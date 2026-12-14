"""UVW convolution with projected weights: triple-backward CUDA and native launch."""

from functools import lru_cache

import torch

from .utils import channel_index, forward_shards, weight_specs

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension, shared_memory_budget
from .....utils.precision import float_literal
from ....utils.layout import build_signed_ij_classes
from ....utils.runtime import DERIVATIVE_STREAM_SOURCE

RECEIVER_RADIAL_TILE = 64
RECEIVER_EDGE_ROWS = 32
RECEIVERS_PER_BLOCK = 4
RECEIVER_FEATURE_COMPONENTS = 8
RECEIVER_PROJECTION_COMPONENTS = 4


def common_cuda(radial_columns):
    return (
        r'''
struct Direction {
    Element value, first, second, mixed;
    __host__ __device__ explicit operator Element() const { return value; }
};

__host__ __device__ inline Element multiply_add(Element a, Element b, Element c) {
    if constexpr (sizeof(Element) == sizeof(float)) return fmaf(a, b, c);
    return fma(a, b, c);
}

__device__ inline Direction input_product(Direction a, Direction b) {
    Element mixed = multiply_add(a.first, b.second, a.second * b.first);
    if constexpr (ProjectionDirections) mixed = multiply_add(a.value, b.mixed, mixed);
    return {a.value * b.value,
            multiply_add(a.first, b.value, a.value * b.first),
            multiply_add(a.second, b.value, a.value * b.second), mixed};
}

__device__ inline void add_product(Direction& sum, Direction a, Direction b, Element scale) {
    const Element value = scale * a.value, first = scale * a.first, second = scale * a.second;
    sum.value = multiply_add(value, b.value, sum.value);
    sum.first = multiply_add(first, b.value, multiply_add(value, b.first, sum.first));
    sum.second = multiply_add(second, b.value, multiply_add(value, b.second, sum.second));
    sum.mixed = multiply_add(first, b.second, multiply_add(second, b.first, sum.mixed));
}

struct Input {
    const Element* value;
    const Element* first;
    const Element* second;

    template<bool Directions = true>
    __device__ Direction load(int64_t i) const {
        if constexpr (Directions)
            return {value[i], first ? first[i] : Element(0),
                    second ? second[i] : Element(0), Element(0)};
        return {value[i], Element(0), Element(0), Element(0)};
    }
};

struct Gradient {
    Element* value;
    Element* direction;
    __device__ bool any() const { return value || direction; }
};

struct Arguments {
    Input x, y, phi, projection, g;
    Gradient dx, dy, dphi, dprojection, dg;
    const int32_t* src;
    const int32_t* dst;
    const Index* feature_edges;
    int64_t edges;
    int radial_dim;
};

enum class Gemm { Weights, EdgeGradient, ProjectionGradient };

template<Gemm Mode>
struct alignas(4 * sizeof(Element)) GemmElement {
    Element value, first, second, mixed;
    __host__ __device__ GemmElement(Element value_ = 0)
        : value(value_), first(0), second(0), mixed(0) {}
    __host__ __device__ GemmElement(Direction x)
        : value(x.value), first(x.first), second(x.second), mixed(x.mixed) {}
    template<Gemm Other>
    __host__ __device__ explicit GemmElement(const GemmElement<Other>& x)
        : value(x.value), first(x.first), second(x.second), mixed(x.mixed) {}
};

template<Gemm Mode>
using GemmOperandB = std::conditional_t<!ProjectionDirections && Mode == Gemm::Weights,
    Element, GemmElement<Mode>>;

// The CUTLASS SIMT mainloop owns the tile movement and the K loop.
// A weight tile carries w, w_r, w_s and w_rs in one accumulator.
template<Gemm Mode>
struct GemmProduct {
    GemmElement<Mode> a, b;

    __host__ __device__ GemmElement<Mode> operator+(GemmElement<Mode> c) const {
        if constexpr (Mode == Gemm::Weights) {
            c.value = multiply_add(a.value, b.value, c.value);
            if constexpr (ProjectionMask & 1)
                c.first = multiply_add(a.value, b.first, c.first);
            c.first = multiply_add(a.first, b.value, c.first);
        }
        if constexpr (Mode == Gemm::ProjectionGradient || (ProjectionMask & 2))
            c.second = multiply_add(a.value, b.second, c.second);
        c.second = multiply_add(a.second, b.value, c.second);
        if constexpr (Mode == Gemm::ProjectionGradient || (ProjectionMask & 1))
            c.mixed = multiply_add(a.second, b.first, c.mixed);
        if constexpr (Mode == Gemm::ProjectionGradient || (ProjectionMask & 2))
            c.mixed = multiply_add(a.first, b.second, c.mixed);
        if constexpr (Mode == Gemm::EdgeGradient)
            c.mixed = multiply_add(a.mixed, b.value, c.mixed);
        if constexpr (Mode == Gemm::ProjectionGradient)
            c.mixed = multiply_add(a.value, b.mixed, c.mixed);
        return c;
    }
};

template<Gemm Mode>
__host__ __device__ GemmProduct<Mode> operator*(GemmElement<Mode> a, GemmElement<Mode> b) {
    return {a, b};
}

constexpr int Tile = 32;
'''
        rf'''constexpr int RadialTile = {radial_columns};
'''
        r'''constexpr int GradientKTile = 256 / RadialTile < 8 ? 8 : 256 / RadialTile;
constexpr int Threads = 128;
constexpr int KTile = 8;
constexpr int ProjectionEdges = 512;

template<class ThreadMap, class Producer, class Value, bool Left, bool RowMajor, int ReductionTile = KTile>
struct TileIterator {
    using Element = Value;
    using Fragment = cutlass::Array<Value, ThreadMap::Iterations::kCount * ThreadMap::kElementsPerAccess>;
    Producer producer;
    cutlass::PitchLinearCoord origin;
    int base = 0;
    int reduction;
    bool enabled = true;

    __device__ TileIterator(Producer make, int k)
        : producer(make), origin(ThreadMap::initial_offset(threadIdx.x)), reduction(k) {}

    __device__ void clear_mask(bool clear) { enabled &= !clear; }
    __device__ TileIterator& operator++() {
        base += ReductionTile;
        return *this;
    }

    __device__ void load(Fragment& fragment) const {
        constexpr bool ReductionContiguous = Left == RowMajor;
        #pragma unroll
        for (int s = 0; s < ThreadMap::Iterations::kStrided; ++s) {
            const int strided = origin.strided() + s * ThreadMap::Delta::kStrided;
            #pragma unroll
            for (int c = 0; c < ThreadMap::Iterations::kContiguous; ++c) {
                #pragma unroll
                for (int e = 0; e < ThreadMap::kElementsPerAccess; ++e) {
                    const int contiguous = origin.contiguous() + c * ThreadMap::Delta::kContiguous + e;
                    const int k = base + (ReductionContiguous ? contiguous : strided);
                    const int outer = ReductionContiguous ? strided : contiguous;
                    Value value{};
                    if (enabled && k < reduction) {
                        if constexpr (Left) value = Value(producer(outer, k));
                        else value = Value(producer(k, outer));
                    }
                    fragment[(s * ThreadMap::Iterations::kContiguous + c) * ThreadMap::kElementsPerAccess + e] = value;
                }
            }
        }
    }
};

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         int WarpRows = (Rows > 64 ? 32 : Rows / 2), int WarpCols = (Cols > 64 ? 32 : Cols / 2)>
using MmaCore = cutlass::gemm::threadblock::DefaultMmaCore<
    cutlass::gemm::GemmShape<Rows, Cols, Mode == Gemm::Weights ? KTile : GradientKTile>,
    cutlass::gemm::GemmShape<WarpRows, WarpCols, Mode == Gemm::Weights ? KTile : GradientKTile>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    GemmElement<Mode>, std::conditional_t<RowA, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>,
    GemmOperandB<Mode>, std::conditional_t<RowB, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>,
    GemmElement<Mode>, cutlass::layout::RowMajor, cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd>;

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         class Core = MmaCore<Mode, RowA, RowB, Rows, Cols>>
using MmaStorage = typename cutlass::gemm::threadblock::MmaBase<
    typename Core::Shape, typename Core::MmaPolicy, 2>::SharedStorage;

struct GradientPair {
    Element second, mixed;
};

template<Gemm Mode>
using TileResult = std::conditional_t<Mode == Gemm::Weights, GemmElement<Mode>, GradientPair>;

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         class Core = MmaCore<Mode, RowA, RowB, Rows, Cols>>
using Accumulator = typename Core::MmaPolicy::Operator::FragmentC;

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         class Core = MmaCore<Mode, RowA, RowB, Rows, Cols>, class MakeA, class MakeB>
__device__ __forceinline__ void accumulate_tile(
    unsigned char* shared, int reduction, MakeA a, MakeB b,
    Accumulator<Mode, RowA, RowB, Rows, Cols, Core>& accum) {
    using Value = GemmElement<Mode>;
    constexpr int ReductionTile = Mode == Gemm::Weights ? KTile : GradientKTile;
    using A = TileIterator<typename Core::IteratorThreadMapA, MakeA, Value, true, RowA, ReductionTile>;
    using B = TileIterator<typename Core::IteratorThreadMapB, MakeB, GemmOperandB<Mode>, false, RowB, ReductionTile>;
    using Mma = cutlass::gemm::threadblock::MmaPipelined<
        typename Core::Shape, A, typename Core::SmemIteratorA, B, typename Core::SmemIteratorB,
        Value, cutlass::layout::RowMajor, typename Core::MmaPolicy>;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto& storage = *reinterpret_cast<MmaStorage<Mode, RowA, RowB, Rows, Cols, Core>*>(shared);
    Mma mma(storage, threadIdx.x, warp, lane);
    mma((reduction + ReductionTile - 1) / ReductionTile, accum, A(a, reduction), B(b, reduction), accum);
    __syncthreads();
}

template<int Cols, class Core>
__device__ __forceinline__ void store_gradient_tile(
    GradientPair* result, const typename Core::MmaPolicy::Operator::FragmentC& accum) {
    using Iterator = typename Core::MmaPolicy::Operator::IteratorC;
    using Writer = cutlass::gemm::warp::MmaSimtTileIterator<
        typename Iterator::Shape, cutlass::gemm::Operand::kC, GradientPair,
        cutlass::layout::RowMajor, typename Iterator::Policy>;
    typename Writer::Fragment output;
    #pragma unroll
    for (int i = 0; i < Writer::Fragment::kElements; ++i) {
        output[i] = {accum[i].second, accum[i].mixed};
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    Writer writer({result, cutlass::layout::RowMajor(Cols)}, lane);
    writer.add_tile_offset({warp % Core::WarpCount::kM, warp / Core::WarpCount::kM});
    writer.store(output);
}

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         class Core = MmaCore<Mode, RowA, RowB, Rows, Cols>, class MakeA, class MakeB>
__device__ TileResult<Mode>* gemm_tile(unsigned char* shared, int reduction, MakeA a, MakeB b) {
    Accumulator<Mode, RowA, RowB, Rows, Cols, Core> accum;
    accum.clear();
    accumulate_tile<Mode, RowA, RowB, Rows, Cols, Core>(shared, reduction, a, b, accum);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto* tile = reinterpret_cast<TileResult<Mode>*>(shared);
    using IteratorC = typename Core::MmaPolicy::Operator::IteratorC;
    if constexpr (Mode == Gemm::Weights) {
        IteratorC writer({tile, cutlass::layout::RowMajor(Cols)}, lane);
        writer.add_tile_offset({warp % Core::WarpCount::kM, warp / Core::WarpCount::kM});
        writer.store(accum);
    } else {
        store_gradient_tile<Cols, Core>(tile, accum);
    }
    __syncthreads();
    return tile;
}

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         class Core = MmaCore<Mode, RowA, RowB, Rows, Cols>>
constexpr int tile_bytes() {
    constexpr int operand_bytes = sizeof(MmaStorage<Mode, RowA, RowB, Rows, Cols, Core>);
    constexpr int output_bytes = sizeof(TileResult<Mode>) * Rows * Cols;
    return operand_bytes > output_bytes ? operand_bytes : output_bytes;
}

__device__ __forceinline__ Direction angular(const Arguments&, int path, int channel, int64_t edge);

struct MixedGradient {
    Element value, direction;

    __device__ void write(Gradient out, int64_t index) const {
        if (out.value) atomicAdd(out.value + index, value);
        if (out.direction) atomicAdd(out.direction + index, direction);
    }
};

'''
    )


SINGLE_TERMINALS = r"""__global__ void uvwconv_weight_phi_triple_backward(Arguments args) {
    extern __shared__ __align__(16) unsigned char shared[];
    const int64_t edge_begin = int64_t(blockIdx.x) * Tile;
    const int radial_begin = int(blockIdx.y) * RadialTile;
    const int rows = min(int64_t(Tile), args.edges - edge_begin);
    const int cols = min(RadialTile, args.radial_dim - radial_begin);
    const auto* gradient = gemm_tile<Gemm::EdgeGradient, true, false, Tile, RadialTile>(shared, WeightDim,
        [&](int row, int w) {
            const auto column = columns[w];
            return row < rows ? angular(args, column.path, column.channel, edge_begin + row) : Direction{};
        },
        [&](int w, int col) {
            return col < cols ? args.projection.load<ProjectionDirections>(int64_t(radial_begin + col) * WeightDim + w) : Direction{};
        });
    for (int i = threadIdx.x; i < Tile * RadialTile; i += blockDim.x) {
        const int row = i / RadialTile, col = i % RadialTile;
        if (row < rows && col < cols) {
            const int64_t offset = (edge_begin + row) * args.radial_dim + radial_begin + col;
            if (args.dphi.value) args.dphi.value[offset] = gradient[i].mixed;
            if (args.dphi.direction) args.dphi.direction[offset] = gradient[i].second;
        }
    }
}

__global__ void uvwconv_weight_projection_triple_backward(Arguments args) {
    extern __shared__ __align__(16) unsigned char shared[];
    const int64_t edge_begin = int64_t(blockIdx.x) * ProjectionEdges;
    const int radial_begin = int(blockIdx.z) * RadialTile;
    const auto tile = path_tiles[blockIdx.y];
    const auto p = paths[tile.path];
    const int reduction = min(int64_t(ProjectionEdges), args.edges - edge_begin);
    const int rows = min(RadialTile, args.radial_dim - radial_begin);
    const int cols = min(Tile, p.channels - tile.channel);
    const auto* gradient = gemm_tile<Gemm::ProjectionGradient, false, true, RadialTile, Tile>(shared, reduction,
        [&](int row, int edge) {
            return row < rows ? args.phi.load((edge_begin + edge) * args.radial_dim + radial_begin + row) : Direction{};
        },
        [&](int edge, int col) {
            return col < cols ? angular(args, tile.path, tile.channel + col, edge_begin + edge) : Direction{};
        });
    for (int i = threadIdx.x; i < RadialTile * Tile; i += blockDim.x) {
        const int row = i / Tile, col = i % Tile;
        if (row < rows && col < cols) {
            const int64_t offset = int64_t(radial_begin + row) * WeightDim + p.weight
                + (tile.channel + col) * p.weight_stride;
            if (args.dprojection.value) atomicAdd(args.dprojection.value + offset, gradient[i].mixed);
            if (args.dprojection.direction) atomicAdd(args.dprojection.direction + offset, gradient[i].second);
        }
    }
}

"""


FEATURE_HELPERS = r"""
__device__ __forceinline__ void add_feature(
    MixedGradient& grad, Direction weighted, Element g, Element sg, Element scale) {
    const Element r = multiply_add(weighted.value, sg, weighted.second * g);
    const Element rs = multiply_add(weighted.first, sg, weighted.mixed * g);
    grad.direction = multiply_add(scale, r, grad.direction);
    grad.value = multiply_add(scale, rs, grad.value);
}

__device__ __forceinline__ void add_node_feature(
    Element& sum, Direction weighted, Direction other, Element scale) {
    const Element rs = multiply_add(weighted.first, other.second,
        multiply_add(weighted.second, other.first, weighted.mixed * other.value));
    sum = multiply_add(scale, rs, sum);
}

template<bool Uniform>
__device__ __forceinline__ void add_edge_feature(
    Gradient out, int64_t offset, MixedGradient grad, int lane, int group, bool valid) {
    int previous = group;
    if constexpr (!Uniform) previous = __shfl_up_sync(0xffffffff, group, 1);
    #pragma unroll
    for (int shift = 16; shift > 0; shift /= 2) {
        Element direction, value;
        if constexpr (!ProjectionDirections && sizeof(Element) == sizeof(float)) {
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                         : "=f"(direction) : "f"(grad.direction), "r"(shift));
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                         : "=f"(value) : "f"(grad.value), "r"(shift));
        } else {
            direction = __shfl_down_sync(0xffffffff, grad.direction, shift);
            value = __shfl_down_sync(0xffffffff, grad.value, shift);
        }
        bool same = true;
        if constexpr (!Uniform) {
            const int other_group = __shfl_down_sync(0xffffffff, group, shift);
            same = lane + shift < 32 && other_group == group;
        }
        if (same) {
            grad.direction += direction;
            grad.value += value;
        }
    }
    if (valid && (lane == 0 || (!Uniform && previous != group))) grad.write(out, offset);
}

"""


def feature_cuda(cases, tile_table, scratch_stride):
    return (
        rf'''template<bool Dense>
__global__ void uvwconv_weight_features_triple_backward(Arguments args) {{
    extern __shared__ __align__(16) unsigned char shared[];
    auto tile = {tile_table};
    const auto path = paths[tile.path];
    const Index edge_tiles = Index((args.edges + Tile - 1) / Tile);
    const int channel_tiles = int((int64_t(path.channels) + Tile - 1) / Tile);
    const Index task = Index(tile.channel / Tile) * edge_tiles + Index(blockIdx.x);
    tile.channel = int(task % channel_tiles) * Tile;
    const int64_t edge_begin = int64_t(task / channel_tiles) * Tile;
    const bool source_order = source_order_for_path(args, tile.path);
    const int rows = min(int64_t(Tile), args.edges - edge_begin);
    constexpr int MmaBytes = tile_bytes<Gemm::Weights, true, true, Tile, Tile>();
    auto* edge_ids = reinterpret_cast<Index*>(shared + MmaBytes);
    auto* publish_scratch = reinterpret_cast<Element*>(edge_ids + Tile)
        + (threadIdx.x / 32) * {scratch_stride};
    const int channels = min(Tile, path.channels - tile.channel);
    // A producer warp owns two groups of rows. The GEMM barriers make these
    // IDs visible to the later CG pass, whose warp stripes differ.
    if (threadIdx.x % KTile == 0) {{
        #pragma unroll
        for (int row = threadIdx.x / KTile; row < Tile; row += Threads / KTile)
            edge_ids[row] = row < rows
                ? Index(source_order ? args.feature_edges[edge_begin + row] : edge_begin + row) : Index(0);
    }}
    __syncwarp();
    const auto* weights = gemm_tile<Gemm::Weights, true, true, Tile, Tile>(shared, args.radial_dim,
        [&](int row, int k) {{
            if (row >= rows) return Direction{{}};
            const int64_t edge = edge_ids[row];
            return args.phi.load(edge * args.radial_dim + k);
        }},
        [&](int k, int col) {{
            const int channel = tile.channel + col;
            return channel < path.channels
                ? args.projection.load<ProjectionDirections>(int64_t(k) * WeightDim + path.weight + channel * path.weight_stride)
                : Direction{{}};
        }});
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int channel = tile.channel + lane;
    const bool valid = channel < path.channels;
    switch (tile.path) {{
'''
        f"{cases}\n"
        r'''    }
}
'''
    )


def angular_source(specs):
    branches = []
    for path, spec in enumerate(specs):
        terms = spec["terms"]
        if not terms:
            continue
        x_components, y_components, g_components = (sorted({term[axis] for term in terms}) for axis in range(3))
        loads = [
            f"        const int64_t x = int64_t(args.src[edge]) * XDim + {spec['x_offset']} + {channel_index(spec, 'x')} * {spec['d1']};",
            f"        const int64_t y = edge * YDim + {spec['y_offset']} + {channel_index(spec, 'y')} * {spec['d2']};",
            f"        const int64_t g = int64_t(args.dst[edge]) * GDim + {spec['out_offset']} + {channel_index(spec, 'out')} * {spec['d3']};",
        ]
        loads.extend(f"        const Direction x{i} = args.x.load(x + {i});" for i in x_components)
        loads.extend(f"        const Direction y{j} = args.y.load(y + {j});" for j in y_components)
        loads.extend(f"        Direction z{k}{{}};" for k in g_components)
        contraction = [
            f"        add_product(z{k}, x{i}, y{j}, {float_literal(scale)});"
            for i, j, k, scale in terms
        ]
        reduction = []
        for k in g_components:
            reduction.extend((
                f"        const Element g{k} = args.g.value[g + {k}];",
                f"        const Element s{k} = args.g.second ? args.g.second[g + {k}] : Element(0);",
                f"        result.value = multiply_add(z{k}.value, g{k}, result.value);",
                f"        result.first = multiply_add(z{k}.first, g{k}, result.first);",
                f"        result.second = multiply_add(z{k}.second, g{k}, multiply_add(z{k}.value, s{k}, result.second));",
                f"        result.mixed = multiply_add(z{k}.mixed, g{k}, multiply_add(z{k}.first, s{k}, result.mixed));",
            ))
        branches.extend((f"    case {path}: {{", *loads, *contraction, *reduction, "        break;", "    }"))
    cases = "\n".join(branches)
    return f"""
__device__ __forceinline__ Direction angular(const Arguments& args, int path, int channel, int64_t edge) {{
    Direction result{{}};
    switch (path) {{
{cases}
    }}
    return result;
}}
"""


FEATURE_TRAVERSAL = r"""
template<int DX, bool Uniform>
__device__ __forceinline__ void publish_dx(
    const Arguments& args, int64_t x, MixedGradient (&sum)[DX],
    int lane, int group, bool valid) {
    #pragma unroll
    for (int i = 0; i < DX; ++i) {
        add_edge_feature<Uniform>(args.dx, x + i, sum[i], lane, group, valid);
        sum[i] = MixedGradient{};
    }
}

template<int DG, int OutChannels>
__device__ __forceinline__ void publish_dg(
    Element* output, int64_t g, Element (&sum)[DG], Element* scratch, int channels) {
    if constexpr (DG > 1 && DG <= MaxPublishComponents && OutChannels % 32 == 0) {
        if (channels == Tile) {
            const int lane = threadIdx.x % 32;
            #pragma unroll
            for (int k = 0; k < DG; ++k) {
                scratch[lane * DG + k] = sum[k];
                sum[k] = Element(0);
            }
            __syncwarp();
            Element* target = output + g - lane * DG;
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if ((reinterpret_cast<uintptr_t>(target) & 15) == 0) {
                #pragma unroll
                for (int i = lane; i < Tile * DG / 4; i += Tile)
                    atomicAdd(reinterpret_cast<float4*>(target) + i,
                        reinterpret_cast<const float4*>(scratch)[i]);
            } else
            #endif
            {
                #pragma unroll
                for (int i = lane; i < Tile * DG; i += Tile)
                    atomicAdd(target + i, scratch[i]);
            }
            __syncwarp();
            return;
        }
    }
    #pragma unroll
    for (int k = 0; k < DG; ++k) {
        atomicAdd(output + g + k, sum[k]);
        sum[k] = Element(0);
    }
}

"""


def feature_contracts(specs, omit=()):
    code = []
    for path, spec in enumerate(specs):
        if path in omit:
            continue
        terms = spec["terms"]
        used_x, used_y, used_g = (sorted({t[axis] for t in terms}) for axis in range(3))
        lines = [
            f"__device__ __forceinline__ void feature_contract_{path}(",
            "    const Arguments& args, bool valid, int lane, int channel, int64_t x, int64_t y, int64_t g,",
            "    Direction w, Element* sum_g, MixedGradient* sum_dx) {",
            "    const bool need_x = args.dx.any(), need_y = args.dy.any(), need_g = args.dg.value;",
        ]
        for k in used_g:
            lines.extend((
                f"    const Element g{k} = valid && (need_x || need_y) ? args.g.value[g + {k}] : Element(0);",
                f"    const Element sg{k} = valid && (need_x || need_y) && args.g.second ? args.g.second[g + {k}] : Element(0);",
            ))
        lines.append("    if (valid && need_x) {")
        for j in used_y:
            lines.extend(("        {", f"            const Direction wy{j} = input_product(args.y.load(y + {j}), w);"))
            lines.extend(f"            add_feature(sum_dx[{i}], wy{j}, g{k}, sg{k}, {float_literal(c)});"
                         for i, inp, k, c in terms if inp == j)
            lines.append("        }")
        lines.extend(("    }", "    if (need_y || need_g) {"))
        lines.extend(f"        const Direction wx{i} = valid ? input_product(args.x.load(x + {i}), w) : Direction{{}};"
                     for i in used_x)
        lines.append("        if (need_y) {")
        for j in used_y:
            lines.extend(("            {", "                MixedGradient dy{};"))
            lines.extend(f"                add_feature(dy, wx{i}, g{k}, sg{k}, {float_literal(c)});"
                         for i, inp, k, c in terms if inp == j)
            lines.extend((f"                add_edge_feature<{str(spec['out_channels'] % 32 == 0).lower()}>(args.dy, y + {j}, dy, lane, channel / {spec['out_channels']}, valid);", "            }"))
        lines.append("        }")
        lines.append("        if (valid && need_g) {")
        for j in used_y:
            lines.extend(("            {", f"                const Direction y{j} = args.y.load(y + {j});"))
            lines.extend(f"                add_node_feature(sum_g[{k}], wx{i}, y{j}, {float_literal(c)});"
                         for i, inp, k, c in terms if inp == j)
            lines.append("            }")
        lines.append("        }")
        lines.extend(("    }", "}"))
        code.extend(lines)
    return "\n".join(code)


def grouped_feature_contracts(specs, grouped):
    source = [r"""struct AngularTerm {
    uint16_t left, right;
    Element scale;
};

struct AngularRows {
    const int* offsets;
    const AngularTerm* terms;
};

struct FeatureTerms {
    AngularRows x, y, g;
};

"""]
    for path in grouped:
        spec = specs[path]
        tables = []
        for axis, side in enumerate(("x", "y", "g")):
            dims = (spec["d1"], spec["d2"], spec["d3"])
            groups = [[] for _ in range(dims[axis])]
            for term in spec["terms"]:
                component = term[axis]
                left, right = (term[other] for other in range(3) if other != axis)
                groups[component].append(f"{{{left}, {right}, {float_literal(term[3])}}}")
            offsets = [0]
            for group in groups:
                offsets.append(offsets[-1] + len(group))
            name = f"feature_{side}_{path}"
            offset_values = ", ".join(str(i) for i in offsets)
            entries = ", ".join(term for group in groups for term in group) or "{0, 0, 0.f}"
            source.append(f"__device__ const int {name}_rows[] = {{{offset_values}}};")
            source.append(f"__device__ const AngularTerm {name}_terms[] = {{{entries}}};")
            tables.append(f"{{{name}_rows, {name}_terms}}")
        source.extend((
            f"__device__ __forceinline__ FeatureTerms feature_terms_{path}() {{",
            f"    return {{{', '.join(tables)}}};",
            "}",
        ))
    return "\n".join(source)


PLANNED_FEATURE = r"""constexpr int feature_group_width(int channels) {
    int width = 32;
    while (channels % width != 0) width /= 2;
    return width;
}

struct EdgeDirection {
    Element value, first, second;

    __device__ Direction unpack() const { return {value, first, second, Element(0)}; }
};

template<bool Staged>
__device__ Direction read_direction(Input operand, int64_t offset, const EdgeDirection* scratch, int component) {
    if constexpr (Staged) return scratch[component].unpack();
    return operand.load(offset + component);
}

template<int OutChannels>
__device__ __forceinline__ Direction reduce_cotangent(Direction h, int lane, int end) {
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        if (step >= OutChannels) continue;
        const Direction other{
            __shfl_down_sync(0xffffffffu, h.value, step),
            __shfl_down_sync(0xffffffffu, h.first, step),
            __shfl_down_sync(0xffffffffu, h.second, step),
            __shfl_down_sync(0xffffffffu, h.mixed, step),
        };
        if (lane + step < end) {
            h.value += other.value;
            h.first += other.first;
            h.second += other.second;
            h.mixed += other.mixed;
        }
    }
    return h;
}

template<bool Staged>
__device__ __forceinline__ void apply_cotangent(
    MixedGradient& out, const AngularRows& rows, int component, Input operand, int64_t offset,
    const EdgeDirection* input, const Direction* angle) {
    for (int t = rows.offsets[component]; t < rows.offsets[component + 1]; ++t) {
        const auto term = rows.terms[t];
        const auto a = read_direction<Staged>(operand, offset, input, term.left);
        const auto h = angle[term.right];
        const Element direction = multiply_add(a.second, h.value, a.value * h.second);
        const Element value = multiply_add(a.first, h.second,
            multiply_add(a.second, h.first, a.value * h.mixed));
        out.direction = multiply_add(term.scale, direction, out.direction);
        out.value = multiply_add(term.scale, value, out.value);
    }
}

template<bool Staged>
__device__ __forceinline__ Direction node_angle(
    const Arguments& args, const AngularRows& rows, int component, int64_t x, int64_t y,
    const EdgeDirection* input_x, const EdgeDirection* input_y) {
    Direction z{};
    for (int t = rows.offsets[component]; t < rows.offsets[component + 1]; ++t) {
        const auto term = rows.terms[t];
        add_product(z,
            read_direction<Staged>(args.x, x, input_x, term.left),
            read_direction<Staged>(args.y, y, input_y, term.right), term.scale);
    }
    return z;
}

template<int XOffset, int YOffset, int GOffset, int DX, int DY, int DG,
         int EdgeChannels, int OutChannels, auto Contract, bool ShareAngles = false, bool StageInputs = false>
__device__ __forceinline__ void apply_feature_tile(
    const Arguments& args, const GemmElement<Gemm::Weights>* weights,
    int64_t edge_begin, int rows, int channel, bool valid, int warp, int lane, const Index* edge_ids,
    Element* publish_scratch, int channels, FeatureTerms terms = {}) {
    constexpr int RowsPerWarp = Tile / (Threads / 32);
    constexpr int MinGroup = ShareAngles ? feature_group_width(OutChannels) : 1;
    constexpr int ComponentsPerLane = (DX + MinGroup - 1) / MinGroup;
    const int input_channel = channel / OutChannels;
    const int tile_channel = channel - lane;
    const int group = ShareAngles ? input_channel - tile_channel / OutChannels : 0;
    const int first_lane = max(0, input_channel * OutChannels - tile_channel);
    const int end_lane = min(32, (input_channel + 1) * OutChannels - tile_channel);
    const int group_width = end_lane - first_lane;
    const int group_lane = lane - first_lane;
    constexpr int GroupFloats = 4 * DG + (StageInputs ? 3 * (DX + DY) : 0);
    auto* angle = reinterpret_cast<Direction*>(publish_scratch + group * GroupFloats);
    auto* x_components = reinterpret_cast<EdgeDirection*>(angle + DG);
    auto* y_components = x_components + DX;

    const bool need_x = args.dx.any(), need_y = args.dy.any(), need_g = args.dg.value;
    int last_source = -1, last_receiver = -1;
    MixedGradient sum_x[ComponentsPerLane]{};
    Element sum_g[DG]{};
    const auto commit_x = [&](int source) {
        const int64_t base = int64_t(source) * XDim + XOffset + (input_channel / EdgeChannels) * DX;
        if constexpr (ShareAngles) {
            if (!valid) return;
            #pragma unroll
            for (int slot = 0; slot < ComponentsPerLane; ++slot) {
                const int component = group_lane + slot * group_width;
                if (component < DX) sum_x[slot].write(args.dx, base + component);
                sum_x[slot] = MixedGradient{};
            }
        } else {
            publish_dx<DX, (EdgeChannels * OutChannels) % 32 == 0>(
                args, base, sum_x, lane, input_channel / EdgeChannels, valid);
        }
    };
    const auto commit_g = [&](int receiver) {
        const int64_t base = int64_t(receiver) * GDim + GOffset + (channel % OutChannels) * DG;
        publish_dg<DG, OutChannels>(args.dg.value, base, sum_g, publish_scratch, channels);
    };
    for (int row = warp * RowsPerWarp; row < min((warp + 1) * RowsPerWarp, rows); ++row) {
        const int64_t edge = edge_ids[row];
        const int source = args.src[edge], receiver = args.dst[edge];
        if (need_x && last_source >= 0 && source != last_source) commit_x(last_source);
        if (need_g && valid && last_receiver >= 0 && receiver != last_receiver) commit_g(last_receiver);
        last_source = source;
        last_receiver = receiver;
        const int64_t x = int64_t(source) * XDim + XOffset + (input_channel / EdgeChannels) * DX;
        const int64_t y = edge * YDim + YOffset + (input_channel % EdgeChannels) * DY;
        const int64_t g = int64_t(receiver) * GDim + GOffset + (channel % OutChannels) * DG;
        const auto weight = weights[row * Tile + lane];
        const Direction w{weight.value, weight.first, weight.second,
                          ProjectionDirections ? weight.mixed : Element(0)};
        if constexpr (ShareAngles) {
            if constexpr (StageInputs) {
                if (valid && (need_y || need_g)) {
                    for (int i = group_lane; i < DX; i += group_width) {
                        const auto value = args.x.load(x + i);
                        x_components[i] = {value.value, value.first, value.second};
                    }
                }
                if (valid && (need_x || need_g)) {
                    for (int j = group_lane; j < DY; j += group_width) {
                        const auto value = args.y.load(y + j);
                        y_components[j] = {value.value, value.first, value.second};
                    }
                }
                if (!(need_x || need_y)) __syncwarp();
            }
            if (need_x || need_y) {
                #pragma unroll
                for (int k = 0; k < DG; ++k) {
                    Direction h{};
                    if (valid) {
                        const Element seed = args.g.value[g + k];
                        const Element change = args.g.second ? args.g.second[g + k] : Element(0);
                        h = {seed * w.value, seed * w.first,
                             multiply_add(seed, w.second, change * w.value),
                             multiply_add(seed, w.mixed, change * w.first)};
                    }
                    h = reduce_cotangent<OutChannels>(h, lane, end_lane);
                    if (group_lane == 0) angle[k] = h;
                }
                __syncwarp();
                if (valid && need_x) {
                    #pragma unroll
                    for (int slot = 0; slot < ComponentsPerLane; ++slot) {
                        const int component = group_lane + slot * group_width;
                        if (component < DX) apply_cotangent<StageInputs>(sum_x[slot], terms.x, component, args.y, y, y_components, angle);
                    }
                }
                if (valid && need_y) {
                    for (int component = group_lane; component < DY; component += group_width) {
                        MixedGradient result{};
                        apply_cotangent<StageInputs>(result, terms.y, component, args.x, x, x_components, angle);
                        result.write(args.dy, y + component);
                    }
                }
                __syncwarp();
            }
            if (need_g) {
                if (valid) {
                    for (int component = group_lane; component < DG; component += group_width)
                        angle[component] = node_angle<StageInputs>(args, terms.g, component, x, y, x_components, y_components);
                }
                __syncwarp();
                if (valid) {
                    #pragma unroll
                    for (int k = 0; k < DG; ++k) {
                        const Direction z = angle[k];
                        sum_g[k] = multiply_add(w.value, z.mixed,
                            multiply_add(w.first, z.second,
                            multiply_add(w.second, z.first,
                            multiply_add(w.mixed, z.value, sum_g[k]))));
                    }
                }
                __syncwarp();
            }
        } else {
            Contract(args, valid, lane, channel, x, y, g, w, sum_g, sum_x);
        }
    }
    if (need_x && last_source >= 0) commit_x(last_source);
    if (need_g && valid && last_receiver >= 0) commit_g(last_receiver);
}

"""

def feature_plan(specs):
    plan = {}
    for path, spec in enumerate(specs):
        width = spec["out_channels"]
        if width % 32:
            continue
        groups = 1
        angular = spec["d1"] + spec["d2"] + spec["d3"]
        eliminated = (32 - groups) * len(spec["terms"])
        reuse_cost = (2 * 32 + 8) * angular
        if eliminated <= reuse_cost:
            continue
        directions = 4 * spec["d3"]
        staged = groups * (directions + 3 * (spec["d1"] + spec["d2"]))
        plan[path] = (staged <= 1792, staged if staged <= 1792 else groups * directions)
    if 0 < len(plan) < len(specs) and len({len(spec["terms"]) > 32 for spec in specs}) == 1:
        # Reuse may repartition the existing launches, with the same launch count.
        return {}
    return plan


@lru_cache(maxsize=32)
def feature_reuse_tiles(op):
    specs = weight_specs(op.meta)
    return sum((specs[path]["channels"] + 31) // 32 for path in feature_plan(specs))


def feature_source(specs, plan):
    # Separate register budgets when the generated CG paths differ in size.
    dense = [path in plan for path in range(len(specs))] if plan else [len(spec["terms"]) > 32 for spec in specs]
    groups = ([], [])
    for path, spec in enumerate(specs):
        groups[dense[path]].extend(f"{{{path}, {col}}}" for col in range(0, spec["channels"], 32))
    split = all(groups)

    cases = []
    for path, spec in enumerate(specs):
        offsets = ", ".join(str(spec[key]) for key in ("x_offset", "y_offset", "out_offset", "d1", "d2", "d3", "edge_channels", "out_channels"))
        extra = ""
        contract = f"feature_contract_{path}"
        if path in plan:
            contract = f"nullptr, true, {str(plan[path][0]).lower()}"
            extra = f", feature_terms_{path}()"
        calls = [
            f"    case {path}:",
            f"        apply_feature_tile<{offsets}, {contract}>(",
            f"            args, weights, edge_begin, rows, channel, valid, warp, lane, edge_ids, publish_scratch, channels{extra});",
            "        break;",
        ]
        if split:
            guard = "Dense" if dense[path] else "!Dense"
            calls[1:3] = [f"        if constexpr ({guard}) {{",
                          *("    " + line for line in calls[1:3]), "        }"]
        cases.extend(calls)
    tile_table = "path_tiles[blockIdx.y]"
    tables = ""
    if split:
        tables = "\n".join(f"__device__ const Column feature_tiles_{tag}[] = {{ {', '.join(group)} }};"
                           for tag, group in zip(("small", "dense"), groups)) + "\n\n"
        tile_table = "Dense ? feature_tiles_dense[blockIdx.y] : feature_tiles_small[blockIdx.y]"
        launch = "\n".join(
            f"        dim3 feature_{tag}_grid(edge_tiles, {len(group)});\n"
            f"        uvwconv_weight_features_triple_backward<{flag}><<<feature_{tag}_grid, Threads, shared, stream>>>(args);"
            for tag, group, flag in zip(("small", "dense"), groups, ("false", "true"))
        )
    else:
        launch = """        dim3 features_grid(edge_tiles, NumPathTiles);
        uvwconv_weight_features_triple_backward<false><<<features_grid, Threads, shared, stream>>>(args);"""
    order_cases = "\n".join(
        f"    case {path}: return source_outputs * {spec['d1']} > receiver_outputs * {spec['d3']};"
        for path, spec in enumerate(specs)
    )
    order = f"""
__device__ __forceinline__ bool source_order_for_path(const Arguments& args, int path) {{
    const int source_outputs = int(args.dx.value != nullptr) + int(args.dx.direction != nullptr);
    const int receiver_outputs = int(args.dg.value != nullptr);
    switch (path) {{
{order_cases}
    }}
    return false;
}}
"""
    contracts = grouped_feature_contracts(specs, plan) + "\n" + feature_contracts(specs, plan)
    scratch_stride = "FeatureScratchFloats" if plan else "Tile * MaxPublishComponents"
    kernel = tables + feature_cuda("\n".join(cases), tile_table, scratch_stride)
    source = FEATURE_HELPERS + order + contracts
    return source + "\n" + FEATURE_TRAVERSAL + PLANNED_FEATURE + "\n" + kernel, launch


SHARED_TERMINAL_ANGLE = r'''
template<int Edges, int Threads, bool NeedProjection, int DX, int DY, int DG,
         int XOffset, int YOffset, int GOffset, int EdgeChannels, int OutChannels, auto Contract>
__device__ __forceinline__ void fill_shared_angle(
    const Arguments& args, int64_t edge_begin, int rows, int first_col, int cols,
    unsigned char* storage, PackedAngle angle) {
    static_assert(Edges % 32 == 0);
    using PanelValue = GemmElement<Gemm::Weights>;
    constexpr int EdgeParts = Edges / 32;
    constexpr int Pitch = Edges + 1;
    constexpr int Warps = Threads / 32;
    constexpr int RowsPerWarp = Edges / Warps;
    auto* z = reinterpret_cast<PanelValue*>(storage);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group_begin = first_col / OutChannels;
    const int groups = (first_col + cols - 1) / OutChannels - group_begin + 1;

    // Produce one angular component for 32 edges in each warp.
    for (int job = warp; job < groups * DG * EdgeParts; job += Warps) {
        const int row = (job % EdgeParts) * 32 + lane;
        if (row >= rows) continue;
        const int field = job / EdgeParts;
        const int group = group_begin + field / DG;
        const int64_t edge = edge_begin + row;
        const int64_t x = int64_t(args.src[edge]) * XDim + XOffset + (group / EdgeChannels) * DX;
        const int64_t y = edge * YDim + YOffset + (group % EdgeChannels) * DY;
        z[field * Pitch + row] = PanelValue(Contract(args, x, y, field % DG));
    }
    __syncthreads();

    const int channel = first_col + lane;
    const int group = channel / OutChannels - group_begin;
    const int out = channel % OutChannels;
    #pragma unroll 1
    for (int i = 0; i < RowsPerWarp; ++i) {
        const int row = warp * RowsPerWarp + i;
        Direction q{};
        if (row < rows && lane < cols) {
            const int64_t g = int64_t(args.dst[edge_begin + row]) * GDim + GOffset + out * DG;
            #pragma unroll
            for (int k = 0; k < DG; ++k) {
                const auto v = z[(group * DG + k) * Pitch + row];
                const Element primal = args.g.value[g + k];
                const Element second = args.g.second ? args.g.second[g + k] : Element(0);
                if constexpr (ProjectionDirections || NeedProjection) {
                    q.value = multiply_add(v.value, primal, q.value);
                    q.first = multiply_add(v.first, primal, q.first);
                }
                q.second = multiply_add(v.second, primal, multiply_add(v.value, second, q.second));
                q.mixed = multiply_add(v.mixed, primal, multiply_add(v.first, second, q.mixed));
            }
        }
        angle(row, lane, q);
    }
}

'''


def terminal_cuda(pair_contractions, pair_cases, native_phi_cases, shared, registers_per_sm):
    attributes = (
        f"__maxnreg__(std::min(255, {registers_per_sm} / TerminalLayout<Edges>::Threads "
        "* (Edges <= PhiRadial ? 3 : 4) / 4)) "
        if registers_per_sm else ""
    )
    return (
        r'''
constexpr int TerminalRadial = RadialTile;
constexpr int NativePhiThreads = 128;
constexpr int NativePhiRows = std::min(128, std::max(32, NativePhiThreads * 32 / TerminalRadial));
constexpr int PhiRadial = TerminalRadial < 64 ? TerminalRadial : 64;
constexpr int PhiHalves = (TerminalRadial + PhiRadial - 1) / PhiRadial;

template<Gemm Mode, bool EdgeGradient, int Rows, int Cols>
using DirectCoreBase = cutlass::gemm::threadblock::DefaultMmaCore<
    cutlass::gemm::GemmShape<Rows, Cols, GradientKTile>,
    cutlass::gemm::GemmShape<Rows / 4, Cols / 2, GradientKTile>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    std::conditional_t<EdgeGradient, GemmElement<Gemm::Weights>, GemmElement<Mode>>,
    std::conditional_t<EdgeGradient, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>,
    std::conditional_t<EdgeGradient, GemmElement<Mode>, GemmElement<Gemm::Weights>>,
    std::conditional_t<EdgeGradient, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>,
    GemmElement<Mode>, cutlass::layout::RowMajor, cutlass::arch::OpClassSimt, 2,
    cutlass::arch::OpMultiplyAdd>;

template<Gemm Mode, bool EdgeGradient, int Rows, int Cols>
struct DirectCore : DirectCoreBase<Mode, EdgeGradient, Rows, Cols> {
    using Base = DirectCoreBase<Mode, EdgeGradient, Rows, Cols>;
    using Warp = typename Base::MmaPolicy::Operator;
    struct MmaPolicy {
        using Operator = cutlass::gemm::warp::MmaSimt<typename Warp::Shape,
            typename Base::ElementA, typename Base::LayoutA,
            typename Base::ElementB, typename Base::LayoutB,
            typename Base::ElementC, typename Base::LayoutC, typename Warp::Policy>;
    };
};

template<int Edges>
struct TerminalLayout {
    // Bypass the double-buffered staging when its reduction tile is wide.
    static constexpr bool Direct = ProjectionDirections && GradientKTile > 8;
    static constexpr int AngleStride = Tile + int(Direct);
    static constexpr int ProjectionRows = Edges < TerminalRadial ? Edges : TerminalRadial;
    using PipelinedPhiCore = MmaCore<Gemm::EdgeGradient, true, false, Edges, PhiRadial, Edges / 4, PhiRadial / 2>;
    using PipelinedProjectionCore = MmaCore<Gemm::ProjectionGradient, false, true,
        ProjectionRows, Tile, ProjectionRows / 4, Tile / 2>;
    using PhiCore = std::conditional_t<Direct,
        DirectCore<Gemm::EdgeGradient, true, Edges, PhiRadial>, PipelinedPhiCore>;
    using ProjectionCore = std::conditional_t<Direct,
        DirectCore<Gemm::ProjectionGradient, false, ProjectionRows, Tile>, PipelinedProjectionCore>;
    static constexpr int Threads = PhiCore::kThreads;
    static_assert(Threads == ProjectionCore::kThreads);
    static constexpr bool ParkMixed = Edges == 128 && !Direct;
    static constexpr int PhiBytes = Direct
        ? std::max(PhiRadial * AngleStride * int(sizeof(GemmElement<Gemm::EdgeGradient>)),
                   Edges * PhiRadial * int(sizeof(GradientPair)))
        : tile_bytes<Gemm::EdgeGradient, true, false, Edges, PhiRadial, PipelinedPhiCore>();
    static constexpr int ProjectionBytes = Direct
        ? Edges * (ProjectionRows + 1) * int(sizeof(GemmElement<Gemm::ProjectionGradient>))
        : tile_bytes<Gemm::ProjectionGradient, false, true, ProjectionRows, Tile, PipelinedProjectionCore>();
    static constexpr int Scratch = PhiBytes > ProjectionBytes ? PhiBytes : ProjectionBytes;
    static constexpr int Payload = Scratch + sizeof(GemmElement<Gemm::Weights>) * Edges * AngleStride;
    static constexpr int SharedBytes = Payload + (ParkMixed ? PhiHalves * Edges * PhiRadial * sizeof(Element) : 0);
};

template<Gemm Mode, class Core, class Load>
__device__ __forceinline__ void accumulate_direct_terminal(
    unsigned char* shared, int angle_stride, GemmElement<Gemm::Weights>* angle,
    int reduction, Load load, typename Core::MmaPolicy::Operator::FragmentC& accum) {
    constexpr bool EdgeGradient = Mode == Gemm::EdgeGradient;
    constexpr int Outer = EdgeGradient ? Core::Shape::kN : Core::Shape::kM;
    const int stride = EdgeGradient ? angle_stride : Outer + 1;
    using Mma = typename Core::MmaPolicy::Operator;
    auto* operand = reinterpret_cast<GemmElement<Mode>*>(shared);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (int i = tid; i < reduction * Outer; i += Core::kThreads) {
        if constexpr (EdgeGradient)
            operand[i / reduction * stride + i % reduction] = GemmElement<Mode>(load(i % reduction, i / reduction));
        else
            operand[i / Outer * stride + i % Outer] = GemmElement<Mode>(load(i % Outer, i / Outer));
    }
    __syncthreads();
    const auto ref_a = [&] {
        if constexpr (EdgeGradient) return typename Mma::IteratorA::TensorRef(
            angle, cutlass::layout::RowMajor(angle_stride));
        else return typename Mma::IteratorA::TensorRef(
            operand, cutlass::layout::ColumnMajor(stride));
    };
    const auto ref_b = [&] {
        if constexpr (EdgeGradient) return typename Mma::IteratorB::TensorRef(
            operand, cutlass::layout::ColumnMajor(stride));
        else return typename Mma::IteratorB::TensorRef(
            angle, cutlass::layout::RowMajor(angle_stride));
    };
    typename Mma::IteratorA a(ref_a(), lane);
    typename Mma::IteratorB b(ref_b(), lane);
    a.add_tile_offset({warp % Core::WarpCount::kM, 0});
    b.add_tile_offset({0, warp / Core::WarpCount::kM});
    Mma mma;
    #pragma unroll 2
    for (int k = 0; k < reduction; ++k) {
        typename Mma::FragmentA va;
        typename Mma::FragmentB vb;
        a.load(va);
        b.load(vb);
        mma(accum, va, vb, accum);
        ++a;
        ++b;
    }
    __syncthreads();
}


__device__ __forceinline__ void add_seed_product(
    Direction& q, Direction x, Element g, Element sg, Element c) {
    const Element x0 = c * x.value, xr = c * x.first, xs = c * x.second;
    q.value = multiply_add(x0, g, q.value);
    q.first = multiply_add(xr, g, q.first);
    q.second = multiply_add(x0, sg, multiply_add(xs, g, q.second));
    q.mixed = multiply_add(xr, sg, q.mixed);
}

template<bool NeedProjection>
__device__ __forceinline__ void add_edge_angle(Direction& angle, Direction q, Direction y) {
    if constexpr (ProjectionDirections || NeedProjection) {
        angle.value = multiply_add(q.value, y.value, angle.value);
        angle.first = multiply_add(q.first, y.value, multiply_add(q.value, y.first, angle.first));
    }
    angle.second = multiply_add(q.second, y.value, multiply_add(q.value, y.second, angle.second));
    angle.mixed = multiply_add(q.mixed, y.value,
        multiply_add(q.first, y.second, multiply_add(q.second, y.first, angle.mixed)));
}

template<int Edges>
struct PhiLayout {
    static constexpr int WarpCols = TerminalRadial < 64 ? TerminalRadial : 64;
    static constexpr int WarpRows = Edges * (TerminalRadial / WarpCols) / (NativePhiThreads / 32);
    using Core = cutlass::gemm::threadblock::DefaultMmaCore<
        cutlass::gemm::GemmShape<Edges, TerminalRadial, 8>,
        cutlass::gemm::GemmShape<WarpRows, WarpCols, 8>,
        cutlass::gemm::GemmShape<1, 1, 1>,
        Element, cutlass::layout::ColumnMajor, Element, cutlass::layout::RowMajor,
        Element, cutlass::layout::RowMajor, cutlass::arch::OpClassSimt, 2,
        cutlass::arch::OpMultiplyAdd>;
    using Mma = typename Core::MmaPolicy::Operator;
    static constexpr int Threads = Core::kThreads;
    static constexpr int AnglePlane = Tile * (Edges + 4);
    static constexpr int ProjectionStride = TerminalRadial + 4;
    static constexpr int ProjectionPlane = Tile * ProjectionStride;
    static constexpr int OutputPlane = Edges * TerminalRadial;
    static constexpr int SharedBytes = sizeof(Element) *
        (2 * AnglePlane + ProjectionPlane + OutputPlane);
    static_assert(Edges % (Threads / 32) == 0);
};

struct PackedAngle {
    GemmElement<Gemm::Weights>* pointer;
    int stride;
    __device__ __forceinline__ void operator()(int row, int lane, Direction value) const {
        pointer[row * stride + lane] = GemmElement<Gemm::Weights>(value);
    }
};

template<int Edges>
struct PhiAngle {
    Element* second;
    Element* mixed;
    __device__ __forceinline__ void operator()(int row, int lane, Direction value) const {
        const int offset = lane * (Edges + 4) + row;
        second[offset] = value.second;
        mixed[offset] = value.mixed;
    }
};

template<int Edges, int ConsumerThreads, int XOffset, int GOffset, int DX, int DG,
         int EdgeChannels, int OutChannels, auto Contract, class Store>
__device__ __forceinline__ void fill_angular_panel(
    const Arguments& args, int64_t edge_begin, int rows, int channel, bool valid,
    Store angle) {
    constexpr int RowsPerWarp = Edges / (ConsumerThreads / 32);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int start = warp * RowsPerWarp, end = (warp + 1) * RowsPerWarp;
    int row = start;
    if (valid) {
        for (; row < min(rows, end);) {
            const int source = args.src[edge_begin + row];
            const int receiver = args.dst[edge_begin + row];
            int stop = row + 1;
            for (; stop < min(rows, end); ++stop) {
                if (args.src[edge_begin + stop] != source || args.dst[edge_begin + stop] != receiver) break;
            }
            const int64_t x = int64_t(source) * XDim + XOffset + (channel / (EdgeChannels * OutChannels)) * DX;
            const int64_t g = int64_t(receiver) * GDim + GOffset + (channel % OutChannels) * DG;
            Contract(args, x, g, channel, edge_begin, row, stop, lane, angle);
            row = stop;
        }
    }
    for (; row < end; ++row) angle(row, lane, Direction{});
}

'''
        f"{shared}{pair_contractions}\n"
        r'''
template<int Edges, bool NeedProjection>
'''
        f"__global__ {attributes}void uvwconv_weight_shared_q_triple_backward(Arguments args) {{"
        r'''
    using Layout = TerminalLayout<Edges>;
    using PhiAccum = Accumulator<Gemm::EdgeGradient, true, false, Edges, PhiRadial, typename Layout::PhiCore>;
    extern __shared__ __align__(16) unsigned char shared[];
    auto* angular_tile = reinterpret_cast<GemmElement<Gemm::Weights>*>(shared + Layout::Scratch);
    auto* saved_mixed = reinterpret_cast<Element*>(shared + Layout::Payload);
    const int64_t edge_begin = int64_t(blockIdx.x) * Edges;
    const int radial_begin = int(blockIdx.y) * TerminalRadial;
    const int rows = min(int64_t(Edges), args.edges - edge_begin);
    const int radial_cols = min(TerminalRadial, args.radial_dim - radial_begin);
    const int tid = threadIdx.x;

    PhiAccum low, high;
    cutlass::Array<Element, PhiAccum::kElements> second_low, second_high;
    if constexpr (Layout::ParkMixed) {
        second_low.clear();
        if constexpr (PhiHalves == 2) second_high.clear();
        for (int i = tid; i < PhiHalves * Edges * PhiRadial; i += Layout::Threads) saved_mixed[i] = 0;
    } else {
        low.clear();
        if constexpr (PhiHalves == 2) high.clear();
    }

    for (int panel = int(blockIdx.z); panel < NumPathTiles; panel += int(gridDim.z)) {
        const auto tile = path_tiles[panel];
        const auto path = paths[tile.path];
        const int cols = min(Tile, path.channels - tile.channel);
        switch (tile.path) {
'''
        f"{pair_cases}\n"
        r'''        }
        __syncthreads();

        const auto angle = [&](int row, int col) -> Direction {
            const auto q = angular_tile[row * Layout::AngleStride + col];
            return {q.value, q.first, q.second, q.mixed};
        };
        const auto projection = [&](int col, int k) -> Direction {
            return col < cols && k < radial_cols ? args.projection.load<ProjectionDirections>(
                int64_t(radial_begin + k) * WeightDim + path.weight
                + (tile.channel + col) * path.weight_stride) : Direction{};
        };
        const auto high_projection = [&](int col, int k) { return projection(col, PhiRadial + k); };
        if constexpr (Layout::ParkMixed) {
            static_assert(Edges * PhiRadial == PhiAccum::kElements * Layout::Threads);
            #pragma unroll
            for (int half = 0; half < PhiHalves; ++half) {
                PhiAccum accum;
                accum.clear();
                #pragma unroll
                for (int i = 0; i < PhiAccum::kElements; ++i) {
                    accum[i].second = half ? second_high[i] : second_low[i];
                    accum[i].mixed = saved_mixed[half * Edges * PhiRadial + i * Layout::Threads + tid];
                }
                accumulate_tile<Gemm::EdgeGradient, true, false, Edges, PhiRadial, typename Layout::PhiCore>(
                    shared, Tile, angle,
                    [&](int col, int k) { return projection(col, half * PhiRadial + k); }, accum);
                #pragma unroll
                for (int i = 0; i < PhiAccum::kElements; ++i) {
                    if (half) second_high[i] = accum[i].second;
                    else second_low[i] = accum[i].second;
                    saved_mixed[half * Edges * PhiRadial + i * Layout::Threads + tid] = accum[i].mixed;
                }
            }
        } else if constexpr (Layout::Direct) {
            accumulate_direct_terminal<Gemm::EdgeGradient, typename Layout::PhiCore>(
                shared, Layout::AngleStride, angular_tile, Tile, projection, low);
        } else {
            accumulate_tile<Gemm::EdgeGradient, true, false, Edges, PhiRadial, typename Layout::PhiCore>(
                shared, Tile, angle, projection, low);
            if constexpr (PhiHalves == 2) {
                accumulate_tile<Gemm::EdgeGradient, true, false, Edges, PhiRadial, typename Layout::PhiCore>(
                    shared, Tile, angle, high_projection, high);
            }
        }

        if constexpr (NeedProjection) {
            #pragma unroll
            for (int half = 0; half < (TerminalRadial + Layout::ProjectionRows - 1) / Layout::ProjectionRows; ++half) {
                const auto phi = [&](int k, int row) {
                    const int radial = half * Layout::ProjectionRows + k;
                    return radial < radial_cols ? args.phi.load(
                        (edge_begin + row) * args.radial_dim + radial_begin + radial) : Direction{};
                };
                const auto* partial = [&] {
                    using Core = typename Layout::ProjectionCore;
                    if constexpr (Layout::Direct) {
                        typename Core::MmaPolicy::Operator::FragmentC accum;
                        accum.clear();
                        accumulate_direct_terminal<Gemm::ProjectionGradient, Core>(
                            shared, Layout::AngleStride, angular_tile, rows, phi, accum);
                        auto* result = reinterpret_cast<GradientPair*>(shared);
                        store_gradient_tile<Tile, Core>(result, accum);
                        __syncthreads();
                        return result;
                    } else {
                        return gemm_tile<Gemm::ProjectionGradient, false, true, Layout::ProjectionRows, Tile, Core>(
                            shared, rows, phi, angle);
                    }
                }();
                for (int i = tid; i < Layout::ProjectionRows * Tile; i += Layout::Threads) {
                    const int radial = half * Layout::ProjectionRows + i / Tile, col = i % Tile;
                    if (col < cols && radial < radial_cols) {
                        const int64_t off = int64_t(radial_begin + radial) * WeightDim + path.weight
                            + (tile.channel + col) * path.weight_stride;
                        if (args.dprojection.value) atomicAdd(args.dprojection.value + off, partial[i].mixed);
                        if (args.dprojection.direction)
                            atomicAdd(args.dprojection.direction + off, partial[i].second);
                    }
                }
                __syncthreads();
            }
        }
    }

    using PhiIter = typename Layout::PhiCore::MmaPolicy::Operator::IteratorC;
    using Writer = cutlass::gemm::warp::MmaSimtTileIterator<
        typename PhiIter::Shape, cutlass::gemm::Operand::kC, GradientPair,
        cutlass::layout::RowMajor, typename PhiIter::Policy>;
    auto* result = reinterpret_cast<GradientPair*>(shared);
    const int warp = tid / 32, lane = tid % 32;
    #pragma unroll
    for (int half = 0; half < PhiHalves; ++half) {
        typename Writer::Fragment fragment;
        #pragma unroll
        for (int i = 0; i < Writer::Fragment::kElements; ++i) {
            if constexpr (Layout::ParkMixed) {
                fragment[i] = {half ? second_high[i] : second_low[i],
                    saved_mixed[half * Edges * PhiRadial + i * Layout::Threads + tid]};
            } else {
                const auto& accum = half ? high : low;
                fragment[i] = {accum[i].second, accum[i].mixed};
            }
        }
        Writer writer({result, cutlass::layout::RowMajor(PhiRadial)}, lane);
        writer.add_tile_offset({warp % Layout::PhiCore::WarpCount::kM, warp / Layout::PhiCore::WarpCount::kM});
        writer.store(fragment);
        __syncthreads();
        for (int i = tid; i < rows * PhiRadial; i += Layout::Threads) {
            const int row = i / PhiRadial, radial = half * PhiRadial + i % PhiRadial;
            if (radial < radial_cols) {
                const int64_t off = (edge_begin + row) * args.radial_dim + radial_begin + radial;
                if (args.dphi.value) {
                    if (gridDim.z == 1) args.dphi.value[off] = result[i].mixed;
                    else atomicAdd(args.dphi.value + off, result[i].mixed);
                }
                if (args.dphi.direction) {
                    if (gridDim.z == 1) args.dphi.direction[off] = result[i].second;
                    else atomicAdd(args.dphi.direction + off, result[i].second);
                }
            }
        }
        __syncthreads();
    }
}

template<int Edges>
__global__ void uvwconv_weight_phi_native_triple_backward(Arguments args) {
    using Layout = PhiLayout<Edges>;
    using Mma = typename Layout::Mma;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    extern __shared__ __align__(16) unsigned char shared[];
    auto* angle = reinterpret_cast<Element*>(shared);
    auto* projection = angle + 2 * Layout::AnglePlane;
    auto* saved = projection + Layout::ProjectionPlane;
    const int64_t edge_begin = int64_t(blockIdx.x) * Edges;
    const int radial_begin = int(blockIdx.y) * TerminalRadial;
    const int rows = min(int64_t(Edges), args.edges - edge_begin);
    const int radial_cols = min(TerminalRadial, args.radial_dim - radial_begin);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // Keep one accumulator live; park the mixed accumulator across CG panels.
    typename Mma::FragmentC second;
    second.clear();
    for (int i = tid; i < Layout::OutputPlane; i += Layout::Threads) saved[i] = 0;

    for (int panel = int(blockIdx.z); panel < NumPathTiles; panel += int(gridDim.z)) {
        const auto tile = path_tiles[panel];
        const auto path = paths[tile.path];
        const int cols = min(Tile, path.channels - tile.channel);
        for (int i = tid; i < Tile * TerminalRadial / 4; i += Layout::Threads) {
            const int radial = 4 * (i / Tile), col = i % Tile;
            Element values[4]{};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (radial + k < radial_cols && col < cols)
                    values[k] = args.projection.value[
                        int64_t(radial_begin + radial + k) * WeightDim + path.weight
                        + (tile.channel + col) * path.weight_stride];
            }
            *reinterpret_cast<float4*>(projection + col * Layout::ProjectionStride + radial) =
                make_float4(values[0], values[1], values[2], values[3]);
        }
        const PhiAngle<Edges> angular_tile{angle, angle + Layout::AnglePlane};
        switch (tile.path) {
'''
        f"{native_phi_cases}\n"
        r'''        }
        __syncthreads();

        typename Mma::FragmentC mixed;
        #pragma unroll
        for (int i = 0; i < Mma::FragmentC::kElements; ++i)
            mixed[i] = saved[i * Layout::Threads + tid];
        typename Mma::IteratorA a({angle, Col(Edges + 4)}, lane);
        typename Mma::IteratorB b({projection, Row(Layout::ProjectionStride)}, lane);
        a.add_tile_offset({warp % Layout::Core::WarpCount::kM, 0});
        b.add_tile_offset({0, warp / Layout::Core::WarpCount::kM});
        Mma mma;
        #pragma unroll 2
        for (int k = 0; k < Tile; ++k) {
            typename Mma::FragmentA a_second, a_mixed;
            typename Mma::FragmentB b_value;
            a.load(a_second);
            a.load_with_pointer_offset(a_mixed, Layout::AnglePlane);
            b.load(b_value);
            mma(second, a_second, b_value, second);
            mma(mixed, a_mixed, b_value, mixed);
            ++a;
            ++b;
        }
        #pragma unroll
        for (int i = 0; i < Mma::FragmentC::kElements; ++i)
            saved[i * Layout::Threads + tid] = mixed[i];
        __syncthreads();
    }

    #pragma unroll
    for (int field = 0; field < 2; ++field) {
        typename Mma::FragmentC accum;
        if (field == 0) {
            #pragma unroll
            for (int i = 0; i < Mma::FragmentC::kElements; ++i)
                accum[i] = saved[i * Layout::Threads + tid];
        } else {
            accum = second;
        }
        __syncthreads();
        typename Mma::IteratorC writer({saved, Row(TerminalRadial)}, lane);
        writer.add_tile_offset({warp % Layout::Core::WarpCount::kM, warp / Layout::Core::WarpCount::kM});
        writer.store(accum);
        __syncthreads();
        for (int i = tid; i < rows * TerminalRadial; i += Layout::Threads) {
            const int row = i / TerminalRadial, radial = i % TerminalRadial;
            if (radial < radial_cols) {
                const int64_t offset = (edge_begin + row) * args.radial_dim + radial_begin + radial;
                if (field == 0) {
                    if (args.dphi.value) {
                        if (gridDim.z == 1) args.dphi.value[offset] = saved[i];
                        else atomicAdd(args.dphi.value + offset, saved[i]);
                    }
                } else {
                    if (args.dphi.direction) {
                        if (gridDim.z == 1) args.dphi.direction[offset] = saved[i];
                        else atomicAdd(args.dphi.direction + offset, saved[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<int Edges, bool NeedProjection>
static int terminal_warps(int device) {
    using Layout = TerminalLayout<Edges>;
    if (Layout::SharedBytes > at::cuda::getDeviceProperties(device)->sharedMemPerBlockOptin) return 0;
    C10_CUDA_CHECK(cudaFuncSetAttribute(uvwconv_weight_shared_q_triple_backward<Edges, NeedProjection>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, Layout::SharedBytes));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
        uvwconv_weight_shared_q_triple_backward<Edges, NeedProjection>, Layout::Threads, Layout::SharedBytes));
    return blocks * Layout::Threads / 32;
}

template<bool NeedProjection>
static int terminal_edges(int device) {
    static thread_local std::vector<int> choices(c10::cuda::device_count(), -1);
    int& edges = choices[device];
    if (edges >= 0) return edges;
    if constexpr (!ProjectionDirections && !NeedProjection) {
        using Layout = PhiLayout<NativePhiRows>;
        const auto* properties = at::cuda::getDeviceProperties(device);
        if (Layout::SharedBytes > properties->sharedMemPerBlockOptin) {
            edges = 0;
        } else {
            if (Layout::SharedBytes > properties->sharedMemPerBlock)
                C10_CUDA_CHECK(cudaFuncSetAttribute(uvwconv_weight_phi_native_triple_backward<NativePhiRows>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, Layout::SharedBytes));
            edges = NativePhiRows;
        }
    } else {
        const int small = terminal_warps<64, NeedProjection>(device);
        const int large = terminal_warps<128, NeedProjection>(device);
        edges = large > 0 && large >= small ? 128 : (small > 0 ? 64 : 0);
    }
    return edges;
}

template<int Edges, bool NeedProjection>
static void launch_shared_terminal(const Arguments& args, int device, cudaStream_t stream) {
    if constexpr (!ProjectionDirections && !NeedProjection) {
        using Layout = PhiLayout<Edges>;
        const int64_t edge_blocks = (args.edges + Edges - 1) / Edges;
        const int radial_blocks = (args.radial_dim + TerminalRadial - 1) / TerminalRadial;
        const int splits = int(std::min<int64_t>(NumPathTiles,
            std::max<int64_t>(1, std::min<int64_t>(16, (1024 + edge_blocks * radial_blocks - 1)
                / (edge_blocks * radial_blocks)))));
        const dim3 grid(edge_blocks, radial_blocks, splits);
        uvwconv_weight_phi_native_triple_backward<Edges><<<grid, Layout::Threads, Layout::SharedBytes, stream>>>(args);
    } else {
        using Layout = TerminalLayout<Edges>;
        const int64_t edge_blocks = (args.edges + Edges - 1) / Edges;
        const int radial_blocks = (args.radial_dim + TerminalRadial - 1) / TerminalRadial;
        const int64_t blocks = edge_blocks * radial_blocks;
        const int target_blocks = 8 * at::cuda::getDeviceProperties(device)->multiProcessorCount;
        // Distribute independent CG panels when edges and radial tiles underfill the GPU.
        const int splits = int(std::min<int64_t>(NumPathTiles,
            std::max<int64_t>(1, std::min<int64_t>(16, (target_blocks + blocks - 1) / blocks))));
        const dim3 grid(edge_blocks, radial_blocks, splits);
        uvwconv_weight_shared_q_triple_backward<Edges, NeedProjection><<<grid, Layout::Threads, Layout::SharedBytes, stream>>>(args);
    }
}
'''
    )


def shares_terminal_angle(spec):
    terms = spec["terms"]
    width, channels = spec["out_channels"], spec["channels"]
    if channels == 0 or (channels > width and width % 32):
        return False
    cols = channels % 32 or 32
    y_components = len({term[1] for term in terms})
    original = cols * (5 * len(terms) + 8 * y_components)
    shared = 7 * len(terms) + cols * 6 * spec["d3"]
    return shared < original


def shared_angle_component(path, terms, components):
    code = [
        f"__device__ __forceinline__ Direction angle_component_{path}(",
        "    const Arguments& args, int64_t x, int64_t y, int component) {",
        "    Direction z{};",
        "    switch (component) {",
    ]
    for k in range(components):
        group = [(i, j, c) for i, j, o, c in terms if o == k]
        if not group:
            continue
        code.append(f"    case {k}: {{")
        code.extend(f"        const Direction x{i} = args.x.load(x + {i});"
                    for i in sorted({i for i, _, _ in group}))
        code.extend(f"        const Direction y{j} = args.y.load(y + {j});"
                    for j in sorted({j for _, j, _ in group}))
        code.extend(f"        add_product(z, x{i}, y{j}, {float_literal(c)});"
                    for i, j, c in group)
        code.extend(("        break;", "    }"))
    code.extend(("    }", "    return z;", "}"))
    return code


def pair_angular_source(specs, signed_native=False, signed_packed=False, *, reuse_angles, registers_per_sm):
    signed_seed = signed_native or signed_packed
    code, cases, native_cases = [], [], []
    uses_shared = False
    for path, spec in enumerate(specs):
        terms = spec["terms"]
        used_x, used_y, used_g = (sorted({t[axis] for t in terms}) for axis in range(3))
        lines = [
            "template<bool NeedProjection, class Store>",
            f"__device__ __forceinline__ void terminal_angle_run_{path}(",
            "    const Arguments& args, int64_t x, int64_t g, int channel, int64_t edge_begin, int start, int stop,",
            "    int lane, Store angle) {",
        ]
        if signed_seed:
            lines[0] = "template<bool NeedProjection, class Store, bool SignedSeed = false>"
        lines.extend(f"    const Direction x{i} = args.x.load(x + {i});" for i in used_x)
        for k in used_g:
            lines.extend((
                f"    const Element g{k} = args.g.value[g + {k}];",
                f"    const Element sg{k} = args.g.second ? args.g.second[g + {k}] : Element(0);",
            ))
        lines.extend(f"    Direction q{j}{{}};" for j in used_y)
        seed = [f"    add_seed_product(q{j}, x{i}, g{k}, sg{k}, {float_literal(c)});"
                for i, j, k, c in terms]
        if signed_seed:
            lines.append("    if constexpr (SignedSeed) {")
            for group in build_signed_ij_classes(terms, spec_y_offset=0, y_name_base=0):
                coefficients = group.members[0].terms
                _, _, k, c = coefficients[0]
                scalar = "const Element" if len(coefficients) == 1 else "Element"
                lines.extend(("        {", f"            {scalar} h = {float_literal(c)} * g{k};",
                              f"            {scalar} sh = {float_literal(c)} * sg{k};"))
                for _, _, k, c in coefficients[1:]:
                    lines.extend((f"            h = multiply_add({float_literal(c)}, g{k}, h);",
                                  f"            sh = multiply_add({float_literal(c)}, sg{k}, sh);"))
                for member in group.members:
                    lines.append(f"            add_seed_product(q{member.j_name}, x{member.i_idx}, h, sh, {float_literal(member.relative_sign)});")
                lines.append("        }")
            lines.append("    } else {")
            lines.extend("    " + line for line in seed)
            lines.append("    }")
        else:
            lines.extend(seed)
        lines.extend((
            "    for (int row = start; row < stop; ++row) {",
            f"        const int64_t y = (edge_begin + row) * YDim + {spec['y_offset']} + {channel_index(spec, 'y')} * {spec['d2']};",
            "        Direction result{};",
        ))
        lines.extend(f"        add_edge_angle<NeedProjection>(result, q{j}, args.y.load(y + {j}));" for j in used_y)
        lines.extend(("        angle(row, lane, result);", "    }", "}"))
        code.extend(lines)

        offsets = ", ".join(str(spec[key]) for key in ("x_offset", "out_offset", "d1", "d3", "edge_channels", "out_channels"))
        fallback = (
            f"fill_angular_panel<Edges, Layout::Threads, {offsets}, "
            f"terminal_angle_run_{path}<NeedProjection, PackedAngle{', true' if signed_packed else ''}>>("
            "args, edge_begin, rows, tile.channel + tid % 32, tid % 32 < cols, "
            "PackedAngle{angular_tile, Layout::AngleStride});"
        )
        if reuse_angles and shares_terminal_angle(spec):
            uses_shared = True
            code.extend(shared_angle_component(path, terms, spec["d3"]))
            config = ", ".join(str(spec[key]) for key in (
                "d1", "d2", "d3", "x_offset", "y_offset", "out_offset", "edge_channels", "out_channels"
            ))
            cases.append(f"""        case {path}:
            if constexpr ({spec['d3']} * (Edges + 1) * sizeof(GemmElement<Gemm::Weights>) <= Layout::Scratch) {{
                fill_shared_angle<Edges, Layout::Threads, NeedProjection, {config}, angle_component_{path}>(
                    args, edge_begin, rows, tile.channel, cols, shared, PackedAngle{{angular_tile, Layout::AngleStride}});
            }} else {{
                {fallback}
            }}
            break;""")
        else:
            cases.append(f"""        case {path}:
            fill_angular_panel<Edges, Layout::Threads, {offsets}, terminal_angle_run_{path}<NeedProjection, PackedAngle{', true' if signed_packed else ''}>>(
                args, edge_begin, rows, tile.channel + tid % 32, tid % 32 < cols, PackedAngle{{angular_tile, Layout::AngleStride}});
            break;""")
        flag = ", true" if signed_native else ""
        native_cases.append(f"""        case {path}:
            fill_angular_panel<Edges, Layout::Threads, {offsets}, terminal_angle_run_{path}<false, PhiAngle<Edges>{flag}>>(
                args, edge_begin, rows, tile.channel + tid % 32, tid % 32 < cols, angular_tile);
            break;""")
    shared = SHARED_TERMINAL_ANGLE if uses_shared else ""
    return terminal_cuda("\n".join(code), "\n".join(cases), "\n".join(native_cases),
                         shared, registers_per_sm if uses_shared else 0)


def native_run_arguments(*, receiver=False):
    if receiver:
        scalar = "float"
        parameters = "    const torch::Tensor& src, const torch::Tensor& rowptr) {\n"
        indices = "        src.data_ptr<int32_t>(), rowptr.data_ptr<Index>(), int(x.size(0)), int(phi.size(1)),\n"
    else:
        scalar = "Element"
        parameters = """    const torch::Tensor& src, const torch::Tensor& dst,
    const torch::Tensor& feature_edges) {
    if (y.size(0) == 0 || phi.size(1) == 0) return;
"""
        indices = """        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(),
        feature_edges.data_ptr<Index>(), y.size(0), int(phi.size(1)),
"""
    return f"""using OptionalTensor = std::optional<torch::Tensor>;

const {scalar}* input_pointer(const OptionalTensor& tensor) {{
    return tensor ? tensor->data_ptr<{scalar}>() : nullptr;
}}

{scalar}* output_pointer(const OptionalTensor& tensor) {{
    return tensor ? tensor->data_ptr<{scalar}>() : nullptr;
}}

void run(const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& phi,
    const torch::Tensor& projection, const torch::Tensor& g,
    const std::array<OptionalTensor, 4>& first, const std::array<OptionalTensor, 5>& second,
    const std::array<OptionalTensor, 5>& gradients, const std::array<OptionalTensor, 4>& directions,
{parameters}    const int device = x.get_device();
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream(device);
    const Arguments args{{
        {{x.data_ptr<{scalar}>(), input_pointer(first[0]), input_pointer(second[0])}},
        {{y.data_ptr<{scalar}>(), input_pointer(first[1]), input_pointer(second[1])}},
        {{phi.data_ptr<{scalar}>(), input_pointer(first[2]), input_pointer(second[2])}},
        {{projection.data_ptr<{scalar}>(), input_pointer(first[3]), input_pointer(second[3])}},
        {{g.data_ptr<{scalar}>(), nullptr, input_pointer(second[4])}},
        {{output_pointer(gradients[0]), output_pointer(directions[0])}},
        {{output_pointer(gradients[1]), output_pointer(directions[1])}},
        {{output_pointer(gradients[2]), output_pointer(directions[2])}},
        {{output_pointer(gradients[3]), output_pointer(directions[3])}},
        {{output_pointer(gradients[4]), nullptr}},
{indices}    }};
"""


def triple_backward_binding(feature_launch, feature_scratch):
    return (
        "\n" + native_run_arguments()
        + r'''    const auto edge_tiles = (args.edges + Tile - 1) / Tile;
    const auto radial_tiles = (args.radial_dim + RadialTile - 1) / RadialTile;

    const bool features = args.dx.value || args.dx.direction || args.dy.value || args.dy.direction || args.dg.value;
    const bool need_phi = args.dphi.value || args.dphi.direction;
    const bool need_projection = args.dprojection.value || args.dprojection.direction;
    int shared_edges = 0;
    if (need_phi) shared_edges = need_projection ? terminal_edges<true>(device) : terminal_edges<false>(device);
    std::optional<DerivativeFork> fork;
    cudaStream_t terminal_stream = stream;
    if (shared_edges && features) {
        auto& lane = derivative_stream(device, stream);
        fork.emplace(lane, stream);
        terminal_stream = lane.stream;
    }
    if constexpr (!ProjectionDirections) {
        if (shared_edges && !need_projection)
            launch_shared_terminal<NativePhiRows, false>(args, device, terminal_stream);
        else if (shared_edges == 128) launch_shared_terminal<128, true>(args, device, terminal_stream);
        else if (shared_edges == 64) launch_shared_terminal<64, true>(args, device, terminal_stream);
    } else {
        if (shared_edges == 128) {
            if (need_projection) launch_shared_terminal<128, true>(args, device, terminal_stream);
            else launch_shared_terminal<128, false>(args, device, terminal_stream);
        } else if (shared_edges == 64) {
            if (need_projection) launch_shared_terminal<64, true>(args, device, terminal_stream);
            else launch_shared_terminal<64, false>(args, device, terminal_stream);
        }
    }

    if (features) {
        constexpr int shared = tile_bytes<Gemm::Weights, true, true, Tile, Tile>()
                             + Tile * sizeof(Index)
'''
        f"                             + {feature_scratch} * sizeof(Element);\n"
        f"{feature_launch}\n"
        r'''    }
    if (shared_edges) {
        if (fork) fork->join();
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (need_phi) {
        dim3 phi_grid(edge_tiles, radial_tiles);
        constexpr int shared = tile_bytes<Gemm::EdgeGradient, true, false, Tile, RadialTile>();
        constexpr int threads = MmaCore<Gemm::EdgeGradient, true, false, Tile, RadialTile>::kThreads;
        uvwconv_weight_phi_triple_backward<<<phi_grid, threads, shared, stream>>>(args);
    }
    if (need_projection) {
        dim3 projection_grid((args.edges + ProjectionEdges - 1) / ProjectionEdges,
                             NumPathTiles, radial_tiles);
        constexpr int shared = tile_bytes<Gemm::ProjectionGradient, false, true, RadialTile, Tile>();
        constexpr int threads = MmaCore<Gemm::ProjectionGradient, false, true, RadialTile, Tile>::kThreads;
        uvwconv_weight_projection_triple_backward<<<projection_grid, threads, shared, stream>>>(args);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
'''
    )


def make_triple_backward_source(op, registers_per_sm, projection_mask=3, radial_columns=128, signed_packed=False,
                                reuse_features=True):
    if op.compute_dtype != torch.float32:
        raise ValueError("Shared angular triple backward is FP32 only")
    specs = weight_specs(op.meta)
    paths, tiles = [], []
    columns = [None] * op.meta['weight_numel']
    for path, spec in enumerate(specs):
        stride, offset = spec.get("weight_stride", 1), spec["weight_offset"]
        paths.append(f"{{{offset}, {stride}, {spec['channels']}}}")
        tiles.extend(f"{{{path}, {col}}}" for col in range(0, spec["channels"], 32))
        for col in range(spec["channels"]):
            columns[offset + col * stride] = f"{{{path}, {col}}}"
    source = f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <optional>
#include <vector>
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma_core_simt.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>

using Element = float;
constexpr int XDim = {op.meta['in1_dim']}, YDim = {op.meta['in2_dim']}, GDim = {op.meta['out_dim']};
constexpr int WeightDim = {op.meta['weight_numel']}, NumPathTiles = {len(tiles)};
constexpr int ProjectionMask = {projection_mask};
constexpr bool ProjectionDirections = ProjectionMask != 0;
constexpr int MaxPublishComponents = {min(32, max(spec["d3"] for spec in specs))};

struct Path {{ int weight, weight_stride, channels; }};
struct Column {{ int path, channel; }};
__device__ const Path paths[] = {{ {", ".join(paths)} }};
__device__ const Column path_tiles[] = {{ {", ".join(tiles)} }};
__device__ const Column columns[] = {{ {", ".join(columns)} }};
"""
    plan = feature_plan(specs) if reuse_features else {}
    features, launch = feature_source(specs, plan)
    feature_scratch = "Threads * MaxPublishComponents"
    if plan:
        scratch = max(32 * min(32, max(s["d3"] for s in specs)), *(v[1] for v in plan.values()))
        # Each warp may read the output staging as float4.
        scratch = (scratch + 3) // 4 * 4
        source += f"constexpr int FeatureScratchFloats = {scratch};\n"
        feature_scratch = "(Threads / 32) * FeatureScratchFloats"
    binding = triple_backward_binding(launch, feature_scratch)
    terminal = pair_angular_source(
        specs, signed_native=projection_mask == 0, signed_packed=signed_packed,
        reuse_angles=radial_columns >= 32,
        registers_per_sm=registers_per_sm if plan and projection_mask and radial_columns > 64 else 0,
    )
    source += common_cuda(radial_columns) + features + SINGLE_TERMINALS + terminal
    source += DERIVATIVE_STREAM_SOURCE + binding + angular_source(specs)
    return source


def load_native(op, name, source, arch):
    # The compact graph and the wide graph bind different index widths.
    return load_cuda_extension(
        name, source, arch=arch, index_bits=op.index_bits, use_fast_math=False,
        minimal_headers=True, compact_native=op.index_bits == 32,
    )


@lru_cache(maxsize=32)
def load_triple_backward(op, arch, registers_per_sm, projection_mask=3, radial_columns=128, signed_packed=False,
                         reuse_features=True):
    name = "lunaeq_uvwconv_weight_triple_backward"
    if signed_packed:
        name += "_signed_packed"
    if projection_mask != 3:
        name += ("_frozen_projection", "_first_projection", "_second_projection")[projection_mask]
    source = make_triple_backward_source(
        op, registers_per_sm, projection_mask, radial_columns, signed_packed, reuse_features,
    )
    return load_native(op, name, source, arch)


def receiver_cuda(layout, *, full_directions):
    def output_guard(field, suffix=""):
        return "" if full_directions else f"if (output.{field}){suffix}"

    if full_directions:
        load_direction = "{__ldg(value + i), __ldg(first + i), __ldg(second + i)}"
        load_g = "{__ldg(input.g.value + g_offset + i), 0.f, __ldg(input.g.second + g_offset + i)}"
        feature_output = "constexpr bool feature_output = true;"
        terminal_output = ""
    else:
        load_direction = ("{__ldg(value + i), first ? __ldg(first + i) : 0.f,\n"
                          "                second ? __ldg(second + i) : 0.f}")
        load_g = "input.g.load(g_offset + i)"
        feature_output = "const bool feature_output = output.x.value || output.x.first || output.y.value || output.y.first;"
        terminal_output = " && (output.g || projection_output)"
    return rf'''
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

constexpr int WarpThreads = 32;
constexpr int PairGroup = {layout["pair_group"]};
constexpr bool ProjectionOutput = {layout["projection_output"]};
constexpr bool ProjectionDirections = {layout["projection_directions"]};
constexpr int Threads = WarpThreads * PairGroup;
constexpr int ReceiverGroup = {layout["group"]};
constexpr int EdgeRows = {RECEIVER_EDGE_ROWS};
constexpr int Radial = {layout["radial"]};
constexpr bool RegisterProjection = {layout["register_projection"]};
constexpr int RadialLanes = {layout["radial_lanes"]};
constexpr int SplitLanes = WarpThreads / RadialLanes;
constexpr int Components = {layout["components"]};
constexpr int OutChannels = {layout["out_channels"]};
constexpr int XDim = {layout["x_dim"]}, YDim = {layout["y_dim"]}, GDim = {layout["g_dim"]}, PDim = {layout["p_dim"]};
constexpr int Pairs = {layout["pairs"]};

struct Linear {{
    float value, first, second;
}};

struct alignas(16) Mixed {{
    float value, first, second, both;
}};

struct Input {{
    const float *value, *first, *second;
    __device__ Linear load(Index i) const {{
        return {load_direction};
    }}
}};

struct Inputs {{
    Input x, y, phi, p, g;
    const int* src;
    const EdgeIndex* rowptr;
    Index nodes;{layout["radial_stride_member"]}
}};

struct Gradient {{
    float *value, *first;
}};

struct Outputs {{
    Gradient x, y, phi, p;
    float* g;
}};

struct Tile {{ int path, pair, count; }};
__device__ const Tile Tiles[Pairs] = {{
{layout["tiles"]}
}};

struct ProjectionTile {{
    float primal[Radial][OutChannels + 1];
    float first[ProjectionDirections ? Radial : 1][ProjectionDirections ? OutChannels + 1 : 1];
    float second[ProjectionDirections ? Radial : 1][ProjectionDirections ? OutChannels + 1 : 1];

    __device__ __forceinline__ void set(int k, int w, Linear p) {{
        primal[k][w] = p.value;
        if constexpr (ProjectionDirections) {{
            first[k][w] = p.first;
            second[k][w] = p.second;
        }}
    }}

    __device__ __forceinline__ Linear get(int k, int w) const {{
        if constexpr (ProjectionDirections) return {{primal[k][w], first[k][w], second[k][w]}};
        return {{primal[k][w], 0.f, 0.f}};
    }}
}};

struct PairBuffers {{
    ProjectionTile p;
    Mixed h[Radial][Components], s[Radial][Components];
    Mixed angular[Components][EdgeRows + 1];
    static constexpr int ProjectionPlane = Radial * OutChannels;
    float drp[ProjectionOutput ? ProjectionPlane * (RegisterProjection ? 1 : 2) : 1];
}};

struct Buffers {{
    PairBuffers pair[PairGroup];
    Linear g[OutChannels][Components];
    Linear phi[Radial][EdgeRows + 1];
}};

__device__ __forceinline__ void contract_linear(Mixed& result, Mixed a, Linear b) {{
    result.value = fmaf(a.value, b.value, result.value);
    result.first = fmaf(a.first, b.value, fmaf(a.value, b.first, result.first));
    result.second = fmaf(a.second, b.value, fmaf(a.value, b.second, result.second));
    result.both = fmaf(a.both, b.value, fmaf(a.first, b.second, fmaf(a.second, b.first, result.both)));
}}

__device__ __forceinline__ void add_angular(Mixed& result, Linear x, Linear y, float coefficient) {{
    x.value *= coefficient;
    x.first *= coefficient;
    x.second *= coefficient;
    result.value = fmaf(x.value, y.value, result.value);
    result.first = fmaf(x.first, y.value, fmaf(x.value, y.first, result.first));
    result.second = fmaf(x.second, y.value, fmaf(x.value, y.second, result.second));
    result.both = fmaf(x.first, y.second, fmaf(x.second, y.first, result.both));
}}

__device__ __forceinline__ void accumulate_feature(float& gradient, float& direction,
                                                    Mixed b, Linear other, float coefficient) {{
    const float value = coefficient * other.value;
    const float first = coefficient * other.first;
    const float second = coefficient * other.second;
    gradient = fmaf(b.both, value, fmaf(b.second, first, fmaf(b.first, second, gradient)));
    direction = fmaf(b.second, value, fmaf(b.value, second, direction));
}}

template<int D1, int D2, int D3, int V, int W, int X0, int Y0, int G0, int P0, class CG>
__device__ void receiver_triple(const Inputs& input, const Outputs& output, Buffers& shared,
                                Index first_node, int first_pair, int pair_count{layout["radial_base_parameter"]}, CG cg) {{
    const int warp = threadIdx.x / WarpThreads, lane = threadIdx.x % WarpThreads;
    const int radial_lane = lane % RadialLanes, split_lane = lane / RadialLanes;
    const int uv = first_pair + warp;
    const int u = uv / V, v = uv % V;
    const bool valid = warp < pair_count;
    PairBuffers& workspace = shared.pair[warp];
    constexpr bool projection_output = ProjectionOutput;
    float p_gradient[RegisterProjection ? Radial : 1]{{}};
    {feature_output}

    if (valid) {{
        for (int i = lane; i < Radial * W; i += WarpThreads) {{
            const int k = i / W, w = i % W;
            workspace.p.set(k, w, input.p.load(Index({layout["projection_row"]}) * PDim + P0 + uv * W + w));
            if constexpr (ProjectionOutput) {{
                if constexpr (!RegisterProjection) workspace.drp[PairBuffers::ProjectionPlane + i] = 0.f;
                workspace.drp[i] = 0.f;
            }}
        }}
    }}

    for (Index node = first_node; node < min(first_node + ReceiverGroup, input.nodes); ++node) {{
        const Index begin = input.rowptr[node], end = input.rowptr[node + 1];
        if (begin == end) continue;
        const Index g_offset = node * GDim + G0;
        for (int i = threadIdx.x; i < W * D3; i += Threads)
            shared.g[i / D3][i % D3] = {load_g};
        __syncthreads();

        if (valid) {{
            Mixed h[D3]{{}};
            if (radial_lane < Radial) {{
                for (int w = split_lane; w < W; w += SplitLanes) {{
                    const Linear p = workspace.p.get(radial_lane, w);
                    #pragma unroll
                    for (int m = 0; m < D3; ++m) {{
                        const Linear g = shared.g[w][m];
                        h[m].value = fmaf(p.value, g.value, h[m].value);
                        h[m].second = fmaf(p.value, g.second, h[m].second);
                        if constexpr (ProjectionDirections) {{
                            h[m].first = fmaf(p.first, g.value, h[m].first);
                            h[m].second = fmaf(p.second, g.value, h[m].second);
                            h[m].both = fmaf(p.first, g.second, h[m].both);
                        }}
                    }}
                }}
            }}
            #pragma unroll
            for (int m = 0; m < D3; ++m) {{
                #pragma unroll
                for (int stride = WarpThreads / 2; stride >= RadialLanes; stride /= 2) {{
                    h[m].value += __shfl_xor_sync(0xffffffffu, h[m].value, stride);
                    h[m].second += __shfl_xor_sync(0xffffffffu, h[m].second, stride);
                    if constexpr (ProjectionDirections) {{
                        h[m].first += __shfl_xor_sync(0xffffffffu, h[m].first, stride);
                        h[m].both += __shfl_xor_sync(0xffffffffu, h[m].both, stride);
                    }}
                }}
                if (split_lane == 0 && radial_lane < Radial) {{
                    workspace.h[radial_lane][m] = h[m];
                    workspace.s[radial_lane][m] = {{}};
                }}
            }}
        }}

        for (Index first = begin; first < end; first += EdgeRows) {{
            const int rows = min(Index(EdgeRows), end - first);
            for (int i = threadIdx.x; i < rows * Radial; i += Threads)
                shared.phi[i % Radial][i / Radial] = input.phi.load({layout["radial_input_index"]});
            __syncthreads();

            const int row = threadIdx.x / PairGroup, slot = threadIdx.x % PairGroup;
            const bool edge_valid = row < rows && slot < pair_count;
            const int edge_pair = first_pair + slot;
            const Index edge = first + row;
            const Index y_offset = edge * YDim + Y0 + (edge_pair % V) * D2;
            float dy[D2]{{}}, dry[D2]{{}};
            if (edge_valid) {{
                auto& edge_workspace = shared.pair[slot];
                const Index x_offset = Index(__ldg(input.src + edge)) * XDim + X0 + (edge_pair / V) * D1;
                Mixed b[D3]{{}}, q[D3]{{}};
                if (feature_output) {{
                    for (int k = 0; k < Radial; ++k) {{
                        const Linear phi = shared.phi[k][row];
                        #pragma unroll
                        for (int m = 0; m < D3; ++m) {{
                            const Mixed h = edge_workspace.h[k][m];
                            if constexpr (ProjectionDirections) {{
                                contract_linear(b[m], h, phi);
                            }} else {{
                                b[m].value = fmaf(h.value, phi.value, b[m].value);
                                b[m].first = fmaf(h.value, phi.first, b[m].first);
                                b[m].second = fmaf(h.second, phi.value, fmaf(h.value, phi.second, b[m].second));
                                b[m].both = fmaf(h.second, phi.first, b[m].both);
                            }}
                        }}
                    }}
                }}
                cg(input, output, x_offset, y_offset, b, q, dy, dry);
                #pragma unroll
                for (int m = 0; m < D3; ++m) edge_workspace.angular[m][row] = q[m];
            }}
            #pragma unroll
            for (int m = 0; m < D2; ++m) {{
                if constexpr (V == 1) {{
                    #pragma unroll
                    for (int stride = PairGroup / 2; stride > 0; stride /= 2) {{
                        dy[m] += __shfl_down_sync(0xffffffffu, dy[m], stride, PairGroup);
                        dry[m] += __shfl_down_sync(0xffffffffu, dry[m], stride, PairGroup);
                    }}
                }}
                if (edge_valid && (V != 1 || slot == 0)) {{
                    {output_guard("y.value", " ")}atomicAdd(output.y.value + y_offset + m, dy[m]);
                    {output_guard("y.first", " ")}atomicAdd(output.y.first + y_offset + m, dry[m]);
                }}
            }}
            __syncthreads();

            if (valid{terminal_output}) {{
                Mixed s[D3]{{}};
                if (radial_lane < Radial) {{
                    for (int row = split_lane; row < rows; row += SplitLanes) {{
                        const Linear phi = shared.phi[radial_lane][row];
                        #pragma unroll
                        for (int m = 0; m < D3; ++m) {{
                            const Mixed q = workspace.angular[m][row];
                            if constexpr (ProjectionDirections || ProjectionOutput)
                                contract_linear(s[m], q, phi);
                            else
                                s[m].both = fmaf(q.both, phi.value,
                                    fmaf(q.first, phi.second, fmaf(q.second, phi.first, s[m].both)));
                        }}
                    }}
                }}
                #pragma unroll
                for (int m = 0; m < D3; ++m) {{
                    #pragma unroll
                    for (int stride = WarpThreads / 2; stride >= RadialLanes; stride /= 2) {{
                        s[m].both += __shfl_xor_sync(0xffffffffu, s[m].both, stride);
                        if constexpr (ProjectionDirections || ProjectionOutput) {{
                            s[m].value += __shfl_xor_sync(0xffffffffu, s[m].value, stride);
                            s[m].first += __shfl_xor_sync(0xffffffffu, s[m].first, stride);
                            s[m].second += __shfl_xor_sync(0xffffffffu, s[m].second, stride);
                        }}
                    }}
                    if (split_lane == 0 && radial_lane < Radial) {{
                        Mixed& sum = workspace.s[radial_lane][m];
                        sum.both += s[m].both;
                        if constexpr (ProjectionDirections || ProjectionOutput) {{
                            sum.value += s[m].value;
                            sum.first += s[m].first;
                            sum.second += s[m].second;
                        }}
                    }}
                }}
            }}
            {output_guard("phi.value || output.phi.first")} {{
                for (int i = threadIdx.x; i < rows * Radial; i += Threads) {{
                    const int k = i % Radial, row = i / Radial;
                    float f = 0.f, rf = 0.f;
                    #pragma unroll
                    for (int pair = 0; pair < PairGroup; ++pair) {{
                        if (pair >= pair_count) break;
                        const PairBuffers& source = shared.pair[pair];
                        #pragma unroll
                        for (int m = 0; m < D3; ++m) {{
                            const Mixed h = source.h[k][m], q = source.angular[m][row];
                            f = fmaf(h.second, q.first, fmaf(h.value, q.both, f));
                            if constexpr (ProjectionDirections)
                                f = fmaf(h.both, q.value, fmaf(h.first, q.second, f));
                            rf = fmaf(h.second, q.value, fmaf(h.value, q.second, rf));
                        }}
                    }}
                    {layout["radial_output_offset"]}{output_guard("phi.value", " ")}atomicAdd(output.phi.value + {layout["radial_output_index"]}, f);
                    {output_guard("phi.first", " ")}atomicAdd(output.phi.first + {layout["radial_output_index"]}, rf);
                }}
            }}
            __syncthreads();
        }}

        if (valid && lane < W{terminal_output}) {{
            const int w = lane;
            float dg[D3]{{}};
            Linear gout[D3];
            if constexpr (ProjectionOutput) {{
                #pragma unroll
                for (int m = 0; m < D3; ++m) gout[m] = shared.g[w][m];
            }}
            {layout["terminal_unroll"]}
            for (int k = 0; k < Radial; ++k) {{
                const int i = k * W + w;
                const Linear p = workspace.p.get(k, w);
                float dp = 0.f, drp = 0.f;
                if constexpr (ProjectionOutput) {{
                    if constexpr (RegisterProjection) dp = p_gradient[k];
                    else dp = workspace.drp[PairBuffers::ProjectionPlane + i];
                    drp = workspace.drp[i];
                }}
                #pragma unroll
                for (int m = 0; m < D3; ++m) {{
                    const Mixed s = workspace.s[k][m];
                    {output_guard("g")} {{
                        dg[m] = fmaf(p.value, s.both, dg[m]);
                        if constexpr (ProjectionDirections)
                            dg[m] = fmaf(p.first, s.second, fmaf(p.second, s.first, dg[m]));
                    }}
                    if constexpr (ProjectionOutput) {{
                        const Linear g = gout[m];
                        {output_guard("p.value", " ")}dp = fmaf(g.value, s.both, fmaf(g.second, s.first, dp));
                        {output_guard("p.first", " ")}drp = fmaf(g.value, s.second, fmaf(g.second, s.value, drp));
                    }}
                }}
                if constexpr (ProjectionOutput) {{
                    if constexpr (RegisterProjection) p_gradient[k] = dp;
                    else workspace.drp[PairBuffers::ProjectionPlane + i] = dp;
                    workspace.drp[i] = drp;
                }}
            }}
            {output_guard("g")} {{
                #pragma unroll
                for (int m = 0; m < D3; ++m) workspace.angular[m][w].value = dg[m];
            }}
        }}
        __syncthreads();

        {output_guard("g")} {{
            for (int i = threadIdx.x; i < W * D3; i += Threads) {{
                const int w = i / D3, m = i % D3;
                float value = 0.f;
                #pragma unroll
                for (int pair = 0; pair < PairGroup; ++pair) {{
                    if (pair >= pair_count) break;
                    value += shared.pair[pair].angular[m][w].value;
                }}
                atomicAdd(output.g + g_offset + i, value);
            }}
        }}
        __syncthreads();
    }}

    if (valid && projection_output && lane < W) {{
        #pragma unroll
        for (int k = 0; k < Radial; ++k) {{
            const Index offset = Index({layout["projection_row"]}) * PDim + P0 + uv * W + lane;
            {output_guard("p.value", " ")}{{
                const float value = RegisterProjection ? p_gradient[k]
                    : workspace.drp[PairBuffers::ProjectionPlane + k * W + lane];
                atomicAdd(output.p.value + offset, value);
            }}
            {output_guard("p.first", " ")}atomicAdd(output.p.first + offset, workspace.drp[k * W + lane]);
        }}
    }}
}}

__global__ __launch_bounds__(Threads, 2) void receiver_triple_backward(Inputs input, Outputs output) {{
    extern __shared__ __align__(16) unsigned char memory[];
    auto& shared = *reinterpret_cast<Buffers*>(memory);
{layout["tile_setup"]}    switch (tile.path) {{
{layout["cases"]}
    }}
}}

__global__ void zero_receiver_outputs(Outputs output, Index nx, Index ny, Index nf, Index np, Index ng) {{
    const Index largest = max(max(max(nx, ny), max(nf, np)), ng);
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < largest;
         i += Index(gridDim.x) * blockDim.x) {{
        if (i < nx) {{
            {output_guard("x.value", " ")}output.x.value[i] = 0.f;
            {output_guard("x.first", " ")}output.x.first[i] = 0.f;
        }}
        if (i < ny) {{
            {output_guard("y.value", " ")}output.y.value[i] = 0.f;
            {output_guard("y.first", " ")}output.y.first[i] = 0.f;
        }}
        if (i < nf) {{
            {output_guard("phi.value", " ")}output.phi.value[i] = 0.f;
            {output_guard("phi.first", " ")}output.phi.first[i] = 0.f;
        }}
        if (i < np) {{
            {output_guard("p.value", " ")}output.p.value[i] = 0.f;
            {output_guard("p.first", " ")}output.p.first[i] = 0.f;
        }}
        if (i < ng && output.g) output.g[i] = 0.f;
    }}
}}

using Optional = std::optional<torch::Tensor>;

const float* read_ptr(const Optional& t) {{
    return t ? t->data_ptr<float>() : nullptr;
}}

float* write_ptr(const Optional& t) {{
    return t ? t->data_ptr<float>() : nullptr;
}}

void configure(int device) {{
    const c10::cuda::CUDAGuard guard(device);
    C10_CUDA_CHECK(cudaFuncSetAttribute(receiver_triple_backward,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Buffers)));
}}

void run_receiver(
    torch::Tensor x, torch::Tensor y, torch::Tensor phi, torch::Tensor p, torch::Tensor g,
    const std::vector<Optional>& first, const std::vector<Optional>& second,
    const std::vector<Optional>& gradients,
    torch::Tensor src, torch::Tensor rowptr
) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    const Inputs input{{
        {{x.data_ptr<float>(), read_ptr(first[0]), read_ptr(second[0])}},
        {{y.data_ptr<float>(), read_ptr(first[1]), read_ptr(second[1])}},
        {{phi.data_ptr<float>(), read_ptr(first[2]), read_ptr(second[2])}},
        {{p.data_ptr<float>(), read_ptr(first[3]), read_ptr(second[3])}},
        {{g.data_ptr<float>(), nullptr, read_ptr(second[4])}},
        src.data_ptr<int>(), rowptr.data_ptr<EdgeIndex>(), static_cast<Index>(x.size(0)){layout["radial_stride_value"]}}};
    const Outputs output{{
        {{write_ptr(gradients[0]), write_ptr(gradients[5])}},
        {{write_ptr(gradients[1]), write_ptr(gradients[6])}},
        {{write_ptr(gradients[2]), write_ptr(gradients[7])}},
        {{write_ptr(gradients[3]), write_ptr(gradients[8])}},
        write_ptr(gradients[4])}};
    const auto nx = static_cast<Index>(output.x.value || output.x.first ? x.numel() : 0);
    const auto ny = static_cast<Index>(output.y.value || output.y.first ? y.numel() : 0);
    const auto nf = static_cast<Index>(output.phi.value || output.phi.first ? phi.numel() : 0);
    const auto np = static_cast<Index>(output.p.value || output.p.first ? p.numel() : 0);
    const auto ng = static_cast<Index>(output.g ? g.numel() : 0);
    const Index largest = std::max(std::max(std::max(nx, ny), std::max(nf, np)), ng);
    if (largest) {{
        const unsigned fills = std::min<Index>((largest - 1) / 256 + 1, 4096);
        zero_receiver_outputs<<<fills, 256, 0, stream>>>(output, nx, ny, nf, np, ng);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }}
    const unsigned blocks = ((x.size(0) + ReceiverGroup - 1) / ReceiverGroup) * Pairs;
{layout["radial_grid_setup"]}    receiver_triple_backward<<<{layout["radial_grid"]}, Threads, sizeof(Buffers), stream>>>(input, output);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("run_receiver", &run_receiver);
    m.def("configure", &configure);
}}
'''


def make_receiver_source(op, radial, projection_output, projection_directions, *, split_radial=False, pair_group=None):
    specs = weight_specs(op.meta)
    large_angular = any(max(spec["d1"], spec["d2"], spec["d3"]) > 5 for spec in specs)
    if pair_group is None:
        pair_group = 2 if radial > 16 else 4
    cases, tiles = [], []
    radial_base_arg = ", radial_base" if split_radial else ""
    for path, spec in enumerate(specs):
        d1, d2, d3 = (spec[name] for name in ("d1", "d2", "d3"))
        v, w = spec["edge_channels"], spec["out_channels"]
        pairs = spec["in_channels"] * v
        tiles.extend(f"{{{path}, {pair}, {min(pair_group, pairs - pair)}}}"
                     for pair in range(0, pairs, pair_group))
        params = ", ".join(str(p) for p in (
            d1, d2, d3, v, w, spec["x_offset"], spec["y_offset"],
            spec["out_offset"], spec["weight_offset"],
        ))
        lines = [f"case {path}:",
                 f"    receiver_triple<{params}>(input, output, shared, first_node, tile.pair, tile.count{radial_base_arg},",
                 "        [] (const Inputs& input, const Outputs& output,",
                 "                        Index xb, Index yb, const Mixed* b, Mixed* q, float* dy, float* dry) {",
                 f"        float dx[{d1}]{{}}, drx[{d1}]{{}};"]
        lines += [f"        const Linear x{i} = input.x.load(xb + {i});" for i in range(d1)]
        lines += [f"        const Linear y{i} = input.y.load(yb + {i});" for i in range(d2)]
        for i, j, m, coefficient in spec["terms"]:
            c = float_literal(coefficient)
            lines += [
                f"        add_angular(q[{m}], x{i}, y{j}, {c});",
                f"        accumulate_feature(dx[{i}], drx[{i}], b[{m}], y{j}, {c});",
                f"        accumulate_feature(dy[{j}], dry[{j}], b[{m}], x{i}, {c});",
            ]
        for i in range(d1):
            for port, gradient in (("value", "dx"), ("first", "drx")):
                guard = "" if split_radial else f"if (output.x.{port}) "
                lines.append(f"        {guard}atomicAdd(output.x.{port} + xb + {i}, {gradient}[{i}]);")
        lines += ["    });", "    break;"]
        cases.append("\n".join(lines))
    layout = {
        "group": RECEIVERS_PER_BLOCK, "pair_group": pair_group, "radial": radial,
        "radial_lanes": 1 << (radial - 1).bit_length(),
        "projection_output": str(projection_output).lower(),
        "projection_directions": str(projection_directions).lower(),
        # Larger angular contractions need the registers during every edge panel.
        # Projection gradients survive across receivers in per-warp shared slots.
        "register_projection": "false" if large_angular else "ProjectionOutput && Radial <= 16",
        "terminal_unroll": ("#pragma unroll 1" if large_angular else
                            "#pragma unroll" if projection_output and radial <= 16 else ""),
        "components": max(spec["d3"] for spec in specs),
        "out_channels": max(spec["out_channels"] for spec in specs),
        "x_dim": op.meta["in1_dim"], "y_dim": op.meta["in2_dim"],
        "g_dim": op.meta["out_dim"], "p_dim": op.meta["weight_numel"],
        "cases": "\n".join(cases), "tiles": ",\n".join(tiles), "pairs": len(tiles),
    }
    # Radial slices share the receiver kernel; each slice owns disjoint rows of dP/dPhi.
    # dX, dY and dG already accumulate atomically across receiver tasks.
    if split_radial:
        # Consecutive receiver groups reuse the same projection tile in the cache.
        layout.update(
            radial_stride_member="\n    int radial_stride;",
            radial_stride_value=", int(phi.size(1))",
            radial_base_parameter=", int radial_base",
            tile_setup=(
                "    const Index groups = (input.nodes - 1) / ReceiverGroup + 1;\n"
                "    const auto tile = Tiles[blockIdx.x / groups];\n"
                "    const Index first_node = Index(blockIdx.x % groups) * ReceiverGroup;\n"
                "    const int radial_base = int(blockIdx.y) * Radial;\n"
            ),
            projection_row="radial_base + k",
            radial_input_index="(first + i / Radial) * input.radial_stride + radial_base + i % Radial",
            radial_output_offset=("const Index offset = (first + row) * input.radial_stride"
                                  " + radial_base + k;\n                    "),
            radial_output_index="offset",
            radial_grid_setup="    const dim3 receiver_grid(blocks, phi.size(1) / Radial);\n",
            radial_grid="receiver_grid",
        )
    else:
        layout.update(
            radial_stride_member="", radial_stride_value="", radial_base_parameter="",
            tile_setup=(
                "    const auto tile = Tiles[blockIdx.x % Pairs];\n"
                "    const Index first_node = Index(blockIdx.x / Pairs) * ReceiverGroup;\n"
            ),
            projection_row="k", radial_input_index="first * Radial + i",
            radial_output_offset="", radial_output_index="first * Radial + i",
            radial_grid_setup="", radial_grid="blocks",
        )
    return receiver_cuda(layout, full_directions=split_radial)


@lru_cache(maxsize=128)
def load_receiver(op, arch, radial, device, projection_output, projection_directions, *, split_radial=False,
                  pair_group=None):
    source = make_receiver_source(op, radial, projection_output, projection_directions,
                                  split_radial=split_radial, pair_group=pair_group)
    extension = load_native(op, "lunatp_uvwconv_weight_triple_receiver", source, arch)
    extension.configure(device)
    return extension


def receiver_h_accumulation(stage, sync, *, table=False):
    if table:
        template, path, members = "template<int Direction>", ", const ReceiverPath& path", "path."
        constant, projection_width = "const ", "32"
        components, output_bound, output_stride = "4", "4 && o < path.DG", "path.GStride"
    else:
        template, path, members = "template<class Path, int Direction>", "", "Path::"
        constant, projection_width = "constexpr ", "FeatureProjectionWidth"
        components, output_bound, output_stride = "Path::DG", "Path::DG", "Path::DG"
    return f"""{template}
__device__ void accumulate_receiver_h(
    const Arguments& args{path}, const float* projection, int node, int first_pair, int first_k,
    float* plane, Jet (&h)[{components}]) {{
    {constant}int Width = {members}W < {projection_width} ? {members}W : {projection_width};
    {constant}int Columns = FeaturePairs * Width;
    {constant}int Pitch = Columns + 1;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool valid = first_pair + warp < {members}Pairs && first_k + lane < args.radial;
    const int64_t gb = int64_t(node) * GDim + {members}G;
    const int off = lane * Pitch + warp * Width;
    for (int panel = 0; panel < {members}W; panel += Width) {{
{stage}

        if (valid) {{
            #pragma unroll 2
            for (int w = 0; w < min(Width, {members}W - panel); ++w) {{
                const float p = plane[off + w];
                #pragma unroll
                for (int o = 0; o < {output_bound}; ++o) {{
                    const int64_t at = gb + (panel + w) * {output_stride} + o;
                    const float g = args.g.value[at];
                    const float sg = args.g.second ? args.g.second[at] : 0.f;
                    if constexpr (Direction == 0) {{
                        h[o].value = fmaf(p, g, h[o].value);
                        h[o].second = fmaf(p, sg, h[o].second);
                    }} else if constexpr (Direction == 1) {{
                        h[o].first = fmaf(p, g, h[o].first);
                        h[o].mixed = fmaf(p, sg, h[o].mixed);
                    }} else {{
                        h[o].second = fmaf(p, g, h[o].second);
                    }}
                }}
            }}
        }}
        {sync}
    }}
}}

"""


def receiver_dg_epilogue(*, table=False):
    if table:
        members, components, output_bound, output_stride = "path.", "4", "4 && o < path.DG", "path.GStride"
        publish_moment = "h_panel[(warp * path.DG + o) * RadialStride + tile * 32 + lane] = make_float2(s[tile][o], 0.f);"
        read_projection = "const float p = args.projection.value[int64_t(first_k + r) * WeightDim + column];"
        contract = """                const auto q = h_panel[(warp * path.DG + o) * RadialStride + r];
                dg[o] = fmaf(q.x, p, dg[o]);"""
    else:
        members, components, output_bound, output_stride = "Path::", "Path::DG", "Path::DG", "Path::DG"
        publish_moment = "store_s((warp * Path::DG + o) * RadialStride + tile * 32 + lane, s[tile][o]);"
        read_projection = "const auto p = args.projection.load(int64_t(first_k + r) * WeightDim + column);"
        contract = """                const auto q = load_s((warp * Path::DG + o) * RadialStride + r);
                if constexpr (Frozen) dg[o] = fmaf(q.mixed, p.value, dg[o]);
                else dg[o] = fmaf(q.mixed, p.value,
                             fmaf(q.second, p.first, fmaf(q.first, p.second, dg[o])));"""
    return f"""    if (!args.dg.value) return;
    #pragma unroll
    for (int tile = 0; tile < RadialPerLane; ++tile) {{
        #pragma unroll
        for (int o = 0; o < {output_bound}; ++o)
            {publish_moment}
    }}
    __syncwarp();
    for (int w = lane; live_pair && w < {members}W; w += 32) {{
        float dg[{components}]{{}};
        const int64_t gb = int64_t(node) * GDim + {members}G + w * {output_stride};
        const int64_t column = {members}Weight + (pair * {members}W + w) * int64_t({members}Stride);
        #pragma unroll 2
        for (int r = 0; r < min(FeatureRadial, args.radial - first_k); ++r) {{
            {read_projection}
            #pragma unroll
            for (int o = 0; o < {output_bound}; ++o) {{
{contract}
            }}
        }}
        #pragma unroll
        for (int o = 0; o < {output_bound}; ++o) atomicAdd(args.dg.value + gb + o, dg[o]);
    }}
"""


def tiled_receiver_cuda(h_stage, h_sync):
    return (
        receiver_derivatives(tiled=True)
        + r'''constexpr int Threads = 128;
constexpr int FeatureRadial = 64;
constexpr int FeatureStageRows = 32;
constexpr int FeaturePairs = 4;
constexpr int ProjectionRadial = 16;
constexpr int ProjectionPairs = 2;
constexpr int ProjectionNodes = 32;

template<class Path>
__device__ void angular(
    const Arguments& args, int pair, Index edge, Jet (&x)[Path::DX], Jet (&y)[Path::DY],
    Jet (&q)[Path::DG]) {
    const int64_t xb = int64_t(args.src[edge]) * XDim + Path::X + pair / Path::EdgeChannels * Path::DX;
    const int64_t yb = int64_t(edge) * YDim + Path::Y + pair % Path::EdgeChannels * Path::DY;
    #pragma unroll
    for (int i = 0; i < Path::DX; ++i) x[i] = args.x.load(xb + i);
    #pragma unroll
    for (int j = 0; j < Path::DY; ++j) y[j] = args.y.load(yb + j);
    Path::contract(x, y, q);
}

template<class Path, int Radial, int Pairs>
__device__ __forceinline__ void stage_tiled_edges(
    const Arguments& args, Index base, int rows, int first_pair, int first_k,
    Jet* phi_panel, Jet* angular_panel) {
    constexpr int RadialStride = Radial + 1;
    for (int item = threadIdx.x; item < rows * Radial; item += Threads) {
        const int row = item / Radial, col = item % Radial;
        const int rk = first_k + col;
        const int64_t at = int64_t(base + row) * args.radial + rk;
        phi_panel[row * RadialStride + col] = rk < args.radial ? args.phi.load(at) : Jet{};
    }
    for (int item = threadIdx.x; item < rows * Pairs; item += Threads) {
        const int row = item / Pairs, uv = first_pair + item % Pairs;
        Jet q[Path::DG]{};
        if (uv < Path::Pairs) {
            Jet x[Path::DX], y[Path::DY];
            angular<Path>(args, uv, base + row, x, y, q);
        }
        #pragma unroll
        for (int o = 0; o < Path::DG; ++o) angular_panel[item * Path::DG + o] = q[o];
    }
    __syncthreads();
}

'''
        + receiver_h_accumulation(h_stage, h_sync)
        + r'''template<class Path, bool Frozen>
__device__ void receiver_features(
    const Arguments& args, int node, int first_pair, int first_k, float* storage) {
    constexpr int Edges = FeatureEdges;
    constexpr int RadialStride = FeatureRadial + 1;
    constexpr int RadialPerLane = FeatureRadial / 32;
    constexpr int Width = Path::W < FeatureProjectionWidth ? Path::W : FeatureProjectionWidth;
    constexpr int ProjectionPlane = FeatureStageRows * (FeaturePairs * Width + 1);
    constexpr int PhiWords = Edges * RadialStride * 4;
    constexpr int AngularWords = Edges * FeaturePairs * Path::DG * 4;
    constexpr int EdgeWords = PhiWords + AngularWords;
    constexpr int Workspace = ProjectionPlane > EdgeWords ? ProjectionPlane : EdgeWords;
    auto* phi_panel = reinterpret_cast<Jet*>(storage);
    auto* angular_panel = reinterpret_cast<Jet*>(storage + PhiWords);

    using Moment = std::conditional_t<Frozen, float2, Jet>;
    auto* h_panel = reinterpret_cast<Moment*>(storage + Workspace);
    const auto store_h = [&](int at, Jet value) {
        if constexpr (Frozen) h_panel[at] = make_float2(value.value, value.second);
        else h_panel[at] = value;
    };
    const auto load_h = [&](int at) -> Jet {
        if constexpr (Frozen) return {h_panel[at].x, 0.f, h_panel[at].y, 0.f};
        else return h_panel[at];
    };
    const auto store_s = [&](int at, Jet value) {
        if constexpr (Frozen) h_panel[at] = make_float2(value.mixed, 0.f);
        else h_panel[at] = value;
    };
    const auto load_s = [&](int at) -> Jet {
        if constexpr (Frozen) return {0.f, 0.f, 0.f, h_panel[at].x};
        else return h_panel[at];
    };
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int pair = first_pair + warp;
    const bool live_pair = pair < Path::Pairs;
    const Index first = args.rowptr[node], last = args.rowptr[node + 1];
    if (first == last) return;
    const int active_radial = min(FeatureRadial, args.radial - first_k);

    #pragma unroll
    for (int tile = 0; tile < RadialPerLane; ++tile) {
        Jet h[Path::DG]{};
        const int col = tile * 32;
        if (col >= active_radial) break;
        accumulate_receiver_h<Path, 0>(args, args.projection.value, node, first_pair, first_k + col, storage, h);
        if constexpr (!Frozen) {
            if (args.projection.first)
                accumulate_receiver_h<Path, 1>(args, args.projection.first, node, first_pair, first_k + col, storage, h);
            if (args.projection.second)
                accumulate_receiver_h<Path, 2>(args, args.projection.second, node, first_pair, first_k + col, storage, h);
        }
        #pragma unroll
        for (int o = 0; o < Path::DG; ++o)
            store_h((warp * Path::DG + o) * RadialStride + col + lane, h[o]);
    }
    __syncthreads();

    Jet s[RadialPerLane][Path::DG]{};
    for (Index base = first; base < last; base += Edges) {
        const int rows = static_cast<int>(min(Index(Edges), last - base));
        stage_tiled_edges<Path, FeatureRadial, FeaturePairs>(
            args, base, rows, first_pair, first_k, phi_panel, angular_panel);

        if (args.dphi.value || args.dphi.direction) {
            for (int item = tid; item < rows * FeatureRadial; item += Threads) {
                const int row = item / FeatureRadial, col = item % FeatureRadial;
                if (first_k + col < args.radial) {
                    GradPair grad{};
                    #pragma unroll
                    for (int i = 0; i < FeaturePairs * Path::DG; ++i) {
                        const auto q = angular_panel[row * FeaturePairs * Path::DG + i];
                        const auto h = load_h(i * RadialStride + col);
                        if constexpr (Frozen) grad.add_frozen_projection(q, h);
                        else grad.add(q, h, 1.f);
                    }
                    const int64_t at = int64_t(base + row) * args.radial + first_k + col;
                    grad.write(args.dphi, at);
                }
            }
        }

        if (args.dg.value && live_pair) {
            for (int row = 0; row < rows; ++row) {
                const auto* q = angular_panel + (row * FeaturePairs + warp) * Path::DG;
                #pragma unroll
                for (int tile = 0; tile < RadialPerLane; ++tile) {
                    const auto phi = phi_panel[row * RadialStride + tile * 32 + lane];
                    #pragma unroll
                    for (int o = 0; o < Path::DG; ++o) {
                        auto& accum = s[tile][o];
                        if constexpr (Frozen) {
                            accum.mixed = fmaf(phi.first, q[o].second, fmaf(phi.second, q[o].first,
                                               fmaf(phi.value, q[o].mixed, accum.mixed)));
                        } else {
                            add_jet(accum, phi, q[o]);
                        }
                    }
                }
            }
        }

        if (args.dx.value || args.dx.direction || args.dy.value || args.dy.direction) {
            for (int item = tid; item < rows * FeaturePairs; item += Threads) {
                const int row = item / FeaturePairs, slot = item % FeaturePairs, uv = first_pair + slot;
                if (uv >= Path::Pairs) continue;
                Jet z[Path::DG]{};
                #pragma unroll 2
                for (int r = 0; r < active_radial; ++r) {
                    const auto phi = phi_panel[row * RadialStride + r];
                    #pragma unroll
                    for (int o = 0; o < Path::DG; ++o) {
                        const auto h = load_h((slot * Path::DG + o) * RadialStride + r);
                        if constexpr (Frozen) {
                            z[o].value = fmaf(phi.value, h.value, z[o].value);
                            z[o].first = fmaf(phi.first, h.value, z[o].first);
                            z[o].second = fmaf(phi.second, h.value, fmaf(phi.value, h.second, z[o].second));
                            z[o].mixed = fmaf(phi.first, h.second, z[o].mixed);
                        } else {
                            add_jet(z[o], phi, h);
                        }
                    }
                }

                const Index edge = base + row;
                const int64_t xb = int64_t(args.src[edge]) * XDim + Path::X + uv / Path::EdgeChannels * Path::DX;
                const int64_t yb = int64_t(edge) * YDim + Path::Y + uv % Path::EdgeChannels * Path::DY;
                Jet x[Path::DX], y[Path::DY];
                #pragma unroll
                for (int i = 0; i < Path::DX; ++i) x[i] = args.x.load(xb + i);
                #pragma unroll
                for (int j = 0; j < Path::DY; ++j) y[j] = args.y.load(yb + j);
                GradPair dx[Path::DX]{}, dy[Path::DY]{};
                Path::feature(x, y, z, dx, dy);
                #pragma unroll
                for (int i = 0; i < Path::DX; ++i) dx[i].write(args.dx, xb + i);
                #pragma unroll
                for (int j = 0; j < Path::DY; ++j) dy[j].write(args.dy, yb + j);
            }
        }
        __syncthreads();
    }

'''
        + receiver_dg_epilogue()
        + r'''}

template<class Path>
__device__ void receiver_projection(
    const Arguments& args, int first_node, int first_pair, int first_k, int first_w, float* storage) {
    constexpr int Rows = ProjectionPairs * ProjectionRadial;
    constexpr int Acc = Rows / (Threads / 32);
    constexpr int Edges = 32;
    constexpr int PhiStride = ProjectionRadial + 1;
    auto* phi_tile = reinterpret_cast<Jet*>(storage);
    auto* q_tile = phi_tile + Edges * PhiStride;
    auto* shared = q_tile + Edges * ProjectionPairs * Path::DG;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int w = first_w + lane;
    const int pair = first_pair + lane / ProjectionRadial;
    const int k = first_k + lane % ProjectionRadial;
    const bool valid = pair < Path::Pairs && k < args.radial;
    GradPair sums[Acc]{};
    for (int node = first_node; node < min(args.nodes, first_node + ProjectionNodes); ++node) {
        const Index first = args.rowptr[node], last = args.rowptr[node + 1];
        if (first == last) continue;
        Jet partial[Path::DG]{};
        for (Index base = first; base < last; base += Edges) {
            const int rows = static_cast<int>(min(Index(Edges), last - base));
            stage_tiled_edges<Path, ProjectionRadial, ProjectionPairs>(
                args, base, rows, first_pair, first_k, phi_tile, q_tile);
            if (valid) {
                for (int row = warp; row < rows; row += Threads / 32) {
                    const auto phi = phi_tile[row * PhiStride + lane % ProjectionRadial];
                    const auto* q = q_tile + (row * ProjectionPairs + lane / ProjectionRadial) * Path::DG;
                    #pragma unroll
                    for (int o = 0; o < Path::DG; ++o) add_jet(partial[o], phi, q[o]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int o = 0; o < Path::DG; ++o)
            shared[(warp * Path::DG + o) * Rows + lane] = partial[o];
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int o = 0; o < Path::DG; ++o) {
                Jet q{};
                #pragma unroll
                for (int w = 0; w < Threads / 32; ++w) {
                    const auto a = shared[(w * Path::DG + o) * Rows + lane];
                    q.value += a.value;
                    q.first += a.first;
                    q.second += a.second;
                    q.mixed += a.mixed;
                }
                shared[o * Rows + lane] = q;
            }
        }
        __syncthreads();

        if (w < Path::W) {
            const int64_t gb = int64_t(node) * GDim + Path::G + w * Path::DG;
            #pragma unroll
            for (int o = 0; o < Path::DG; ++o) {
                const auto g = args.g.load(gb + o);
                #pragma unroll
                for (int r = 0; r < Acc; ++r) {
                    const auto q = shared[o * Rows + r * (Threads / 32) + warp];
                    sums[r].direction = fmaf(q.second, g.value, fmaf(q.value, g.second, sums[r].direction));
                    sums[r].value = fmaf(q.mixed, g.value, fmaf(q.first, g.second, sums[r].value));
                }
            }
        }
        __syncthreads();
    }

    if (w < Path::W) {
        #pragma unroll
        for (int r = 0; r < Acc; ++r) {
            const int row = r * (Threads / 32) + warp;
            const int pair = first_pair + row / ProjectionRadial;
            const int k = first_k + row % ProjectionRadial;
            const int64_t at = int64_t(k) * WeightDim + Path::Weight + (pair * Path::W + w) * int64_t(Path::Stride);
            if (pair < Path::Pairs && k < args.radial) sums[r].write(args.dprojection, at);
        }
    }
}
'''
    )


RECEIVER_RUN_START = r"""__device__ void clear_gradient(Gradient gradient, int64_t i, int64_t size) {
    if (i < size) {
        if (gradient.value) gradient.value[i] = 0.f;
        if (gradient.direction) gradient.direction[i] = 0.f;
    }
}

__global__ void clear_tiled_receiver_outputs(Arguments args, int64_t nx, int64_t ny,
    int64_t nphi, int64_t np, int64_t ng, int64_t largest) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < largest;
         i += int64_t(gridDim.x) * blockDim.x) {
        clear_gradient(args.dx, i, nx);
        clear_gradient(args.dy, i, ny);
        clear_gradient(args.dphi, i, nphi);
        clear_gradient(args.dprojection, i, np);
        clear_gradient(args.dg, i, ng);
    }
}

""" + native_run_arguments(receiver=True) + r"""    const int64_t nx = args.dx.value || args.dx.direction ? x.numel() : 0;
    const int64_t ny = args.dy.value || args.dy.direction ? y.numel() : 0;
    const int64_t nf = args.dphi.value || args.dphi.direction ? phi.numel() : 0;
    const int64_t np = args.dprojection.value || args.dprojection.direction ? projection.numel() : 0;
    const int64_t ng = args.dg.value ? g.numel() : 0;
    const int64_t largest = std::max({nx, ny, nf, np, ng});
    if (!largest) return;
    const unsigned fills = std::min<int64_t>((largest - 1) / 256 + 1, 4096);
    clear_tiled_receiver_outputs<<<fills, 256, 0, stream>>>(args, nx, ny, nf, np, ng, largest);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

"""


def receiver_tile_descriptors(features, projections, shared):
    projection_table = projection_count = ""
    if projections is not None:
        projection_table = f"__device__ const TileAddress projection_tiles[] = {{{', '.join(projections)}}};\n"
        projection_count = f"constexpr int ProjectionTiles = {len(projections)};\n"
    return f"""
struct TileAddress {{ int path, pair, channel; }};

__device__ const TileAddress feature_tiles[] = {{{", ".join(features)}}};
{projection_table}constexpr int FeatureTiles = {len(features)};
{projection_count}constexpr int SharedMemory = {shared};
"""


def tiled_receiver_binding(
    features, projections, shared, frozen_shared, launch_thread_bounds, feature_dispatch, projection_dispatch,
):
    return (
        receiver_tile_descriptors(features, projections, shared)
        + rf'''constexpr int FrozenSharedMemory = {frozen_shared};

template<bool Frozen>
__global__ __launch_bounds__({launch_thread_bounds}) void uvwconv_weight_receiver_triple_backward(Arguments args, int64_t feature_blocks) {{
'''
        r'''    extern __shared__ __align__(16) float storage[];
    const int feature_radial = (args.radial + FeatureRadial - 1) / FeatureRadial;
    const auto task = int64_t(blockIdx.x);
    if (task < feature_blocks) {
        const auto tile = feature_tiles[task % FeatureTiles];
        const auto tile_task = task / FeatureTiles;
        const int first_k = tile_task % feature_radial * FeatureRadial;
        const int node = tile_task / feature_radial;
        switch (tile.path) {
'''
        f"{feature_dispatch}\n"
        r'''        }
    } else if constexpr (!Frozen) {
        const auto projection_task = task - feature_blocks;
        const auto tile = projection_tiles[projection_task % ProjectionTiles];
        const int projection_radial = (args.radial + ProjectionRadial - 1) / ProjectionRadial;
        const auto tile_task = projection_task / ProjectionTiles;
        const int first_k = tile_task % projection_radial * ProjectionRadial;
        const int first_node = tile_task / projection_radial * ProjectionNodes;
        switch (tile.path) {
'''
        f"{projection_dispatch}\n"
        r'''        }
    }
}

'''
        + RECEIVER_RUN_START
        + r'''    const int64_t feature_blocks = nx || ny || nf || ng ? int64_t(args.nodes) * FeatureTiles
        * ((args.radial + FeatureRadial - 1) / FeatureRadial) : 0;
    int64_t blocks = feature_blocks;
    if (args.dprojection.value || args.dprojection.direction)
        blocks += ((int64_t(args.nodes) + ProjectionNodes - 1) / ProjectionNodes) * ProjectionTiles
            * ((args.radial + ProjectionRadial - 1) / ProjectionRadial);
    if (!np && !args.projection.first && !args.projection.second)
        uvwconv_weight_receiver_triple_backward<true><<<blocks, Threads, FrozenSharedMemory, stream>>>(args, feature_blocks);
    else
        uvwconv_weight_receiver_triple_backward<false><<<blocks, Threads, SharedMemory, stream>>>(args, feature_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
'''
    )


def receiver_path(spec, number):
    constants = {
        "X": spec["x_offset"], "Y": spec["y_offset"], "G": spec["out_offset"],
        "DX": spec["d1"], "DY": spec["d2"], "DG": spec["d3"],
        "W": spec["out_channels"], "EdgeChannels": spec["edge_channels"],
        "Weight": spec["weight_offset"], "Stride": spec.get("weight_stride", 1),
        "Pairs": spec["channels"] // spec["out_channels"],
    }
    lines = [f"struct Path{number} {{"]
    lines.extend(f"    static constexpr int {key} = {value};" for key, value in constants.items())
    lines.append("    __device__ static void contract(const Jet* x, const Jet* y, Jet* q) {")
    lines.extend(f"        add_jet(q[{o}], x[{i}], y[{j}], {float_literal(c)});"
                 for i, j, o, c in spec["terms"])
    lines.extend(("    }", "    __device__ static void feature(const Jet* x, const Jet* y, const Jet* z,",
                  "                                   GradPair* dx, GradPair* dy) {"))
    for i, j, o, c in spec["terms"]:
        lines.extend((f"        dx[{i}].add(y[{j}], z[{o}], {float_literal(c)});",
                      f"        dy[{j}].add(x[{i}], z[{o}], {float_literal(c)});"))
    lines.extend(("    }", "};"))
    return "\n".join(lines)


def receiver_h_cta_stage(path):
    return rf"""        for (int i = threadIdx.x; i < FeatureStageRows * Columns; i += Threads) {{
            const int local_k = i / Columns, local_col = i % Columns;
            const int uv = first_pair + local_col / Width;
            const int w = panel + local_col % Width;
            const int64_t out = uv * {path}W + w;
            const int64_t at = int64_t(first_k + local_k) * WeightDim + {path}Weight + out * {path}Stride;
            plane[local_k * Pitch + local_col] = first_k + local_k < args.radial && uv < {path}Pairs && w < {path}W
                                             ? projection[at] : 0.f;
        }}
        __syncthreads();"""


RECEIVER_H_WARP_STAGE = r"""        const int uv = first_pair + warp;
        for (int i = lane; i < FeatureStageRows * Width; i += 32) {
            const int local_k = i / Width, local_w = i % Width;
            const int w = panel + local_w;
            const int64_t out = uv * Path::W + w;
            const int64_t at = int64_t(first_k + local_k) * WeightDim + Path::Weight + out * Path::Stride;
            plane[local_k * Pitch + warp * Width + local_w] =
                first_k + local_k < args.radial && uv < Path::Pairs && w < Path::W ? projection[at] : 0.f;
        }
        __syncwarp();"""


def receiver_feature_bytes(spec, edge_tile, projection_width, *, frozen=False):
    width = min(projection_width, spec["out_channels"])
    components = spec["d3"]
    scratch = max(32 * (4 * width + 1), edge_tile * (65 + 4 * components) * 4)
    return 4 * scratch + (8 if frozen else 16) * 4 * components * 65


def make_tiled_receiver_source(op, narrow_panels, shared_limit):
    specs = weight_specs(op.meta)
    edge_tile, projection_width = (8, 16) if narrow_panels else (16, 32)
    header = f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <optional>
#include <type_traits>

constexpr int XDim = {op.meta['in1_dim']}, YDim = {op.meta['in2_dim']}, GDim = {op.meta['out_dim']};
constexpr int WeightDim = {op.meta['weight_numel']};
constexpr int FeatureEdges = {edge_tile}, FeatureProjectionWidth = {projection_width};
"""
    body = "\n".join(receiver_path(spec, i) for i, spec in enumerate(specs))
    features, projections = [], []
    for path, spec in enumerate(specs):
        pairs = spec["channels"] // spec["out_channels"]
        features.extend(f"{{{path}, {pair}, 0}}" for pair in range(0, pairs, 4))
        projections.extend(f"{{{path}, {pair}, {column}}}"
                           for pair in range(0, pairs, 2)
                           for column in range(0, spec["out_channels"], 32))
    shared = max(receiver_feature_bytes(s, edge_tile, projection_width) for s in specs)
    shared = max(shared, max(16 * (32 * 17 + 32 * 2 * spec["d3"]
                                 + 4 * 32 * spec["d3"]) for spec in specs))

    frozen_shared = max(receiver_feature_bytes(s, edge_tile, projection_width, frozen=True) for s in specs)
    if max(shared, frozen_shared) > shared_limit:
        return None
    feature_dispatch = "\n".join(
        f"        case {i}: receiver_features<Path{i}, Frozen>(args, node, tile.pair, first_k, storage); break;"
        for i in range(len(specs)))
    projection_dispatch = "\n".join(
        f"        case {i}: receiver_projection<Path{i}>(args, first_node, tile.pair, first_k, tile.channel, storage); break;"
        for i in range(len(specs)))
    launch = tiled_receiver_binding(
        features, projections, shared, frozen_shared, "Threads, 4" if narrow_panels else "Threads",
        feature_dispatch, projection_dispatch,
    )
    stage = RECEIVER_H_WARP_STAGE if narrow_panels else receiver_h_cta_stage("Path::")
    sync = "__syncwarp();" if narrow_panels else "__syncthreads();"
    core = tiled_receiver_cuda(stage, sync)
    return header + core + body + "\n" + launch


@lru_cache(maxsize=16)
def load_tiled_receiver(op, arch, narrow_panels, shared_limit):
    source = make_tiled_receiver_source(op, narrow_panels, shared_limit)
    if source is None and not narrow_panels:
        source = make_tiled_receiver_source(op, True, shared_limit)
    if source is None:
        return None
    return load_native(op, "lunaeq_uvwconv_weight_triple_frozen_feature_receiver", source, arch)


@lru_cache(maxsize=32)
def use_tiled_receiver_plan(op):
    specs = weight_specs(op.meta)
    return bool(specs) and all(
        spec["out_channels"] >= 1
        and max(spec["d1"], spec["d2"], spec["d3"]) <= 5
        for spec in specs
    )


@lru_cache(maxsize=32)
def use_narrow_receiver_panels(op, shared_budget):
    specs = op.meta["generated_specs"]
    return (
        all(spec["out_channels"] >= 64 for spec in specs)
        and max(receiver_feature_bytes(spec, 16, 32) for spec in specs) > shared_budget
    )


@lru_cache(maxsize=32)
def small_receiver_min_neighbors(op, radial):
    """Select the graph density needed to reuse the receiver's projection tile."""
    specs = op.meta["generated_specs"]
    if not specs:
        return None
    angular = max(max(spec["d1"], spec["d2"], spec["d3"]) for spec in specs)
    min_width = min(spec["out_channels"] for spec in specs)
    max_width = max(spec["out_channels"] for spec in specs)
    if radial <= 16 and angular == 1 and max_width <= 16:
        return 8
    if angular <= 7 and min_width >= 16 and max_width <= 32:
        return 16
    return None


@lru_cache(maxsize=32)
def narrow_receiver_tiles(op, radial, device):
    specs = op.meta["generated_specs"]
    if not specs:
        return 0, 0
    width = max(spec["out_channels"] for spec in specs)
    components = max(max(spec["d1"], spec["d2"], spec["d3"]) for spec in specs)
    if width > 16 or components > 16:
        return 0, 0

    shared_budget = shared_memory_budget(get_device_properties(device), 2)
    # PairBuffers retains the three projection directions, two receiver
    # moments, and one edge panel. Budget the full projection gradients.
    projection = (3 * radial * (width + 1) + 3) // 4 * 4
    angular = 4 * components * (2 * radial + RECEIVER_EDGE_ROWS + 1)
    pair_bytes = 16 * ((projection + angular + 2 * radial * width + 3) // 4)
    staging = 3 * (width * components + radial * (RECEIVER_EDGE_ROWS + 1))
    staging_bytes = 16 * ((staging + 3) // 4)
    for pair_group in (4, 2):
        if pair_group * pair_bytes + staging_bytes <= shared_budget:
            tiles = sum((spec["in_channels"] * spec["edge_channels"] + pair_group - 1) // pair_group
                        for spec in specs)
            return pair_group, tiles
    return 0, 0


def receiver_derivatives(*, tiled=False):
    input_direction = r"""struct InputDirection {
    float value, first, second;
};

""" if not tiled else ""
    load_direction = r"""    __device__ InputDirection load_direction(int64_t i) const {
        return {value[i], first ? first[i] : 0.f, second ? second[i] : 0.f};
    }

""" if not tiled else ""
    table_cotangent = r"""    __device__ void add(InputDirection a, Jet b, float coefficient) {
        const float s = fmaf(a.value, b.second, a.second * b.value);
        const float rs = fmaf(a.value, b.mixed, fmaf(a.first, b.second, a.second * b.first));
        direction = fmaf(coefficient, s, direction);
        value = fmaf(coefficient, rs, value);
    }

""" if not tiled else ""
    table_products = r"""__device__ void add_angular(Jet& total, InputDirection a, InputDirection b, float coefficient) {
    const float value = coefficient * a.value;
    const float first = coefficient * a.first;
    const float second = coefficient * a.second;
    total.value = fmaf(value, b.value, total.value);
    total.first = fmaf(first, b.value, fmaf(value, b.first, total.first));
    total.second = fmaf(second, b.value, fmaf(value, b.second, total.second));
    total.mixed = fmaf(first, b.second, fmaf(second, b.first, total.mixed));
}

__device__ void add_jet(Jet& total, InputDirection a, Jet b) {
    total.value = fmaf(a.value, b.value, total.value);
    total.first = fmaf(a.first, b.value, fmaf(a.value, b.first, total.first));
    total.second = fmaf(a.second, b.value, fmaf(a.value, b.second, total.second));
    total.mixed = fmaf(a.first, b.second, fmaf(a.second, b.first,
                       fmaf(a.value, b.mixed, total.mixed)));
}

""" if not tiled else ""
    tiled_cotangent = r"""    __device__ void add_frozen_projection(Jet q, Jet h) {
        direction = fmaf(q.value, h.second, fmaf(q.second, h.value, direction));
        value = fmaf(q.first, h.second, fmaf(q.mixed, h.value, value));
    }

""" if tiled else ""
    return (
        r"""
struct alignas(16) Jet {
    float value, first, second, mixed;
};

"""
        + input_direction
        + r"""struct Input {
    const float* value;
    const float* first;
    const float* second;

"""
        + load_direction
        + r"""    __device__ Jet load(int64_t i) const {
        return {value[i], first ? first[i] : 0.f, second ? second[i] : 0.f, 0.f};
    }
};

struct Gradient {
    float* value;
    float* direction;
};

struct Arguments {
    Input x, y, phi, projection, g;
    Gradient dx, dy, dphi, dprojection, dg;
    const int32_t* src;
    const Index* rowptr;
    int nodes, radial;
};

struct GradPair {
    float value, direction;

    __device__ void add(Jet a, Jet b, float coefficient) {
        const float s = fmaf(a.value, b.second, a.second * b.value);
        const float rs = fmaf(a.value, b.mixed, fmaf(a.first, b.second,
                         fmaf(a.second, b.first, a.mixed * b.value)));
        direction = fmaf(coefficient, s, direction);
        value = fmaf(coefficient, rs, value);
    }

"""
        + table_cotangent + tiled_cotangent
        + r"""    __device__ void write(Gradient out, int64_t index) const {
        if (out.value) atomicAdd(out.value + index, value);
        if (out.direction) atomicAdd(out.direction + index, direction);
    }
};

__device__ void add_jet(Jet& total, Jet a, Jet b, float coefficient = 1.f) {
    const float value = coefficient * a.value;
    const float first = coefficient * a.first;
    const float second = coefficient * a.second;
    const float mixed = coefficient * a.mixed;
    total.value = fmaf(value, b.value, total.value);
    total.first = fmaf(first, b.value, fmaf(value, b.first, total.first));
    total.second = fmaf(second, b.value, fmaf(value, b.second, total.second));
    total.mixed = fmaf(mixed, b.value, fmaf(first, b.second,
                  fmaf(second, b.first, fmaf(value, b.mixed, total.mixed))));
}

"""
        + table_products
        + r"""__device__ Jet sum_warp(Jet x) {
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
        x.value += __shfl_down_sync(0xffffffff, x.value, shift);
        x.first += __shfl_down_sync(0xffffffff, x.first, shift);
        x.second += __shfl_down_sync(0xffffffff, x.second, shift);
        x.mixed += __shfl_down_sync(0xffffffff, x.mixed, shift);
    }
    return x;
}

"""
    )


def receiver_edge_direction(term_type):
    return f"""__device__ void edge_direction(const ReceiverPath& path, {term_type} terms, const InputDirection* other,
    const Jet* z, Gradient gradient, int64_t index, int row) {{
    if (!(gradient.value || gradient.direction)) return;
    const auto* rows = cg_rowptr + path.Row;
    GradPair sum{{}};
    for (int t = rows[row]; t < rows[row + 1]; ++t) {{
        const auto term = terms[t];
        sum.add(other[term.index & 15], z[term.index >> 4], term.coefficient);
    }}
    sum.write(gradient, index);
}}

"""


TABLE_RECEIVER_FEATURES = r"""
__device__ __forceinline__ void stage_receiver_inputs(
    const Arguments& args, const ReceiverPath& path, InputDirection* inputs,
    Index base, int first_pair, int rows) {
    const int tid = threadIdx.x;
    const int inputs_per_pair = path.DX + path.DY;
    for (int item = tid; item < rows * FeaturePairs * inputs_per_pair; item += Threads) {
        const int row_pair = item / inputs_per_pair, component = item % inputs_per_pair;
        const int row = row_pair / FeaturePairs, uv = first_pair + row_pair % FeaturePairs;
        if (uv >= path.Pairs) continue;
        int64_t xb, yb;
        angular_bases(args, path, uv, base + row, xb, yb);
        inputs[item] = component < path.DX ? args.x.load_direction(xb + component)
                                          : args.y.load_direction(yb + component - path.DX);
    }
}

template<class Terms>
__device__ __forceinline__ void publish_receiver_inputs(
    const Arguments& args, const ReceiverPath& path, Terms terms, const InputDirection* inputs,
    const Jet* angular_panel, Index base, int first_pair, int rows) {
    const int tid = threadIdx.x;
    const int inputs_per_pair = path.DX + path.DY;
    for (int item = tid; item < rows * FeaturePairs * inputs_per_pair; item += Threads) {
        const int row_pair = item / inputs_per_pair, component = item % inputs_per_pair;
        const int row = row_pair / FeaturePairs, uv = first_pair + row_pair % FeaturePairs;
        if (uv >= path.Pairs) continue;
        int64_t xb, yb;
        angular_bases(args, path, uv, base + row, xb, yb);
        const auto* x = inputs + row_pair * inputs_per_pair;
        const auto* y = x + path.DX;
        const auto* z = angular_panel + row_pair * path.DG;
        if (component < path.DX)
            edge_direction(path, terms, y, z, args.dx, xb + component, path.DG + component);
        else
            edge_direction(path, terms, x, z, args.dy, yb + component - path.DX, path.DG + component);
    }
}

__device__ __forceinline__ void add_phi_cotangent(
    GradPair& out, Jet q, float2 h, bool, bool) {
    out.direction = fmaf(q.value, h.y, fmaf(q.second, h.x, out.direction));
    out.value = fmaf(q.first, h.y, fmaf(q.mixed, h.x, out.value));
}

__device__ __forceinline__ void add_phi_cotangent(
    GradPair& out, Jet q, Jet h, bool need_value, bool need_direction) {
    if (need_direction)
        out.direction = fmaf(q.value, h.second, fmaf(q.second, h.value, out.direction));
    if (need_value)
        out.value = fmaf(q.value, h.mixed, fmaf(q.first, h.second,
            fmaf(q.second, h.first, fmaf(q.mixed, h.value, out.value))));
}

template<int Radial, int CompiledRadial, class H>
__device__ __forceinline__ void receiver_phi_gradient(
    const Arguments& args, const ReceiverPath& path, const Jet* angular,
    const H* h, Index first, int rows, int first_k) {
    constexpr int Stride = Radial + 1;
    constexpr bool Complete = CompiledRadial && CompiledRadial % FeatureRadial == 0;
    const int radial = CompiledRadial ? CompiledRadial : args.radial;
    const int width = FeaturePairs * path.DG;
    const bool need_value = args.dphi.value != nullptr;
    const bool need_direction = args.dphi.direction != nullptr;
    for (int item = threadIdx.x; item < rows * FeatureRadial; item += Threads) {
        const int row = item / FeatureRadial, k = item % FeatureRadial;
        if (!Complete && first_k + k >= radial) continue;
        GradPair out{};
        #pragma unroll
        for (int m = 0; m < width; ++m)
            add_phi_cotangent(out, angular[row * width + m], h[m * Stride + k],
                              need_value, need_direction);
        out.write(args.dphi, int64_t(first + row) * radial + first_k + k);
    }
}

"""


FROZEN_ANGULAR_CORE = receiver_derivatives() + r"""constexpr int Threads = 128;
constexpr int FeatureRadial = 64;
constexpr int FeatureStageRows = 32;
constexpr int FeaturePairs = 4;

__device__ void angular_bases(const Arguments& args, const ReceiverPath& path, int pair,
    Index edge, int64_t& xb, int64_t& yb) {
    xb = int64_t(args.src[edge]) * XDim + path.X + pair / path.EdgeChannels * path.DX;
    yb = int64_t(edge) * YDim + path.Y + pair % path.EdgeChannels * path.DY;
}

struct SharedCgTerms {
    float* coefficients;
    uint8_t* indices;

    __device__ CgTerm operator[](int term) const {
        return {indices[term], coefficients[term]};
    }
};

__device__ void edge_angular(const ReceiverPath& path, SharedCgTerms terms,
    const InputDirection* x, const InputDirection* y, Jet (&q)[4]) {
    const auto* rows = cg_rowptr + path.Row;
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        if (o >= path.DG) break;
        Jet sum{};
        for (int t = rows[o]; t < rows[o + 1]; ++t) {
            const auto term = terms[t];
            add_angular(sum, x[term.index & 15], y[term.index >> 4], term.coefficient);
        }
        q[o] = sum;
    }
}

""" + receiver_edge_direction("SharedCgTerms") + TABLE_RECEIVER_FEATURES + r"""__device__ void stage_terms(const ReceiverPath& path, SharedCgTerms terms) {
    for (int t = threadIdx.x; t < path.NumTerms; t += Threads) {
        const auto term = cg_terms[path.Term + t];
        terms.coefficients[t] = term.coefficient;
        terms.indices[t] = uint8_t(term.index);
    }
}

""" + receiver_h_accumulation(
    receiver_h_cta_stage("path."), "__syncthreads();", table=True,
) + r"""__device__ void receiver_features(
    const Arguments& args, const ReceiverPath& path, int node, int first_pair, int first_k, float* storage) {
    constexpr int Edges = 8;
    constexpr int RadialStride = FeatureRadial + 1;
    constexpr int RadialPerLane = FeatureRadial / 32;
    const int Width = path.W < 32 ? path.W : 32;
    const int ProjectionPlane = FeatureStageRows * (FeaturePairs * Width + 1);
    constexpr int PhiWords = Edges * RadialStride * 3;
    const int AngularWords = Edges * FeaturePairs * path.DG * 4;
    const int EdgeWords = PhiWords + AngularWords;
    const int Workspace = ProjectionPlane > EdgeWords ? ProjectionPlane : EdgeWords;
    auto* phi_panel = reinterpret_cast<InputDirection*>(storage);
    auto* angular_panel = reinterpret_cast<Jet*>(storage + PhiWords);
    auto* h_panel = reinterpret_cast<float2*>(storage + Workspace);

    const int inputs_per_pair = path.DX + path.DY;
    auto* inputs = reinterpret_cast<InputDirection*>(h_panel + FeaturePairs * path.DG * RadialStride);
    auto* coefficients = reinterpret_cast<float*>(inputs + Edges * FeaturePairs * inputs_per_pair);
    const SharedCgTerms terms{coefficients, reinterpret_cast<uint8_t*>(coefficients + path.NumTerms)};
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int pair = first_pair + warp;
    const bool live_pair = pair < path.Pairs;
    const Index first = args.rowptr[node], last = args.rowptr[node + 1];
    if (first == last) return;
    stage_terms(path, terms);

    #pragma unroll
    for (int tile = 0; tile < RadialPerLane; ++tile) {
        Jet h[4]{};
        const int col = tile * 32;
        accumulate_receiver_h<0>(args, path, args.projection.value, node, first_pair, first_k + col, storage, h);
        #pragma unroll
        for (int o = 0; o < 4 && o < path.DG; ++o)
            h_panel[(warp * path.DG + o) * RadialStride + col + lane] = make_float2(h[o].value, h[o].second);
    }
    __syncthreads();

    float s[RadialPerLane][4]{};
    for (Index base = first; base < last; base += Edges) {
        const int rows = static_cast<int>(min(Index(Edges), last - base));
        for (int item = tid; item < rows * FeatureRadial; item += Threads) {
            const int row = item / FeatureRadial, col = item % FeatureRadial;
            const int rk = first_k + col;
            const int64_t at = int64_t(base + row) * args.radial + rk;
            phi_panel[row * RadialStride + col] = rk < args.radial ? args.phi.load_direction(at) : InputDirection{};
        }
        stage_receiver_inputs(args, path, inputs, base, first_pair, rows);
        __syncthreads();
        for (int item = tid; item < rows * FeaturePairs; item += Threads) {
            const int uv = first_pair + item % FeaturePairs;
            Jet q[4]{};
            if (uv < path.Pairs) {
                const auto* x = inputs + item * inputs_per_pair;
                edge_angular(path, terms, x, x + path.DX, q);
            }
            #pragma unroll
            for (int o = 0; o < 4; ++o)
                if (o < path.DG) angular_panel[item * path.DG + o] = q[o];
        }
        __syncthreads();

        if (args.dphi.value || args.dphi.direction)
            receiver_phi_gradient<FeatureRadial, 0>(args, path, angular_panel, h_panel, base, rows, first_k);

        if (args.dg.value && live_pair) {
            for (int row = 0; row < rows; ++row) {
                const auto* q = angular_panel + (row * FeaturePairs + warp) * path.DG;
                #pragma unroll
                for (int tile = 0; tile < RadialPerLane; ++tile) {
                    const auto phi = phi_panel[row * RadialStride + tile * 32 + lane];
                    #pragma unroll
                    for (int o = 0; o < 4 && o < path.DG; ++o) {
                        auto& accum = s[tile][o];
                        accum = fmaf(phi.first, q[o].second, fmaf(phi.second, q[o].first,
                                     fmaf(phi.value, q[o].mixed, accum)));
                    }
                }
            }
        }

        if (args.dx.value || args.dx.direction || args.dy.value || args.dy.direction) {
            __syncthreads();
            for (int item = tid; item < rows * FeaturePairs * path.DG; item += Threads) {
                const int row_pair = item / path.DG, component = item % path.DG;
                const int row = row_pair / FeaturePairs, slot = row_pair % FeaturePairs;
                if (first_pair + slot >= path.Pairs) continue;
                Jet z{};
                for (int r = 0; r < FeatureRadial; ++r) {
                    const auto phi = phi_panel[row * RadialStride + r];
                    const auto h = h_panel[(slot * path.DG + component) * RadialStride + r];

                    z.value = fmaf(phi.value, h.x, z.value);
                    z.first = fmaf(phi.first, h.x, z.first);
                    z.second = fmaf(phi.second, h.x, fmaf(phi.value, h.y, z.second));
                    z.mixed = fmaf(phi.first, h.y, z.mixed);
                }
                angular_panel[item] = z;
            }
            __syncthreads();
            publish_receiver_inputs(args, path, terms, inputs, angular_panel, base, first_pair, rows);
        }
        __syncthreads();
    }

""" + receiver_dg_epilogue(table=True) + r"""}


"""


def frozen_angular_binding(features, shared):
    return (
        receiver_tile_descriptors(features, None, shared)
        + r'''
__global__ __launch_bounds__(Threads) void uvwconv_weight_receiver_triple_backward(Arguments args, int64_t feature_blocks) {
    extern __shared__ __align__(16) float storage[];
    const int feature_radial = (args.radial + FeatureRadial - 1) / FeatureRadial;
    const auto task = int64_t(blockIdx.x);
    if (task < feature_blocks) {
        const auto tile_task = task / args.nodes;
        const auto tile = feature_tiles[tile_task / feature_radial];
        const int first_k = tile_task % feature_radial * FeatureRadial;
        const int node = task % args.nodes;
        receiver_features(args, receiver_paths[tile.path], node, tile.pair, first_k, storage);
    }
}

'''
        + RECEIVER_RUN_START
        + r'''    const int64_t feature_blocks = nx || ny || nf || ng ? int64_t(args.nodes) * FeatureTiles
        * ((args.radial + FeatureRadial - 1) / FeatureRadial) : 0;
    uvwconv_weight_receiver_triple_backward<<<feature_blocks, Threads, SharedMemory, stream>>>(args, feature_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
'''
    )


def receiver_angular_slices(specs, width):
    for spec in specs:
        for start in range(0, spec["d3"], width):
            count = min(width, spec["d3"] - start)
            terms = [(i, j, o - start, c) for i, j, o, c in spec["terms"]
                     if start <= o < start + count]
            if terms:
                yield dict(spec, d3=count, out_offset=spec["out_offset"] + start,
                           g_stride=spec["d3"], terms=terms)


def receiver_cg_tables(specs):
    offsets, terms, paths = [], [], []
    for spec in specs:
        row_start, term_start = len(offsets), len(terms)
        for key, index_a, index_b, rows in ((2, 0, 1, spec["d3"]), (0, 1, 2, spec["d1"]),
                                            (1, 0, 2, spec["d2"])):
            for row in range(rows):
                offsets.append(str(len(terms) - term_start))
                for term in spec["terms"]:
                    if term[key] == row:
                        packed = term[index_a] | (term[index_b] << 4)
                        terms.append("{" + str(packed) + ", " + float_literal(term[3]) + "}")
        count = len(terms) - term_start
        offsets.append(str(count))
        values = (spec["x_offset"], spec["y_offset"], spec["out_offset"], spec["d1"],
                  spec["d2"], spec["d3"], spec["out_channels"], spec["edge_channels"],
                  spec["weight_offset"], spec.get("weight_stride", 1),
                  spec["channels"] // spec["out_channels"], spec["g_stride"],
                  row_start, term_start, count)
        paths.append("{" + ", ".join(map(str, values)) + "}")
        spec["packed_terms"] = count
    return """
struct ReceiverPath {
    int X, Y, G, DX, DY, DG, W, EdgeChannels, Weight, Stride, Pairs, GStride;
    int Row, Term, NumTerms;
};
struct CgTerm { int index; float coefficient; };
""" + "\n".join(f"__device__ const {kind} {name}[] = {{" + ", ".join(values) + "};"
                  for kind, name, values in (("int", "cg_rowptr", offsets),
                                             ("CgTerm", "cg_terms", terms),
                                             ("ReceiverPath", "receiver_paths", paths)))


def table_receiver_header(op):
    return f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <optional>

constexpr int XDim = {op.meta['in1_dim']}, YDim = {op.meta['in2_dim']}, GDim = {op.meta['out_dim']};
constexpr int WeightDim = {op.meta['weight_numel']};
"""


def frozen_angular_make_tiled_receiver_source(op, shared_limit):
    specs = tuple(receiver_angular_slices(weight_specs(op.meta), 4))
    header = table_receiver_header(op)
    tables = receiver_cg_tables(specs)
    features = []
    for path, spec in enumerate(specs):
        pairs = spec["channels"] // spec["out_channels"]
        features.extend(f"{{{path}, {pair}, 0}}" for pair in range(0, pairs, 4))
    feature_shared = max(4 * (max(32 * (4 * min(32, s["out_channels"]) + 1),
                                 8 * 65 * 3 + 8 * 4 * s["d3"] * 4)
                             + 4 * s["d3"] * 65 * 2 + 8 * 4 * (s["d1"] + s["d2"]) * 3)
                         + 5 * s["packed_terms"] for s in specs)
    if feature_shared > shared_limit:
        return None
    launch = frozen_angular_binding(features, feature_shared)
    return header + tables + FROZEN_ANGULAR_CORE + "\n" + launch


@lru_cache(maxsize=16)
def load_frozen_angular_receiver(op, arch, shared_limit):
    source = frozen_angular_make_tiled_receiver_source(op, shared_limit)
    if source is None:
        return None
    return load_native(op, "lunaeq_uvwconv_weight_triple_frozen_compact_cg", source, arch)



@lru_cache(maxsize=32)
def use_frozen_angular_plan(op):
    specs = weight_specs(op.meta)
    if not specs or any(
        max(spec["d1"], spec["d2"], spec["d3"]) > 13 or spec["out_channels"] > 32
        for spec in specs
    ):
        return False
    if max(max(spec["d1"], spec["d2"], spec["d3"]) for spec in specs) < 11:
        return False
    total = sum(spec["channels"] * len(spec["terms"]) for spec in specs)
    dense = sum(
        spec["channels"] * len(spec["terms"]) for spec in specs
        if min(spec["d1"], spec["d2"], spec["d3"]) >= 7
    )
    return total > 0 and 3 * dense >= total



def trainable_receiver_cuda(uniform_width, uniform_edge, uniform_stride):
    return (
        r'''
'''
        rf'''constexpr int UniformWidth = {uniform_width};
constexpr int UniformEdge = {uniform_edge};
constexpr int UniformStride = {uniform_stride};
'''
        r'''
__device__ __forceinline__ int receiver_width(const ReceiverPath& path) {
    return UniformWidth ? UniformWidth : path.W;
}

__device__ __forceinline__ int edge_width(const ReceiverPath& path) {
    return UniformEdge ? UniformEdge : path.EdgeChannels;
}

__device__ __forceinline__ int weight_stride(const ReceiverPath& path) {
    return UniformStride ? UniformStride : path.Stride;
}
'''
        + receiver_derivatives()
        + r'''constexpr int Threads = 128;
constexpr int FeatureRadial = 64;
constexpr int FeatureStageRows = 32;
constexpr int FeaturePairs = 2;
constexpr int ProjectionRadial = 64;
constexpr int ProjectionPairs = 1;
constexpr int ProjectionNodes = 32;
constexpr bool CompleteFeatureTile = CompiledRadial % FeatureRadial == 0;
constexpr bool CompleteProjectionTile = CompiledRadial % ProjectionRadial == 0;

__device__ void angular_bases(const Arguments& args, const ReceiverPath& path, int pair,
    Index edge, int64_t& xb, int64_t& yb) {
    xb = int64_t(args.src[edge]) * XDim + path.X + pair / edge_width(path) * path.DX;
    yb = int64_t(edge) * YDim + path.Y + pair % edge_width(path) * path.DY;
}

__device__ Jet edge_angular(const ReceiverPath& path, const CgTerm* terms,
    const InputDirection* x, const InputDirection* y, int component) {
    const auto* rows = cg_rowptr + path.Row;
    Jet sum{};
    for (int t = rows[component]; t < rows[component + 1]; ++t) {
        const auto term = terms[t];
        add_angular(sum, x[term.index & 15], y[term.index >> 4], term.coefficient);
    }
    return sum;
}

'''
        + receiver_edge_direction("const CgTerm*")
        + TABLE_RECEIVER_FEATURES
        + r'''__device__ void stage_terms(const ReceiverPath& path, CgTerm* terms) {
    for (int t = threadIdx.x; t < path.NumTerms; t += Threads) terms[t] = cg_terms[path.Term + t];
}

template<int Radial>
__device__ void accumulate_receiver_h(
    const Arguments& args, const ReceiverPath& path, int node, int first_pair, int first_k,
    const float2* g_panel, Jet* h, float* shared_projection) {
    constexpr int WTile = 4, KTile = 64, PairK = KTile * WTile;
    constexpr int Plane = FeaturePairs * PairK, Stride = Radial + 1;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int pair = warp % FeaturePairs, uv = first_pair + pair;
    const int k_group = (warp / FeaturePairs) * 32;
    const int width = receiver_width(path), w_stride = weight_stride(path);
    const int64_t gb = int64_t(node) * GDim + path.G;
    #pragma unroll
    for (int slab = 0; slab < Radial; slab += KTile) {
        Jet accum[4][2]{};
        for (int w0 = 0; w0 < width; w0 += WTile) {
            for (int index = tid; index < Plane; index += Threads) {
                const int input_pair = index / PairK;
                const int k = index % PairK / WTile, wn = index % WTile;
                const bool valid = first_pair + input_pair < path.Pairs && w0 + wn < width
                    && (CompleteFeatureTile || first_k + slab + k < CompiledRadial);
                const auto coefficient = valid ? args.projection.load(
                    int64_t(first_k + slab + k) * WeightDim + path.Weight
                    + ((first_pair + input_pair) * width + w0 + wn) * int64_t(w_stride)) : Jet{};
                const int out = input_pair * PairK + wn * KTile + k;
                shared_projection[out] = coefficient.value;
                shared_projection[Plane + out] = coefficient.first;
                shared_projection[2 * Plane + out] = coefficient.second;
            }
            __syncthreads();
            #pragma unroll
            for (int wi = 0; wi < WTile; ++wi) {
                float2 g[2]{};
                #pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    const int m = lane / 8 + ci * 4;
                    if (m < path.DG && w0 + wi < width) {
                        const int64_t at = gb + (w0 + wi) * path.GStride + m;
                        g[ci] = g_panel ? g_panel[(w0 + wi) * path.DG + m]
                            : make_float2(args.g.value[at], args.g.second ? args.g.second[at] : 0.f);
                    }
                }
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int k = k_group + ki * 8 + lane % 8;
                    const int at = pair * PairK + wi * KTile + k;
                    const float p = shared_projection[at], pr = shared_projection[Plane + at];
                    const float ps = shared_projection[2 * Plane + at];
                    #pragma unroll
                    for (int ci = 0; ci < 2; ++ci) {
                        auto& v = accum[ki][ci];
                        v.value = fmaf(p, g[ci].x, v.value);
                        v.first = fmaf(pr, g[ci].x, v.first);
                        v.second = fmaf(p, g[ci].y, fmaf(ps, g[ci].x, v.second));
                        v.mixed = fmaf(pr, g[ci].y, v.mixed);
                    }
                }
            }
            __syncthreads();
        }
        if (uv < path.Pairs) {
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k = slab + k_group + ki * 8 + lane % 8;
                #pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    const int m = lane / 8 + ci * 4;
                    if (m < path.DG) h[(pair * path.DG + m) * Stride + k] = accum[ki][ci];
                }
            }
        }
    }
}

__device__ void stage_feature_basis(
    const Arguments& args, InputDirection* phi, Index edge, int first_k, int rows) {
    constexpr int Stride = FeatureRadial + 1;
    for (int item = threadIdx.x; item < rows * FeatureRadial; item += Threads) {
        const int row = item / FeatureRadial, col = item % FeatureRadial;
        const int k = first_k + col;
        const int64_t at = int64_t(edge + row) * CompiledRadial + k;
        phi[row * Stride + col] = (CompleteFeatureTile || k < CompiledRadial)
            ? args.phi.load_direction(at) : InputDirection{};
    }
}

template<int Radial>
__device__ void form_edge_cotangents(
    const Arguments& args, const ReceiverPath& path, InputDirection* phi,
    const Jet* h, Jet* angular, Index edge, int first_k, int first_pair, int rows) {
    constexpr int Lanes = 8, Groups = Threads / Lanes;
    constexpr int Stride = Radial + 1, BasisStride = FeatureRadial + 1;
    const int lane = threadIdx.x % Lanes, group = threadIdx.x / Lanes;
    const int width = FeaturePairs * path.DG;
    #pragma unroll
    for (int slab = 0; slab < Radial; slab += FeatureRadial) {
        if (slab != 0) {
            __syncthreads();
            stage_feature_basis(args, phi, edge, first_k + slab, rows);
            __syncthreads();
        }
        for (int task = 0; task < rows * width; task += Groups) {
            const int output = task + group;
            Jet z{};
            if (output < rows * width) {
                const int row = output / width, m = output % width;
                const int pair = first_pair + m / path.DG;
                if (pair < path.Pairs) {
                    #pragma unroll 2
                    for (int k = lane; k < FeatureRadial; k += Lanes)
                        add_jet(z, phi[row * BasisStride + k], h[m * Stride + slab + k]);
                }
            }
            #pragma unroll
            for (int shift = Lanes / 2; shift > 0; shift >>= 1) {
                z.value += __shfl_xor_sync(0xffffffff, z.value, shift, Lanes);
                z.first += __shfl_xor_sync(0xffffffff, z.first, shift, Lanes);
                z.second += __shfl_xor_sync(0xffffffff, z.second, shift, Lanes);
                z.mixed += __shfl_xor_sync(0xffffffff, z.mixed, shift, Lanes);
            }
            if (lane == 0 && output < rows * width) {
                if (slab == 0) angular[output] = z;
                else {
                    auto& prior = angular[output];
                    prior.value += z.value;
                    prior.first += z.first;
                    prior.second += z.second;
                    prior.mixed += z.mixed;
                }
            }
        }
    }
}

template<int Radial>
__device__ void receiver_features(
    const Arguments& args, const ReceiverPath& path, int node, int first_pair, int first_k, float* storage) {
    constexpr int Edges = 8;
    constexpr int RadialStride = Radial + 1;
    constexpr int PhiWords = Edges * (FeatureRadial + 1) * 3;
    const int AngularWords = Edges * FeaturePairs * path.DG * 4;
    const int EdgeWords = PhiWords + AngularWords;
    auto* phi_panel = reinterpret_cast<InputDirection*>(storage);
    auto* angular_panel = reinterpret_cast<Jet*>(storage + PhiWords);
    auto* h_panel = reinterpret_cast<Jet*>(storage + EdgeWords);

    const int inputs_per_pair = path.DX + path.DY;
    auto* inputs = reinterpret_cast<InputDirection*>(h_panel + FeaturePairs * path.DG * RadialStride);
    auto* terms = reinterpret_cast<CgTerm*>(inputs + Edges * FeaturePairs * inputs_per_pair);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const Index first = args.rowptr[node], last = args.rowptr[node + 1];
    if (first == last) return;
    stage_terms(path, terms);
    const int g_elements = receiver_width(path) * path.DG;
    const int input_stage_bytes = Edges * FeaturePairs * inputs_per_pair * sizeof(InputDirection);
    auto* g_panel = g_elements * sizeof(float2) <= input_stage_bytes
        ? reinterpret_cast<float2*>(inputs) : nullptr;
    if (g_panel) {
        const int64_t gb = int64_t(node) * GDim + path.G;
        for (int i = tid; i < g_elements; i += Threads) {
            const int64_t at = gb + (i / path.DG) * path.GStride + i % path.DG;
            g_panel[i] = make_float2(args.g.value[at], args.g.second ? args.g.second[at] : 0.f);
        }
    }

    for (int i = tid; i < FeaturePairs * path.DG * Radial; i += Threads)
        h_panel[(i / Radial) * RadialStride + i % Radial] = Jet{};
    __syncthreads();
    accumulate_receiver_h<Radial>(args, path, node, first_pair, first_k, g_panel, h_panel, storage);
    __syncthreads();

    const bool need_angular = args.dphi.value || args.dphi.direction;
    const bool need_transpose = args.dx.value || args.dx.direction || args.dy.value || args.dy.direction;
    for (Index base = first; base < last; base += Edges) {
        const int rows = static_cast<int>(min(Index(Edges), last - base));
        if (need_transpose) stage_feature_basis(args, phi_panel, base, first_k, rows);
        stage_receiver_inputs(args, path, inputs, base, first_pair, rows);
        __syncthreads();
        if (need_angular) {
            for (int item = tid; item < rows * FeaturePairs * path.DG; item += Threads) {
                const int edge_pair = item / path.DG, component = item % path.DG;
                const int uv = first_pair + edge_pair % FeaturePairs;
                Jet q{};
                if (uv < path.Pairs) {
                    const auto* x = inputs + edge_pair * inputs_per_pair;
                    q = edge_angular(path, terms, x, x + path.DX, component);
                }
                angular_panel[item] = q;
            }
            __syncthreads();
            #pragma unroll
            for (int slab = 0; slab < Radial; slab += FeatureRadial)
                receiver_phi_gradient<Radial, CompiledRadial>(args, path, angular_panel, h_panel + slab,
                                          base, rows, first_k + slab);
            if (need_transpose) __syncthreads();
        }

        if (need_transpose) {
            form_edge_cotangents<Radial>(args, path, phi_panel, h_panel, angular_panel,
                                        base, first_k, first_pair, rows);
            __syncthreads();
            publish_receiver_inputs(args, path, terms, inputs, angular_panel, base, first_pair, rows);
        }
        __syncthreads();
    }

}

constexpr int TerminalEdgeBatch = 8;

__device__ Jet warp_angular(const Arguments& args, const ReceiverPath& path,
    const CgTerm* terms, int pair, Index begin, Index last, int lane) {
    constexpr int LanesPerEdge = 32 / TerminalEdgeBatch;
    const Index edge = begin + lane / LanesPerEdge;
    const int o = lane % LanesPerEdge;
    Jet sum{};
    if (edge < last && o < path.DG) {
        const auto* rows = cg_rowptr + path.Row;
        int64_t xb, yb;
        angular_bases(args, path, pair, edge, xb, yb);
        for (int t = rows[o]; t < rows[o + 1]; ++t) {
            const auto term = terms[t];
            add_angular(sum, args.x.load_direction(xb + (term.index & 15)),
                    args.y.load_direction(yb + (term.index >> 4)), term.coefficient);
        }
    }
    return sum;
}

__device__ __forceinline__ int projection_moment(int row, int radial) {
    return row * ProjectionRadial + (radial ^ ((row & 3) * 8));
}

__device__ void receiver_projection(
    const Arguments& args, const ReceiverPath& path, int first_node, int pair, int first_k, int first_w,
    float* storage) {
    constexpr int Warps = Threads / 32;
    constexpr int Radial = ProjectionRadial;
    static_assert(Warps == 4 && Radial % 32 == 0);
    constexpr int RadialPerLane = Radial / 32;
    constexpr int RadialTiles = Radial / 4;
    float* moments = storage;
    const int moment_elements = Warps * path.DG * Radial;
    auto* terms = reinterpret_cast<CgTerm*>(moments + 4 * moment_elements);
    const int width = min(32, receiver_width(path) - first_w);
    const int pitch = width <= 8 ? 8 : width <= 24 ? 24 : 32;
    const int projection_plane = Radial * pitch;

    const int term_count = cg_rowptr[path.Row + path.DG];
    float* p_tile = reinterpret_cast<float*>(terms + (term_count + 1) / 2 * 2);
    const int64_t column = path.Weight + (pair * receiver_width(path) + first_w) * int64_t(weight_stride(path));
    if (args.dg.value) {
        for (int item = threadIdx.x; item < projection_plane; item += Threads) {
            const int r = item / pitch, w = item % pitch;
            const int64_t offset = int64_t(first_k + r) * WeightDim + column + w * weight_stride(path);
            const auto p = first_w + w < receiver_width(path) && (CompleteProjectionTile || first_k + r < CompiledRadial)
                         ? args.projection.load(offset) : Jet{};
            const int at = r * pitch + (pitch == 32 ? w ^ ((r & 3) * 8) : w);
            p_tile[at] = p.value;
            p_tile[projection_plane + at] = p.first;
            p_tile[2 * projection_plane + at] = p.second;
        }
    }
    for (int t = threadIdx.x; t < term_count; t += Threads) terms[t] = cg_terms[path.Term + t];
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int k_first = first_k + lane;
    const int limit = min(args.nodes, first_node + ProjectionNodes);
    const bool need_value = args.dprojection.value != nullptr;
    const bool need_direction = args.dprojection.direction != nullptr;
    const int w = warp * 8 + lane % 8;
    float value[RadialTiles]{}, direction[RadialTiles]{};
    for (int batch = first_node; batch < limit; batch += Warps) {
        const int node = batch + warp;
        Jet partial[4][RadialPerLane]{};
        if (node < limit) {
            const Index last = args.rowptr[node + 1];
            for (Index base = args.rowptr[node]; base < last; base += TerminalEdgeBatch) {
                const Jet q = warp_angular(args, path, terms, pair, base, last, lane);
                const int count = int(min(Index(TerminalEdgeBatch), last - base));
                for (int edge_slot = 0; edge_slot < count; ++edge_slot) {
                    const Index edge = base + edge_slot;
                    Jet basis[RadialPerLane];
                    #pragma unroll
                    for (int tile = 0; tile < RadialPerLane; ++tile) {
                        const int k = k_first + tile * 32;
                        basis[tile] = (CompleteProjectionTile || k < CompiledRadial)
                            ? args.phi.load(int64_t(edge) * CompiledRadial + k) : Jet{};
                    }
                    #pragma unroll
                    for (int o = 0; o < 4; ++o) {
                        if (o >= path.DG) break;
                        const int src_lane = edge_slot * (32 / TerminalEdgeBatch) + o;
                        const Jet angular{
                            __shfl_sync(0xffffffff, q.value, src_lane),
                            __shfl_sync(0xffffffff, q.first, src_lane),
                            __shfl_sync(0xffffffff, q.second, src_lane),
                            __shfl_sync(0xffffffff, q.mixed, src_lane),
                        };
                        #pragma unroll
                        for (int tile = 0; tile < RadialPerLane; ++tile)
                            add_jet(partial[o][tile], basis[tile], angular);
                    }
                }
            }
            #pragma unroll
            for (int o = 0; o < 4; ++o) {
                if (o < path.DG) {
                    #pragma unroll
                    for (int tile = 0; tile < RadialPerLane; ++tile) {
                        const int at = projection_moment(warp * path.DG + o, lane + tile * 32);
                        moments[at] = partial[o][tile].value;
                        moments[moment_elements + at] = partial[o][tile].first;
                        moments[2 * moment_elements + at] = partial[o][tile].second;
                        moments[3 * moment_elements + at] = partial[o][tile].mixed;
                    }
                }
            }
        }
        __syncthreads();

        const int rows = min(Warps, limit - batch) * path.DG;
        if ((need_value || need_direction) && w < width) {
            for (int row = 0; row < rows; ++row) {
                const int node_in = batch + row / path.DG, m = row % path.DG;
                const int64_t g_offset = int64_t(node_in) * GDim + path.G
                                       + (first_w + w) * path.GStride + m;
                const Jet g = args.g.load(g_offset);
                #pragma unroll
                for (int r = 0; r < RadialTiles; ++r) {
                    const int at = projection_moment(row, r * 4 + lane / 8);
                    if (need_value)
                        value[r] = fmaf(moments[moment_elements + at], g.second,
                            fmaf(moments[3 * moment_elements + at], g.value, value[r]));
                    if (need_direction)
                        direction[r] = fmaf(moments[at], g.second,
                            fmaf(moments[2 * moment_elements + at], g.value, direction[r]));
                }
            }
        }
        if (args.dg.value && w < width) {
            const int row0 = lane / 8;
            for (int row = row0; row < rows; row += 4) {
                float sum = 0.f;
                #pragma unroll 4
                for (int k = 0; k < Radial; ++k) {
                    const int p = k * pitch + (pitch == 32 ? w ^ ((k & 3) * 8) : w);
                    const int h = projection_moment(row, k);
                    sum = fmaf(moments[3 * moment_elements + h], p_tile[p],
                              fmaf(moments[2 * moment_elements + h], p_tile[projection_plane + p],
                              fmaf(moments[moment_elements + h], p_tile[2 * projection_plane + p], sum)));
                }
                const int target = batch + row / path.DG, m = row % path.DG;
                if (args.rowptr[target] != args.rowptr[target + 1]) {
                    const int64_t off = int64_t(target) * GDim + path.G
                                      + (first_w + w) * path.GStride + m;
                    atomicAdd(args.dg.value + off, sum);
                }
            }
        }
        __syncthreads();
    }

    if ((need_value || need_direction) && w < width) {
        #pragma unroll
        for (int r = 0; r < RadialTiles; ++r) {
            const int k = first_k + r * 4 + lane / 8;
            if (!CompleteProjectionTile && k >= CompiledRadial) continue;
            const int64_t off = int64_t(k) * WeightDim + column + w * int64_t(weight_stride(path));
            if (need_value) atomicAdd(args.dprojection.value + off, value[r]);
            if (need_direction) atomicAdd(args.dprojection.direction + off, direction[r]);
        }
    }
}

'''
    )


def trainable_receiver_binding(features, projections, shared):
    return (
        receiver_tile_descriptors(features, projections, shared)
        + r'''
__global__ __launch_bounds__(Threads, 4) void uvwconv_weight_receiver_triple_backward(
    const __grid_constant__ Arguments args, int64_t feature_blocks, int receiver_groups_per_band) {
    extern __shared__ __align__(16) float storage[];
    const auto task = int64_t(blockIdx.x);
    if (task < feature_blocks) {
        const auto tile_task = task / args.nodes;
        const auto tile = feature_tiles[tile_task];
        const auto path = receiver_paths[tile.path];
        const int node = task % args.nodes;
        if constexpr (CompiledRadial >= 128 && CompiledRadial % 128 == 0) {
            if (path.DG <= 4) {
                receiver_features<128>(args, path, node, tile.pair, tile.channel, storage);
                return;
            }
        }
        receiver_features<FeatureRadial>(args, path, node, tile.pair, tile.channel, storage);
    } else {
        const auto projection_task = task - feature_blocks;
        const int node_groups = (args.nodes + ProjectionNodes - 1) / ProjectionNodes;
        const int projection_radial = (CompiledRadial + ProjectionRadial - 1) / ProjectionRadial;
        int group_base = 0, band_groups = node_groups;
        auto local = projection_task;
        if (node_groups > receiver_groups_per_band) {
            constexpr int RadialTiles = (CompiledRadial + ProjectionRadial - 1) / ProjectionRadial;
            const int64_t band_tasks = int64_t(receiver_groups_per_band) * ProjectionTiles * RadialTiles;
            group_base = int(projection_task / band_tasks) * receiver_groups_per_band;
            band_groups = min(receiver_groups_per_band, node_groups - group_base);
            local = projection_task % band_tasks;
        }
        const auto tile_task = local / band_groups;
        const auto tile = projection_tiles[tile_task / projection_radial];
        const int first_k = tile_task % projection_radial * ProjectionRadial;
        const int first_node = (group_base + local % band_groups) * ProjectionNodes;
        receiver_projection(args, receiver_paths[tile.path], first_node, tile.pair, first_k, UniformWidth && UniformWidth <= 32 ? 0 : tile.channel, storage);
    }
}

'''
        + RECEIVER_RUN_START
        + r'''    const int64_t feature_blocks = nx || ny || nf ? int64_t(args.nodes) * FeatureTiles : 0;
    int64_t blocks = feature_blocks;
    if (np || ng)
        blocks += ((int64_t(args.nodes) + ProjectionNodes - 1) / ProjectionNodes) * ProjectionTiles
            * ((args.radial + ProjectionRadial - 1) / ProjectionRadial);
    // Keep the active CSR window small enough to reuse its radial directions
    // across projection tiles. Keep each band's receiver ranges aligned with
    // the existing projection reduction groups.
    constexpr int64_t EdgeBudget = 8192;
    constexpr int64_t MaxNodesPerBand = 512;
    const int64_t nodes_per_band = std::min(MaxNodesPerBand, EdgeBudget * x.size(0) / std::max<int64_t>(1, y.size(0)));
    const int receiver_groups_per_band = std::max<int>(1, nodes_per_band / ProjectionNodes);
    uvwconv_weight_receiver_triple_backward<<<blocks, Threads, SharedMemory, stream>>>(
        args, feature_blocks, receiver_groups_per_band);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
'''
    )


def make_trainable_receiver_source(op, radial, shared_limit):
    base_specs = weight_specs(op.meta)
    feature_specs = tuple(receiver_angular_slices(base_specs, RECEIVER_FEATURE_COMPONENTS))
    projection_specs = tuple(receiver_angular_slices(base_specs, RECEIVER_PROJECTION_COMPONENTS))
    header = table_receiver_header(op)
    tables = receiver_cg_tables((*feature_specs, *projection_specs))
    def feature_radial(spec):
        return 128 if radial >= 128 and radial % 128 == 0 and spec["d3"] <= 4 else 64

    features = [f"{{{path}, {pair}, {first_k}}}" for path, spec in enumerate(feature_specs)
                for pair in range(0, spec["channels"] // spec["out_channels"], 2)
                for first_k in range(0, radial, feature_radial(spec))]
    projections = [f"{{{path}, {pair}, {column}}}"
                   for path, spec in enumerate(projection_specs, start=len(feature_specs))
                   for pair in range(spec["channels"] // spec["out_channels"])
                   for column in range(0, spec["out_channels"], 32)]
    feature_shared = max(4 * (8 * 65 * 3 + 8 * 2 * s["d3"] * 4
                             + 2 * s["d3"] * (feature_radial(s) + 1) * 4 + 8 * 2 * (s["d1"] + s["d2"]) * 3)
                         + 8 * s["packed_terms"] for s in feature_specs)
    projection_shared = max(16 * 4 * 64 * s["d3"]
                            + 12 * 64 * (8 if s["out_channels"] <= 8 else 24 if s["out_channels"] <= 24 else 32)
                            + 8 * (s["packed_terms"] + 1) for s in projection_specs)
    shared = max(feature_shared, projection_shared)
    if shared > shared_limit:
        return None
    launch = trainable_receiver_binding(features, projections, shared)

    def uniform(key):
        values = {spec.get(key, 1) for spec in base_specs}
        return next(iter(values)) if len(values) == 1 else 0

    core = trainable_receiver_cuda(
        uniform("out_channels"), uniform("edge_channels"), uniform("weight_stride"),
    )
    return header + tables + f"\nconstexpr int CompiledRadial = {radial};\n" + core + "\n" + launch


@lru_cache(maxsize=16)
def load_trainable_receiver(op, arch, radial, shared_limit):
    source = make_trainable_receiver_source(op, radial, shared_limit)
    if source is None:
        return None
    return load_native(op, f"lunaeq_uvwconv_weight_triple_receiver_simt_tiled_h_{radial}", source, arch)


@lru_cache(maxsize=32)
def use_dense_angular_projection(op):
    specs = weight_specs(op.meta)
    if not specs:
        return False
    # The second feature slice must amortize another traversal of the
    # neighbors. Input pairs reuse edge features within one output panel.
    tail = max(s["d3"] for s in specs) - RECEIVER_FEATURE_COMPONENTS
    return 4 * tail >= 3 * RECEIVER_PROJECTION_COMPONENTS and all(
        s["edge_channels"] == 1 and 16 <= s["out_channels"] <= 32
        and max(s["d1"], s["d2"], s["d3"]) <= 16 for s in specs
    )


@lru_cache(maxsize=32)
def small_receiver_dispatch_threshold(op, radial):
    min_neighbors = small_receiver_min_neighbors(op, radial)
    if min_neighbors != 16:
        return min_neighbors
    angular = max(max(spec["d1"], spec["d2"], spec["d3"]) for spec in op.meta["generated_specs"])
    # The receiver uses a power-of-two warp subdivision for the radial dimension.
    radial_lanes = 1 << (radial - 1).bit_length()
    return 8 if radial_lanes * angular <= 128 else min_neighbors


def run(op, x, y, phi, projection, g, rx, ry, rphi, rprojection,
        sx, sy, sphi, sprojection, sg, graph, *, needs=(True,) * 9):
    inputs = (x, y, phi, projection, g, rx, ry, rphi, rprojection)
    has_work = any(needs) and y.shape[0] > 0 and phi.shape[1] > 0
    arch = get_cuda_arch(x.device) if has_work else None
    radial = phi.shape[1]
    receiver_work = has_work and x.dtype == torch.float32 and x.shape[0] > 0
    dense = receiver_work and y.shape[0] >= 16 * x.shape[0]
    min_neighbors = small_receiver_dispatch_threshold(op, radial) if receiver_work and radial <= 32 else None
    use_small = min_neighbors is not None and y.shape[0] >= min_neighbors * x.shape[0]
    receiver_pairs = None
    if (not use_small and dense and radial <= 16
            and any(needs[i] for i in (0, 1, 4, 5, 6))
            and any(needs[i] for i in (2, 3, 7, 8))):
        pairs, tiles = narrow_receiver_tiles(op, radial, x.device)
        blocks = ((x.shape[0] + RECEIVERS_PER_BLOCK - 1) // RECEIVERS_PER_BLOCK) * tiles
        if pairs and blocks < 2**31:
            use_small = True
            receiver_pairs = pairs
    tiled_radial = radial > 32 and dense
    full_directions = all(needs) and all(
        value is not None for value in (rx, ry, rphi, rprojection, sx, sy, sphi, sprojection, sg)
    )
    # Terminal tiles handle the final partial radial panel with the same mask
    # used for the edge and projection tails.
    use_signed = tiled_radial and full_directions and use_dense_angular_projection(op)
    single_receiver_tile = radial <= RECEIVER_RADIAL_TILE
    use_factored = use_signed and single_receiver_tile
    wide_panels = (
        dense and not tiled_radial and op.index_bits == 32
        and all(s["out_channels"] > 32 for s in op.meta["generated_specs"])
        and forward_shards(graph, y.shape[0], x.shape[0])[0] is None
    )
    use_tiled = (tiled_radial or wide_panels) and not use_signed and use_tiled_receiver_plan(op)
    use_frozen = (
        tiled_radial and single_receiver_tile
        and rprojection is None and sprojection is None and not needs[3] and not needs[8]
        and use_frozen_angular_plan(op)
    )
    radial_slice = 16
    # The sliced receiver assigns whole radial slices to the y dimension of the grid.
    use_split_receiver = (
        tiled_radial and op.index_bits == 32 and not use_signed and not use_tiled
        and full_directions and 2 * RECEIVER_RADIAL_TILE <= radial <= 65535 * radial_slice
        and radial % radial_slice == 0
        and small_receiver_min_neighbors(op, radial_slice) == 16
        and all(spec["edge_channels"] == 1 for spec in op.meta["generated_specs"])
    )
    receiver = None
    if use_frozen or use_factored or use_tiled:
        device = get_device_properties(x.device)
        shared_limit = device.shared_memory_per_block
        if use_frozen:
            receiver = load_frozen_angular_receiver(op, arch, shared_limit)
        elif use_factored:
            receiver = load_trainable_receiver(op, arch, radial, shared_limit)
        else:
            projection_work = needs[3] or rprojection is not None or sprojection is not None
            budget = min(shared_limit, shared_memory_budget(device, 4))
            narrow_panels = projection_work and use_narrow_receiver_panels(op, budget)
            receiver = load_tiled_receiver(op, arch, narrow_panels, shared_limit)
    clear_outputs_in_kernel = use_small or use_split_receiver or receiver is not None
    allocate = torch.empty_like if clear_outputs_in_kernel else torch.zeros_like
    outputs = tuple(allocate(value) if need and value is not None else None
                    for value, need in zip(inputs, needs))
    if not has_work:
        return outputs
    if receiver is not None:
        receiver.run(x, y, phi, projection, g, (rx, ry, rphi, rprojection),
                     (sx, sy, sphi, sprojection, sg), outputs[:5], outputs[5:],
                     graph.src, graph.dst_rowptr)
        return outputs
    if use_small or use_split_receiver:
        projection_directions = rprojection is not None or sprojection is not None
        extension = load_receiver(
            op, arch, radial_slice if use_split_receiver else radial, x.get_device(),
            outputs[3] is not None or outputs[8] is not None, projection_directions,
            split_radial=use_split_receiver, pair_group=receiver_pairs,
        )
        extension.run_receiver(
            x, y, phi, projection, g, (rx, ry, rphi, rprojection),
            (sx, sy, sphi, sprojection, sg), outputs, graph.src, graph.dst_rowptr,
        )
        return outputs
    projection_mask = int(rprojection is not None) | (int(sprojection is not None) << 1)
    radial_columns = min(128, max(16, 1 << (radial - 1).bit_length()))
    device = get_device_properties(x.device)
    reuse_tiles = feature_reuse_tiles(op) if any(outputs[i] is not None for i in (0, 1, 4, 5, 6)) else 0
    # Keep enough independent blocks for the angular reuse to fill the GPU.
    reuse_features = bool(reuse_tiles and reuse_tiles * ((y.shape[0] + 31) // 32)
                          >= device.multi_processor_count)
    extension = load_triple_backward(op, arch, device.regs_per_multiprocessor,
                                    projection_mask, radial_columns, use_signed, reuse_features)
    extension.run(x, y, phi, projection, g, (rx, ry, rphi, rprojection), (sx, sy, sphi, sprojection, sg),
                  outputs[:5], outputs[5:], graph.src, graph.dst, graph.edge_ids_by_src)
    return outputs
