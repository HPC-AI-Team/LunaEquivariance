"""UVU convolution with projected weights: triple-backward CUDA and native launch."""

from functools import lru_cache

import torch

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension
from .....utils.precision import float_literal
from ....utils.layout import build_signed_ij_classes
from ....utils.runtime import DERIVATIVE_STREAM_SOURCE


def common_cuda(radial_columns, channel_tile):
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
    Input bias;
    Gradient dbias;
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
};

template<Gemm Mode>
using GemmOperandB = std::conditional_t<!ProjectionDirections && Mode == Gemm::Weights,
    Element, GemmElement<Mode>>;

// The CUTLASS SIMT mainloop owns the tile movement and the K loop.
// A weight tile carries w, w_r, w_s and w_rs in one accumulator.
template<bool Active>
__host__ __device__ __forceinline__ Element optional_product(Element a, Element b, Element c) {
    if constexpr (Active) return multiply_add(a, b, c);
    return c;
}

template<Gemm Mode>
struct GemmProduct {
    GemmElement<Mode> a, b;

    __host__ __device__ GemmElement<Mode> operator+(GemmElement<Mode> c) const {
        constexpr bool ProjectionGradient = Mode == Gemm::ProjectionGradient;
        if constexpr (Mode == Gemm::Weights) {
            c.value = multiply_add(a.value, b.value, c.value);
            c.first = multiply_add(a.first, b.value, optional_product<FirstProjection>(a.value, b.first, c.first));
        }
        // Keep the paired accumulator for a partially filled channel tile.
        if constexpr (!ProjectionGradient || FirstProjection || !FullChannelTiles)
            c.second = multiply_add(a.second, b.value,
                optional_product<ProjectionGradient || SecondProjection>(a.value, b.second, c.second));
        c.mixed = optional_product<ProjectionGradient || SecondProjection>(a.first, b.second,
            optional_product<ProjectionGradient || FirstProjection>(a.second, b.first, c.mixed));
        if constexpr (Mode == Gemm::EdgeGradient)
            c.mixed = multiply_add(a.mixed, b.value, c.mixed);
        if constexpr (ProjectionGradient)
            c.mixed = multiply_add(a.value, b.mixed, c.mixed);
        return c;
    }
};

template<Gemm Mode>
__host__ __device__ GemmProduct<Mode> operator*(GemmElement<Mode> a, GemmElement<Mode> b) {
    return {a, b};
}

constexpr int EdgeTile = 32;
'''
        rf'''constexpr int ChannelTile = {channel_tile};
constexpr int RadialTile = {radial_columns};
'''
        r'''constexpr int GradientKTile = 256 / RadialTile < 8 ? 8 : 256 / RadialTile;
constexpr int Threads = std::min(128, EdgeTile * ChannelTile / 4);
constexpr int KTile = std::max(8, Threads / ChannelTile);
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

template<Gemm Mode, int Cols>
constexpr int reduction_tile() {
    if constexpr (Mode == Gemm::Weights) return KTile;
    if constexpr (Mode == Gemm::ProjectionGradient) return std::max(GradientKTile, 256 / Cols);
    return GradientKTile;
}

template<Gemm Mode, bool RowA, bool RowB, int Rows, int Cols,
         int WarpRows = (Rows > 64 ? 32 : Rows / 2), int WarpCols = (Cols > 64 ? 32 : Cols / 2)>
using MmaCore = cutlass::gemm::threadblock::DefaultMmaCore<
    cutlass::gemm::GemmShape<Rows, Cols, reduction_tile<Mode, Cols>()>,
    cutlass::gemm::GemmShape<WarpRows, WarpCols, reduction_tile<Mode, Cols>()>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    GemmElement<Mode>, std::conditional_t<RowA, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>,
    GemmOperandB<Mode>, std::conditional_t<RowB, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>,
    GemmElement<Mode>, cutlass::layout::RowMajor, cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd>;

using FeatureCore = MmaCore<Gemm::Weights, true, true, EdgeTile, ChannelTile,
    EdgeTile * 64 / Threads, ChannelTile / 2>;
static_assert(FeatureCore::kThreads == Threads);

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
    constexpr int ReductionTile = Core::Shape::kK;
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
        using Writer = cutlass::gemm::warp::MmaSimtTileIterator<
            typename IteratorC::Shape, cutlass::gemm::Operand::kC, GradientPair,
            cutlass::layout::RowMajor, typename IteratorC::Policy>;
        typename Writer::Fragment output;
        #pragma unroll
        for (int i = 0; i < Writer::Fragment::kElements; ++i)
            output[i] = {accum[i].second, accum[i].mixed};
        Writer writer({tile, cutlass::layout::RowMajor(Cols)}, lane);
        writer.add_tile_offset({warp % Core::WarpCount::kM, warp / Core::WarpCount::kM});
        writer.store(output);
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

template<class ReadAngle>
__device__ __forceinline__ void reduce_bias(
    const Arguments& args, Column tile, Path path, int first, int last, ReadAngle angle) {
    const int lane = threadIdx.x % 32;
    const int channel = tile.channel + lane;
    if (lane >= ChannelTile || channel >= path.channels) return;
    GradientPair sum{};
    for (int row = first; row < last; ++row) {
        const auto q = angle(row, lane);
        sum.second += q.second;
        sum.mixed += q.mixed;
    }
    const int64_t index = path.weight + int64_t(channel) * path.weight_stride;
    if (args.dbias.value) atomicAdd(args.dbias.value + index, sum.mixed);
    if (args.dbias.direction) atomicAdd(args.dbias.direction + index, sum.second);
}

struct MixedGradient {
    Element value, direction;

    __device__ void write(Gradient out, int64_t index) const {
        if (out.value) atomicAdd(out.value + index, value);
        if (out.direction) atomicAdd(out.direction + index, direction);
    }
};

'''
    )


SINGLE_TERMINALS = r"""
template<int Rows>
constexpr int projection_radial_tile() {
    constexpr int bytes = tile_bytes<Gemm::ProjectionGradient, false, true, Rows, ChannelTile>();
    if constexpr (Rows > 16 && bytes > SharedLimit / 2)
        return projection_radial_tile<Rows / 2>();
    return Rows;
}

constexpr int ProjectionRadialTile = projection_radial_tile<RadialTile>();

__global__ void uvuconv_weight_bias_triple_backward(Arguments args) {
    if constexpr (!WithBias) return;
    const auto tile = path_tiles[blockIdx.y];
    const auto path = paths[tile.path];
    const int64_t edge_begin = int64_t(blockIdx.x) * EdgeTile;
    constexpr int RowsPerWarp = EdgeTile / (Threads / 32);
    const int first = threadIdx.x / 32 * RowsPerWarp;
    const int rows = min(int64_t(EdgeTile), args.edges - edge_begin);
    reduce_bias(args, tile, path, first, min(rows, first + RowsPerWarp), [&](int row, int lane) {
        const auto q = angular(args, tile.path, tile.channel + lane, edge_begin + row);
        return GradientPair{q.second, q.mixed};
    });
}

__global__ void uvuconv_weight_phi_triple_backward(Arguments args) {
    extern __shared__ __align__(16) unsigned char shared[];
    const int64_t edge_begin = int64_t(blockIdx.x) * EdgeTile;
    const int radial_begin = int(blockIdx.y) * RadialTile;
    const int rows = min(int64_t(EdgeTile), args.edges - edge_begin);
    const int cols = min(RadialTile, args.radial_dim - radial_begin);
    const auto* gradient = gemm_tile<Gemm::EdgeGradient, true, false, EdgeTile, RadialTile>(shared, WeightDim,
        [&](int row, int w) {
            const auto column = columns[w];
            return row < rows ? angular(args, column.path, column.channel, edge_begin + row) : Direction{};
        },
        [&](int w, int col) {
            return col < cols ? args.projection.load<ProjectionDirections>(int64_t(radial_begin + col) * WeightDim + w) : Direction{};
        });
    for (int i = threadIdx.x; i < EdgeTile * RadialTile; i += blockDim.x) {
        const int row = i / RadialTile, col = i % RadialTile;
        if (row < rows && col < cols) {
            const int64_t offset = (edge_begin + row) * args.radial_dim + radial_begin + col;
            if (args.dphi.value) args.dphi.value[offset] = gradient[i].mixed;
            if (args.dphi.direction) args.dphi.direction[offset] = gradient[i].second;
        }
    }
}

__global__ void uvuconv_weight_projection_triple_backward(Arguments args) {
    extern __shared__ __align__(16) unsigned char shared[];
    const int64_t edge_begin = int64_t(blockIdx.x) * ProjectionEdges;
    const int radial_begin = int(blockIdx.z) * ProjectionRadialTile;
    const auto tile = path_tiles[blockIdx.y];
    const auto p = paths[tile.path];
    const int reduction = min(int64_t(ProjectionEdges), args.edges - edge_begin);
    const int rows = min(ProjectionRadialTile, args.radial_dim - radial_begin);
    const int cols = min(ChannelTile, p.channels - tile.channel);
    const auto* gradient = gemm_tile<Gemm::ProjectionGradient, false, true, ProjectionRadialTile, ChannelTile>(shared, reduction,
        [&](int row, int edge) {
            return row < rows ? args.phi.load((edge_begin + edge) * args.radial_dim + radial_begin + row) : Direction{};
        },
        [&](int edge, int col) {
            return col < cols ? angular(args, tile.path, tile.channel + col, edge_begin + edge) : Direction{};
        });
    for (int i = threadIdx.x; i < ProjectionRadialTile * ChannelTile; i += blockDim.x) {
        const int row = i / ChannelTile, col = i % ChannelTile;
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
template<int Slot>
__device__ __forceinline__ void save_feature_direction(volatile Element* scratch, Direction value) {
    scratch[(4 * Slot + 0) * 32] = value.value;
    scratch[(4 * Slot + 1) * 32] = value.first;
    scratch[(4 * Slot + 2) * 32] = value.second;
    scratch[(4 * Slot + 3) * 32] = value.mixed;
}

template<int Slot>
__device__ __forceinline__ Direction load_feature_direction(const volatile Element* scratch) {
    return {scratch[(4 * Slot + 0) * 32], scratch[(4 * Slot + 1) * 32],
            scratch[(4 * Slot + 2) * 32], scratch[(4 * Slot + 3) * 32]};
}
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

__device__ __forceinline__ void add_edge_feature(
    Gradient out, int64_t offset, MixedGradient grad, int lane) {

    const unsigned mask = (0xffffffffu >> (32 - ChannelTile)) << ((threadIdx.x % 32) & ~(ChannelTile - 1));
    #pragma unroll
    for (int shift = ChannelTile / 2; shift > 0; shift /= 2) {
        if constexpr (ChannelTile == 32 && !ProjectionDirections && sizeof(Element) == sizeof(float)) {
            Element direction, value;
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                         : "=f"(direction) : "f"(grad.direction), "r"(shift));
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                         : "=f"(value) : "f"(grad.value), "r"(shift));
            grad.direction += direction;
            grad.value += value;
        } else {
            grad.direction += __shfl_down_sync(mask, grad.direction, shift, ChannelTile);
            grad.value += __shfl_down_sync(mask, grad.value, shift, ChannelTile);
        }
    }
    if (lane == 0) grad.write(out, offset);
}

"""


def feature_cuda(cases, tile_table):
    return (
        r'''template<bool Dense>
__global__ void uvuconv_weight_features_triple_backward(Arguments args) {
    extern __shared__ __align__(16) unsigned char shared[];
'''
        f'    auto tile = {tile_table};\n'
        r'''    const auto path = paths[tile.path];
    const Index edge_tiles = Index((args.edges + EdgeTile - 1) / EdgeTile);
    const int channel_tiles = int((int64_t(path.channels) + ChannelTile - 1) / ChannelTile);
    const Index task = Index(tile.channel / ChannelTile) * edge_tiles + Index(blockIdx.x);
    tile.channel = int(task % channel_tiles) * ChannelTile;
    const int64_t edge_begin = int64_t(task / channel_tiles) * EdgeTile;
    const bool source_order = source_order_for_path(args, tile.path);
    const int rows = min(int64_t(EdgeTile), args.edges - edge_begin);
    constexpr int MmaBytes = tile_bytes<Gemm::Weights, true, true, EdgeTile, ChannelTile, FeatureCore>();
    auto* edge_ids = reinterpret_cast<Index*>(shared + MmaBytes);
    auto* scratch = reinterpret_cast<Element*>(edge_ids + EdgeTile);
    auto* publish_scratch = scratch + (threadIdx.x / 32) * 32 * FeatureScratchFields;
    const int channels = min(ChannelTile, path.channels - tile.channel);
    // A producer warp owns two groups of rows. The GEMM barriers make these
    // IDs visible to the later CG pass, whose warp stripes differ.
    if (threadIdx.x % KTile == 0) {
        #pragma unroll
        for (int row = threadIdx.x / KTile; row < EdgeTile; row += Threads / KTile)
            edge_ids[row] = row < rows
                ? Index(source_order ? args.feature_edges[edge_begin + row] : edge_begin + row) : Index(0);
    }
    __syncwarp();
    const auto* weights = gemm_tile<Gemm::Weights, true, true, EdgeTile, ChannelTile, FeatureCore>(shared, args.radial_dim,
        [&](int row, int k) {
            if (row >= rows) return Direction{};
            const int64_t edge = edge_ids[row];
            return args.phi.load(edge * args.radial_dim + k);
        },
        [&](int k, int col) {
            const int channel = tile.channel + col;
            return channel < path.channels
                ? args.projection.load<ProjectionDirections>(int64_t(k) * WeightDim + path.weight + channel * path.weight_stride)
                : Direction{};
        });
    const int lane = threadIdx.x % ChannelTile;
    const int warp = threadIdx.x / ChannelTile;
    const int channel = tile.channel + lane;
    const bool valid = channel < path.channels;
    Direction bias{};
    if constexpr (WithBias) {
        if (valid) bias = args.bias.load(path.weight + int64_t(channel) * path.weight_stride);
    }
    switch (tile.path) {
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
            f"        const int64_t x = int64_t(args.src[edge]) * XDim + {spec['x_offset']} + channel * {spec['d1']};",
            f"        const int64_t y = edge * YDim + {spec['y_offset']};",
            f"        const int64_t g = int64_t(args.dst[edge]) * GDim + {spec['out_offset']} + channel * {spec['d3']};",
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
template<int DX>
__device__ __forceinline__ void publish_dx(
    const Arguments& args, int64_t x, MixedGradient (&sum)[DX]) {
    #pragma unroll
    for (int i = 0; i < DX; ++i) {
        sum[i].write(args.dx, x + i);
        sum[i] = MixedGradient{};
    }
}

template<int DG>
__device__ __forceinline__ void publish_dg(
    Element* output, int64_t g, Element (&sum)[DG], Element* scratch, int channels) {
    if constexpr (ChannelTile == 32 && DG > 1 && DG <= MaxPublishComponents) {
        if (channels % ChannelTile == 0) {
            if constexpr (ParkedFeatureFields > 0) __syncwarp();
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
                for (int i = lane; i < 32 * DG / 4; i += 32)
                    atomicAdd(reinterpret_cast<float4*>(target) + i,
                        reinterpret_cast<const float4*>(scratch)[i]);
            } else
            #endif
            {
                #pragma unroll
                for (int i = lane; i < 32 * DG; i += 32)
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

template<int XOffset, int YOffset, int GOffset, int DX, int DG, auto Contract>
__device__ __forceinline__ void apply_feature_tile(
    const Arguments& args, const GemmElement<Gemm::Weights>* weights,
    int64_t edge_begin, int rows, int channel, bool valid, int warp, int lane, const Index* edge_ids,
    Element* publish_scratch, volatile Element* direction_scratch, int channels, Direction bias) {
    constexpr int RowsPerWarp = EdgeTile / (Threads / ChannelTile);
    const bool need_x = args.dx.any(), need_g = args.dg.value;
    int last_source = -1, last_receiver = -1;
    MixedGradient sum_dx[DX]{};
    Element sum_g[DG]{};
    for (int row = warp * RowsPerWarp; row < min((warp + 1) * RowsPerWarp, rows); ++row) {
        const int64_t edge = edge_ids[row];
        const int source = args.src[edge], receiver = args.dst[edge];
        if (valid && need_x && last_source >= 0 && source != last_source) {
            const int64_t x = int64_t(last_source) * XDim + XOffset + channel * DX;
            publish_dx(args, x, sum_dx);
        }
        if (valid && need_g && last_receiver >= 0 && receiver != last_receiver) {
            const int64_t g = int64_t(last_receiver) * GDim + GOffset + channel * DG;
            publish_dg(args.dg.value, g, sum_g, publish_scratch, channels);
        }
        last_source = source;
        last_receiver = receiver;
        const int64_t x = int64_t(source) * XDim + XOffset + channel * DX;
        const int64_t y = edge * YDim + YOffset;
        const int64_t g = int64_t(receiver) * GDim + GOffset + channel * DG;
        const auto projected = weights[row * ChannelTile + lane];
        Direction w{projected.value, projected.first, projected.second,
                    ProjectionDirections ? projected.mixed : Element(0)};
        if constexpr (WithBias) {
            w.value += bias.value;
            w.first += bias.first;
            w.second += bias.second;
        }
        Contract(args, valid, lane, x, y, g, w, sum_g, sum_dx, direction_scratch);
    }
    if (valid && need_x && last_source >= 0) {
        const int64_t x = int64_t(last_source) * XDim + XOffset + channel * DX;
        publish_dx(args, x, sum_dx);
    }
    if (valid && need_g && last_receiver >= 0) {
        const int64_t g = int64_t(last_receiver) * GDim + GOffset + channel * DG;
        publish_dg(args.dg.value, g, sum_g, publish_scratch, channels);
    }
}
"""


def parked_feature_components(spec):
    counts = {}
    for i, _, _, _ in spec["terms"]:
        counts[i] = counts.get(i, 0) + 1
    by_frequency = sorted(counts, key=counts.__getitem__)
    return {component: slot for slot, component in enumerate(by_frequency[:-8])}


def feature_contracts(specs):
    code = []
    for path, spec in enumerate(specs):
        terms = spec["terms"]
        parked = parked_feature_components(spec)
        used_x, used_y, used_g = (sorted({t[axis] for t in terms}) for axis in range(3))
        lines = [
            f"__device__ __forceinline__ void feature_contract_{path}(",
            "    const Arguments& args, bool valid, int lane, int64_t x, int64_t y, int64_t g,",
            "    Direction w, Element* sum_g, MixedGradient* sum_dx, volatile Element* scratch) {",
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
        def restore(j):
            columns = {i for i, inp, _, _ in terms if inp == j}
            return [f"                const Direction wx{i} = load_feature_direction<{slot}>(scratch);"
                    for i, slot in parked.items() if i in columns]

        for i in used_x:
            wx = f"valid ? input_product(args.x.load(x + {i}), w) : Direction{{}}"
            if i in parked:
                lines.append(f"        save_feature_direction<{parked[i]}>(scratch, {wx});")
            else:
                lines.append(f"        const Direction wx{i} = {wx};")
        lines.append("        if (need_y) {")
        for j in used_y:
            lines.extend(("            {", "                MixedGradient dy{};", *restore(j)))
            lines.extend(f"                add_feature(dy, wx{i}, g{k}, sg{k}, {float_literal(c)});"
                         for i, inp, k, c in terms if inp == j)
            lines.extend((f"                add_edge_feature(args.dy, y + {j}, dy, lane);", "            }"))
        lines.append("        }")
        lines.append("        if (valid && need_g) {")
        for j in used_y:
            lines.extend(("            {", f"                const Direction y{j} = args.y.load(y + {j});", *restore(j)))
            lines.extend(f"                add_node_feature(sum_g[{k}], wx{i}, y{j}, {float_literal(c)});"
                         for i, inp, k, c in terms if inp == j)
            lines.append("            }")
        lines.append("        }")
        lines.extend(("    }", "}"))
        code.extend(lines)
    return "\n".join(code)


def feature_source(specs, channel_tile):
    # Separate register budgets when the generated CG paths differ in size.
    dense = [len(spec["terms"]) > 32 for spec in specs]
    groups = ([], [])
    for path, spec in enumerate(specs):
        groups[dense[path]].extend(f"{{{path}, {col}}}" for col in range(0, spec["channels"], channel_tile))
    split = all(groups)

    cases = []
    for path, spec in enumerate(specs):
        offsets = ", ".join(str(spec[key]) for key in ("x_offset", "y_offset", "out_offset", "d1", "d3"))
        calls = [
            f"    case {path}:",
            f"        apply_feature_tile<{offsets}, feature_contract_{path}>(",
            "            args, weights, edge_begin, rows, channel, valid, warp, lane, edge_ids, publish_scratch, publish_scratch + threadIdx.x % 32, channels, bias);",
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
            f"        uvuconv_weight_features_triple_backward<{flag}><<<feature_{tag}_grid, Threads, shared, stream>>>(args);"
            for tag, group, flag in zip(("small", "dense"), groups, ("false", "true"))
        )
    else:
        launch = """        dim3 features_grid(edge_tiles, NumPathTiles);
        uvuconv_weight_features_triple_backward<false><<<features_grid, Threads, shared, stream>>>(args);"""
    kernel = tables + feature_cuda("\n".join(cases), tile_table)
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
    source = FEATURE_HELPERS + order + feature_contracts(specs)
    return source + "\n" + FEATURE_TRAVERSAL + "\n" + kernel, launch


def terminal_cuda(pair_contractions, pair_cases, native_phi_cases):
    return (
        r'''
constexpr int TerminalRadial = RadialTile;
constexpr int PanelsPerTile = TerminalColumns / TerminalSpan;
constexpr int NumTerminalTiles = (NumPathTiles + PanelsPerTile - 1) / PanelsPerTile;
constexpr int MinPanelsPerBlock = (12 + PanelsPerTile - 1) / PanelsPerTile;
constexpr int NativePhiThreads = 128;
constexpr int NativePhiRows = std::min(128, std::max(32, NativePhiThreads * 32 / TerminalRadial));
constexpr int PhiRadial = TerminalRadial < 64 ? TerminalRadial : 64;
constexpr int PhiHalves = (TerminalRadial + PhiRadial - 1) / PhiRadial;

template<int Edges>
struct TerminalLayout {
    // Eight warps divide the two live dphi fragments across more lanes.
    using PhiCore = MmaCore<Gemm::EdgeGradient, true, false, Edges, PhiRadial, Edges / 4, PhiRadial / 2>;
    static constexpr int AlignedRows = 1 << (31 - __builtin_clz(unsigned(Edges)));
    static constexpr int ProjectionRows = std::max(256 / TerminalColumns, std::min(AlignedRows, TerminalRadial));
    using ProjectionCore = MmaCore<Gemm::ProjectionGradient, false, true,
        ProjectionRows, TerminalColumns, ProjectionRows / 4, TerminalColumns / 2>;
    static constexpr int Threads = PhiCore::kThreads;
    static_assert(Threads == ProjectionCore::kThreads);
    static constexpr bool ParkMixed = Edges == 128;
    // The final dphi epilogue uses the angular tile after the last path.
    static constexpr int PhiBytes = sizeof(MmaStorage<Gemm::EdgeGradient, true, false, Edges, PhiRadial, PhiCore>);
    static constexpr int ProjectionBytes = tile_bytes<Gemm::ProjectionGradient, false, true,
        ProjectionRows, TerminalColumns, ProjectionCore>();
    static constexpr int Scratch = PhiBytes > ProjectionBytes ? PhiBytes : ProjectionBytes;
    static constexpr int Payload = Scratch + sizeof(GemmElement<Gemm::Weights>) * Edges * TerminalColumns;
    static constexpr int SharedBytes = Payload + (ParkMixed ? PhiHalves * Edges * PhiRadial * sizeof(Element) : 0);
};


constexpr int LargerEdgeTile = SharedLimit && TerminalLayout<128>::SharedBytes > SharedLimit ? 96 : 128;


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
    if constexpr (SecondProjection || (NeedProjection && FirstProjection))
        angle.value = multiply_add(q.value, y.value, angle.value);
    if constexpr (SecondProjection || NeedProjection)
        angle.first = multiply_add(q.first, y.value, multiply_add(q.value, y.first, angle.first));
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
    static constexpr int AnglePlane = ChannelTile * (Edges + 4);
    static constexpr int ProjectionStride = TerminalRadial + 4;
    static constexpr int ProjectionPlane = ChannelTile * ProjectionStride;
    static constexpr int OutputPlane = Edges * TerminalRadial;
    static constexpr int SharedBytes = sizeof(Element) *
        (2 * AnglePlane + ProjectionPlane + OutputPlane);
    static_assert(Edges % (Threads / 32) == 0);
};

struct PackedAngle {
    GemmElement<Gemm::Weights>* pointer;
    int column;
    __device__ __forceinline__ void operator()(int row, int lane, Direction value) const {
        pointer[row * TerminalColumns + column + lane] = GemmElement<Gemm::Weights>(value);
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

template<int Edges, int ConsumerThreads, int Span, int XOffset, int GOffset, int DX, int DG, auto Contract, class Store>
__device__ __forceinline__ void fill_angular_panel(
    const Arguments& args, int64_t edge_begin, int rows, int channel, bool valid,
    Store angle) {
    constexpr int Groups = ConsumerThreads / Span;
    constexpr int RowsPerWarp = (Edges + Groups - 1) / Groups;
    const int warp = threadIdx.x / Span, lane = threadIdx.x % Span;
    const int start = warp * RowsPerWarp, end = min(Edges, (warp + 1) * RowsPerWarp);
    int row = start;
    if (valid) {
        for (; row < min(rows, end);) {
            const int source = args.src[edge_begin + row];
            const int receiver = args.dst[edge_begin + row];
            int stop = row + 1;
            for (; stop < min(rows, end); ++stop) {
                if (args.src[edge_begin + stop] != source || args.dst[edge_begin + stop] != receiver) break;
            }
            const int64_t x = int64_t(source) * XDim + XOffset + channel * DX;
            const int64_t g = int64_t(receiver) * GDim + GOffset + channel * DG;
            Contract(args, x, g, edge_begin, row, stop, lane, angle);
            row = stop;
        }
    }
    for (; row < end; ++row) angle(row, lane, Direction{});
}

'''
        f"{pair_contractions}\n"
        r'''
template<int Edges, bool NeedProjection>
__global__ void uvuconv_weight_shared_q_triple_backward(Arguments args) {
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

    const bool split_panels = gridDim.z > 1;
    const int panel_start = int(blockIdx.z), panel_step = int(gridDim.z);
    for (int panel = panel_start; panel < NumTerminalTiles; panel += panel_step) {
        const int first_tile = panel * PanelsPerTile;
        const int tile_count = min(PanelsPerTile, NumPathTiles - first_tile);
        for (int slot = 0; slot < tile_count; ++slot) {
            const auto tile = path_tiles[first_tile + slot];
            const auto path = paths[tile.path];
            const int cols = min(TerminalSpan, path.channels - tile.channel);
            switch (tile.path) {
'''
        f"{pair_cases}\n"
        r'''            }
        }
        if (tile_count < PanelsPerTile) {
            for (int i = tid; i < Edges * TerminalColumns; i += Layout::Threads)
                if (i % TerminalColumns >= tile_count * TerminalSpan)
                    angular_tile[i] = GemmElement<Gemm::Weights>{};
        }
        __syncthreads();

        const auto angle = [&](int row, int col) -> Direction {
            const auto q = angular_tile[row * TerminalColumns + col];
            return {q.value, q.first, q.second, q.mixed};
        };
        if constexpr (WithBias) {
            if (blockIdx.y == 0 && tid < TerminalSpan && args.dbias.any()) {
                for (int slot = 0; slot < tile_count; ++slot) {
                    const auto tile = path_tiles[first_tile + slot];
                    reduce_bias(args, tile, paths[tile.path], 0, rows, [&](int row, int lane) {
                        return angle(row, slot * TerminalSpan + lane);
                    });
                }
            }
        }
        const auto weight_column = [&](int col) -> int64_t {
            if constexpr (DenseTerminalColumns) {
                const int64_t weight = int64_t(first_tile) * TerminalSpan + col;
                return weight < WeightDim ? weight : -1;
            }
            const int slot = col / TerminalSpan, lane = col % TerminalSpan;
            if (slot >= tile_count) return -1;
            const auto tile = path_tiles[first_tile + slot];
            const auto path = paths[tile.path];
            const int channel = tile.channel + lane;
            return channel < path.channels ? path.weight + int64_t(channel) * path.weight_stride : -1;
        };
        const auto projection = [&](int col, int k) -> Direction {
            const int64_t weight = weight_column(col);
            return weight >= 0 && k < radial_cols ? args.projection.load<ProjectionDirections>(
                int64_t(radial_begin + k) * WeightDim + weight) : Direction{};
        };
        const auto last_tile = path_tiles[first_tile + tile_count - 1];
        const int active_channels = (tile_count - 1) * TerminalSpan
            + min(TerminalSpan, paths[last_tile.path].channels - last_tile.channel);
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
                    shared, active_channels, angle,
                    [&](int col, int k) { return projection(col, half * PhiRadial + k); }, accum);
                #pragma unroll
                for (int i = 0; i < PhiAccum::kElements; ++i) {
                    if (half) second_high[i] = accum[i].second;
                    else second_low[i] = accum[i].second;
                    saved_mixed[half * Edges * PhiRadial + i * Layout::Threads + tid] = accum[i].mixed;
                }
            }
        } else {
            accumulate_tile<Gemm::EdgeGradient, true, false, Edges, PhiRadial, typename Layout::PhiCore>(
                shared, active_channels, angle, projection, low);
            if constexpr (PhiHalves == 2) {
                accumulate_tile<Gemm::EdgeGradient, true, false, Edges, PhiRadial, typename Layout::PhiCore>(
                    shared, active_channels, angle, high_projection, high);
            }
        }

        if constexpr (NeedProjection) {
            #pragma unroll
            for (int half = 0; half < (TerminalRadial + Layout::ProjectionRows - 1) / Layout::ProjectionRows; ++half) {
                const auto* partial = gemm_tile<Gemm::ProjectionGradient, false, true, Layout::ProjectionRows, TerminalColumns, typename Layout::ProjectionCore>(
                    shared, rows, [&](int k, int row) {
                        const int radial = half * Layout::ProjectionRows + k;
                        return radial < radial_cols ? args.phi.load(
                            (edge_begin + row) * args.radial_dim + radial_begin + radial) : Direction{};
                    }, angle);
                for (int i = tid; i < Layout::ProjectionRows * TerminalColumns; i += Layout::Threads) {
                    const int radial = half * Layout::ProjectionRows + i / TerminalColumns;
                    const int64_t weight = weight_column(i % TerminalColumns);
                    if (weight >= 0 && radial < radial_cols) {
                        const int64_t off = int64_t(radial_begin + radial) * WeightDim + weight;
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
    static_assert(sizeof(GradientPair) * Edges * PhiRadial <= Layout::Payload);
    auto* result = reinterpret_cast<GradientPair*>(TerminalColumns == 32
        ? reinterpret_cast<unsigned char*>(angular_tile) : shared);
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
                if (!split_panels) {
                    if (args.dphi.value) args.dphi.value[off] = result[i].mixed;
                    if (args.dphi.direction) args.dphi.direction[off] = result[i].second;
                } else {
                    if (args.dphi.value) atomicAdd(args.dphi.value + off, result[i].mixed);
                    if (args.dphi.direction) atomicAdd(args.dphi.direction + off, result[i].second);
                }
            }
        }
        __syncthreads();
    }
}

template<int Edges>
__global__ void uvuconv_weight_phi_native_triple_backward(Arguments args) {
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

    for (int panel = 0; panel < NumPathTiles; ++panel) {
        const auto tile = path_tiles[panel];
        const auto path = paths[tile.path];
        const int cols = min(ChannelTile, path.channels - tile.channel);
        for (int i = tid; i < ChannelTile * TerminalRadial / 4; i += Layout::Threads) {
            const int radial = 4 * (i / ChannelTile), col = i % ChannelTile;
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

        if constexpr (WithBias) {
            if (blockIdx.y == 0 && tid < ChannelTile && args.dbias.any())
                reduce_bias(args, tile, path, 0, rows, [&](int row, int col) {
                    const int offset = col * (Edges + 4) + row;
                    return GradientPair{angular_tile.second[offset], angular_tile.mixed[offset]};
                });
        }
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
        for (int k = 0; k < ChannelTile; ++k) {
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
                    if (args.dphi.value) args.dphi.value[offset] = saved[i];
                } else {
                    if (args.dphi.direction) args.dphi.direction[offset] = saved[i];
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
    C10_CUDA_CHECK(cudaFuncSetAttribute(uvuconv_weight_shared_q_triple_backward<Edges, NeedProjection>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, Layout::SharedBytes));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
        uvuconv_weight_shared_q_triple_backward<Edges, NeedProjection>, Layout::Threads, Layout::SharedBytes));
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
                C10_CUDA_CHECK(cudaFuncSetAttribute(uvuconv_weight_phi_native_triple_backward<NativePhiRows>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, Layout::SharedBytes));
            edges = NativePhiRows;
        }
    } else {
        const int small = terminal_warps<64, NeedProjection>(device);
        const int large = terminal_warps<LargerEdgeTile, NeedProjection>(device);
        edges = large > 0 && large >= small ? LargerEdgeTile : (small > 0 ? 64 : 0);
    }
    return edges;
}

template<int Edges, bool NeedProjection>
static void launch_shared_terminal(const Arguments& args, int device, cudaStream_t stream) {
    if constexpr (!ProjectionDirections && !NeedProjection) {
        using Layout = PhiLayout<Edges>;
        const dim3 grid((args.edges + Edges - 1) / Edges,
                        (args.radial_dim + TerminalRadial - 1) / TerminalRadial);
        uvuconv_weight_phi_native_triple_backward<Edges><<<grid, Layout::Threads, Layout::SharedBytes, stream>>>(args);
    } else {
        using Layout = TerminalLayout<Edges>;
        const dim3 grid((args.edges + Edges - 1) / Edges,
                        (args.radial_dim + TerminalRadial - 1) / TerminalRadial);
        // Keep enough panels per block to amortize the partial dphi writes.
        const auto blocks = int64_t(grid.x) * grid.y;
        const int multiprocessors = at::cuda::getDeviceProperties(device)->multiProcessorCount;
        const int max_splits = std::max(1, NumTerminalTiles / MinPanelsPerBlock);
        const int splits = blocks * 3 <= multiprocessors
            ? std::min<int64_t>((multiprocessors + blocks - 1) / blocks, max_splits) : 1;
        const dim3 launch_grid(grid.x, grid.y, splits);
        uvuconv_weight_shared_q_triple_backward<Edges, NeedProjection><<<launch_grid, Layout::Threads, Layout::SharedBytes, stream>>>(args);
    }
}
'''
    )


def pair_angular_source(specs, signed_native=False):
    code, cases, native_cases = [], [], []
    for path, spec in enumerate(specs):
        terms = spec["terms"]
        used_x, used_y, used_g = (sorted({t[axis] for t in terms}) for axis in range(3))
        lines = [
            "template<bool NeedProjection, class Store>",
            f"__device__ __forceinline__ void terminal_angle_run_{path}(",
            "    const Arguments& args, int64_t x, int64_t g, int64_t edge_begin, int start, int stop,",
            "    int lane, Store angle) {",
        ]
        if signed_native:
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
        if signed_native:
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
            f"        const int64_t y = (edge_begin + row) * YDim + {spec['y_offset']};",
            "        Direction result{};",
        ))
        lines.extend(f"        add_edge_angle<NeedProjection>(result, q{j}, args.y.load(y + {j}));" for j in used_y)
        lines.extend(("        angle(row, lane, result);", "    }", "}"))
        code.extend(lines)

        offsets = ", ".join(str(spec[key]) for key in ("x_offset", "out_offset", "d1", "d3"))
        cases.append(f"""        case {path}:
                fill_angular_panel<Edges, Layout::Threads, TerminalSpan, {offsets}, terminal_angle_run_{path}<NeedProjection, PackedAngle, true>>(
                    args, edge_begin, rows, tile.channel + tid % TerminalSpan, tid % TerminalSpan < cols,
                    PackedAngle{{angular_tile, slot * TerminalSpan}});
            break;""")
        flag = ", true" if signed_native else ""
        native_cases.append(f"""        case {path}:
            fill_angular_panel<Edges, Layout::Threads, ChannelTile, {offsets}, terminal_angle_run_{path}<false, PhiAngle<Edges>{flag}>>(
                args, edge_begin, rows, tile.channel + tid % ChannelTile, tid % ChannelTile < cols, angular_tile);
            break;""")
    return terminal_cuda("\n".join(code), "\n".join(cases), "\n".join(native_cases))


def triple_backward_binding(feature_launch):
    return (
        r'''
using OptionalTensor = std::optional<torch::Tensor>;

const Element* input_pointer(const OptionalTensor& tensor) {
    return tensor ? tensor->data_ptr<Element>() : nullptr;
}

Element* output_pointer(const OptionalTensor& tensor) {
    return tensor ? tensor->data_ptr<Element>() : nullptr;
}

void run(const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& phi,
    const torch::Tensor& projection, const torch::Tensor& g,
    const std::array<OptionalTensor, 4>& first, const std::array<OptionalTensor, 5>& second,
    const std::array<OptionalTensor, 5>& gradients, const std::array<OptionalTensor, 4>& directions,
    const std::array<OptionalTensor, 3>& bias, const std::array<OptionalTensor, 2>& dbias,
    const torch::Tensor& src, const torch::Tensor& dst,
    const torch::Tensor& feature_edges) {
    if (y.size(0) == 0 || phi.size(1) == 0) return;
    const int device = x.get_device();
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream(device);
    const Arguments args{
        {x.data_ptr<Element>(), input_pointer(first[0]), input_pointer(second[0])},
        {y.data_ptr<Element>(), input_pointer(first[1]), input_pointer(second[1])},
        {phi.data_ptr<Element>(), input_pointer(first[2]), input_pointer(second[2])},
        {projection.data_ptr<Element>(), input_pointer(first[3]), input_pointer(second[3])},
        {g.data_ptr<Element>(), nullptr, input_pointer(second[4])},
        {output_pointer(gradients[0]), output_pointer(directions[0])},
        {output_pointer(gradients[1]), output_pointer(directions[1])},
        {output_pointer(gradients[2]), output_pointer(directions[2])},
        {output_pointer(gradients[3]), output_pointer(directions[3])},
        {output_pointer(gradients[4]), nullptr},
        {input_pointer(bias[0]), input_pointer(bias[1]), input_pointer(bias[2])},
        {output_pointer(dbias[0]), output_pointer(dbias[1])},
        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(),
        feature_edges.data_ptr<Index>(), y.size(0), int(phi.size(1)),
    };
    const auto edge_tiles = (args.edges + EdgeTile - 1) / EdgeTile;
    const auto radial_tiles = (args.radial_dim + RadialTile - 1) / RadialTile;

    const bool features = args.dx.value || args.dx.direction || args.dy.value || args.dy.direction || args.dg.value;
    const bool need_phi = args.dphi.value || args.dphi.direction;
    const bool need_projection = args.dprojection.value || args.dprojection.direction;
    int shared_edges = 0;
    if (need_phi) shared_edges = need_projection ? terminal_edges<true>(device) : terminal_edges<false>(device);
    if constexpr (LargerEdgeTile < 128) {
        if (shared_edges == LargerEdgeTile) {
            const auto blocks = ((args.edges + LargerEdgeTile - 1) / LargerEdgeTile) * radial_tiles;
            if (blocks < at::cuda::getDeviceProperties(device)->multiProcessorCount) shared_edges = 64;
        }
    }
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
        else if (shared_edges == LargerEdgeTile) launch_shared_terminal<LargerEdgeTile, true>(args, device, terminal_stream);
        else if (shared_edges == 64) launch_shared_terminal<64, true>(args, device, terminal_stream);
    } else {
        if (shared_edges == LargerEdgeTile) {
            if (need_projection) launch_shared_terminal<LargerEdgeTile, true>(args, device, terminal_stream);
            else launch_shared_terminal<LargerEdgeTile, false>(args, device, terminal_stream);
        } else if (shared_edges == 64) {
            if (need_projection) launch_shared_terminal<64, true>(args, device, terminal_stream);
            else launch_shared_terminal<64, false>(args, device, terminal_stream);
        }
    }

    if (features) {
        constexpr int shared = tile_bytes<Gemm::Weights, true, true, EdgeTile, ChannelTile, FeatureCore>()
                             + EdgeTile * sizeof(Index)
                             + Threads * FeatureScratchFields * sizeof(Element);
'''
        f"{feature_launch}\n"
        r'''    }
    if (shared_edges) {
        if (fork) fork->join();
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (need_phi) {
        dim3 phi_grid(edge_tiles, radial_tiles);
        constexpr int shared = tile_bytes<Gemm::EdgeGradient, true, false, EdgeTile, RadialTile>();
        constexpr int threads = MmaCore<Gemm::EdgeGradient, true, false, EdgeTile, RadialTile>::kThreads;
        uvuconv_weight_phi_triple_backward<<<phi_grid, threads, shared, stream>>>(args);
    }
    if constexpr (WithBias) {
        if (args.dbias.value || args.dbias.direction) {
            const dim3 bias_grid(edge_tiles, NumPathTiles);
            uvuconv_weight_bias_triple_backward<<<bias_grid, Threads, 0, stream>>>(args);
        }
    }
    if (need_projection) {
        dim3 projection_grid((args.edges + ProjectionEdges - 1) / ProjectionEdges,
                             NumPathTiles, (args.radial_dim + ProjectionRadialTile - 1) / ProjectionRadialTile);
        constexpr int shared = tile_bytes<Gemm::ProjectionGradient, false, true, ProjectionRadialTile, ChannelTile>();
        constexpr int threads = MmaCore<Gemm::ProjectionGradient, false, true, ProjectionRadialTile, ChannelTile>::kThreads;
        static thread_local int configured_projection = -1;
        if (configured_projection != device) {
            if (shared > at::cuda::getDeviceProperties(device)->sharedMemPerBlock)
                C10_CUDA_CHECK(cudaFuncSetAttribute(uvuconv_weight_projection_triple_backward,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
            configured_projection = device;
        }
        uvuconv_weight_projection_triple_backward<<<projection_grid, threads, shared, stream>>>(args);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
'''
    )


def make_triple_backward_source(op, radial_columns, with_bias, min_channels, projection_mask, shared_limit):
    if op.compute_dtype != torch.float32:
        raise ValueError("Shared angular triple backward is FP32 only")
    specs = op.generated_specs
    channel_tile = min(32, max(min_channels, 1 << (op.max_channels - 1).bit_length()))
    paths, tiles = [], []
    columns = [None] * op.weight_numel
    for path, spec in enumerate(specs):
        stride, offset = spec.get("weight_stride", 1), spec["weight_offset"]
        paths.append(f"{{{offset}, {stride}, {spec['channels']}}}")
        tiles.extend(f"{{{path}, {col}}}" for col in range(0, spec["channels"], channel_tile))
        for col in range(spec["channels"]):
            columns[offset + col * stride] = f"{{{path}, {col}}}"
    parked_fields = 4 * max(len(parked_feature_components(spec)) for spec in specs)
    full_channel_tiles = all(spec["channels"] % channel_tile == 0 for spec in specs)
    terminal_span = min(channel_tile, max(4, 1 << (op.max_channels - 1).bit_length()))
    terminal_columns = max(8, min(32, terminal_span * (1 << (len(tiles) - 1).bit_length())))
    terminal_dense = True
    column = 0
    for spec in specs:
        stride = spec.get("weight_stride", 1)
        for start in range(0, spec["channels"], channel_tile):
            terminal_dense = terminal_dense and (
                stride == 1 and spec["weight_offset"] + start == column
                and min(channel_tile, spec["channels"] - start) == terminal_span
            )
            column += terminal_span
    terminal_dense = terminal_dense and column == op.weight_numel
    publish_fields = min(32, max(spec["d3"] for spec in specs)) if channel_tile == 32 else 0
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
constexpr int XDim = {op.in1_dim}, YDim = {op.in2_dim}, GDim = {op.out_dim};
constexpr int WeightDim = {op.weight_numel}, NumPathTiles = {len(tiles)};
constexpr int TerminalSpan = {terminal_span}, TerminalColumns = {terminal_columns};
constexpr bool DenseTerminalColumns = {str(terminal_dense).lower()};
constexpr bool ProjectionDirections = {str(bool(projection_mask)).lower()};
constexpr bool FirstProjection = {str(bool(projection_mask & 1)).lower()};
constexpr bool SecondProjection = {str(bool(projection_mask & 2)).lower()};
constexpr int ParkedFeatureFields = {parked_fields};
constexpr int FeatureScratchFields = {max(parked_fields, publish_fields)};
constexpr bool WithBias = {str(with_bias).lower()};
constexpr int SharedLimit = {shared_limit};
constexpr bool FullChannelTiles = {str(full_channel_tiles).lower()};
constexpr int MaxPublishComponents = {min(32, max(spec["d3"] for spec in specs))};

struct Path {{ int weight, weight_stride, channels; }};
struct Column {{ int path, channel; }};
__device__ const Path paths[] = {{ {", ".join(paths)} }};
__device__ const Column path_tiles[] = {{ {", ".join(tiles)} }};
__device__ const Column columns[] = {{ {", ".join(columns)} }};
"""
    features, launch = feature_source(specs, channel_tile)
    common = common_cuda(radial_columns, channel_tile)
    source += common + features + SINGLE_TERMINALS + pair_angular_source(specs, signed_native=True)
    source += DERIVATIVE_STREAM_SOURCE + triple_backward_binding(launch) + angular_source(specs)
    return source


@lru_cache(maxsize=32)
def load_triple_backward(op, arch, radial_columns, with_bias, min_channels, projection_mask, shared_limit):
    name = "lunaeq_uvuconv_weight_triple_backward"
    if not projection_mask:
        name += "_frozen_projection"
    if with_bias:
        name += "_affine"
    if projection_mask in (1, 2):
        name += f"_projection_mask{projection_mask}"
    return load_cuda_extension(
        name, make_triple_backward_source(
            op, radial_columns, with_bias, min_channels, projection_mask, shared_limit,
        ), arch=arch,
        index_bits=op.index_bits, use_fast_math=False, minimal_headers=True,
        compact_native=op.index_bits == 32,
    )


@lru_cache(maxsize=64)
def terminal_radial_columns(op, radial_dim):
    # Both terminal products use five FP32 products per radial/channel pair.
    # Each radial tile also repeats the angle seed and its edge contraction.
    projection_work = 10 * op.weight_numel
    angular_work = sum(spec["channels"] * (5 * len(spec["terms"]) + 8 * spec["d2"])
                       for spec in op.generated_specs)
    return min((128, 64, 32), key=lambda tile:
               ((radial_dim + tile - 1) // tile) * (projection_work * tile + angular_work))


def run(op, x, y, phi, projection, g, rx, ry, rphi, rprojection,
        sx, sy, sphi, sprojection, sg, graph, *, needs=(True,) * 9,
        bias=None, rbias=None, sbias=None, bias_needs=(False, False)):
    inputs = (x, y, phi, projection, g, rx, ry, rphi, rprojection)
    outputs = tuple(torch.zeros_like(value) if need and value is not None else None
                    for value, need in zip(inputs, needs))
    with_bias = bias is not None
    bias_outputs = tuple(torch.zeros_like(value) if need and value is not None else None
                         for value, need in zip((bias, rbias), bias_needs))
    result = outputs + bias_outputs if with_bias else outputs
    if not (any(needs) or any(bias_needs)) or y.shape[0] == 0 or phi.shape[1] == 0:
        return result
    projection_mask = int(rprojection is not None) + 2 * int(sprojection is not None)
    radial_dim = phi.shape[1]
    radial_columns = min(128, max(16, 1 << (radial_dim - 1).bit_length()))
    if (radial_dim > 128 and projection_mask and (outputs[2] is not None or outputs[7] is not None)
            and (outputs[3] is not None or outputs[8] is not None)):
        radial_columns = terminal_radial_columns(op, radial_dim)
    min_channels = 8 if any(needs[:4]) or any(needs[5:]) else 16
    extension = load_triple_backward(
        op, get_cuda_arch(x.device), radial_columns, with_bias, min_channels, projection_mask,
        get_device_properties(x.device).shared_memory_per_block_optin,
    )
    extension.run(x, y, phi, projection, g, (rx, ry, rphi, rprojection), (sx, sy, sphi, sprojection, sg),
                  outputs[:5], outputs[5:], (bias, rbias, sbias), bias_outputs,
                  graph.src, graph.dst, graph.edge_ids_by_src)
    return result
