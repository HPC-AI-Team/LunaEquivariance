"""Fuse edge gradients and reduce projection gradients on independent streams."""

from collections import defaultdict
from textwrap import indent

import torch

from .utils import channel_index, weight_specs

from ....utils.layout import build_signed_ij_classes
from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension, shared_memory_budget
from .....utils.precision import float_literal
from .....utils.streams import STREAM_SOURCE

PARAMETER_FEATURE_TILE = 128
PARAMETER_EDGE_ROWS = 32
PARAMETER_COLUMNS = 32


def pair_parameter_tiles(specs, radial, tile, device, *, splits=1):
    # Reuse the angular contraction across two radial tiles when both have useful work.
    if tile != PARAMETER_FEATURE_TILE or not 3 * tile <= 2 * radial <= 4 * tile:
        return False
    weights = sum(spec["channels"] for spec in specs)
    chunks = sum((spec["channels"] + PARAMETER_COLUMNS - 1) // PARAMETER_COLUMNS for spec in specs)
    panels = (chunks + 1) // 2
    columns = 2 * PARAMETER_COLUMNS
    if splits * panels < 2 * device.multi_processor_count or 8 * weights < 7 * panels * columns:
        return False
    rows = PARAMETER_EDGE_ROWS
    # Two basis tiles, the parked projection partial, weights, and the angular panel.
    values = rows * (3 + 2 * (tile + 4)) + (rows + tile) * (columns + 4) + 32 * (rows + 1)
    shared = values * torch.float32.itemsize
    return shared <= shared_memory_budget(device, 2)


def make_angular_path(path, spec, reuse_angular):
    d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
    lines = [f"const Element* g = inputs.g + Index(dst) * kOut + {spec['out_offset']} + {channel_index(spec, 'out')} * {d3};"]
    lines += [f"const Element g{k} = g[{k}];" for k in range(d3)]
    lines += [f"Element a{i} = 0;" for i in range(d1)]
    classes = build_signed_ij_classes(spec["terms"], spec_y_offset=0, y_name_base=0)
    for index, group in enumerate(classes):
        terms = [f"{float_literal(c)} * g{k}" for _, _, k, c in group.members[0].terms]
        lines.append(f"const Element h{index} = {' + '.join(terms)};")
        for member in group.members:
            sign = "+=" if member.relative_sign > 0 else "-="
            lines.append(f"a{member.i_idx} {sign} y[{member.j_name}] * h{index};")
    lines += ["Element dw = 0;", *(f"dw += x[{i}] * a{i};" for i in range(d1)), "return dw;"]
    body = indent("\n".join(lines), "        ")
    shared = ""
    if reuse_angular:
        d, output = spec["d3"], spec["out_channels"]
        share = 24 <= output and output % 8 == 0 and d <= 16
        shared = f"    static constexpr bool ShareCG = {str(share).lower()};\n"
        if share:
            angular = [
                f"    static constexpr int OutputDim={d}, OutputOffset={spec['out_offset']};",
                "    __device__ __forceinline__ static void angular(const float* x, const float* y, float* z) {",
            ]
            angular += [f"        z[{o}]=0.f;" for o in range(d)]
            angular += [f"        z[{o}]=fmaf({float_literal(c)}*x[{i}], y[{j}], z[{o}]);"
                        for i, j, o, c in spec["terms"]]
            shared += "\n".join([*angular, "    }", ""])
    return f"""
struct Path{path} {{
{shared}    static constexpr int XDim = {d1};
    static constexpr int YDim = {d2};
    static constexpr int XOffset = {spec['x_offset']};
    static constexpr int YOffset = {spec['y_offset']};
    static constexpr int OutChannels = {spec['out_channels']};
    static constexpr int EdgeChannels = {spec['edge_channels']};
    __device__ static int x_channel(int channel) {{ return channel / (EdgeChannels * OutChannels); }}
    __device__ static int y_channel(int channel) {{ return channel / OutChannels % EdgeChannels; }}

    __device__ __forceinline__ static Element parameter_adjoint(
        const Inputs& inputs, EdgeIndex edge, int src, int dst, int channel) {{
        const Element* x = inputs.x + Index(src) * kX + XOffset + x_channel(channel) * XDim;
        const Element* y = inputs.y + Index(edge) * kY + YOffset + y_channel(channel) * YDim;
{body}
    }}
}};
"""


CUDA_HEADERS = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/arch/memory_sm80.h>
#include <optional>

'''


SHARED_ANGULAR_REUSE = r'''
    if constexpr (Path::ShareCG) {
        const int p0 = span.channel / Path::OutChannels;
        const int p1 = (span.channel + span.count - 1) / Path::OutChannels;
        const int tid = threadIdx.x;
        if (tid < kRows * (p0 == p1 ? 1 : 2)) {
            const int row = tid % kRows, group = tid / kRows;
            const EdgeIndex edge = tile.edge[row];
            if (edge >= 0) {
                const int pair = group == 0 ? p0 : p1;
                const Element* xp = inputs.x + Index(tile.src[row]) * kX + Path::XOffset
                    + (pair / Path::EdgeChannels) * Path::XDim;
                const Element* yp = inputs.y + Index(edge) * kY + Path::YOffset
                    + (pair % Path::EdgeChannels) * Path::YDim;
                float x[Path::XDim], y[Path::YDim], cg[Path::OutputDim];
                #pragma unroll
                for (int i = 0; i < Path::XDim; ++i) x[i] = __ldg(xp + i);
                #pragma unroll
                for (int j = 0; j < Path::YDim; ++j) y[j] = __ldg(yp + j);
                Path::angular(x, y, cg);
                #pragma unroll
                for (int o = 0; o < Path::OutputDim; ++o)
                    tile.angular[(group * 16 + o) * (kRows + 1) + row] = cg[o];
            }
        }
        __syncthreads();
        const int group = channel / Path::OutChannels == p0 ? 0 : 1;
        for (int row = row_begin; row < row_begin + kWarpRows; ++row) {
            const EdgeIndex edge = tile.edge[row];
            if (lane < span.count) {
                float dw = 0.f;
                if (edge >= 0) {
                    const Element* g = inputs.g + Index(tile.dst[row]) * kOut + Path::OutputOffset
                        + (channel % Path::OutChannels) * Path::OutputDim;
                    #pragma unroll
                    for (int o = 0; o < Path::OutputDim; ++o) {
                        const float cg = tile.angular[(group * 16 + o) * (kRows + 1) + row];
                        dw = fmaf(cg, __ldg(g + o), dw);
                    }
                }
                tile.weight[row * kPanelLd + column] = dw;
            }
        }
        __syncthreads();
        return;
    }
'''

SECOND_RADIAL_FIELDS = r'''
    alignas(16) Element phi_second[kRows * kFeatureLd];
    alignas(16) Element partial[kFeatureTile * kPanelLd];'''

RADIAL_SLICE_TYPE = r'''constexpr int kParameterSlice = 32;
constexpr int kParameterSliceWarpM = kParameterSlice / kParameterWarpRows;
using ProjectionSliceMma = WarpGemm<kParameterSliceWarpM, kParameterWarpN, ColumnMajor, RowMajor, 4, 4>;
static_assert(kFeatureTile < kK && kK <= 2 * kFeatureTile);

'''

SPLIT_BEGIN = r'''    const EdgeIndex first = EdgeIndex(split) * rows_per_split;
    if (first >= end) return;
'''

ASYNC_SECOND_RADIAL = r'''
                const bool second_valid = valid && (kK % kFeatureTile == 0 || k + kFeatureTile < kK);
                const Element* src_second = second_valid ? src + kFeatureTile : inputs.phi;
                cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Always>(
                    tile.phi_second + row * kFeatureLd + i % kFeatureTile, src_second, second_valid);'''

SCALAR_SECOND_RADIAL = r'''
            tile.phi_second[(i / kFeatureTile) * kFeatureLd + i % kFeatureTile] =
                (edge < end && k + kFeatureTile < kK)
                ? inputs.phi[int64_t(edge) * kK + k + kFeatureTile] : Element(0);'''

ACCUMULATE_SECOND_RADIAL = r'''
        #pragma unroll 1
        for (int slice = 0; slice < kFeatureTile; slice += kParameterSlice) {
            const int local_row = slice + (warp % kParameterWarpRows) * kParameterSliceWarpM;
            Element* saved = tile.partial + local_row * kPanelLd + projection_column;
            typename ProjectionSliceMma::FragmentC fragment;
            if (begin == first) {
                fragment.clear();
            } else {
                typename ProjectionSliceMma::IteratorC read({saved, RowMajor(kPanelLd)}, lane);
                read.load(fragment);
            }
            accumulate<kRows, ProjectionSliceMma>(fragment,
                tile.phi_second + local_row, kFeatureLd, tile.weight + projection_column, kPanelLd);
            store<ProjectionSliceMma>(fragment, saved, kPanelLd);
        }'''

PUBLISH_SECOND_RADIAL = r'''    for (int i = threadIdx.x; i < kFeatureTile * kPanelChannels; i += kThreads) {
        const int row = i / kPanelChannels, col = i % kPanelChannels;
        const ProjectionChunk chunk = projection_chunks[panel_index * 2 + col / kChannels];
        const int k = feature_base + kFeatureTile + row, column = col % kChannels;
        if (k < kK && column < chunk.count)
            atomicAdd(output + int64_t(k) * kWeights + chunk.offset
                + column * chunk.stride, tile.partial[row * kPanelLd + col]);
    }
'''

def parameter_header(config, paths, panels, span_cases, *, tile, reuse_angular):
    reuse_code = SHARED_ANGULAR_REUSE if reuse_angular else ""
    tile_width = (
        'constexpr int kFeatureTile = kK <= 16 ? 16 : (kK < 64 ? (1 + (kK - 1) / 32) * 32 : 64);'
        if tile == 64 else 'constexpr int kFeatureTile = kK <= 16 ? 16\n    : (kK < 128 ? (1 + (kK - 1) / 32) * 32 : 128);'
    )
    feature_blocks = ('constexpr int kFeatureBlocks = 1;' if tile > PARAMETER_FEATURE_TILE else
                      'constexpr int kFeatureBlocks = 1 + (kK - 1) / kFeatureTile;')
    return (
        f"{config}\n"
        rf'''constexpr int kThreads = 128;
constexpr int kRows = {PARAMETER_EDGE_ROWS};
constexpr int kChannels = {PARAMETER_COLUMNS};
constexpr int kPanelChannels = 64;
constexpr int kPanelLd = kPanelChannels + 4;
constexpr int kWarpRows = kRows / (kThreads / 32);
''' + tile_width + r'''
constexpr int kFeatureLd = kFeatureTile + 4;
''' + feature_blocks + r'''

using RowMajor = cutlass::layout::RowMajor;
using ColumnMajor = cutlass::layout::ColumnMajor;

template <int M, int N, class LayoutA, class LayoutB, int LaneM = 2,
          int LaneN = 4, int LaneK = 1>
using WarpGemm = cutlass::gemm::warp::MmaSimt<
    cutlass::gemm::GemmShape<M, N, 8>,
    Element, LayoutA, Element, LayoutB, Element, RowMajor,
    cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>,
        cutlass::gemm::GemmShape<LaneM, LaneN, LaneK>>>;

template <int K, class Mma>
__device__ __forceinline__ void accumulate(
    typename Mma::FragmentC& sum, Element* a, int ld_a, Element* b, int ld_b) {
    const int lane = threadIdx.x & 31;
    typename Mma::IteratorA read_a({a, typename Mma::LayoutA(ld_a)}, lane);
    typename Mma::IteratorB read_b({b, typename Mma::LayoutB(ld_b)}, lane);
    Mma mma;
    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        typename Mma::FragmentA frag_a;
        typename Mma::FragmentB frag_b;
        read_a.load(frag_a);
        read_b.load(frag_b);
        mma(sum, frag_a, frag_b, sum);
        ++read_a;
        ++read_b;
    }
}

template <class Mma>
__device__ __forceinline__ void store(
    const typename Mma::FragmentC& sum, Element* data, int ld) {
    typename Mma::IteratorC write({data, RowMajor(ld)}, threadIdx.x & 31);
    write.store(sum);
}

constexpr int kParameterWarpColumns = 2;
constexpr int kParameterWarpRows = (kThreads / 32) / kParameterWarpColumns;
constexpr int kParameterWarpM = kFeatureTile / kParameterWarpRows;
constexpr int kParameterWarpN = kPanelChannels / kParameterWarpColumns;
using ProjectionMma = WarpGemm<kParameterWarpM, kParameterWarpN, ColumnMajor, RowMajor,
    kParameterWarpM < 16 ? 2 : 4, kParameterWarpN < 32 ? 2 : 4>;
static_assert(ProjectionMma::InstructionShape::kM == 1 &&
              ProjectionMma::InstructionShape::kN == 1 &&
              ProjectionMma::InstructionShape::kK == 1, "IEEE SIMT GEMM required");

struct Inputs {
    const Element* x;
    const Element* y;
    const Element* phi;
    const Element* projection;
    const Element* g;
    const int32_t* src;
    const int32_t* dst;
    const EdgeIndex* source_edges;
};

struct InputGrads {
    Element* dx;
    Element* dy;
    Element* dphi;
};

'''
        f"{paths}\n"
        r'''
struct FeatureSpan { int channel, column, count; };
struct FeaturePanel { int kind, channel0, channel1, count0, count1; };
struct ProjectionChunk { int offset, stride, count; };
'''
        f"{panels}\n"
        r'''
template <class Path, class Tile>
__device__ __forceinline__ void consume_span(
    Tile& tile, const Inputs& inputs, FeatureSpan span) {
    const int lane = threadIdx.x & 31;
    const int row_begin = (threadIdx.x / 32) * kWarpRows;
    const int channel = span.channel + lane;
    const int column = span.column + lane;
''' + reuse_code + r'''    #pragma unroll 1
    for (int row = row_begin; row < row_begin + kWarpRows; ++row) {
        const EdgeIndex e = tile.edge[row];
        Element dw = 0;
        if (e >= 0 && lane < span.count)
            dw = Path::parameter_adjoint(inputs, e, tile.src[row], tile.dst[row], channel);
        if (lane < span.count) tile.weight[row * kPanelLd + column] = dw;
    }
}

template <class Tile>
__device__ __forceinline__ void consume_panel(
    Tile& tile, const Inputs& inputs, FeaturePanel panel) {
    switch (panel.kind) {
'''
        f"{span_cases}\n"
        r'''    }
}

'''
    )


def parameter_tile_source(tile, reuse_angular):
    paired = tile > PARAMETER_FEATURE_TILE
    extra_fields = SECOND_RADIAL_FIELDS if paired else ""
    angular_field = "\n    alignas(16) Element angular[2 * 16 * (kRows + 1)];" if reuse_angular else ""
    slice_type = RADIAL_SLICE_TYPE if paired else ""
    split_begin = SPLIT_BEGIN if paired else ""
    loop_begin = "first" if paired else "EdgeIndex(split) * rows_per_split"
    async_second = ASYNC_SECOND_RADIAL if paired else ""
    scalar_second = SCALAR_SECOND_RADIAL if paired else ""
    second_accumulate = ACCUMULATE_SECOND_RADIAL if paired else ""
    second_store = PUBLISH_SECOND_RADIAL if paired else ""
    return (
        r'''
struct ProjectionTile {
    EdgeIndex edge[kRows];
    int src[kRows];
    int dst[kRows];
    alignas(16) Element phi[kRows * kFeatureLd];''' + extra_fields + r'''
    alignas(16) Element weight[kRows * kPanelLd];''' + angular_field + r'''
};

''' + slice_type + r'''__device__ __forceinline__ void projection_tile_backward(
    ProjectionTile& tile, const Inputs& inputs, Element* output, Element* dbias,
    EdgeIndex edges, int panel_index, int splits, int split, int feature_base) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const int projection_row = (warp % kParameterWarpRows) * kParameterWarpM;
    const int projection_column = (warp / kParameterWarpRows) * kParameterWarpN;
    const FeaturePanel panel = feature_panels[panel_index];
    const EdgeIndex rows_per_split = ((edges - 1) / (splits * kRows) + 1) * kRows;
    const EdgeIndex end = min(edges, EdgeIndex(split + 1) * rows_per_split);
''' + split_begin + r'''    Element bias_sum = 0;
    typename ProjectionMma::FragmentC dprojection;
    dprojection.clear();
    const bool async_phi = sizeof(Element) == 4 && kK % 4 == 0
        && reinterpret_cast<uintptr_t>(inputs.phi) % 16 == 0;
    #pragma unroll 1
    for (EdgeIndex begin = ''' + loop_begin + r'''; begin < end; begin += kRows) {
        if (threadIdx.x < kRows) {
            const EdgeIndex position = begin + threadIdx.x;
            const EdgeIndex edge = position < end ? position : -1;
            tile.edge[threadIdx.x] = edge;
            tile.src[threadIdx.x] = edge >= 0 ? inputs.src[edge] : -1;
            tile.dst[threadIdx.x] = edge >= 0 ? inputs.dst[edge] : -1;
        }
        if (async_phi) {
            for (int i = threadIdx.x * 4; i < kRows * kFeatureTile; i += kThreads * 4) {
                const int row = i / kFeatureTile;
                const int k = feature_base + i % kFeatureTile;
                const EdgeIndex edge = begin + row;
                const bool valid = edge < end && k < kK;
                const Element* src = valid ? inputs.phi + int64_t(edge) * kK + k : inputs.phi;
                cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Always>(
                    tile.phi + row * kFeatureLd + i % kFeatureTile, src, valid);''' + async_second + r'''
            }
            cutlass::arch::cp_async_fence();
        } else for (int i = threadIdx.x; i < kRows * kFeatureTile; i += kThreads) {
            const EdgeIndex edge = begin + i / kFeatureTile;
            const int k = feature_base + i % kFeatureTile;
            tile.phi[(i / kFeatureTile) * kFeatureLd + i % kFeatureTile] =
                (edge < end && k < kK) ? inputs.phi[int64_t(edge) * kK + k] : Element(0);''' + scalar_second + r'''
        }
        __syncthreads();
        if constexpr (!kCompleteChunks) {
            for (int row = warp * kWarpRows; row < (warp + 1) * kWarpRows; ++row) {
                if (lane >= panel.count0) tile.weight[row * kPanelLd + lane] = 0;
                if (lane >= panel.count1) tile.weight[row * kPanelLd + kChannels + lane] = 0;
            }
        }
        consume_panel(tile, inputs, panel);
        if (async_phi) cutlass::arch::cp_async_wait<0>();
        __syncthreads();
        if constexpr (kNeedBias) {
            if (feature_base == 0 && threadIdx.x < kPanelChannels) {
                #pragma unroll
                for (int row = 0; row < kRows; ++row)
                    bias_sum += tile.weight[row * kPanelLd + threadIdx.x];
            }
        }
        accumulate<kRows, ProjectionMma>(dprojection,
            tile.phi + projection_row, kFeatureLd,
            tile.weight + projection_column, kPanelLd);''' + second_accumulate + r'''
        __syncthreads();
    }
    if constexpr (kNeedBias) {
        if (feature_base == 0 && threadIdx.x < kPanelChannels) {
            const ProjectionChunk chunk = projection_chunks[panel_index * 2 + threadIdx.x / kChannels];
            const int col = threadIdx.x % kChannels;
            if (col < chunk.count) atomicAdd(dbias + chunk.offset + col * chunk.stride, bias_sum);
        }
    }
    // Phi is dead. Publish one 32-column half at a time through its input storage.
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (warp / kParameterWarpRows == half)
            store<ProjectionMma>(dprojection, tile.phi + projection_row * kChannels, kChannels);
        __syncthreads();
        const ProjectionChunk chunk = projection_chunks[panel_index * 2 + half];
        for (int i = threadIdx.x; i < kFeatureTile * kChannels; i += kThreads) {
            const int k = feature_base + i / kChannels;
            const int column = i % kChannels;
            if (k < kK && column < chunk.count)
                atomicAdd(output + int64_t(k) * kWeights + chunk.offset
                    + column * chunk.stride, tile.phi[i]);
        }
        __syncthreads();
    }
''' + second_store + r'''}

'''
    )


def backward_cuda(parameters, receiver, *, parallel):
    stream_configure = """
    (void) derivative_stream(device, at::cuda::getCurrentCUDAStream(device));
""" if parallel else ""
    stream_setup = """
    auto& auxiliary = derivative_stream(x.get_device(), stream);
    C10_CUDA_CHECK(cudaEventRecord(auxiliary.ready, stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(auxiliary.stream, auxiliary.ready, 0));
    projection_stream = auxiliary.stream;
""" if parallel else ""
    stream_join = """
    C10_CUDA_CHECK(cudaEventRecord(auxiliary.done, projection_stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, auxiliary.done, 0));
""" if parallel else ""
    common, projection = parameters
    return (
        CUDA_HEADERS + (STREAM_SOURCE if parallel else "") + "\n\nnamespace {\n\n"
        + common + receiver + "\n" + projection + r'''__global__ __launch_bounds__(kThreads, 3)
void projection_backward(Inputs inputs, Element* output, Element* dbias, EdgeIndex edges, int splits) {
    extern __shared__ __align__(16) unsigned char shared[];
    ProjectionTile& tile = *reinterpret_cast<ProjectionTile*>(shared);
    projection_tile_backward(tile, inputs, output, dbias, edges, int(blockIdx.x),
        splits, int(blockIdx.y), int(blockIdx.z) * kFeatureTile);
}

}  // namespace

void configure(int device) {
    const c10::cuda::CUDAGuard guard(device);
    if constexpr (kNeedProjection)
        C10_CUDA_CHECK(cudaFuncSetAttribute(projection_backward,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ProjectionTile)));
'''
        f"{stream_configure}\n"
        r'''}

void backward(
    const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& phi,
    const torch::Tensor& projection, const torch::Tensor& grad_out,
    const torch::Tensor& src, const torch::Tensor& dst, const torch::Tensor& source_edges,
    const torch::Tensor& rowptr,
    const std::optional<torch::Tensor>& dx, const std::optional<torch::Tensor>& dy,
    const std::optional<torch::Tensor>& dphi, const std::optional<torch::Tensor>& dprojection,
    int splits, const std::optional<torch::Tensor>& dbias) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const EdgeIndex edges = y.size(0);
    const Inputs inputs{
        x.data_ptr<Element>(), y.data_ptr<Element>(), phi.data_ptr<Element>(),
        projection.data_ptr<Element>(), grad_out.data_ptr<Element>(),
        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), source_edges.data_ptr<EdgeIndex>()};
    const InputGrads grads{
        dx ? dx->data_ptr<Element>() : nullptr, dy ? dy->data_ptr<Element>() : nullptr,
        dphi ? dphi->data_ptr<Element>() : nullptr};
    cudaStream_t projection_stream = stream;
'''
        f"{stream_setup}\n"
        r'''    if constexpr (kNeedX || kNeedY || kNeedPhi)
        receiver_backward<<<dim3(x.size(0) * ReceiverTiles, (kK + 15) / 16), kThreads, 0, stream>>>(
            inputs, grads, rowptr.data_ptr<EdgeIndex>(), x.size(0));
    if (dprojection) {
        projection_backward<<<dim3(kPanels, splits, kFeatureBlocks),
            kThreads, sizeof(ProjectionTile), projection_stream>>>(
            inputs, dprojection->data_ptr<Element>(), dbias ? dbias->data_ptr<Element>() : nullptr, edges, splits);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
'''
        f"{stream_join}\n"
        r'''}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("backward", &backward);
    m.def("configure", &configure);
}
'''
    )


def pair_weight_chunks(specs):
    buckets = defaultdict(list)
    for path, spec in enumerate(specs):
        for channel in range(0, spec["channels"], 32):
            key = tuple(spec[name] for name in (
                "x_offset", "y_offset", "d1", "d2", "channels")) + (channel,)
            buckets[key].append((path, channel, min(32, spec["channels"] - channel)))
    pairs, leftovers = [], []
    for key in sorted(buckets):
        group = buckets[key]
        pairs.extend((group[i], group[i + 1]) for i in range(0, len(group) - 1, 2))
        if len(group) % 2:
            leftovers.append(group[-1])
    leftovers.sort(key=lambda chunk: specs[chunk[0]]["weight_offset"]
                   + chunk[1] * specs[chunk[0]].get("weight_stride", 1))
    pairs.extend((leftovers[i], leftovers[i + 1])
                 for i in range(0, len(leftovers) - 1, 2))
    if len(leftovers) % 2:
        pairs.append((leftovers[-1], None))
    return pairs


def make_receiver_source(specs):
    """Reuse P @ g per receiver and contract angular terms after the K sum."""
    cases, tiles = [], []
    for path, spec in enumerate(specs):
        d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
        u, v, w = (spec[key] for key in ("in_channels", "edge_channels", "out_channels"))
        tiles.extend(f"{{{path}, {pair}}}" for pair in range(0, u * v, 16))
        lines = [f"case {path}: {{",
                 "    for (int t = warp; t < 256; t += 4) {",
                 "        const int k = feature_base + t / 16, pair = pair_base + t % 16;"]
        lines += [f"        float h{o} = 0.f;" for o in range(d3)]
        lines += [f"        if (k < kK && pair < {u * v}) {{",
                  f"            for (int w = lane; w < {w}; w += 32) {{",
                  f"                const float value = __ldg(inputs.projection + Index(k) * kWeights + {spec['weight_offset']} + pair * {w} + w);"]
        lines += [f"                h{o} = fmaf(value, __ldg(inputs.g + Index(node) * kOut + {spec['out_offset']} + w * {d3} + {o}), h{o});" for o in range(d3)]
        lines += ["            }", "        }", "        #pragma unroll",
                  "        for (int delta = 16; delta > 0; delta >>= 1) {"]
        lines += [f"            h{o} += __shfl_down_sync(0xffffffffu, h{o}, delta);" for o in range(d3)]
        lines += ["        }"]
        lines += [f"        if (lane == 0) contracted[t * {d3} + {o}] = h{o};" for o in range(d3)]
        lines += ["    }", "    __syncthreads();",
                  "    const int t = threadIdx.x, local_pair = t % 16;",
                  "    const int k0 = feature_base + t / 16, k1 = k0 + 8;",
                  "    const int pair = pair_base + local_pair;",
                  f"    const int u = pair / {v}, v = pair % {v};",
                  f"    const bool valid_pair = pair < {u * v};",
                  "    const bool owner = warp == 0 && lane < 16 && valid_pair;"]
        for half in range(2):
            lines += [f"    const float h{half}_{o} = contracted[(t + {half * 128}) * {d3} + {o}];" for o in range(d3)]
        lines += ["    for (EdgeIndex edge = first_edge; edge < last_edge; ++edge) {",
                  "        const int source = __ldg(inputs.src + edge);",
                  f"        const Index xb = Index(source) * kX + {spec['x_offset']} + u * {d1};",
                  f"        const Index yb = Index(edge) * kY + {spec['y_offset']} + v * {d2};"]
        lines += [f"        const float x{i} = owner && (kNeedY || kNeedPhi) ? __ldg(inputs.x + xb + {i}) : 0.f;" for i in range(d1)]
        lines += [f"        const float y{j} = owner && (kNeedX || kNeedPhi) ? __ldg(inputs.y + yb + {j}) : 0.f;" for j in range(d2)]
        lines += ["        if constexpr (kNeedPhi) {", "            if (warp == 0) {"]
        lines += [f"                float z{o} = 0.f;" for o in range(d3)]
        lines += [f"                z{o} = fmaf({float_literal(c)} * x{i}, y{j}, z{o});" for i,j,o,c in spec["terms"]]
        lines += [f"                if (lane < 16) angular[{o} * 16 + local_pair] = z{o};" for o in range(d3)]
        lines += ["            }", "        }", "        if constexpr (kNeedX || kNeedY) {"]
        lines += [f"            const float phi{half} = valid_pair && k{half} < kK ? __ldg(inputs.phi + Index(edge) * kK + k{half}) : 0.f;" for half in range(2)]
        for o in range(d3):
            lines += [f"            float value{o} = fmaf(phi1, h1_{o}, phi0 * h0_{o});",
                      f"            value{o} += __shfl_down_sync(0xffffffffu, value{o}, 16);",
                      f"            if (lane < 16) partial[({o} * 4 + warp) * 16 + local_pair] = value{o};"]
        lines += ["        }", "        __syncthreads();",
                  "        if constexpr (kNeedX || kNeedY) {", "            if (warp == 0) {"]
        for o in range(d3):
            subtotal = " + ".join(f"partial[({o} * 4 + {part}) * 16 + local_pair]" for part in range(4))
            lines += [f"                const float weight{o} = lane < 16 ? {subtotal} : 0.f;"]
        lines += [f"                float a{i} = 0.f;" for i in range(d1)]
        lines += [f"                float b{j} = 0.f;" for j in range(d2)]
        for i,j,o,c in spec["terms"]:
            literal = float_literal(c)
            lines += [f"                if constexpr (kNeedX) a{i} = fmaf({literal} * weight{o}, y{j}, a{i});",
                      f"                if constexpr (kNeedY) b{j} = fmaf({literal} * weight{o}, x{i}, b{j});"]
        lines += ["                if constexpr (kNeedX) {"]
        for i in range(d1):
            if v > 1:
                lines += ["                    #pragma unroll", "                    for (int delta = 8; delta > 0; delta >>= 1) {",
                          f"                        const float other = __shfl_down_sync(0xffffffffu, a{i}, delta);",
                          "                        const int key = __shfl_down_sync(0xffffffffu, u, delta);",
                          f"                        if (lane + delta < 16 && key == u) a{i} += other;", "                    }",
                          f"                    const int previous{i} = __shfl_up_sync(0xffffffffu, u, 1);"]
            leader = f" && (lane == 0 || previous{i} != u)" if v > 1 else ""
            lines += [f"                    if (lane < 16 && valid_pair{leader}) atomicAdd(grads.dx + xb + {i}, a{i});"]
        lines += ["                }", "                if constexpr (kNeedY) {"]
        for j in range(d2):
            if v == 1:
                lines += ["                    #pragma unroll", "                    for (int delta = 8; delta > 0; delta >>= 1)",
                          f"                        b{j} += __shfl_down_sync(0xffffffffu, b{j}, delta);",
                          f"                    if (lane == 0) atomicAdd(grads.dy + yb + {j}, b{j});"]
            else:
                lines += [f"                    if (lane < 16 && valid_pair) atomicAdd(grads.dy + yb + {j}, b{j});"]
        lines += ["                }", "            }", "        }", "        if constexpr (kNeedPhi) {",
                  "            float value0 = 0.f, value1 = 0.f;"]
        for o in range(d3):
            lines += ["            {", f"                const float z = angular[{o} * 16 + local_pair];",
                      f"                value0 = fmaf(h0_{o}, z, value0);",
                      f"                value1 = fmaf(h1_{o}, z, value1);", "            }"]
        lines += ["            #pragma unroll", "            for (int delta = 8; delta > 0; delta >>= 1) {"]
        lines += [f"                value{half} += __shfl_down_sync(0xffffffffu, value{half}, delta);" for half in range(2)]
        lines += ["            }"]
        lines += [f"            if (lane % 16 == 0 && k{half} < kK) atomicAdd(grads.dphi + Index(edge) * kK + k{half}, value{half});" for half in range(2)]
        lines += ["        }", "        __syncthreads();", "    }", "    break;", "}"]
        cases.append('\n'.join(lines))
    return f"""
struct ReceiverTile {{ int path, pair; }};
__device__ const ReceiverTile receiver_tiles[] = {{ {', '.join(tiles)} }};
constexpr int ReceiverTiles = {len(tiles)};

__global__ __launch_bounds__(kThreads, 3)
void receiver_backward(Inputs inputs, InputGrads grads, const EdgeIndex* rowptr, int64_t nodes) {{
    __shared__ float contracted[256 * {max(spec['d3'] for spec in specs)}];
    __shared__ float partial[(kNeedX || kNeedY) ? 64 * {max(spec['d3'] for spec in specs)} : 1];
    __shared__ float angular[kNeedPhi ? 16 * {max(spec['d3'] for spec in specs)} : 1];
    const int64_t node = int64_t(blockIdx.x) / ReceiverTiles;
    const ReceiverTile tile = receiver_tiles[blockIdx.x % ReceiverTiles];
    if (node >= nodes) return;
    const EdgeIndex first_edge = rowptr[node], last_edge = rowptr[node + 1];
    if (first_edge == last_edge) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int feature_base = int(blockIdx.y) * 16, pair_base = tile.pair;
    switch (tile.path) {{
{indent(chr(10).join(cases), '    ')}
    }}
}}
"""


def parameter_source(op, radial_dim, needs, *, tile=128, reuse_angular=False, need_bias=False):
    path_defs = []
    span_cases = []
    specs = weight_specs(op.meta)
    for path, spec in enumerate(specs):
        path_defs.append(make_angular_path(path, spec, reuse_angular))
    # Pair matching inputs and retain their original projection columns.
    pairs = pair_weight_chunks(specs)
    consumer_kinds, panels, chunks = {}, [], []
    for first, second in pairs:
        path_pair = first[0], None if second is None else second[0]
        kind = consumer_kinds.setdefault(path_pair, len(consumer_kinds))
        channel1, count1 = (0, 0) if second is None else second[1:]
        panels.append(f"{{{kind}, {first[1]}, {channel1}, {first[2]}, {count1}}}")
        for chunk in (first, second):
            if chunk is None:
                chunks.append((0, 1, 0))
                continue
            path, channel, count = chunk
            spec = specs[path]
            stride = spec.get("weight_stride", 1)
            offset = spec["weight_offset"] + channel * stride
            chunks.append((offset, stride, count))
    for (first, second), kind in consumer_kinds.items():
        calls = (f"consume_span<Path{first}>(tile, inputs, "
                 "FeatureSpan{panel.channel0, 0, panel.count0});")
        if second is not None:
            calls += (f"\n                    consume_span<Path{second}>(tile, inputs, "
                      "FeatureSpan{panel.channel1, kChannels, panel.count1});")
        span_cases.append(f"""                case {kind}:
                    {calls}
                    break;""")
    chunk_rows = ", ".join(f"{{{offset}, {stride}, {count}}}" for offset, stride, count in chunks)
    panel_tables = (
        f"__device__ const ProjectionChunk projection_chunks[] = {{ {chunk_rows or '{0, 1, 0}'} }};\n"
        f"__device__ const FeaturePanel feature_panels[] = {{ {', '.join(panels) or '{0, 0, 0, 0, 0}'} }};\n"
    )
    config = f"""
using Element = float;
constexpr int kK = {radial_dim};
constexpr int kX = {op.meta['in1_dim']};
constexpr int kY = {op.meta['in2_dim']};
constexpr int kOut = {op.meta['out_dim']};
constexpr int kWeights = {op.meta['weight_numel']};
constexpr int kPanels = {len(pairs)};
constexpr bool kCompleteChunks = {str(all(count == 32 for _, _, count in chunks)).lower()};
constexpr bool kNeedX = {str(needs[0]).lower()};
constexpr bool kNeedY = {str(needs[1]).lower()};
constexpr bool kNeedPhi = {str(needs[2]).lower()};
constexpr bool kNeedProjection = {str(needs[3]).lower()};
constexpr bool kNeedBias = {str(need_bias).lower()};
"""
    common = parameter_header(
        config.strip(), "\n".join(path_defs), panel_tables, "\n".join(span_cases),
        tile=tile, reuse_angular=reuse_angular,
    )
    return common, parameter_tile_source(tile, reuse_angular)


def make_source(op, radial_dim, needs, *, tile, need_bias):
    return backward_cuda(
        parameter_source(op, radial_dim, needs, tile=tile, need_bias=need_bias),
        make_receiver_source(weight_specs(op.meta)),
        parallel=needs[3] and any(needs[:3]),
    )


def run(op, x, y, phi, projection, g, graph, *, needs=(True, True, True, True),
        combine_radial_tiles=False, bias_gradient=None):
    """Compute requested first gradients without storing projected edge weights."""
    if y.shape[0] == 0 or phi.shape[1] == 0:
        return tuple(torch.zeros_like(v) if need else None
                     for v, need in zip((x, y, phi, projection), needs))
    if not any(needs):
        return (None, None, None, None)

    radial_dim = phi.shape[1]
    rows_per_split = max(512, 8 * radial_dim)
    splits = min(32, (y.shape[0] + rows_per_split - 1) // rows_per_split)
    if needs[3]:
        # Two 32-column chunks retain the original panel-times-edge work per CTA.
        splits = min((y.shape[0] + 31) // 32, 2 * splits)
    tile = PARAMETER_FEATURE_TILE
    if combine_radial_tiles and pair_parameter_tiles(
        weight_specs(op.meta), radial_dim, tile, get_device_properties(x.device), splits=splits
    ):
        tile *= 2
    arch = get_cuda_arch(x.device)
    need_bias = bias_gradient is not None
    key = (radial_dim, arch, x.device, needs, tile, need_bias)
    cache = getattr(op, "uvwconv_weight_backward_kernels", None)
    if cache is None:
        cache = {}
        op.uvwconv_weight_backward_kernels = cache
    kernel = cache.get(key)
    if kernel is None:
        kernel = load_cuda_extension(
            "lunatp_uvwconv_weight_backward_projection_panels", make_source(op, radial_dim, needs, tile=tile, need_bias=need_bias),
            arch=arch, use_fast_math=False, index_bits=op.index_bits,
            minimal_headers=True,
        )
        kernel.configure(x.get_device())
        cache[key] = kernel

    dx = torch.zeros_like(x) if needs[0] else None
    dy = None
    if needs[1]:
        dy = torch.zeros_like(y)
    dphi = None
    if needs[2]:
        dphi = torch.zeros_like(phi)
    dprojection = torch.zeros_like(projection) if needs[3] else None
    kernel.backward(
        x, y, phi, projection, g, graph.src, graph.dst, graph.edge_ids_by_src, graph.dst_rowptr,
        dx, dy, dphi, dprojection, splits, bias_gradient,
    )
    return dx, dy, dphi, dprojection
