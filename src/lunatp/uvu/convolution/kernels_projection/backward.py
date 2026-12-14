"""Fuse edge gradients and reduce projection gradients on independent streams."""

from collections import defaultdict
from textwrap import indent

import torch

from ....utils.layout import build_signed_ij_classes
from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension, shared_memory_budget
from .....utils.precision import float_literal
from .....utils.streams import STREAM_SOURCE


def make_angular_path(path, spec):
    d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
    lines = [f"const Element* g = inputs.g + NodeOffset(dst) * kOut + {spec['out_offset']} + channel * {d3};"]
    lines += [f"const Element g{k} = g[{k}];" for k in range(d3)]
    # Contract g against y for dx/dW, and against x for dy.
    lines += [f"Element a{i} = 0;" for i in range(d1)]
    lines += [f"Element b{j} = 0;" for j in range(d2)]
    classes = build_signed_ij_classes(spec["terms"], spec_y_offset=0, y_name_base=0)
    for index, group in enumerate(classes):
        terms = [f"{float_literal(c)} * g{k}" for _, _, k, c in group.members[0].terms]
        lines += [f"const Element h{index} = {' + '.join(terms)};"]
        for member in group.members:
            i, j = member.i_idx, member.j_name
            sign = "+=" if member.relative_sign > 0 else "-="
            lines += [
                f"if constexpr (DX || DW) a{i} {sign} y[{j}] * h{index};",
                f"if constexpr (DY) b{j} {sign} x[{i}] * h{index};",
            ]
    lines += ["Element dw = 0;"]
    for i in range(d1):
        lines += [
            f"if constexpr (DX) dx[{i}] += weight * a{i};",
            f"if constexpr (DW) dw += x[{i}] * a{i};",
        ]
    for j in range(d2):
        lines += [f"if constexpr (DY) dy[{j}] += weight * b{j};"]
    lines += ["return dw;"]
    body = indent("\n".join(lines), "        ")
    return f"""
struct Path{path} {{
    static constexpr int Channels = {spec['channels']};
    static constexpr int XDim = {d1};
    static constexpr int YDim = {d2};
    static constexpr int XOffset = {spec['x_offset']};
    static constexpr int YOffset = {spec['y_offset']};
    static constexpr int WeightOffset = {spec['weight_offset']};
    static constexpr int WeightStride = {spec.get('weight_stride', 1)};

    template <bool DX, bool DY, bool DW>
    __device__ __forceinline__ static Element backward_loaded(
        const Inputs& inputs, int dst, int channel, Element weight,
        const Element* x, const Element* y,
        Element (&dx)[XDim], Element (&dy)[YDim]) {{
{body}
    }}

    template <bool DX, bool DY, bool DW>
    __device__ __forceinline__ static Element backward(
        const Inputs& inputs, EdgeIndex edge, int src, int dst, int channel,
        Element weight, Element (&dx)[XDim], Element (&dy)[YDim]) {{
        const Element* x = inputs.x + NodeOffset(src) * kX + XOffset + channel * XDim;
        const Element* y = inputs.y + Index(edge) * kY + YOffset;
        return backward_loaded<DX, DY, DW>(inputs, dst, channel, weight, x, y, dx, dy);
    }}
}};
"""


def backward_cuda(config, paths, panels, span_cases, *, parallel, split_input_adjoints, projection_in_edge):
    projection_member = "    Element* dp;\n" if projection_in_edge else ""
    projection_argument = ", dprojection->data_ptr<Element>()" if projection_in_edge else ""
    reduce_projection = r'''            for (int i = threadIdx.x; i < kK * kPanelChannels; i += kThreads) {
                const int k = i / kPanelChannels, col = i % kPanelChannels;
                const auto chunk = projection_chunks[2 * panel_index + col / kChannels];
                const int lane = col % kChannels;
                if (lane < chunk.count) {
                    Element sum = 0;
                    #pragma unroll
                    for (int row = 0; row < kRows; ++row)
                        sum = fmaf(tile.phi()[k * kRowsLd + row],
                                   tile.weight()[row * kPanelLd + col], sum);
                    atomicAdd(grads.dp + int64_t(k) * kWeights + chunk.offset + lane * chunk.stride, sum);
                }
            }
''' if projection_in_edge else ""
    merge_inputs = "false" if split_input_adjoints else "kFeatureBlocks == 1"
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
    return (
        r'''
#include <torch/extension.h>
#include <numeric>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/arch/memory_sm80.h>
#include <optional>

'''
        rf'''{STREAM_SOURCE if parallel else ""}
'''
        r'''
namespace {

'''
        f"{config}\n"
        r'''constexpr int kWarpThreads = 32;
constexpr int kWarpColumns = 2;
constexpr int kWarpRows = kThreads / (kWarpColumns * kWarpThreads);
constexpr int kPanelChannels = 2 * kChannels;
constexpr int kPanelLd = kPanelChannels + 4;
constexpr int kConsumerRows = kRows / (kThreads / kChannels);
constexpr int kMmaRows = kRows / kWarpRows;
constexpr int kRowsLd = kRows + 4;
constexpr int kFeatureTile = kK <= 16 ? 16
    : (kK < 128 ? (1 + (kK - 1) / 32) * 32 : 128);
constexpr int kProjectionTile = kFeatureTile > 64 ? 64 : kFeatureTile;
constexpr int kProjectionParts = (kFeatureTile + kProjectionTile - 1) / kProjectionTile;
constexpr int kHighFeatures = kProjectionParts == 2 ? kFeatureTile - kProjectionTile : kProjectionTile;
constexpr int kFeatureLd = kFeatureTile + 4;
constexpr int kFeatureBlocks = 1 + (kK - 1) / kFeatureTile;
constexpr int kFullPhi = kKeepPhi ? (1 + (kK - 1) / kProjectionTile) * kProjectionTile : kProjectionTile;
constexpr int kLowWeightFeatures = kFeatureTile == 16 ? kK : kProjectionTile;
constexpr bool kStageEdgeGrad = kY <= 64;
constexpr bool kSlicePhi = kFeatureBlocks == 2 && kK % 8 == 0;
constexpr bool kBiasInEdge = kNeedBias && !kNeedProjection && (kNeedX || kNeedY || kNeedPhi);
constexpr bool kBiasInParameters = kNeedBias && !kBiasInEdge;

using RowMajor = cutlass::layout::RowMajor;
using ColumnMajor = cutlass::layout::ColumnMajor;

template <int M, int N, class LayoutA, class LayoutB, int LaneM = 2,
          int LaneN = 4, int LaneK = 1>
using WarpGemm = cutlass::gemm::warp::MmaSimt<
    cutlass::gemm::GemmShape<M, N, 8>,
    Element, LayoutA, Element, LayoutB, Element, RowMajor,
    cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<(N < 8 ? 8 : 4), (N < 8 ? 4 : 8)>,
        cutlass::layout::RowMajorInterleaved<2>,
        cutlass::gemm::GemmShape<(N < 8 ? std::min(LaneM, M / 8) : LaneM), LaneN, LaneK>>>;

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

using WeightMma = WarpGemm<kMmaRows, kChannels, ColumnMajor, RowMajor, 4, std::max(1, kChannels / 8)>;
using LowFeatureMma = WarpGemm<kMmaRows, kProjectionTile / 2, RowMajor, ColumnMajor, 4, 1, 4>;
using HighFeatureMma = WarpGemm<kMmaRows, kHighFeatures / 2, RowMajor, ColumnMajor, 4, 1, 4>;
constexpr int kParameterWarpRows = kWarpRows;
constexpr int kParameterWarpM = kFeatureTile / kParameterWarpRows;
constexpr int kParameterWarpN = kPanelChannels / kWarpColumns;
constexpr int kParameterRowsPerLane = kParameterWarpM / (kParameterWarpN < 8 ? 8 : 4);
constexpr int kParameterLaneM = std::gcd(kParameterRowsPerLane, std::min(kParameterRowsPerLane, 4));
using ProjectionMma = WarpGemm<kParameterWarpM, kParameterWarpN, ColumnMajor, RowMajor,
    kParameterLaneM, std::max(1, kParameterWarpN / 8)>;
static_assert(WeightMma::InstructionShape::kM == 1 &&
              WeightMma::InstructionShape::kN == 1 &&
              WeightMma::InstructionShape::kK == 1, "IEEE SIMT GEMM required");

template <class Mma>
__device__ __forceinline__ typename Mma::FragmentB load_edge_projection(
    const Element* projection, int channel, int lane) {
    typename Mma::FragmentB fragment;
    #pragma unroll
    for (int k = 0; k < Mma::Shape::kN / 8; ++k) {
        const Element* ptr = projection + (((lane >> 1) & 7) + k * 8) * kPanelLd + channel;
        cutlass::Array<Element, 4> values;
        cutlass::arch::shared_load(values, ptr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) fragment[k * 4 + i] = values[i];
    }
    return fragment;
}

// Reuse the same angular adjoints when both radial panels are resident.
template <class Mma, class SecondMma = Mma>
__device__ __forceinline__ void accumulate_edge_features(
    typename Mma::FragmentC& sum, const Element* dw, const Element* projection,
    typename SecondMma::FragmentC* second_sum = nullptr, const Element* second_projection = nullptr) {
    const int lane = threadIdx.x & 31;
    Mma mma;
    #pragma unroll 1
    for (int q = 0; q < kPanelChannels; q += 4) {
        typename Mma::FragmentA a;
        #pragma unroll
        for (int row = 0; row < kMmaRows / 4; ++row) {
            const int mma_row = ((lane & 1) | ((lane >> 3) & 2)) * 4;
            const int local_row = mma_row + row % 4 + (row / 4) * 16;
            const Element* ptr = dw + local_row * kPanelLd + q;
            cutlass::Array<Element, 4> values;
            cutlass::arch::shared_load(values, ptr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[row * 4 + i] = values[i];
        }
        mma(sum, a, load_edge_projection<Mma>(projection, q, lane), sum);
        if (second_sum) {
            SecondMma second_mma;
            second_mma(*second_sum, a, load_edge_projection<SecondMma>(second_projection, q, lane),
                       *second_sum);
        }
    }
}

struct Inputs {
    const Element* x;
    const Element* y;
    const Element* phi;
    const Element* projection;
    const Element* g;
    const int32_t* src;
    const int32_t* dst;
    const EdgeIndex* source_edges;
    const Element* bias;
};

struct InputGrads {
    Element* dx;
    Element* dy;
    Element* dphi;
    Element* dbias;
'''
        f"{projection_member}"
        r'''};

'''
        f"{paths}\n"
        r'''
struct FeatureSpan { int channel, column, count; };
struct FeaturePanel { int kind, channel0, channel1, count0, count1; };
struct ProjectionChunk { int offset, stride, count; };
'''
        f"{panels}\n"
        r'''
template <class Path, bool UseBias>
__device__ __forceinline__ Element load_bias(const Inputs& inputs, int channel, int count) {
    if constexpr (UseBias) {
        if (threadIdx.x % kChannels < count)
            return inputs.bias[Path::WeightOffset + channel * Path::WeightStride];
    }
    return 0;
}

__device__ __forceinline__ void publish_bias(Element* dbias, int panel, const Element (&sum)[2]) {
    const int lane = threadIdx.x % kChannels;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        Element value = sum[half];
        // The subwarps own different edges but the same bias column.
        #pragma unroll
        for (int shift = 16; shift >= kChannels; shift >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, shift);
        const ProjectionChunk chunk = projection_chunks[panel * 2 + half];
        if ((threadIdx.x & 31) < kChannels && lane < chunk.count)
            atomicAdd(dbias + chunk.offset + lane * chunk.stride, value);
    }
}

template <bool W, bool DY, bool DPhi>
struct EdgeTile {
    static constexpr int PhiSize = W && !DPhi && (kSlicePhi || kKeepPhi)
        ? (kKeepPhi ? kFullPhi : kProjectionTile) * kRowsLd
        : (kFeatureTile * kRowsLd > kRows * kFeatureLd
            ? kFeatureTile * kRowsLd : kRows * kFeatureLd);
    static constexpr int ProjectionSize = (kKeepProjection && DPhi ? kFeatureTile : kProjectionTile) * kPanelLd;
    static constexpr int WeightSize = kRows * kPanelLd;
    static constexpr int ProjectionBase = W ? PhiSize : 0;
    // The projection tile dies before W is published unless it is reused for dphi.
    static constexpr int WeightBase = ProjectionBase + (DPhi ? ProjectionSize : 0);
    static constexpr int LiveSize = WeightBase + WeightSize > ProjectionBase + ProjectionSize
        ? WeightBase + WeightSize : ProjectionBase + ProjectionSize;
    // On dphi-only CTAs the epilogue reuses the now-dead projection and Q tiles.
    static constexpr int Size = PhiSize > LiveSize ? PhiSize : LiveSize;

    EdgeIndex edge[kRows];
    int src[kRows];
    int dst[kRows];
    alignas(16) Element storage[Size];
    Element dy[DY && kStageEdgeGrad ? kRows * kY : 1];

    __device__ __forceinline__ Element* phi() { return storage; }
    __device__ __forceinline__ Element* projection() { return storage + ProjectionBase; }
    __device__ __forceinline__ Element* weight() { return storage + WeightBase; }
};

template <int Rows = kProjectionTile, bool Wait = true, class Tile>
__device__ __forceinline__ void load_projection(
    Tile& tile, const Element* projection, int panel, int feature_base) {
    const int q = (threadIdx.x * 4) % kPanelChannels;
    const int first_k = (threadIdx.x * 4) / kPanelChannels;
    const ProjectionChunk chunk = projection_chunks[panel * 2 + q / kChannels];
    const int channel = q % kChannels;
    const int column = chunk.offset + channel * chunk.stride;
    if constexpr (kWeights % 4 == 0 && kVectorProjectionChunks) {
        if (reinterpret_cast<uintptr_t>(projection) % 16 == 0) {
            for (int k = first_k; k < Rows; k += kThreads * 4 / kPanelChannels) {
                const bool valid = feature_base + k < kK && channel < chunk.count;
                const Element* src = valid ? projection + int64_t(feature_base + k) * kWeights
                    + column : projection;
                cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Always>(
                    tile.projection() + k * kPanelLd + q, src, valid);
            }
            cutlass::arch::cp_async_fence();
            if constexpr (Wait) cutlass::arch::cp_async_wait<0>();
            return;
        }
    }
    for (int k = first_k; k < Rows; k += kThreads * 4 / kPanelChannels) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            tile.projection()[k * kPanelLd + q + i] =
                (feature_base + k < kK && channel + i < chunk.count)
                    ? projection[int64_t(feature_base + k) * kWeights
                        + column + i * chunk.stride]
                    : Element(0);
        }
    }
}

template <int Width = kFeatureTile, bool Striped = false>
__device__ __forceinline__ void load_phi(
    Element* tile, const Element* phi, const EdgeIndex* edge, int feature_base) {
    for (int i = threadIdx.x; i < kRows * Width; i += kThreads) {
        // Coalesce each eight-float strip and spread its transpose across shared banks.
        const int row = Striped ? i / 8 % kRows : i / Width;
        const int k = Striped ? i / (kRows * 8) * 8 + i % 8 : i % Width;
        const EdgeIndex e = edge[row];
        tile[k * kRowsLd + row] = (e >= 0 && feature_base + k < kK)
            ? phi[int64_t(e) * kK + feature_base + k] : Element(0);
    }
}

template <class Path, class Tile>
__device__ __forceinline__ void add_edge_gradient(
    Tile& tile, const InputGrads& grads, int row, EdgeIndex edge, int lane,
    const Element (&dy)[Path::YDim]) {
    #pragma unroll
    for (int j = 0; j < Path::YDim; ++j) {
        Element value = dy[j];
        #pragma unroll
        for (int d = kChannels / 2; d > 0; d >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, d, kChannels);
        if (lane == 0 && edge >= 0) {
            if constexpr (kStageEdgeGrad)
                tile.dy[row * kY + Path::YOffset + j] += value;
            else
                atomicAdd(grads.dy + Index(edge) * kY + Path::YOffset + j, value);
        }
    }
}

template <class Path, bool DX, bool DY, bool DW, bool DB, class Tile>
__device__ __forceinline__ void consume_span(
    Tile& tile, const Inputs& inputs, const InputGrads& grads, FeatureSpan span,
    Element& bias_sum) {
    const int lane = threadIdx.x % kChannels;
    const int row_begin = (threadIdx.x / kChannels) * kConsumerRows;
    const int channel = span.channel + lane;
    const int column = span.column + lane;
    const Element bias = load_bias<Path, kUseBias && (DX || DY)>(inputs, channel, span.count);
    Element dx[Path::XDim] = {};
    int owner = -1;
    #pragma unroll 1
    for (int row = row_begin; row < row_begin + kConsumerRows; ++row) {
        const EdgeIndex e = tile.edge[row];
        const int src = tile.src[row];
        if constexpr (DX) {
            if (owner != src) {
                if (owner >= 0 && lane < span.count) {
                    #pragma unroll
                    for (int i = 0; i < Path::XDim; ++i)
                        atomicAdd(grads.dx + NodeOffset(owner) * kX + Path::XOffset
                            + channel * Path::XDim + i, dx[i]);
                }
                #pragma unroll
                for (int i = 0; i < Path::XDim; ++i) dx[i] = 0;
                owner = src;
            }
        }
        Element dy[Path::YDim] = {};
        Element dw = 0;
        if (e >= 0 && lane < span.count) {
            Element w = 0;
            if constexpr (DX || DY) {
                w = tile.weight()[row * kPanelLd + column];
                if constexpr (kUseBias) w += bias;
            }
            dw = Path::template backward<DX, DY, DW || DB>(
                inputs, e, src, tile.dst[row], channel, w, dx, dy);
        }
        if constexpr (DY) add_edge_gradient<Path>(tile, grads, row, e, lane, dy);
        if constexpr (DW)
            if (lane < span.count) tile.weight()[row * kPanelLd + column] = dw;
        if constexpr (DB) bias_sum += dw;
    }
    if constexpr (DX) {
        if (owner >= 0 && lane < span.count) {
            #pragma unroll
            for (int i = 0; i < Path::XDim; ++i)
                atomicAdd(grads.dx + NodeOffset(owner) * kX + Path::XOffset
                    + channel * Path::XDim + i, dx[i]);
        }
    }
}

template <class First, class Second, bool DX, bool DY, bool DW, bool DB, class Tile>
__device__ __forceinline__ void consume_pair(
    Tile& tile, const Inputs& inputs, const InputGrads& grads, FeaturePanel panel,
    Element (&bias_sum)[2]) {
    static_assert(First::XOffset == Second::XOffset && First::XDim == Second::XDim);
    constexpr bool ShareEdgeFeatures = First::YOffset == Second::YOffset && First::YDim == Second::YDim;
    static_assert(First::Channels == Second::Channels);
    const int lane = threadIdx.x % kChannels;
    const int row_begin = (threadIdx.x / kChannels) * kConsumerRows;
    const int channel = panel.channel0 + lane;
    const Element bias0 = load_bias<First, kUseBias && (DX || DY)>(inputs, channel, panel.count0);
    const Element bias1 = load_bias<Second, kUseBias && (DX || DY)>(inputs, channel, panel.count0);
    Element dx[First::XDim] = {};
    int owner = -1;
    #pragma unroll 1
    for (int row = row_begin; row < row_begin + kConsumerRows; ++row) {
        const EdgeIndex e = tile.edge[row];
        const int src = tile.src[row];
        if constexpr (DX) {
            if (owner != src) {
                if (owner >= 0 && lane < panel.count0) {
                    #pragma unroll
                    for (int i = 0; i < First::XDim; ++i)
                        atomicAdd(grads.dx + NodeOffset(owner) * kX + First::XOffset
                            + channel * First::XDim + i, dx[i]);
                }
                #pragma unroll
                for (int i = 0; i < First::XDim; ++i) dx[i] = 0;
                owner = src;
            }
        }
        Element dy[First::YDim] = {}, dy_second[ShareEdgeFeatures ? 1 : Second::YDim] = {};
        Element h0 = 0, h1 = 0;
        if (e >= 0 && lane < panel.count0) {
            Element x[First::XDim], y[First::YDim];
            if constexpr (DY || DW || DB) {
                #pragma unroll
                for (int i = 0; i < First::XDim; ++i)
                    x[i] = inputs.x[NodeOffset(src) * kX + First::XOffset + channel * First::XDim + i];
            }
            if constexpr (DX || DW || DB) {
                #pragma unroll
                for (int j = 0; j < First::YDim; ++j)
                    y[j] = inputs.y[Index(e) * kY + First::YOffset + j];
            }
            Element w0 = 0, w1 = 0;
            if constexpr (DX || DY) {
                w0 = tile.weight()[row * kPanelLd + lane];
                w1 = tile.weight()[row * kPanelLd + kChannels + lane];
                if constexpr (kUseBias) {
                    w0 += bias0;
                    w1 += bias1;
                }
            }
            h0 = First::template backward_loaded<DX, DY, DW || DB>(
                inputs, tile.dst[row], channel, w0, x, y, dx, dy);
            if constexpr (ShareEdgeFeatures) {
                h1 = Second::template backward_loaded<DX, DY, DW || DB>(
                    inputs, tile.dst[row], channel, w1, x, y, dx, dy);
            } else {
                Element y_second[Second::YDim];
                if constexpr (DX || DW || DB) {
                    #pragma unroll
                    for (int j = 0; j < Second::YDim; ++j)
                        y_second[j] = inputs.y[Index(e) * kY + Second::YOffset + j];
                }
                h1 = Second::template backward_loaded<DX, DY, DW || DB>(
                    inputs, tile.dst[row], channel, w1, x, y_second, dx, dy_second);
            }
        }
        if constexpr (DY) {
            add_edge_gradient<First>(tile, grads, row, e, lane, dy);
            if constexpr (!ShareEdgeFeatures)
                add_edge_gradient<Second>(tile, grads, row, e, lane, dy_second);
        }
        if constexpr (DW) {
            if (lane < panel.count0) {
                tile.weight()[row * kPanelLd + lane] = h0;
                tile.weight()[row * kPanelLd + kChannels + lane] = h1;
            }
        }
        if constexpr (DB) {
            bias_sum[0] += h0;
            bias_sum[1] += h1;
        }
    }
    if constexpr (DX) {
        if (owner >= 0 && lane < panel.count0) {
            #pragma unroll
            for (int i = 0; i < First::XDim; ++i)
                atomicAdd(grads.dx + NodeOffset(owner) * kX + First::XOffset
                    + channel * First::XDim + i, dx[i]);
        }
    }
}

template <class First, class Second, bool DX, bool DY, bool DW, bool DB, class Tile>
__device__ __forceinline__ void consume_y_pair(
    Tile& tile, const Inputs& inputs, const InputGrads& grads, FeaturePanel panel,
    Element (&bias_sum)[2]) {
    static_assert(First::YOffset == Second::YOffset && First::YDim == Second::YDim);
    const int lane = threadIdx.x % kChannels;
    const int row_begin = (threadIdx.x / kChannels) * kConsumerRows;
    const int channel0 = panel.channel0 + lane;
    const int channel1 = panel.channel1 + lane;
    const Element bias0 = load_bias<First, kUseBias && (DX || DY)>(inputs, channel0, panel.count0);
    const Element bias1 = load_bias<Second, kUseBias && (DX || DY)>(inputs, channel1, panel.count1);
    Element dx0[First::XDim] = {}, dx1[Second::XDim] = {};
    int owner = -1;
    #pragma unroll 1
    for (int row = row_begin; row < row_begin + kConsumerRows; ++row) {
        const EdgeIndex e = tile.edge[row];
        const int src = tile.src[row];
        if constexpr (DX) {
            if (owner != src) {
                if (owner >= 0) {
                    if (lane < panel.count0) {
                        #pragma unroll
                        for (int i = 0; i < First::XDim; ++i)
                            atomicAdd(grads.dx + NodeOffset(owner) * kX + First::XOffset
                                + channel0 * First::XDim + i, dx0[i]);
                    }
                    if (lane < panel.count1) {
                        #pragma unroll
                        for (int i = 0; i < Second::XDim; ++i)
                            atomicAdd(grads.dx + NodeOffset(owner) * kX + Second::XOffset
                                + channel1 * Second::XDim + i, dx1[i]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < First::XDim; ++i) dx0[i] = 0;
                #pragma unroll
                for (int i = 0; i < Second::XDim; ++i) dx1[i] = 0;
                owner = src;
            }
        }
        Element dy[First::YDim] = {};
        Element y[First::YDim];
        Element h0 = 0, h1 = 0;
        if constexpr (DX || DW || DB) {
            if (e >= 0 && lane < max(panel.count0, panel.count1)) {
                #pragma unroll
                for (int j = 0; j < First::YDim; ++j)
                    y[j] = inputs.y[Index(e) * kY + First::YOffset + j];
            }
        }
        if (e >= 0 && lane < panel.count0) {
            Element x[First::XDim];
            if constexpr (DY || DW || DB) {
                #pragma unroll
                for (int i = 0; i < First::XDim; ++i)
                    x[i] = inputs.x[NodeOffset(src) * kX + First::XOffset
                        + channel0 * First::XDim + i];
            }
            Element w = 0;
            if constexpr (DX || DY) {
                w = tile.weight()[row * kPanelLd + lane];
                if constexpr (kUseBias) w += bias0;
            }
            h0 = First::template backward_loaded<DX, DY, DW || DB>(
                inputs, tile.dst[row], channel0, w, x, y, dx0, dy);
        }
        if (e >= 0 && lane < panel.count1) {
            Element x[Second::XDim];
            if constexpr (DY || DW || DB) {
                #pragma unroll
                for (int i = 0; i < Second::XDim; ++i)
                    x[i] = inputs.x[NodeOffset(src) * kX + Second::XOffset
                        + channel1 * Second::XDim + i];
            }
            Element w = 0;
            if constexpr (DX || DY) {
                w = tile.weight()[row * kPanelLd + kChannels + lane];
                if constexpr (kUseBias) w += bias1;
            }
            h1 = Second::template backward_loaded<DX, DY, DW || DB>(
                inputs, tile.dst[row], channel1, w, x, y, dx1, dy);
        }
        if constexpr (DY) add_edge_gradient<First>(tile, grads, row, e, lane, dy);
        if constexpr (DW) {
            if (lane < panel.count0) tile.weight()[row * kPanelLd + lane] = h0;
            if (lane < panel.count1) tile.weight()[row * kPanelLd + kChannels + lane] = h1;
        }
        if constexpr (DB) {
            bias_sum[0] += h0;
            bias_sum[1] += h1;
        }
    }
    if constexpr (DX) {
        if (owner >= 0) {
            if (lane < panel.count0) {
                #pragma unroll
                for (int i = 0; i < First::XDim; ++i)
                    atomicAdd(grads.dx + NodeOffset(owner) * kX + First::XOffset
                        + channel0 * First::XDim + i, dx0[i]);
            }
            if (lane < panel.count1) {
                #pragma unroll
                for (int i = 0; i < Second::XDim; ++i)
                    atomicAdd(grads.dx + NodeOffset(owner) * kX + Second::XOffset
                        + channel1 * Second::XDim + i, dx1[i]);
            }
        }
    }
}

template <bool DX, bool DY, bool DW, bool DB, class Tile>
__device__ __forceinline__ void consume_panel(
    Tile& tile, const Inputs& inputs, const InputGrads& grads,
    FeaturePanel panel, Element (&bias_sum)[2]) {
    switch (panel.kind) {
'''
        f"{span_cases}\n"
        r'''    }
}

template <bool DX, bool DY, bool DPhi>
__device__ __forceinline__ void backward_panels(
    EdgeTile<DX || DY, DY, DPhi>& tile, const Inputs& inputs,
    const InputGrads& grads, int feature_base,
    typename LowFeatureMma::FragmentC& dphi_low,
    typename HighFeatureMma::FragmentC& dphi_high) {
    const int row_begin = (threadIdx.x / kChannels) * kConsumerRows;
    const int warp = threadIdx.x / kWarpThreads;
    const int column = warp / kWarpRows;
    const int mma_row = (warp % kWarpRows) * kMmaRows;
    const int mma_column = column * kChannels;
    const int low_feature = column * (kProjectionTile / 2);
    const int high_feature = column * (kHighFeatures / 2);
    for (int panel_index = 0; panel_index < kPanels; ++panel_index) {
        if constexpr (DX || DY) {
            typename WeightMma::FragmentC weight;
            weight.clear();
            if constexpr (kKeepProjection && DPhi) {
                load_projection<kFeatureTile>(tile, inputs.projection, panel_index, feature_base);
                __syncthreads();
                accumulate<kFeatureTile, WeightMma>(weight, tile.phi() + mma_row, kRowsLd,
                    tile.projection() + mma_column, kPanelLd);
            } else if constexpr ((kSlicePhi || kKeepPhi) && !DPhi) {
                #pragma unroll 1
                for (int base = 0; base < kK; base += kProjectionTile) {
                    load_projection<kProjectionTile, false>(tile, inputs.projection, panel_index, base);
                    if constexpr (!kKeepPhi)
                        load_phi<kProjectionTile, true>(tile.phi(), inputs.phi, tile.edge, base);
                    cutlass::arch::cp_async_wait<0>();
                    __syncthreads();
                    const int phi_base = kKeepPhi ? base * kRowsLd : 0;
                    accumulate<kProjectionTile, WeightMma>(weight, tile.phi() + phi_base + mma_row, kRowsLd,
                        tile.projection() + mma_column, kPanelLd);
                    __syncthreads();
                }
            } else {
                #pragma unroll 1
                for (int part = 0; part < kFeatureBlocks; ++part) {
                    if constexpr (kFeatureBlocks > 1)
                        load_phi(tile.phi(), inputs.phi, tile.edge, part * kFeatureTile);
                    load_projection<kProjectionTile>(tile, inputs.projection, panel_index,
                        part * kFeatureTile);
                    __syncthreads();
                    accumulate<kLowWeightFeatures, WeightMma>(weight, tile.phi() + mma_row, kRowsLd,
                        tile.projection() + mma_column, kPanelLd);
                    __syncthreads();
                    if constexpr (kProjectionParts == 2) {
                        load_projection<kHighFeatures>(tile, inputs.projection, panel_index,
                            part * kFeatureTile + kProjectionTile);
                        __syncthreads();
                        accumulate<kHighFeatures, WeightMma>(weight,
                            tile.phi() + kProjectionTile * kRowsLd + mma_row, kRowsLd,
                            tile.projection() + mma_column, kPanelLd);
                        __syncthreads();
                    }
                }
            }
            store<WeightMma>(weight,
                tile.weight() + mma_row * kPanelLd + mma_column, kPanelLd);
            __syncthreads();
        }
        const FeaturePanel panel = feature_panels[panel_index];
        if constexpr (DPhi && !kCompleteChunks) {
            const int lane = threadIdx.x % kChannels;
            for (int row = row_begin; row < row_begin + kConsumerRows; ++row) {
                if (lane >= panel.count0) tile.weight()[row * kPanelLd + lane] = 0;
                if (lane >= panel.count1) tile.weight()[row * kPanelLd + kChannels + lane] = 0;
            }
        }
        constexpr bool Bias = kBiasInEdge && (kFeatureBlocks == 1 || DPhi || !kNeedPhi);
        Element bias_sum[2] = {};
        consume_panel<DX, DY, DPhi, Bias>(tile, inputs, grads, panel, bias_sum);
        if constexpr (Bias)
            if (!feature_base) publish_bias(grads.dbias, panel_index, bias_sum);
        if constexpr (DPhi) {
            __syncthreads();
'''
        f"{reduce_projection}"
        r'''            constexpr bool reuse_projection = (DX || DY) && kFeatureBlocks == 1;
            const Element* dw = tile.weight() + mma_row * kPanelLd;
            if constexpr (kProjectionParts == 2 && kKeepProjection && reuse_projection) {
                accumulate_edge_features<LowFeatureMma, HighFeatureMma>(
                    dphi_low, dw, tile.projection() + low_feature * kPanelLd,
                    &dphi_high, tile.projection() + (kProjectionTile + high_feature) * kPanelLd);
            } else {
                if constexpr (kProjectionParts == 2) {
                    if constexpr (!reuse_projection) {
                        load_projection<kHighFeatures>(tile, inputs.projection, panel_index,
                            feature_base + kProjectionTile);
                        __syncthreads();
                    }
                    accumulate_edge_features<HighFeatureMma>(dphi_high, dw,
                        tile.projection() + high_feature * kPanelLd);
                    __syncthreads();
                }
                if constexpr (!reuse_projection || kProjectionParts == 2) {
                    load_projection<kProjectionTile>(tile, inputs.projection, panel_index, feature_base);
                    __syncthreads();
                }
                accumulate_edge_features<LowFeatureMma>(dphi_low, dw,
                    tile.projection() + low_feature * kPanelLd);
            }
        }
        __syncthreads();
    }
}

template <bool DX, bool DY, bool DPhi>
__global__ __launch_bounds__(kThreads, kResidentBlocks)
void edge_backward(Inputs inputs, InputGrads grads, EdgeIndex edges) {
    extern __shared__ __align__(16) unsigned char shared[];
    using Tile = EdgeTile<DX || DY, DY, DPhi>;
    auto& tile = *reinterpret_cast<Tile*>(shared);
    const int feature_base = int(blockIdx.y) * kFeatureTile;
    if (threadIdx.x < kRows) {
        const EdgeIndex position = EdgeIndex(blockIdx.x) * kRows + threadIdx.x;
        EdgeIndex edge = -1;
        if (position < edges) edge = DX ? inputs.source_edges[position] : position;
        tile.edge[threadIdx.x] = edge;
        tile.src[threadIdx.x] = edge >= 0 ? inputs.src[edge] : -1;
        tile.dst[threadIdx.x] = edge >= 0 ? inputs.dst[edge] : -1;
    }
    if constexpr (DY && kStageEdgeGrad) {
        for (int i = threadIdx.x; i < kRows * kY; i += kThreads) tile.dy[i] = 0;
    }
    __syncthreads();
    if constexpr ((DX || DY) && kFeatureBlocks == 1)
        load_phi(tile.phi(), inputs.phi, tile.edge, 0);
    else if constexpr ((DX || DY) && kKeepPhi && !DPhi)
        load_phi<kFullPhi, true>(tile.phi(), inputs.phi, tile.edge, 0);
    typename LowFeatureMma::FragmentC dphi_low;
    typename HighFeatureMma::FragmentC dphi_high;
    if constexpr (DPhi) {
        dphi_low.clear();
        if constexpr (kProjectionParts == 2) dphi_high.clear();
    }
    backward_panels<DX, DY, DPhi>(tile, inputs, grads, feature_base, dphi_low, dphi_high);
    if constexpr (DPhi) {
        const int warp = threadIdx.x / kWarpThreads;
        const int row = (warp % kWarpRows) * kMmaRows;
        const int column = warp / kWarpRows;
        const int low_feature = column * (kProjectionTile / 2);
        store<LowFeatureMma>(dphi_low, tile.phi() + row * kFeatureLd + low_feature, kFeatureLd);
        if constexpr (kProjectionParts == 2) {
            const int high_feature = kProjectionTile + column * (kHighFeatures / 2);
            store<HighFeatureMma>(dphi_high, tile.phi() + row * kFeatureLd + high_feature, kFeatureLd);
        }
    }
    __syncthreads();
    if constexpr (DPhi) {
        for (int i = threadIdx.x; i < kRows * kFeatureTile; i += kThreads) {
            const int row = i / kFeatureTile;
            const int k = i % kFeatureTile;
            const EdgeIndex e = tile.edge[row];
            if (e >= 0 && feature_base + k < kK)
                grads.dphi[int64_t(e) * kK + feature_base + k] = tile.phi()[row * kFeatureLd + k];
        }
    }
    if constexpr (DY && kStageEdgeGrad) {
        for (int i = threadIdx.x; i < kRows * kY; i += kThreads) {
            const EdgeIndex e = tile.edge[i / kY];
            if (e >= 0) grads.dy[Index(e) * kY + i % kY] = tile.dy[i];
        }
    }
}

struct ProjectionTile {
    EdgeIndex edge[kRows];
    int src[kRows];
    int dst[kRows];
    alignas(16) Element phi_storage[kNeedProjection ? kRows * kFeatureLd : 1];
    alignas(16) Element weight_storage[kNeedProjection ? kRows * kPanelLd : 1];
    __device__ __forceinline__ Element* phi() { return phi_storage; }
    __device__ __forceinline__ Element* weight() { return weight_storage; }
};

__device__ __forceinline__ void projection_tile_backward(
    ProjectionTile& tile, const Inputs& inputs, Element* output, Element* dbias,
    EdgeIndex edges, int panel_index, int splits, int split, int feature_base) {
    const int lane = threadIdx.x % kChannels;
    const int warp = threadIdx.x / 32;
    const int consumer_row = (threadIdx.x / kChannels) * kConsumerRows;
    const int projection_row = (warp % kParameterWarpRows) * kParameterWarpM;
    const int projection_column = (warp / kParameterWarpRows) * kParameterWarpN;
    const FeaturePanel panel = feature_panels[panel_index];
    const InputGrads unused{};
    const EdgeIndex rows_per_split = ((edges - 1) / (splits * kRows) + 1) * kRows;
    const EdgeIndex end = min(edges, EdgeIndex(split + 1) * rows_per_split);
    typename ProjectionMma::FragmentC dprojection;
    if constexpr (kNeedProjection) dprojection.clear();
    Element bias_sum[2] = {};
    const bool async_phi = kK % 4 == 0
        && reinterpret_cast<uintptr_t>(inputs.phi) % 16 == 0;
    #pragma unroll 1
    for (EdgeIndex begin = EdgeIndex(split) * rows_per_split; begin < end; begin += kRows) {
        if (threadIdx.x < kRows) {
            const EdgeIndex position = begin + threadIdx.x;
            const EdgeIndex edge = position < end ? position : -1;
            tile.edge[threadIdx.x] = edge;
            tile.src[threadIdx.x] = edge >= 0 ? inputs.src[edge] : -1;
            tile.dst[threadIdx.x] = edge >= 0 ? inputs.dst[edge] : -1;
        }
        if constexpr (kNeedProjection) {
            if (async_phi) {
                for (int i = threadIdx.x * 4; i < kRows * kFeatureTile; i += kThreads * 4) {
                    const int row = i / kFeatureTile;
                    const int k = feature_base + i % kFeatureTile;
                    const EdgeIndex edge = begin + row;
                    const bool valid = edge < end && k < kK;
                    const Element* src = valid ? inputs.phi + int64_t(edge) * kK + k : inputs.phi;
                    cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Always>(
                        tile.phi() + row * kFeatureLd + i % kFeatureTile, src, valid);
                }
                cutlass::arch::cp_async_fence();
            } else for (int i = threadIdx.x; i < kRows * kFeatureTile; i += kThreads) {
                const EdgeIndex edge = begin + i / kFeatureTile;
                const int k = feature_base + i % kFeatureTile;
                tile.phi()[(i / kFeatureTile) * kFeatureLd + i % kFeatureTile] =
                    (edge < end && k < kK) ? inputs.phi[int64_t(edge) * kK + k] : Element(0);
            }
        }
        __syncthreads();
        if constexpr (kNeedProjection && !kCompleteChunks) {
            for (int row = consumer_row; row < consumer_row + kConsumerRows; ++row) {
                if (lane >= panel.count0) tile.weight()[row * kPanelLd + lane] = 0;
                if (lane >= panel.count1) tile.weight()[row * kPanelLd + kChannels + lane] = 0;
            }
        }
        consume_panel<false, false, kNeedProjection, kBiasInParameters>(
            tile, inputs, unused, panel, bias_sum);
        if constexpr (kNeedProjection) {
            if (async_phi) cutlass::arch::cp_async_wait<0>();
            __syncthreads();
            accumulate<kRows, ProjectionMma>(dprojection,
                tile.phi() + projection_row, kFeatureLd,
                tile.weight() + projection_column, kPanelLd);
        }
        __syncthreads();
    }
    if constexpr (kBiasInParameters)
        if (!feature_base) publish_bias(dbias, panel_index, bias_sum);
    // Phi is dead. Publish one channel chunk at a time through its input storage.
    if constexpr (kNeedProjection) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (warp / kParameterWarpRows == half)
                store<ProjectionMma>(dprojection, tile.phi() + projection_row * kChannels, kChannels);
            __syncthreads();
            const ProjectionChunk chunk = projection_chunks[panel_index * 2 + half];
            for (int i = threadIdx.x; i < kFeatureTile * kChannels; i += kThreads) {
                const int k = feature_base + i / kChannels;
                const int column = i % kChannels;
                if (k < kK && column < chunk.count)
                    atomicAdd(output + int64_t(k) * kWeights + chunk.offset
                        + column * chunk.stride, tile.phi()[i]);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kThreads, kResidentBlocks)
void projection_backward(Inputs inputs, Element* output, Element* dbias, EdgeIndex edges, int splits) {
    extern __shared__ __align__(16) unsigned char shared[];
    ProjectionTile& tile = *reinterpret_cast<ProjectionTile*>(shared);
    projection_tile_backward(tile, inputs, output, dbias, edges, int(blockIdx.x),
        splits, int(blockIdx.y), int(blockIdx.z) * kFeatureTile);
}

template <bool DX, bool DY, bool DPhi>
void configure_edge() {
    C10_CUDA_CHECK(cudaFuncSetAttribute(edge_backward<DX, DY, DPhi>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(EdgeTile<DX || DY, DY, DPhi>)));
}

}  // namespace

void configure(int device) {
    const c10::cuda::CUDAGuard guard(device);
    if constexpr (kNeedProjection || kBiasInParameters)
        C10_CUDA_CHECK(cudaFuncSetAttribute(projection_backward,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ProjectionTile)));
'''
        f'    if constexpr ({merge_inputs}) {{\n'
        r'''        if constexpr (kNeedX || kNeedY || kNeedPhi)
            configure_edge<kNeedX, kNeedY, kNeedPhi>();
    } else {
        if constexpr (kNeedX || kNeedY) configure_edge<kNeedX, kNeedY, false>();
        if constexpr (kNeedPhi) configure_edge<false, false, true>();
    }
'''
        f"{stream_configure}\n"
        r'''}

void backward(
    const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& phi,
    const torch::Tensor& projection, const torch::Tensor& grad_out,
    const torch::Tensor& src, const torch::Tensor& dst, const torch::Tensor& source_edges,
    const std::optional<torch::Tensor>& dx, const std::optional<torch::Tensor>& dy,
    const std::optional<torch::Tensor>& dphi, const std::optional<torch::Tensor>& dprojection,
    const std::optional<torch::Tensor>& bias, const std::optional<torch::Tensor>& dbias, int splits) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const EdgeIndex edges = y.size(0);
    const Inputs inputs{
        x.data_ptr<Element>(), y.data_ptr<Element>(), phi.data_ptr<Element>(),
        projection.data_ptr<Element>(), grad_out.data_ptr<Element>(),
        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), source_edges.data_ptr<EdgeIndex>(),
        bias ? bias->data_ptr<Element>() : nullptr};
    const InputGrads grads{
        dx ? dx->data_ptr<Element>() : nullptr, dy ? dy->data_ptr<Element>() : nullptr,
        dphi ? dphi->data_ptr<Element>() : nullptr, dbias ? dbias->data_ptr<Element>() : nullptr'''
        f"{projection_argument}"
        r'''};
    const int64_t edge_tiles = (int64_t(edges) + kRows - 1) / kRows;
    splits = int(std::min<int64_t>(splits, edge_tiles));
    cudaStream_t projection_stream = stream;
'''
        f"{stream_setup}\n"
        f'    if constexpr ({merge_inputs}) {{\n'
        r'''        if constexpr (kNeedX || kNeedY || kNeedPhi)
            edge_backward<kNeedX, kNeedY, kNeedPhi><<<dim3(edge_tiles), kThreads,
                sizeof(EdgeTile<kNeedX || kNeedY, kNeedY, kNeedPhi>), stream>>>(
                inputs, grads, edges);
    } else {
        if constexpr (kNeedX || kNeedY)
            edge_backward<kNeedX, kNeedY, false><<<dim3(edge_tiles), kThreads,
                sizeof(EdgeTile<true, kNeedY, false>), stream>>>(
                inputs, grads, edges);
        if constexpr (kNeedPhi)
            edge_backward<false, false, true><<<dim3(edge_tiles, kFeatureBlocks), kThreads,
                sizeof(EdgeTile<false, false, true>), stream>>>(
                inputs, grads, edges);
    }
    if constexpr (kNeedProjection || kBiasInParameters) {
        projection_backward<<<dim3(kPanels, splits, kNeedProjection ? kFeatureBlocks : 1),
            kThreads, sizeof(ProjectionTile), projection_stream>>>(
            inputs, dprojection ? dprojection->data_ptr<Element>() : nullptr,
            grads.dbias, edges, splits);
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


def pair_weight_chunks(specs, channel_chunk):
    buckets = defaultdict(list)
    for path, spec in enumerate(specs):
        for channel in range(0, spec["channels"], channel_chunk):
            key = tuple(spec[name] for name in (
                "x_offset", "y_offset", "d1", "d2", "channels")) + (channel,)
            buckets[key].append((path, channel, min(channel_chunk, spec["channels"] - channel)))
    pairs = []
    source_buckets = defaultdict(list)
    for key in sorted(buckets):
        group = buckets[key]
        pairs.extend((group[i], group[i + 1], True) for i in range(0, len(group) - 1, 2))
        if len(group) % 2:
            input_offset, _, input_dim, _, channels, channel = key
            source_buckets[input_offset, input_dim, channels, channel].append(group[-1])
    leftovers = []
    for key in sorted(source_buckets):
        group = source_buckets[key]
        pairs.extend((group[i], group[i + 1], True) for i in range(0, len(group) - 1, 2))
        if len(group) % 2:
            leftovers.append(group[-1])
    leftovers.sort(key=lambda chunk: specs[chunk[0]]["weight_offset"]
                   + chunk[1] * specs[chunk[0]].get("weight_stride", 1))
    pairs.extend((leftovers[i], leftovers[i + 1], False)
                 for i in range(0, len(leftovers) - 1, 2))
    if len(leftovers) % 2:
        pairs.append((leftovers[-1], None, False))
    return pairs


def edge_tile_rows(op, radial_dim, channels, needs, budget):
    if not budget or radial_dim * op.weight_numel < 128 or radial_dim > 128:
        return 32

    rows = 64
    features = 16 if radial_dim <= 16 else min(128, ((radial_dim + 31) // 32) * 32)
    panel_ld = 2 * channels + 4
    projection_tile = min(64, features)
    meta = (rows * (8 + op.index_bits // 8) + 15) // 16 * 16
    shared = 0
    if any(needs[:3]):
        phi = max(features * (rows + 4), rows * (features + 4))
        projection = projection_tile * panel_ld
        weight = rows * panel_ld
        base = phi if any(needs[:2]) else 0
        reuse_projection = needs[2] and radial_dim <= features
        weight_base = base + projection if reuse_projection else base
        dy = rows * op.in2_dim if needs[1] and op.in2_dim <= 64 else 1
        shared = meta + 4 * (max(phi, weight_base + weight, base + projection) + dy)
    if needs[3]:
        shared = max(shared, meta + 4 * rows * (features + 4 + panel_ld))
    return rows if (shared + 15) // 16 * 16 <= budget else 32


def make_source(op, radial_dim, needs, use_bias=False, *, row_budget=0, shared_budget=0,
                warp_size, allow_wide_rows=False, projection_in_edge=False):
    needs = (*needs, False) if len(needs) == 4 else needs
    path_defs = []
    span_cases = []
    for path, spec in enumerate(op.generated_specs):
        path_defs.append(make_angular_path(path, spec))
    # Compare the padded columns handled by the same projection tile.
    channel_chunk = 32
    pairs = pair_weight_chunks(op.generated_specs, channel_chunk)
    widths = (16, 8, 4) if radial_dim > 64 and op.max_channels <= 4 else (16, 8)
    for width in widths:
        compact = pair_weight_chunks(op.generated_specs, width)
        if 10 * width * len(compact) < 9 * channel_chunk * len(pairs):
            pairs, channel_chunk = compact, width
    # Use more warps for a larger row tile while preserving each warp's GEMM shape.
    prefer_wide_rows = allow_wide_rows and len(pairs) > 1
    narrow_angular_tile = (
        all(needs[:3]) and not needs[3] and op.in2_dim > warp_size // 2
        and all(spec["channels"] == op.max_channels for spec in op.generated_specs)
    )
    rows = 32
    if radial_dim <= 64 or (prefer_wide_rows and not narrow_angular_tile):
        rows = edge_tile_rows(op, radial_dim, channel_chunk, needs, row_budget)
    short_adjoint = (
        all(needs[:3]) and not needs[3] and radial_dim <= warp_size // 2
        and op.in2_dim <= warp_size // 4
        and all(max(spec["d1"], spec["d2"], spec["d3"]) <= warp_size // 8
                for spec in op.generated_specs)
    )
    wide_rows = rows > 32 and (prefer_wide_rows or short_adjoint)
    split_input_adjoints = False
    # Splitting keeps the large edge-gradient tile and radial adjoint out of the same CTA.
    if (rows == 32 and 64 < radial_dim <= 128 and op.in2_dim > warp_size
            and all(needs[:3]) and not needs[4]):
        rows = edge_tile_rows(op, radial_dim, channel_chunk, (*needs[:2], False, *needs[3:]), row_budget)
        split_input_adjoints = rows > 32
    # Keep both projection slabs live when they fit with enough resident CTAs.
    keep_projection = False
    if prefer_wide_rows and all(needs[:3]):
        width = (radial_dim + 31) // 32 * 32
        for tile_rows in (rows, 32) if rows != 32 else (32,):
            panel = 2 * channel_chunk + 4
            meta_bytes = tile_rows * (8 + op.index_bits // 8)
            values = width * (tile_rows + 4) + (width + tile_rows) * panel
            values += tile_rows * op.in2_dim if op.in2_dim <= 64 else 1
            budget = row_budget if tile_rows > 32 else shared_budget
            if (meta_bytes + 4 * values + 15) // 16 * 16 <= budget:
                keep_projection = True
                rows = tile_rows
                wide_rows = rows > 32
                split_input_adjoints = False
                break
    # Keep the edge radial tile across all path panels when it is resident-friendly.
    panel_ld = 2 * channel_chunk + 4
    projection_tile = 64
    radial_width = (radial_dim + projection_tile - 1) // projection_tile * projection_tile
    dy = rows * op.in2_dim if needs[1] and op.in2_dim <= 64 else 1
    meta = rows * (8 + op.index_bits // 8)
    cached_bytes = meta + 4 * (radial_width * (rows + 4)
                                 + max(projection_tile, rows) * panel_ld + dy)
    keep_phi = (radial_dim > 128 and any(needs[:2]) and len(pairs) > 1
                and (cached_bytes + 15) // 16 * 16 <= shared_budget)
    consumer_kinds, panels, chunks = {}, [], []
    for first, second, matched in pairs:
        path_pair = first[0], None if second is None else second[0], matched
        kind = consumer_kinds.setdefault(path_pair, len(consumer_kinds))
        channel1, count1 = (0, 0) if second is None else second[1:]
        panels.append(f"{{{kind}, {first[1]}, {channel1}, {first[2]}, {count1}}}")
        for chunk in (first, second):
            if chunk is None:
                chunks.append((0, 1, 0))
                continue
            path, channel, count = chunk
            spec = op.generated_specs[path]
            stride = spec.get("weight_stride", 1)
            offset = spec["weight_offset"] + channel * stride
            chunks.append((offset, stride, count))
    for (first, second, matched), kind in consumer_kinds.items():
        if matched:
            calls = f"consume_pair<Path{first}, Path{second}, DX, DY, DW, DB>(tile, inputs, grads, panel, bias_sum);"
        else:
            calls = (f"consume_span<Path{first}, DX, DY, DW, DB>(tile, inputs, grads, "
                     "FeatureSpan{panel.channel0, 0, panel.count0}, bias_sum[0]);")
            if second is not None:
                calls += (f"\n                    consume_span<Path{second}, DX, DY, DW, DB>(tile, inputs, grads, "
                          "FeatureSpan{panel.channel1, kChannels, panel.count1}, bias_sum[1]);")
            if (second is not None and all(
                    op.generated_specs[first][name] == op.generated_specs[second][name]
                    for name in ("y_offset", "d2"))):
                calls = (f"if constexpr (DY) {{\n"
                         f"                        consume_y_pair<Path{first}, Path{second}, DX, DY, DW, DB>(tile, inputs, grads, panel, bias_sum);\n"
                         "                    } else {\n"
                         f"                        {calls}\n"
                         "                    }")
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
constexpr int kRows = {rows};
constexpr int kThreads = {256 if wide_rows else 128};
constexpr int kResidentBlocks = {2 if wide_rows else 3};
constexpr int kChannels = {channel_chunk};
using NodeOffset = std::make_unsigned_t<Index>;
constexpr int kX = {op.in1_dim};
constexpr int kY = {op.in2_dim};
constexpr int kOut = {op.out_dim};
constexpr int kWeights = {op.weight_numel};
constexpr int kPanels = {len(pairs)};
constexpr bool kKeepPhi = {str(keep_phi).lower()};
constexpr bool kKeepProjection = {str(keep_projection).lower()};
constexpr bool kCompleteChunks = {str(all(count == channel_chunk for _, _, count in chunks)).lower()};
constexpr bool kVectorProjectionChunks = {str(all(stride == 1 and offset % 4 == 0 and count % 4 == 0 for offset, stride, count in chunks)).lower()};
constexpr bool kNeedX = {str(needs[0]).lower()};
constexpr bool kNeedY = {str(needs[1]).lower()};
constexpr bool kNeedPhi = {str(needs[2]).lower()};
constexpr bool kNeedProjection = {str(needs[3] and not projection_in_edge).lower()};
constexpr bool kNeedBias = {str(needs[4]).lower()};
constexpr bool kUseBias = {str(use_bias and any(needs[:2])).lower()};
"""
    parallel = needs[3] and any(needs[:3]) and not projection_in_edge
    return backward_cuda(
        config.strip(), "\n".join(path_defs),
        panel_tables, "\n".join(span_cases), parallel=parallel, split_input_adjoints=split_input_adjoints,
        projection_in_edge=projection_in_edge,
    )


def run(op, x, y, phi, projection, g, graph, *, needs=(True, True, True, True)):
    """Compute requested first gradients without storing projected edge weights."""
    return run_with_bias(op, x, y, phi, projection, g, graph, None, needs=(*needs, False))[:4]


def run_with_bias(op, x, y, phi, projection, g, graph, bias, *, needs=(True, True, True, True, True)):
    """Compute affine first gradients using the same projected-weight panels."""
    if y.shape[0] == 0 or phi.shape[1] == 0:
        return tuple(torch.zeros_like(v) if need else None
                     for v, need in zip((x, y, phi, projection, bias), needs))
    if not any(needs):
        return (None,) * 5

    radial_dim = phi.shape[1]
    arch = get_cuda_arch(x.device)
    use_bias = bias is not None and any(needs[:2])
    properties = get_device_properties(x.device)
    enough_edges = y.shape[0] >= 2 * 64 * properties.multi_processor_count
    shared_budget = shared_memory_budget(properties, 3)
    allow_wide_rows = (
        enough_edges and 64 < radial_dim <= 128
        and op.in2_dim <= properties.warp_size and all(needs[:3])
    )
    if allow_wide_rows:
        row_budget = shared_memory_budget(properties, 2)
    else:
        row_budget = shared_budget if enough_edges else 0
    projection_in_edge = (all(needs[:4]) and radial_dim * op.weight_numel <= 256
                          and radial_dim <= 4 and y.shape[0] <= 64 * properties.multi_processor_count)
    key = (radial_dim, arch, x.device, needs, use_bias, row_budget, shared_budget, projection_in_edge)
    cache = getattr(op, "uvuconv_weight_backward_kernels", None)
    if cache is None:
        cache = {}
        op.uvuconv_weight_backward_kernels = cache
    kernel = cache.get(key)
    if kernel is None:
        kernel = load_cuda_extension(
            "lunatp_uvuconv_weight_backward_projection_panels",
            make_source(op, radial_dim, needs, use_bias, row_budget=row_budget,
                        shared_budget=shared_budget, warp_size=properties.warp_size, allow_wide_rows=allow_wide_rows,
                        projection_in_edge=projection_in_edge),
            arch=arch, use_fast_math=False, index_bits=op.index_bits,
            minimal_headers=True, compact_native=op.index_bits == 32,
        )
        kernel.configure(x.get_device())
        cache[key] = kernel

    dx = torch.zeros_like(x) if needs[0] else None
    dy = None
    if needs[1]:
        dy = torch.zeros_like(y) if op.in2_dim > 64 else torch.empty_like(y)
    dphi = None
    if needs[2]:
        dphi = torch.empty_like(phi)
    dprojection = torch.zeros_like(projection) if needs[3] else None
    dbias = torch.zeros_like(bias) if needs[4] else None
    rows_per_split = max(512, 8 * radial_dim) if needs[3] else 512
    splits = min(32, (y.shape[0] + rows_per_split - 1) // rows_per_split)
    if needs[3]:
        # Each projection CTA reduces the two channel chunks in its panel.
        splits *= 2
    kernel.backward(
        x, y, phi, projection, g, graph.src, graph.dst, graph.edge_ids_by_src,
        dx, dy, dphi, dprojection, bias if use_bias else None, dbias, splits,
    )
    return dx, dy, dphi, dprojection, dbias
