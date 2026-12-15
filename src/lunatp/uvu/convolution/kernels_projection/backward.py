"""Fuse edge gradients and reduce projection gradients on independent streams."""

from collections import defaultdict
from textwrap import indent
from typing import NamedTuple

import torch

from ....utils.layout import build_signed_ij_classes
from ....utils.runtime import DERIVATIVE_STREAM_SOURCE
from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension, shared_memory_budget
from .....utils.precision import float_literal


def make_angular_path(path, spec):
    d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
    lines = [f"const Element* g = inputs.g + NodeOffset(dst) * kOut + {spec['out_offset']} + channel * {d3};"]
    lines.extend(f"const Element g{k} = g[{k}];" for k in range(d3))
    # Contract g against y for dx/dW, and against x for dy.
    for name, dim in (("a", d1), ("b", d2)):
        lines.extend(f"Element {name}{i} = 0;" for i in range(dim))
    classes = build_signed_ij_classes(spec["terms"], spec_y_offset=0, y_name_base=0)
    for index, group in enumerate(classes):
        terms = [f"{float_literal(c)} * g{k}" for _, _, k, c in group.members[0].terms]
        lines += [f"const Element h{index} = {' + '.join(terms)};"]
        for member in group.members:
            i, j = member.i_idx, member.j_name
            sign = "+=" if member.relative_sign > 0 else "-="
            lines += [
                f"a{i} {sign} y[{j}] * h{index};",
                f"b{j} {sign} x[{i}] * h{index};",
            ]
    lines.append("Element dw = 0;")
    for i in range(d1):
        lines.extend((f"dx[{i}] += weight * a{i};", f"dw += x[{i}] * a{i};"))
    lines.extend(f"dy[{j}] += weight * b{j};" for j in range(d2))
    lines.append("return dw;")
    body = indent("\n".join(lines), "        ")
    return f"""
struct Path{path} {{
    static constexpr int Channels = {spec['channels']};
    static constexpr bool Full = Channels % kChannels == 0;
    static constexpr int XDim = {d1}, YDim = {d2};
    static constexpr int XOffset = {spec['x_offset']}, YOffset = {spec['y_offset']};
    static constexpr int WeightOffset = {spec['weight_offset']}, WeightStride = {spec.get('weight_stride', 1)};

    __device__ __forceinline__ static Element backward(
        const Inputs& inputs, int dst, int channel, Element weight,
        const Element* x, const Element* y,
        Element* dx, Element* dy) {{
{body}
    }}
}};
"""


def backward_cuda(config, paths, panels, panel_cases, *, parallel):
    stream_configure = "    (void) derivative_stream(device, at::cuda::getCurrentCUDAStream(device));"
    stream_setup = """
    auto& auxiliary = derivative_stream(x.get_device(), stream);
    DerivativeFork fork(auxiliary, stream);
    projection_stream = auxiliary.stream;
""" if parallel else ""
    return (
        rf'''
#include <torch/extension.h>
#include <numeric>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/arch/memory_sm80.h>
#include <optional>

{DERIVATIVE_STREAM_SOURCE if parallel else ""}
namespace {{

{config}
'''
        r'''constexpr int kWarpThreads = 32;
constexpr int kWarpColumns = 2;
constexpr int kWarpRows = kThreads / (kWarpColumns * kWarpThreads);
constexpr int kPanelChannels = 2 * kChannels;
constexpr int kPanelLd = kPanelChannels + 4;
constexpr int kConsumerRows = kRows / (kThreads / kChannels);
constexpr int kMmaRows = kRows / kWarpRows;
constexpr int kRowsLd = kRows + 4;
constexpr int kFeatureTile = kK <= 16 ? 16 : std::min(kTileLimit, (kK + 31) / 32 * 32);
constexpr int kProjectionTile = std::min(kFeatureTile, kTileLimit / 2);
constexpr int kProjectionParts = (kFeatureTile + kProjectionTile - 1) / kProjectionTile;
constexpr int kHighFeatures = kProjectionParts == 2 ? kFeatureTile - kProjectionTile : kProjectionTile;
constexpr int kFeatureLd = kFeatureTile + 4;
constexpr int kFeatureBlocks = 1 + (kK - 1) / kFeatureTile;
constexpr int kWeightTile = std::min(kProjectionTile, kSlab);
constexpr int kFullPhi = (kK + kWeightTile - 1) / kWeightTile * kWeightTile;
constexpr int kWeightRows = kKeepProjection ? kFeatureTile : kProjectionTile;
constexpr int kLowWeightFeatures = kFeatureTile == 16 ? kK : kWeightRows;
constexpr bool kSplitProjection = kProjectionParts == 2 && !kKeepProjection;
static_assert(kSplitInputs || kFeatureBlocks == 1);
static_assert(!kKeepProjection || (!kSplitInputs && kNeedPhi && kProjectionParts == 2));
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

template <int K, class Mma, int Unroll = 4>
__device__ __forceinline__ void accumulate(
    typename Mma::FragmentC& sum, Element* a, int ld_a, Element* b, int ld_b, int count = K) {
    const int lane = threadIdx.x & 31;
    typename Mma::IteratorA read_a({a, typename Mma::LayoutA(ld_a)}, lane);
    typename Mma::IteratorB read_b({b, typename Mma::LayoutB(ld_b)}, lane);
    Mma mma;
    #pragma unroll Unroll
    for (int k = 0; k < count; ++k) {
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
constexpr int kParameterWarpM = kFeatureTile / kWarpRows;
constexpr int kParameterWarpN = kPanelChannels / kWarpColumns;
constexpr int kParameterRowsPerLane = kParameterWarpM / (kParameterWarpN < 8 ? 8 : 4);
constexpr int kParameterLaneM = std::gcd(kParameterRowsPerLane, std::min(kParameterRowsPerLane, 4));
using ProjectionMma = WarpGemm<kParameterWarpM, kParameterWarpN, ColumnMajor, RowMajor,
    kParameterLaneM, std::max(1, kParameterWarpN / 8)>;
static_assert(WeightMma::InstructionShape::kM == 1 &&
              WeightMma::InstructionShape::kN == 1 &&
              WeightMma::InstructionShape::kK == 1, "IEEE SIMT GEMM required");

// The dphi MMA reads four adjacent channels per lane from both operands.
template <class Fragment, int Group>
__device__ __forceinline__ Fragment load_fragment(const Element* src, int offset, int stride, int q) {
    Fragment fragment;
    #pragma unroll
    for (int i = 0; i < Fragment::kElements / 4; ++i) {
        const int row = offset + (i / Group) * stride + i % Group;
        cutlass::Array<Element, 4> values;
        cutlass::arch::shared_load(values, src + row * kPanelLd + q);
        #pragma unroll
        for (int j = 0; j < 4; ++j) fragment[4 * i + j] = values[j];
    }
    return fragment;
}

template <class Mma>
__device__ __forceinline__ void accumulate_edge_features(
    typename Mma::FragmentC& sum, const Element* dw, const Element* projection,
    typename HighFeatureMma::FragmentC* upper_sum = nullptr, const Element* upper = nullptr) {
    const int lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int q = 0; q < kPanelChannels; q += 4) {
        const int row = ((lane & 1) | ((lane >> 3) & 2)) * 4;
        auto a = load_fragment<typename Mma::FragmentA, 4>(dw, row, 16, q);
        const int column = (lane >> 1) & 7;
        auto b = load_fragment<typename Mma::FragmentB, 1>(projection, column, 8, q);
        Mma{}(sum, a, b, sum);
        if (upper) {
            auto high = load_fragment<HighFeatureMma::FragmentB, 1>(upper, column, 8, q);
            HighFeatureMma{}(*upper_sum, a, high, *upper_sum);
        }
    }
}

struct Inputs {
    const Element *x, *y, *phi, *projection, *g;
    const int32_t *src, *dst;
    const EdgeIndex* source_edges;
    const Element* bias;
};

struct InputGrads {
    Element *dx, *dy, *dphi, *dbias, *dp;
};

'''
        f"{paths}\n"
        r'''
struct FeaturePanel { int kind, channel0, channel1; };
struct ProjectionChunk { int offset, stride, count; };
'''
        f"{panels}\n"
        r'''
template <class Path, bool UseBias>
__device__ __forceinline__ Element load_bias(const Inputs& inputs, int channel, bool active) {
    if (UseBias && active)
        return inputs.bias[Path::WeightOffset + channel * Path::WeightStride];
    return 0;
}

template <bool Enabled>
__device__ __forceinline__ void publish_bias(
    Element* dbias, int panel, int feature_base, const Element (&sum)[2]) {
    if (!Enabled || feature_base != 0) return;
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

template <bool BySource, class Tile>
__device__ __forceinline__ void load_edges(Tile& tile, const Inputs& inputs, EdgeIndex begin, EdgeIndex end) {
    if (threadIdx.x < kRows) {
        const EdgeIndex pos = begin + threadIdx.x;
        EdgeIndex edge = -1;
        if (pos < end) edge = BySource ? inputs.source_edges[pos] : pos;
        tile.edge[threadIdx.x] = edge;
        tile.src[threadIdx.x] = edge >= 0 ? inputs.src[edge] : -1;
        tile.dst[threadIdx.x] = edge >= 0 ? inputs.dst[edge] : -1;
    }
}

struct EdgeRows {
    EdgeIndex edge[kRows];
    int src[kRows], dst[kRows];
};

template <bool W, bool DY, bool DPhi>
struct EdgeTile : EdgeRows {
    static constexpr int PhiSize = W && !DPhi && (kSlicePhi || kKeepPhi)
        ? (kKeepPhi ? kFullPhi : kProjectionTile) * kRowsLd
        : std::max(kFeatureTile * kRowsLd, kRows * kFeatureLd);
    static constexpr int ProjectionRows = W && !DPhi ? kStages * kWeightTile
        : kWeightRows;
    static constexpr int ProjectionBase = W ? PhiSize : 0;
    // dphi consumes the projection after W. Otherwise W overwrites it.
    static constexpr int WeightBase = ProjectionBase + (DPhi ? ProjectionRows * kPanelLd : 0);
    static constexpr int LiveRows = DPhi ? ProjectionRows + kRows : std::max(ProjectionRows, kRows);
    static constexpr int Size = std::max(PhiSize, ProjectionBase + LiveRows * kPanelLd);

    alignas(16) Element storage[Size];
    Element dy[DY && kStageEdgeGrad ? kRows * kY : 1];

    __device__ __forceinline__ Element* phi() { return storage; }
    __device__ __forceinline__ Element* projection() { return storage + ProjectionBase; }
    __device__ __forceinline__ Element* weight() { return storage + WeightBase; }
};

template <int Rows = kProjectionTile, bool Wait = true, class Tile>
__device__ __forceinline__ void load_projection(
    Tile& tile, const Element* projection, int panel, int feature_base, int stage = 0) {
    Element* dst = tile.projection() + stage * Rows * kPanelLd;
    const int q = (threadIdx.x * 4) % kPanelChannels;
    const int first_k = (threadIdx.x * 4) / kPanelChannels;
    const ProjectionChunk chunk = projection_chunks[panel * 2 + q / kChannels];
    const int channel = q % kChannels;
    const int column = chunk.offset + channel * chunk.stride;
    if (kWeights % 4 == 0 && kVectorProjectionChunks && reinterpret_cast<uintptr_t>(projection) % 16 == 0) {
        for (int k = first_k; k < Rows; k += kThreads * 4 / kPanelChannels) {
            const bool valid = feature_base + k < kK && channel < chunk.count;
            const Element* src = valid ? projection + int64_t(feature_base + k) * kWeights
                + column : projection;
            cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Always>(
                dst + k * kPanelLd + q, src, valid);
        }
        cutlass::arch::cp_async_fence();
        if constexpr (Wait) cutlass::arch::cp_async_wait<0>();
    } else {
        for (int k = first_k; k < Rows; k += kThreads * 4 / kPanelChannels) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[k * kPanelLd + q + i] =
                    (feature_base + k < kK && channel + i < chunk.count)
                        ? projection[int64_t(feature_base + k) * kWeights
                            + column + i * chunk.stride]
                        : Element(0);
            }
        }
    }
    if constexpr (Wait) __syncthreads();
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

template <class Path>
struct NodeGradient {
    Element dx[Path::XDim] = {};

    __device__ __forceinline__ void flush(Element* grad, int src, int channel, bool active) {
        if (src >= 0 && active) {
            #pragma unroll
            for (int i = 0; i < Path::XDim; ++i)
                atomicAdd(grad + NodeOffset(src) * kX + Path::XOffset
                    + channel * Path::XDim + i, dx[i]);
        }
        #pragma unroll
        for (int i = 0; i < Path::XDim; ++i) dx[i] = 0;
    }
};

template <int Dim>
struct Features {
    Element data[Dim];

    __device__ __forceinline__ void load(const Element* src) {
        #pragma unroll
        for (int i = 0; i < Dim; ++i) data[i] = src[i];
    }
};

template <bool Weighted, class Tile>
__device__ __forceinline__ Element load_weight(Tile& tile, int row, int column, Element bias) {
    if constexpr (!Weighted) return 0;
    const Element w = tile.weight()[row * kPanelLd + column];
    return kUseBias ? w + bias : w;
}

// A panel has one or two paths. Paths that share an input accumulate into
// the same register fragment before the warp reduction or global update.
template <bool DX, bool DY, bool DW, class First, class Next = void, bool ShareX = false, class Tile>
__device__ __forceinline__ void consume_paths(
    Tile& tile, const Inputs& inputs, const InputGrads& grads, FeaturePanel panel,
    Element* bias_sum) {
    constexpr bool Pair = !std::is_void_v<Next>;
    using Second = std::conditional_t<Pair, Next, First>;
    constexpr bool ShareY = First::YOffset == Second::YOffset && First::YDim == Second::YDim;
    const int lane = threadIdx.x % kChannels;
    const int begin = (threadIdx.x / kChannels) * kConsumerRows;
    const int c0 = panel.channel0 + lane, c1 = ShareX ? c0 : panel.channel1 + lane;
    const bool active0 = First::Full || c0 < First::Channels;
    const bool active1 = ShareX ? active0 : (Second::Full || c1 < Second::Channels);
    constexpr bool Bias = kUseBias && (DX || DY);
    const Element bias0 = load_bias<First, Bias>(inputs, c0, active0);
    const Element bias1 = load_bias<Second, Pair && Bias>(inputs, c1, active1);
    NodeGradient<First> node0;
    NodeGradient<Second> node1;
    auto flush = [&](int src) {
        node0.flush(grads.dx, src, c0, active0);
        if constexpr (Pair && !ShareX) node1.flush(grads.dx, src, c1, active1);
    };
    int owner = -1;
    #pragma unroll 1
    for (int row = begin; row < begin + kConsumerRows; ++row) {
        const EdgeIndex e = tile.edge[row];
        const int src = tile.src[row];
        if (DX && owner != src) {
            flush(owner);
            owner = src;
        }
        Element dy0[First::YDim] = {}, dy1[Second::YDim] = {};
        Element h0 = 0, h1 = 0;
        Features<First::XDim> x;
        Features<First::YDim> y;
        if (e >= 0 && (active0 || (Pair && ShareY && active1)))
            y.load(inputs.y + Index(e) * kY + First::YOffset);
        if (e >= 0 && active0) {
            x.load(inputs.x + NodeOffset(src) * kX + First::XOffset + c0 * First::XDim);
            const auto w = load_weight<DX || DY>(tile, row, lane, bias0);
            h0 = First::backward(inputs, tile.dst[row], c0, w, x.data, y.data, node0.dx, dy0);
        }
        if (Pair && e >= 0 && active1) {
            Features<Second::XDim> x1;
            Features<Second::YDim> y1;
            if constexpr (!ShareX)
                x1.load(inputs.x + NodeOffset(src) * kX + Second::XOffset + c1 * Second::XDim);
            if constexpr (!ShareY) y1.load(inputs.y + Index(e) * kY + Second::YOffset);
            const auto w = load_weight<DX || DY>(tile, row, kChannels + lane, bias1);
            h1 = Second::backward(inputs, tile.dst[row], c1, w, ShareX ? x.data : x1.data,
                ShareY ? y.data : y1.data, ShareX ? node0.dx : node1.dx, ShareY ? dy0 : dy1);
        }
        if constexpr (DY) {
            add_edge_gradient<First>(tile, grads, row, e, lane, dy0);
            if constexpr (Pair && !ShareY) add_edge_gradient<Second>(tile, grads, row, e, lane, dy1);
        }
        if constexpr (DW) {
            tile.weight()[row * kPanelLd + lane] = h0;
            tile.weight()[row * kPanelLd + kChannels + lane] = h1;
        }
        bias_sum[0] += h0;
        bias_sum[1] += h1;
    }
    if constexpr (DX) flush(owner);
}

template <bool DX, bool DY, bool DW, class Tile>
__device__ __forceinline__ void consume_panel(
    Tile& tile, const Inputs& inputs, const InputGrads& grads,
    FeaturePanel panel, Element (&bias_sum)[2]) {
    switch (panel.kind) {
'''
        f"{panel_cases}\n"
        r'''    }
}

template <class Tile>
__device__ __forceinline__ void reduce_projection(Tile& tile, Element* dp, int panel_index) {
    for (int i = threadIdx.x; i < kK * kPanelChannels; i += kThreads) {
        const int k = i / kPanelChannels, col = i % kPanelChannels;
        const auto chunk = projection_chunks[2 * panel_index + col / kChannels];
        const int lane = col % kChannels;
        if (lane < chunk.count) {
            Element sum = 0;
            #pragma unroll
            for (int row = 0; row < kRows; ++row)
                sum = fmaf(tile.phi()[k * kRowsLd + row],
                           tile.weight()[row * kPanelLd + col], sum);
            atomicAdd(dp + int64_t(k) * kWeights + chunk.offset + lane * chunk.stride, sum);
        }
    }
}

template <class Tile>
__device__ __forceinline__ void stream_weights(
    WeightMma::FragmentC& weight, Tile& tile, const Inputs& inputs,
    int panel_index, int mma_row, int mma_column) {
    // Reuse resident phi across panels or stage one strip alongside the projection.
    if constexpr (kStages == 2)
        load_projection<kWeightTile, false>(tile, inputs.projection, panel_index, 0);
    #pragma unroll 1
    for (int base = 0; base < kK; base += kWeightTile) {
        const int stage = (base / kWeightTile) % kStages;
        const int next = base + (kStages - 1) * kWeightTile;
        if (next < kK)
            load_projection<kWeightTile, false>(tile, inputs.projection, panel_index,
                                                next, (stage + 1) % kStages);
        if constexpr (!kKeepPhi)
            load_phi<kWeightTile, true>(tile.phi(), inputs.phi, tile.edge, base);
        if (kStages == 2 && next < kK) cutlass::arch::cp_async_wait<1>();
        else cutlass::arch::cp_async_wait<0>();
        __syncthreads();
        const int phi_base = kKeepPhi ? base * kRowsLd : 0;
        constexpr int Step = kStages * 16;
        constexpr int Width = (kK + Step - 1) / Step * Step;
        const int count = Width % kWeightTile ? min(kWeightTile, Width - base) : kWeightTile;
        accumulate<kWeightTile, WeightMma, Step>(weight,
            tile.phi() + phi_base + mma_row, kRowsLd,
            tile.projection() + stage * kWeightTile * kPanelLd + mma_column, kPanelLd, count);
        __syncthreads();
    }
}

template <int Rows, int Count = Rows, class Tile>
__device__ __forceinline__ void project_slab(
    WeightMma::FragmentC& weight, Tile& tile, const Element* projection, int panel,
    int base, int row, int column) {
    load_projection<Rows>(tile, projection, panel, base);
    accumulate<Count, WeightMma>(weight, tile.phi() + row, kRowsLd, tile.projection() + column, kPanelLd);
    if constexpr (!kKeepProjection) __syncthreads();
}

template <bool DX, bool DY, bool DPhi>
__device__ __forceinline__ void backward_panels(
    EdgeTile<DX || DY, DY, DPhi>& tile, const Inputs& inputs,
    const InputGrads& grads, int feature_base,
    typename LowFeatureMma::FragmentC& dphi_low,
    typename HighFeatureMma::FragmentC& dphi_high) {
    constexpr bool Weighted = DX || DY;
    const int warp = threadIdx.x / kWarpThreads;
    const int column = warp / kWarpRows;
    const int mma_row = (warp % kWarpRows) * kMmaRows;
    const int mma_column = column * kChannels;
    const int low_feature = column * (kProjectionTile / 2);
    const int high_feature = column * (kHighFeatures / 2);
    for (int panel_index = 0; panel_index < kPanels; ++panel_index) {
        if constexpr (Weighted) {
            typename WeightMma::FragmentC weight;
            weight.clear();
            if constexpr (kSlicePhi || kKeepPhi) {
                stream_weights(weight, tile, inputs, panel_index, mma_row, mma_column);
            } else {
                #pragma unroll 1
                for (int part = 0; part < kFeatureBlocks; ++part) {
                    const int base = kKeepProjection ? feature_base : part * kFeatureTile;
                    if constexpr (kFeatureBlocks > 1) load_phi(tile.phi(), inputs.phi, tile.edge, base);
                    project_slab<kWeightRows, kLowWeightFeatures>(weight, tile, inputs.projection,
                        panel_index, base, mma_row, mma_column);
                    if constexpr (kSplitProjection)
                        project_slab<kHighFeatures>(weight, tile, inputs.projection, panel_index,
                            base + kProjectionTile, mma_row + kProjectionTile * kRowsLd, mma_column);
                }
            }
            store<WeightMma>(weight,
                tile.weight() + mma_row * kPanelLd + mma_column, kPanelLd);
            __syncthreads();
        }
        const FeaturePanel panel = feature_panels[panel_index];
        constexpr bool Bias = kBiasInEdge && (DPhi || !kNeedPhi);
        Element bias_sum[2] = {};
        consume_panel<DX, DY, DPhi>(tile, inputs, grads, panel, bias_sum);
        publish_bias<Bias>(grads.dbias, panel_index, feature_base, bias_sum);
        if constexpr (DPhi) {
            __syncthreads();
            if constexpr (kInlineProjection) reduce_projection(tile, grads.dp, panel_index);
            const Element* dw = tile.weight() + mma_row * kPanelLd;
            // If W left the upper half in shared memory, consume it before reloading the lower half.
            if constexpr (kSplitProjection) {
                if constexpr (!Weighted)
                    load_projection<kHighFeatures>(tile, inputs.projection, panel_index,
                        feature_base + kProjectionTile);
                accumulate_edge_features<HighFeatureMma>(dphi_high, dw,
                    tile.projection() + high_feature * kPanelLd);
                __syncthreads();
            }
            if constexpr (!Weighted || kSplitProjection)
                load_projection<kProjectionTile>(tile, inputs.projection, panel_index, feature_base);
            const Element* upper = kKeepProjection
                ? tile.projection() + (kProjectionTile + high_feature) * kPanelLd : nullptr;
            accumulate_edge_features<LowFeatureMma>(
                dphi_low, dw, tile.projection() + low_feature * kPanelLd, &dphi_high, upper);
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
    load_edges<DX>(tile, inputs, EdgeIndex(blockIdx.x) * kRows, edges);
    if constexpr (DY && kStageEdgeGrad) {
        for (int i = threadIdx.x; i < kRows * kY; i += kThreads) tile.dy[i] = 0;
    }
    __syncthreads();
    if constexpr ((DX || DY) && (kKeepPhi || kFeatureBlocks == 1))
        load_phi<kKeepPhi ? kFullPhi : kFeatureTile, kKeepPhi>(tile.phi(), inputs.phi, tile.edge, 0);
    typename LowFeatureMma::FragmentC dphi_low;
    typename HighFeatureMma::FragmentC dphi_high;
    dphi_low.clear();
    dphi_high.clear();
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
        __syncthreads();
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

struct ProjectionTile : EdgeRows {
    alignas(16) Element phi_storage[kNeedProjection ? kRows * kFeatureLd : 1];
    alignas(16) Element weight_storage[kNeedProjection ? kRows * kPanelLd : 1];
    __device__ __forceinline__ Element* phi() { return phi_storage; }
    __device__ __forceinline__ Element* weight() { return weight_storage; }
};

__global__ __launch_bounds__(kThreads, kResidentBlocks)
void projection_backward(Inputs inputs, Element* output, Element* dbias, EdgeIndex edges, int splits) {
    extern __shared__ __align__(16) unsigned char shared[];
    auto& tile = *reinterpret_cast<ProjectionTile*>(shared);
    const int panel_index = int(blockIdx.x), split = int(blockIdx.y);
    const int feature_base = int(blockIdx.z) * kFeatureTile;
    const int warp = threadIdx.x / kWarpThreads;
    const int projection_row = (warp % kWarpRows) * kParameterWarpM;
    const int projection_column = (warp / kWarpRows) * kParameterWarpN;
    const FeaturePanel panel = feature_panels[panel_index];
    const InputGrads unused{};
    const EdgeIndex rows_per_split = ((edges - 1) / (splits * kRows) + 1) * kRows;
    const EdgeIndex end = min(edges, EdgeIndex(split + 1) * rows_per_split);
    typename ProjectionMma::FragmentC dprojection;
    dprojection.clear();
    Element bias_sum[2] = {};
    const bool async_phi = kK % 4 == 0
        && reinterpret_cast<uintptr_t>(inputs.phi) % 16 == 0;
    #pragma unroll 1
    for (EdgeIndex begin = EdgeIndex(split) * rows_per_split; begin < end; begin += kRows) {
        load_edges<false>(tile, inputs, begin, end);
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
        consume_panel<false, false, kNeedProjection>(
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
    publish_bias<kBiasInParameters>(dbias, panel_index, feature_base, bias_sum);
    // Phi is dead. Publish one channel chunk at a time through its input storage.
    if constexpr (kNeedProjection) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (warp / kWarpRows == half)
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

template <bool DX, bool DY, bool DPhi>
struct EdgePass {
    static constexpr bool Active = DX || DY || DPhi;
    static constexpr int SharedBytes = sizeof(EdgeTile<DX || DY, DY, DPhi>);

    static void configure() {
        if constexpr (Active)
            C10_CUDA_CHECK(cudaFuncSetAttribute(edge_backward<DX, DY, DPhi>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes));
    }

    static void launch(const Inputs& inputs, const InputGrads& grads, EdgeIndex edges,
                       int64_t edge_tiles, cudaStream_t stream) {
        if constexpr (Active) {
            const dim3 grid(edge_tiles, DPhi ? kFeatureBlocks : 1);
            edge_backward<DX, DY, DPhi><<<grid, kThreads, SharedBytes, stream>>>(inputs, grads, edges);
        }
    }
};

using InputPass = EdgePass<kNeedX, kNeedY, kNeedPhi && !kSplitInputs>;
using RadialPass = EdgePass<false, false, kNeedPhi && kSplitInputs>;

}  // namespace

void configure(int device) {
    const c10::cuda::CUDAGuard guard(device);
    if constexpr (kNeedProjection || kBiasInParameters)
        C10_CUDA_CHECK(cudaFuncSetAttribute(projection_backward,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ProjectionTile)));
    InputPass::configure();
    RadialPass::configure();
'''
        f"{stream_configure if parallel else ''}\n"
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
        dphi ? dphi->data_ptr<Element>() : nullptr, dbias ? dbias->data_ptr<Element>() : nullptr,
        dprojection ? dprojection->data_ptr<Element>() : nullptr};
    const int64_t edge_tiles = (int64_t(edges) + kRows - 1) / kRows;
    splits = int(std::min<int64_t>(splits, edge_tiles));
    cudaStream_t projection_stream = stream;
'''
        f"{stream_setup}\n"
        r'''    InputPass::launch(inputs, grads, edges, edge_tiles, stream);
    RadialPass::launch(inputs, grads, edges, edge_tiles, stream);
    if constexpr (kNeedProjection || kBiasInParameters) {
        projection_backward<<<dim3(kPanels, splits, kNeedProjection ? kFeatureBlocks : 1),
            kThreads, sizeof(ProjectionTile), projection_stream>>>(
            inputs, grads.dp, grads.dbias, edges, splits);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
'''
        f"{'    fork.join();' if parallel else ''}\n"
        r'''}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("backward", &backward);
    m.def("configure", &configure);
}
'''
    )


def pair_weight_chunks(specs, width):
    remaining = []
    for path, spec in enumerate(specs):
        stride = spec.get("weight_stride", 1)
        for channel in range(0, spec["channels"], width):
            count = min(width, spec["channels"] - channel)
            offset = spec["weight_offset"] + channel * stride
            remaining.append((path, channel, (offset, stride, count)))

    # Pair paths sharing both inputs first, then those sharing only the source.
    pairs = []
    for fields in (("x_offset", "y_offset", "d1", "d2", "channels"), ("x_offset", "d1", "channels")):
        groups = defaultdict(list)
        for chunk in remaining:
            path, channel, _ = chunk
            key = (*(specs[path][name] for name in fields), channel)
            groups[key].append(chunk)
        remaining = []
        for _, group in sorted(groups.items()):
            pairs.extend((a, b, True) for a, b in zip(group[::2], group[1::2]))
            if len(group) % 2:
                remaining.append(group[-1])
    remaining.sort(key=lambda chunk: chunk[2][0])
    if len(remaining) % 2:
        remaining.append((None, 0, (0, 1, 0)))
    pairs.extend((a, b, False) for a, b in zip(remaining[::2], remaining[1::2]))
    return pairs


class BackwardTile(NamedTuple):
    rows: int = 32
    threads: int = 128
    split: bool = False
    keep_projection: bool = False
    keep_phi: bool = False
    stages: int = 1
    feature_limit: int = 128

    @property
    def resident_blocks(self):
        return 2 if self.threads == 256 else 3


def select_tile(op, radial_dim, needs, channels, panels, device, full_grid, panel_blocks):
    dx, dy, dphi, dp, db = needs
    warp = device.warp_size
    panel_ld = 2 * channels + 4
    width = 16 if radial_dim <= 16 else (radial_dim + 31) // 32 * 32

    def fits(tile, blocks):
        # Match EdgeTile. W can overwrite P unless this block also computes dphi.
        rows = tile.rows
        features = (width + 63) // 64 * 64 if tile.keep_phi else width
        projection = width if tile.keep_projection else min(width, 64 * tile.stages)
        phi = max(features * (rows + 4), rows * (features + 4))
        live = rows + projection if dphi and not tile.split else max(rows, projection)
        edge = phi + live * panel_ld if dx or dy else max(phi, live * panel_ld)
        edge += rows * op.in2_dim if (dy or tile.keep_projection) and op.in2_dim <= 64 else 1
        params = rows * (features + 4 + panel_ld) if dp else 0
        size = rows * (8 + op.index_bits // 8) + 4 * max(edge if dx or dy or dphi else 0, params)
        return (size + 15) // 16 * 16 <= shared_memory_budget(device, blocks)

    if radial_dim > 128:
        # A short grid can keep the full projection without displacing other blocks.
        resident = BackwardTile(keep_projection=True, feature_limit=256)
        if panel_blocks and fits(resident, panel_blocks):
            return resident
        cached = BackwardTile(split=True, keep_phi=True)
        if not (dx or dy) or panels < 2 or not fits(cached, 3):
            return BackwardTile(split=True)
        pipeline = BackwardTile(split=True, keep_phi=True, stages=2, feature_limit=256 if dphi else 128)
        return pipeline if full_grid and not dp and fits(pipeline, 3) else cached

    default = BackwardTile()
    if not full_grid or radial_dim * op.weight_numel < 128:
        return default

    joint = dx and dy and dphi
    if radial_dim > 64 and joint and op.in2_dim <= warp and panels > 1:
        # Prefer projection reuse, then more rows per block.
        cached = BackwardTile(keep_projection=True)
        candidates = (cached,)
        if dp or op.max_channels <= channels:
            candidates = (BackwardTile(rows=64, threads=256, keep_projection=True),
                          cached, BackwardTile(rows=64, threads=256))
        return next((t for t in candidates if fits(t, t.resident_blocks)), default)

    if radial_dim > 64:
        # Stage large angular gradients separately from dphi.
        split = BackwardTile(rows=64, split=True)
        return split if joint and op.in2_dim > warp and not db and fits(split, 3) else default

    compact = (joint and not dp and radial_dim <= warp // 2 and op.in2_dim <= warp // 4
               and all(max(s["d1"], s["d2"], s["d3"]) <= warp // 8 for s in op.generated_specs))
    tile = BackwardTile(rows=64, threads=256 if compact else 128)
    use_rows = compact or not joint or op.max_channels < warp
    return tile if use_rows and fits(tile, 3) else default


def make_source(op, radial_dim, needs, use_bias=False, *, device, full_grid, panel_blocks, projection_in_edge=False):
    needs = (*needs, False) if len(needs) == 4 else needs
    path_defs = [make_angular_path(path, spec) for path, spec in enumerate(op.generated_specs)]
    # Compare the padded columns handled by the same projection tile.
    channel_chunk = 32
    pairs = pair_weight_chunks(op.generated_specs, channel_chunk)
    widths = (16, 8, 4) if radial_dim > 64 and op.max_channels <= 4 else (16, 8)
    for width in widths:
        compact = pair_weight_chunks(op.generated_specs, width)
        if 10 * width * len(compact) < 9 * channel_chunk * len(pairs):
            pairs, channel_chunk = compact, width
    tile = select_tile(op, radial_dim, needs, channel_chunk, len(pairs), device, full_grid, panel_blocks)
    kinds, panels, chunks, panel_cases = {}, [], [], []
    for (first, c0, left), (second, c1, right), shared in pairs:
        paths = f"Path{first}"
        if second is not None:
            paths += f", Path{second}, {str(shared).lower()}"
        kind = kinds.setdefault(paths, len(kinds))
        panels.append(f"{{{kind}, {c0}, {c1}}}")
        chunks.extend((left, right))
    for paths, kind in kinds.items():
        panel_cases.append(f"""        case {kind}:
            consume_paths<DX, DY, DW, {paths}>(tile, inputs, grads, panel, bias_sum);
            break;""")
    chunk_rows = ", ".join(f"{{{offset}, {stride}, {count}}}" for offset, stride, count in chunks)
    panel_tables = (
        f"__device__ const ProjectionChunk projection_chunks[] = {{ {chunk_rows or '{0, 1, 0}'} }};\n"
        f"__device__ const FeaturePanel feature_panels[] = {{ {', '.join(panels) or '{0, 0, 0}'} }};\n"
    )
    dx, dy, dphi, dp, db = needs
    vector = all(stride == 1 and offset % 4 == count % 4 == 0 for offset, stride, count in chunks)
    dimensions = dict(K=radial_dim, Rows=tile.rows, Threads=tile.threads, ResidentBlocks=tile.resident_blocks,
                      Channels=channel_chunk, X=op.in1_dim, Y=op.in2_dim, Out=op.out_dim, Weights=op.weight_numel,
                      Panels=len(pairs), TileLimit=tile.feature_limit, Slab=64, Stages=tile.stages)
    flags = dict(SplitInputs=tile.split, KeepPhi=tile.keep_phi, KeepProjection=tile.keep_projection,
                 VectorProjectionChunks=vector, InlineProjection=projection_in_edge,
                 NeedX=dx, NeedY=dy, NeedPhi=dphi, NeedProjection=dp and not projection_in_edge,
                 NeedBias=db, UseBias=use_bias and (dx or dy))
    config = ["using Element = float;", "using NodeOffset = std::make_unsigned_t<Index>;"]
    config.extend(f"constexpr int k{name} = {value};" for name, value in dimensions.items())
    config.extend(f"constexpr bool k{name} = {str(value).lower()};" for name, value in flags.items())
    parallel = flags["NeedProjection"] and (dx or dy or dphi)
    return backward_cuda("\n".join(config), "\n".join(path_defs), panel_tables,
                         "\n".join(panel_cases), parallel=parallel)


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
    wave = 32 * properties.multi_processor_count
    edges = y.shape[0]
    full_grid = edges >= 4 * wave
    panel_blocks = 0
    if 128 < radial_dim <= 256 and edges <= 2 * wave and needs[2] and not needs[3] and any(needs[:2]):
        panel_blocks = (edges + wave - 1) // wave
    projection_in_edge = (all(needs[:4]) and radial_dim * op.weight_numel <= 256
                          and radial_dim <= 4 and edges <= 2 * wave)
    key = (radial_dim, arch, x.device, needs, use_bias, full_grid, panel_blocks, projection_in_edge)
    cache = getattr(op, "uvuconv_weight_backward_kernels", None)
    if cache is None:
        cache = {}
        op.uvuconv_weight_backward_kernels = cache
    kernel = cache.get(key)
    if kernel is None:
        kernel = load_cuda_extension(
            "lunatp_uvuconv_weight_backward_projection_panels",
            make_source(op, radial_dim, needs, use_bias, device=properties, full_grid=full_grid,
                        panel_blocks=panel_blocks, projection_in_edge=projection_in_edge),
            arch=arch, use_fast_math=False, index_bits=op.index_bits,
            minimal_headers=True, compact_native=op.index_bits == 32,
        )
        kernel.configure(x.get_device())
        cache[key] = kernel

    dx = torch.zeros_like(x) if needs[0] else None
    make_dy = torch.zeros_like if op.in2_dim > 64 else torch.empty_like
    dy = make_dy(y) if needs[1] else None
    dphi = torch.empty_like(phi) if needs[2] else None
    dprojection = torch.zeros_like(projection) if needs[3] else None
    dbias = torch.zeros_like(bias) if needs[4] else None
    rows_per_split = max(512, 8 * radial_dim) if needs[3] else 512
    splits = min(32, (edges + rows_per_split - 1) // rows_per_split)
    # Each projection CTA reduces two channel chunks.
    kernel.backward(
        x, y, phi, projection, g, graph.src, graph.dst, graph.edge_ids_by_src,
        dx, dy, dphi, dprojection, bias if use_bias else None, dbias, 2 * splits if needs[3] else splits,
    )
    return dx, dy, dphi, dprojection, dbias
