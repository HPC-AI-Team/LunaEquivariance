"""UVU convolution with projected weights: forward CUDA and native launch."""

from collections import Counter, defaultdict
from functools import lru_cache
from textwrap import indent

import torch

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension
from .....utils.precision import float_literal
from ....utils.layout import canonical_signed_signature


CUDA_HEADER = r"""
#include <torch/extension.h>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cutlass/gemm/threadblock/default_mma.h>

using RowMajor = cutlass::layout::RowMajor;
using cutlass::gemm::GemmShape;
using cutlass::gemm::threadblock::MmaPipelined;
using cutlass::transform::PitchLinearStripminedThreadMap;
using cutlass::transform::threadblock::PredicatedTileIterator;
using cutlass::transform::threadblock::RegularTileIterator;
"""

BASE_MMA = r"""
using MmaDefaults = cutlass::gemm::threadblock::DefaultMma<
    float, RowMajor, 1, float, RowMajor, 1, float, RowMajor,
    cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    GemmShape<EdgeRows, Columns, 8>, GemmShape<{warp_rows}, WarpColumns, 8>,
    GemmShape<1, 1, 1>, 2, cutlass::arch::OpMultiplyAdd>;
using BaseMma = MmaDefaults::ThreadblockMma;
"""

STRIDED_MMA = r"""
using ProjectionLayout = cutlass::layout::AffineRank2RowMajor;
using ProjectionIterator = PredicatedTileIterator<
    cutlass::MatrixShape<Depth, Columns>, float, ProjectionLayout, 0,
    BaseMma::IteratorB::ThreadMap, 1>;
using ScalarMma = MmaPipelined<
    BaseMma::Shape, BaseMma::IteratorA, BaseMma::SmemIteratorA, ProjectionIterator,
    BaseMma::SmemIteratorB, float, RowMajor, BaseMma::Policy>;
"""

SCALAR_TILE = r"""
template <int Cols>
struct ProjectionTile {
    static_assert(Cols == Columns);
    using Mma = ScalarMma;
};
"""

VECTORIZED_MMA = r"""
template <int Cols>
struct ProjectionTile {
    using Defaults = cutlass::gemm::threadblock::DefaultMma<
        float, RowMajor, 1, float, RowMajor, 1, float, RowMajor,
        cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
        GemmShape<EdgeRows, Cols, Depth>, GemmShape<32, Cols * WarpColumns / Columns, Depth>,
        GemmShape<1, 1, 1>, 2, cutlass::arch::OpMultiplyAdd>;
    using Base = typename Defaults::ThreadblockMma;
    static constexpr int ThreadCount = Base::WarpCount::kCount * 32;
    static constexpr int ProjectionVector = Cols * Depth >= 4 * ThreadCount ? 4 : 1;
    static_assert(ThreadCount == 128);
    static_assert((EdgeRows * Depth) % (PhiVector * ThreadCount) == 0);
    static_assert(Cols * Depth >= ProjectionVector * ThreadCount);

    using PhiMap = PitchLinearStripminedThreadMap<
        cutlass::layout::PitchLinearShape<Depth, EdgeRows>, ThreadCount, PhiVector>;
    using ProjectionMap = PitchLinearStripminedThreadMap<
        cutlass::layout::PitchLinearShape<Cols, Depth>, ThreadCount, ProjectionVector>;
    using PhiIterator = PredicatedTileIterator<
        cutlass::MatrixShape<EdgeRows, Depth>, float, RowMajor, 1, PhiMap, PhiVector>;
    using ProjectionIterator = PredicatedTileIterator<
        cutlass::MatrixShape<Depth, Cols>, float, RowMajor, 0,
        ProjectionMap, ProjectionVector>;
    using SharedProjectionIterator = RegularTileIterator<
        cutlass::MatrixShape<Depth, Cols>, float, RowMajor, 0,
        ProjectionMap, sizeof(float) * ProjectionVector>;

    // Global phi is edge-major; the SIMT warp operator reads column-major A.
    struct SharedPhiIterator {
        using Element = float;
        using TensorRef = cutlass::TensorRef<float, cutlass::layout::ColumnMajor>;
        TensorRef ref;
        int row, k;

        __device__ SharedPhiIterator(TensorRef ref, int thread) : ref(ref) {
            const auto coord = PhiMap::initial_offset(thread);
            row = coord.strided();
            k = coord.contiguous();
        }

        __device__ void store(const typename PhiIterator::Fragment& fragment) const {
            #pragma unroll
            for (int r = 0; r < PhiMap::Iterations::kStrided; ++r) {
                #pragma unroll
                for (int c = 0; c < PhiMap::Iterations::kContiguous; ++c) {
                    const int m = row + r * PhiMap::Delta::kStrided;
                    const int n = k + c * PhiMap::Delta::kContiguous;
                    #pragma unroll
                    for (int i = 0; i < PhiVector; ++i) {
                        ref.at({m, n + i}) =
                            fragment[(r * PhiMap::Iterations::kContiguous + c) * PhiVector + i];
                    }
                }
            }
        }

        __device__ SharedPhiIterator& operator++() {
            k += Depth;
            return *this;
        }

        __device__ void add_tile_offset(cutlass::MatrixCoord coord) {
            row += coord.row() * EdgeRows;
            k += coord.column() * Depth;
        }
    };

    using Pipeline = MmaPipelined<
        typename Base::Shape, PhiIterator, SharedPhiIterator, ProjectionIterator,
        SharedProjectionIterator, float, RowMajor, typename Base::Policy>;

    // Reuse CUTLASS MmaPipelined storage, stage iterators and SIMT warp operator.
    struct Mma : Pipeline {
        using Pipeline::Pipeline;
        using FragmentC = typename Pipeline::FragmentC;
        using Warp = typename Pipeline::Operator;

        CUTLASS_DEVICE void operator()(int iterations, FragmentC& accum,
            typename Pipeline::IteratorA a, typename Pipeline::IteratorB b,
            const FragmentC& initial) {
            this->prologue(a, b, iterations);
            this->gmem_wait();
            accum = initial;

            typename Warp::FragmentA warp_a[2];
            typename Warp::FragmentB warp_b[2];
            this->warp_tile_iterator_A_.set_kgroup_index(0);
            this->warp_tile_iterator_B_.set_kgroup_index(0);
            this->warp_tile_iterator_A_.load(warp_a[0]);
            this->warp_tile_iterator_B_.load(warp_b[0]);
            ++this->warp_tile_iterator_A_;
            ++this->warp_tile_iterator_B_;

            typename Pipeline::FragmentA next_a;
            typename Pipeline::FragmentB next_b;
            constexpr int WarpSteps = Pipeline::kWarpGemmIterations;
            for (; iterations > 1; --iterations) {
                #pragma unroll
                for (int k = 0; k < WarpSteps; ++k) {
                    if (k == WarpSteps - 1) {
                        this->smem_iterator_A_.store(this->transform_A_(next_a));
                        this->smem_iterator_B_.store(this->transform_B_(next_b));
                        this->gmem_wait();
                        this->advance_smem_stages();
                    }
                    const int next = (k + 1) % 2;
                    this->warp_tile_iterator_A_.set_kgroup_index((k + 1) % WarpSteps);
                    this->warp_tile_iterator_B_.set_kgroup_index((k + 1) % WarpSteps);
                    this->warp_tile_iterator_A_.load(warp_a[next]);
                    this->warp_tile_iterator_B_.load(warp_b[next]);
                    ++this->warp_tile_iterator_A_;
                    ++this->warp_tile_iterator_B_;
                    if (k == 0) {
                        next_a.clear();
                        next_b.clear();
                        a.load(next_a);
                        b.load(next_b);
                        ++a;
                        ++b;
                    }
                    this->warp_mma(accum, warp_a[k % 2], warp_b[k % 2], accum);
                }
            }

            // The final tile has no following shared stage or warp fragment.
            #pragma unroll
            for (int k = 0; k < WarpSteps; ++k) {
                if (k + 1 < WarpSteps) {
                    const int next = (k + 1) % 2;
                    this->warp_tile_iterator_A_.set_kgroup_index(k + 1);
                    this->warp_tile_iterator_B_.set_kgroup_index(k + 1);
                    this->warp_tile_iterator_A_.load(warp_a[next]);
                    this->warp_tile_iterator_B_.load(warp_b[next]);
                    ++this->warp_tile_iterator_A_;
                    ++this->warp_tile_iterator_B_;
                }
                this->warp_mma(accum, warp_a[k % 2], warp_b[k % 2], accum);
            }
        }
    };
};
"""


def forward_cuda(path_cases, pair_cases):
    return (
        r'''
using Mma = ProjectionTile<Columns>::Mma;
// A projection with only tail panels needs no full-width shared tile.
constexpr int StorageColumns =
    VECTOR_PROJECTION && WeightNumel < Columns ? (WeightNumel >= 64 ? 64 : 32) : Columns;
constexpr int Threads = Mma::WarpCount::kCount * 32;
constexpr int WeightPadding = VECTOR_PROJECTION ? 4 : 0;

__device__ __forceinline__ int path_for_chunk(int chunk) {
    int low = 0, high = NumPaths;
    while (low + 1 < high) {
        const int mid = (low + high) / 2;
        if (paths[mid].first_chunk <= chunk) low = mid;
        else high = mid;
    }
    return low;
}

template <bool Packed, class Iterator>
__device__ __forceinline__ Iterator projection_tile(const float* p, int inner, int panel, int thread) {
    if constexpr (Packed) {
        const int offset = panel * Columns;
        return Iterator({RowMajor(WeightNumel)}, const_cast<float*>(p + offset),
                        {inner, min(Columns, WeightNumel - offset)}, thread);
    } else {
        using Layout = cutlass::layout::AffineRank2RowMajor;
        const Path spec = paths[path_for_chunk(panel)];
        const int channel = (panel - spec.first_chunk) * Columns;
        const auto offset = spec.weight_offset + int64_t(channel) * spec.weight_stride;
        return Iterator({Layout(WeightNumel, spec.weight_stride)}, const_cast<float*>(p + offset),
                        {inner, min(Columns, spec.channels - channel)}, thread);
    }
}

template <int Cols>
union ProjectionShared {
    using Mma = typename ProjectionTile<Cols>::Mma;
    typename Mma::SharedStorage mma;
    alignas(16) float weight[EdgeRows][Cols + WeightPadding];
};

template <bool CacheEdges>
struct EdgeFeatures {
    alignas(16) float y[CacheEdges ? EdgeRows * EdgeDim : 1];
    alignas(16) int32_t src[CacheEdges ? EdgeRows : 1];
    alignas(16) int32_t dst[CacheEdges ? EdgeRows : 1];
};

template <bool CacheEdges>
struct SharedStorage {
    ProjectionShared<StorageColumns> projection;
    EdgeFeatures<CacheEdges> features;
    float scratch[CacheEdges ? Threads / ChannelTile : 1][CacheEdges ? ChannelTile * MaxOutputDim : 1];
};

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    const unsigned shared_address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(shared_address), "l"(src) : "memory");
}

__device__ void stage_edges(EdgeFeatures<true>& shared, const float* y,
                            const int32_t* src, const int32_t* dst, int rows) {
    const int thread = threadIdx.x;
    const bool aligned =
        ((uintptr_t(y) | uintptr_t(src) | uintptr_t(dst)) & 15) == 0;
    const int edge_vectors = aligned ? rows / 4 : 0;
    const int y_vectors = aligned ? rows * EdgeDim / 4 : 0;
    for (int i = thread; i < edge_vectors; i += Threads) {
        copy16(shared.src + 4 * i, src + 4 * i);
        copy16(shared.dst + 4 * i, dst + 4 * i);
    }
    for (int i = 4 * edge_vectors + thread; i < rows; i += Threads) {
        shared.src[i] = src[i];
        shared.dst[i] = dst[i];
    }
    for (int i = thread; i < y_vectors; i += Threads) {
        copy16(shared.y + 4 * i, y + 4 * i);
    }
    for (int i = 4 * y_vectors + thread; i < rows * EdgeDim; i += Threads) {
        shared.y[i] = y[i];
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool CacheEdges, int D3>
__device__ __forceinline__ void store_receiver(
    float* result, const float* sum, float* scratch, bool partial) {
    if constexpr (CacheEdges && D3 > 1) {
        const int lane = threadIdx.x % ChannelTile;
        const unsigned mask = ChannelTile == 32 ? 0xffffffffu : 0xffffu << (threadIdx.x & 16);
        #pragma unroll
        for (int k = 0; k < D3; ++k) scratch[lane * D3 + k] = sum[k];
        __syncwarp(mask);
        float* tile = result - lane * D3;
        #pragma unroll
        for (int k = 0; k < D3; ++k) {
            const int i = k * ChannelTile + lane;
            if (partial) atomicAdd(tile + i, scratch[i]);
            else tile[i] = scratch[i];
        }
        __syncwarp(mask);
    } else {
        #pragma unroll
        for (int k = 0; k < D3; ++k) {
            if (partial) atomicAdd(result + k, sum[k]);
            else result[k] = sum[k];
        }
    }
}

template <bool CacheEdges, int WeightColumns, int XOffset, int YOffset, int OutOffset,
          int D1, int D3, bool Add, auto Contract>
__device__ __forceinline__ void accumulate(
    const float* x, const float* y, const int32_t* src, const int32_t* dst,
    const Index* rowptr, const float (*weights)[WeightColumns], float* out,
    Index edge_begin, int begin, int end, int col, int u, float* scratch, float weight_bias) {
    // A warp sums each receiver's edges in its stripe before publishing.
    for (int row = begin; row < end;) {
        const int node = dst[row];
        const Index node_end = rowptr[node + 1];
        const int stop = int(min(Index(end), node_end - edge_begin));
        const bool partial =
            Add || edge_begin + row != rowptr[node] || edge_begin + stop != node_end;
        float sum[D3] = {};
        for (; row < stop; ++row) {
            const float* a = x + NodeOffset(src[row]) * InputDim + XOffset + u * D1;
            const float* b = y + row * EdgeDim + YOffset;
            const float w = weights[row][col];
            Contract(a, b, WithBias && !VECTOR_PROJECTION ? w + weight_bias : w, sum);
        }
        float* result = out + NodeOffset(node) * OutputDim + OutOffset + u * D3;
        store_receiver<CacheEdges, D3>(result, sum, scratch, partial);
    }
}


template <bool CacheEdges, int Cols, int XOffset, int YOffset, int Out0, int Out1,
          int D1, int D30, int D31, bool Add0, bool Add1, auto Contract>
__device__ __forceinline__ void accumulate_pair(
    const float* x, const float* y, const int32_t* src, const int32_t* dst,
    const Index* rowptr, const float (*weights)[Cols], float* out,
    Index edge_begin, int begin, int end, int col, int u, float* scratch) {
    for (int row = begin; row < end;) {
        const int node = dst[row];
        const Index node_end = rowptr[node + 1];
        const int stop = int(min(Index(end), node_end - edge_begin));
        const bool partial =
            edge_begin + row != rowptr[node] || edge_begin + stop != node_end;
        float sum0[D30] = {}, sum1[D31] = {};
        for (; row < stop; ++row) {
            const float* a = x + NodeOffset(src[row]) * InputDim + XOffset + u * D1;
            const float* b = y + row * EdgeDim + YOffset;
            Contract(a, b, weights[row][col], weights[row][col + ChannelTile], sum0, sum1);
        }
        float* base = out + NodeOffset(node) * OutputDim;
        store_receiver<CacheEdges, D30>(base + Out0 + u * D30, sum0, scratch, Add0 || partial);
        store_receiver<CacheEdges, D31>(base + Out1 + u * D31, sum1, scratch, Add1 || partial);
    }
}


template <int Cols, bool CacheEdges>
__device__ __forceinline__ void process_panel(
    const float* x, const float* y, const float* phi, const float* projection,
    const int32_t* src, const int32_t* dst, const Index* rowptr, Index edges,
    int inner, float* out, const float* bias, Index edge_begin, int column_begin,
    SharedStorage<CacheEdges>& storage) {
    using Tile = ProjectionTile<Cols>;
    using Mma = typename Tile::Mma;
    static_assert(sizeof(ProjectionShared<Cols>) <= sizeof(storage.projection));
    auto& shared = *reinterpret_cast<ProjectionShared<Cols>*>(&storage.projection);
    constexpr int GemmEdgeWarps = Mma::WarpCount::kM;
    constexpr int EdgeGroups = Threads / Cols;
    constexpr int EdgesPerGroup = EdgeRows / EdgeGroups;

    const int rows = int(min(Index(EdgeRows), edges - edge_begin));
    const int thread = threadIdx.x;
    const int warp = thread / 32, lane = thread % 32;
    y += edge_begin * EdgeDim;
    src += edge_begin;
    dst += edge_begin;
    if constexpr (CacheEdges) stage_edges(storage.features, y, src, dst, rows);

    typename Mma::FragmentC accum;
    accum.clear();
    if (inner) {
        typename Mma::IteratorA a(
            {RowMajor(inner)}, const_cast<float*>(phi + int64_t(edge_begin) * inner),
            {rows, inner}, thread);
#if VECTOR_PROJECTION
        using ProjectionMap = typename Tile::ProjectionMap;
        const int local_chunk = ProjectionMap::initial_offset(thread).contiguous() / ChannelTile;
        const int source_column = column_offsets[column_begin / ChannelTile + local_chunk];
        typename Mma::IteratorB b(
            {RowMajor(WeightNumel)}, const_cast<float*>(projection + source_column),
            {inner, ChannelTile}, thread, {0, -local_chunk * ChannelTile});
#else
        auto b = projection_tile<PackedPaths, typename Mma::IteratorB>(
            projection, inner, column_begin / Columns, thread);
#endif
        Mma mma(shared.mma, thread, warp, lane);
        mma((inner - 1) / Depth + 1, accum, a, b, accum);
    }
    if constexpr (CacheEdges) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

#if VECTOR_PROJECTION
    if constexpr (WithBias) {
        using Iterator = typename Mma::Operator::IteratorC;
        using Policy = typename Iterator::Policy;
        constexpr int LaneColumns = Policy::LaneMmaShape::kN;
        constexpr int ThreadRows = Iterator::ThreadShape::kRow;
        constexpr int ThreadColumns = Iterator::ThreadShape::kColumn;
        const int first = (warp / GemmEdgeWarps) * Iterator::Shape::kColumn
            + Policy::get_lane_layout().inverse(lane).column() * LaneColumns;
        // The accumulator fragment stores each thread's strided tile in row-major order.
        #pragma unroll
        for (int n = 0; n < ThreadColumns; ++n) {
            const int col = first + (n / LaneColumns) * Iterator::Delta::kColumn + n % LaneColumns;
            const float b = __ldg(bias + column_offsets[(column_begin + col) / ChannelTile] + col % ChannelTile);
            #pragma unroll
            for (int m = 0; m < ThreadRows; ++m) accum[m * ThreadColumns + n] += b;
        }
    }
#endif
    typename Mma::Operator::IteratorC c({&shared.weight[0][0], RowMajor(Cols + WeightPadding)}, lane);
    c.add_tile_offset({warp % GemmEdgeWarps, warp / GemmEdgeWarps});
    c.store(accum);
    __syncthreads();

    const int group = thread / ChannelTile;
    const int channel_lane = thread % ChannelTile;
    float* warp_scratch = CacheEdges ? storage.scratch[group] : nullptr;
    if constexpr (CacheEdges) {
        y = storage.features.y;
        src = storage.features.src;
        dst = storage.features.dst;
    }
#if VECTOR_PROJECTION
    if constexpr (Cols >= 2 * ChannelTile && NumPairKinds > 0) {
        constexpr int PairEdgeWarps = 2 * EdgeGroups;
        constexpr int PairRows = EdgeRows / PairEdgeWarps;
        const int pair_group = group / PairEdgeWarps;
        const Pair pair = pairs[column_begin / (2 * ChannelTile) + pair_group];
        if (pair.kind >= 0) {
            const int begin = (group % PairEdgeWarps) * PairRows;
            const int end = min(begin + PairRows, rows);
            const int col = pair_group * 2 * ChannelTile + channel_lane;
            const int u = pair.channel + channel_lane;
            switch (pair.kind) {
'''
        f"{pair_cases}\n"
        r'''            }
            return;
        }
    }
#endif

    const int col_group = group / EdgeGroups;
    const int edge_group = group % EdgeGroups;
#if VECTOR_PROJECTION
    const int chunk = column_offsets[column_begin / ChannelTile + col_group] / ChannelTile;
#else
    const int chunk = column_begin / ChannelTile + col_group;
    if (chunk >= NumChunks) return;
#endif
    const int path = path_for_chunk(chunk);
    const int u = (chunk - paths[path].first_chunk) * ChannelTile + channel_lane;
#if !VECTOR_PROJECTION
    if (u >= paths[path].channels) return;
#endif
    const int begin = edge_group * EdgesPerGroup;
    const int end = min(begin + EdgesPerGroup, rows);
    const int col = col_group * ChannelTile + channel_lane;
    float weight_bias = 0.0f;
    if constexpr (WithBias && !VECTOR_PROJECTION)
        weight_bias = __ldg(bias + paths[path].weight_offset + int64_t(u) * paths[path].weight_stride);
    switch (path) {
'''
        f"{path_cases}\n"
        r'''    }
}

template <bool CacheEdges>
__global__ void uvuconv_weight_forward(
    const float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ phi, const float* __restrict__ projection,
    const int32_t* __restrict__ src, const int32_t* __restrict__ dst,
    const Index* __restrict__ rowptr, Index edges, int inner, float* __restrict__ out, const float* bias) {
    const int panel = int(blockIdx.y + blockIdx.z * 65535);
    if (panel >= NumPanels) return;
    const Index edge_begin = Index(blockIdx.x) * EdgeRows;
    extern __shared__ __align__(16) unsigned char bytes[];
    auto& storage = *reinterpret_cast<SharedStorage<CacheEdges>*>(bytes);

    constexpr int FullPanels = WeightNumel / Columns;
    constexpr int Remainder = WeightNumel % Columns;
    if constexpr (!VECTOR_PROJECTION || Remainder == 0) {
        process_panel<Columns, CacheEdges>(x, y, phi, projection, src, dst, rowptr, edges,
                                          inner, out, bias, edge_begin, panel * Columns, storage);
    } else {
        if constexpr (FullPanels > 0) {
            if (panel < FullPanels) {
                process_panel<Columns, CacheEdges>(x, y, phi, projection, src, dst, rowptr, edges,
                                                  inner, out, bias, edge_begin, panel * Columns, storage);
                return;
            }
        }
        if constexpr (Remainder >= 64) {
            if (panel == FullPanels) {
                process_panel<64, CacheEdges>(x, y, phi, projection, src, dst, rowptr, edges,
                                              inner, out, bias, edge_begin, FullPanels * Columns, storage);
                return;
            }
        }
        constexpr int TailOffset = FullPanels * Columns + (Remainder / 64) * 64;
        if constexpr (Remainder % 32) {
            if (panel == NumPanels - 1) {
                process_panel<16, CacheEdges>(x, y, phi, projection, src, dst, rowptr, edges, inner,
                                              out, bias, edge_begin, WeightNumel - 16, storage);
                return;
            }
        }
        if constexpr (Remainder % 64 >= 32) {
            process_panel<32, CacheEdges>(x, y, phi, projection, src, dst, rowptr, edges, inner,
                                          out, bias, edge_begin, TailOffset, storage);
        }
    }
}


template <bool CacheEdges>
torch::Tensor forward(
    torch::Tensor x, torch::Tensor y, torch::Tensor phi, torch::Tensor projection,
    torch::Tensor src, torch::Tensor dst, torch::Tensor rowptr,
    const c10::optional<torch::Tensor>& bias) {
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty({x.size(0), OutputDim}, x.options());
    out.zero_();
    if (!phi.size(0)) return out;
    TORCH_CHECK(phi.size(1) <= INT_MAX, "UVU projection width exceeds CUTLASS index range");
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid((phi.size(0) - 1) / EdgeRows + 1,
                    std::min(NumPanels, 65535), (NumPanels - 1) / 65535 + 1);
    uvuconv_weight_forward<CacheEdges><<<grid, Threads, sizeof(SharedStorage<CacheEdges>), stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), phi.data_ptr<float>(), projection.data_ptr<float>(),
        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), rowptr.data_ptr<Index>(),
        phi.size(0), phi.size(1), out.data_ptr<float>(),
        bias ? bias->data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

pybind11::object configure(int device) {
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device));
    if constexpr (VECTOR_PROJECTION) {
        const auto* properties = at::cuda::getDeviceProperties(device);
        constexpr auto bytes = sizeof(SharedStorage<true>);
        if (bytes <= properties->sharedMemPerBlockOptin) {
            if (bytes > properties->sharedMemPerBlock)
                C10_CUDA_CHECK(cudaFuncSetAttribute(uvuconv_weight_forward<true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            return pybind11::cpp_function(&forward<true>);
        }
    }
    return pybind11::cpp_function(&forward<false>);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("configure", &configure);
}
'''
    )


def pair_weight_chunks(specs, channel_tile):
    buckets = defaultdict(list)
    for path, spec in enumerate(specs):
        for channel in range(0, spec["channels"], channel_tile):
            key = (spec["x_offset"], spec["y_offset"], spec["d1"], spec["channels"], channel)
            buckets[key].append((path, channel, spec["weight_offset"] + channel))
    pairs, leftovers = [], []
    for key in sorted(buckets):
        group = sorted(buckets[key])
        pairs.extend((group[i], group[i + 1], True) for i in range(0, len(group) - 1, 2))
        if len(group) % 2:
            leftovers.append(group[-1])
    leftovers.sort(key=lambda chunk: chunk[2])
    pairs.extend((leftovers[i], leftovers[i + 1], False)
                 for i in range(0, len(leftovers) - 1, 2))
    if len(leftovers) % 2:
        pairs.append((leftovers[-1], None, False))
    return pairs


def contraction_terms(terms, group_terms):
    if not group_terms:
        return [f"value{k} += {float_literal(c)} * x{i} * y{j};" for i, j, k, c in terms]
    ij, ik, jk = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, j, k, c in terms:
        ij[i, j].append((k, c))
        ik[i, k].append((j, c))
        jk[j, k].append((i, c))
    variants = (("ij", ij), ("ik", ik), ("jk", jk))
    old_cost = len(terms) + min(len(groups) for _, groups in variants)
    choices = []
    for axis, groups in variants:
        classes = defaultdict(list)
        for key, entries in groups.items():
            signature, orientation = canonical_signed_signature(entries)
            classes[signature].append((key, entries, orientation))
        cost = sum(len(signature) + len(members) for signature, members in classes.items())
        choices.append((cost, axis, classes))
    cost, axis, classes = min(choices, key=lambda choice: choice[0])
    if cost >= old_cost:
        axes, groups = min(variants, key=lambda pair: len(pair[1]))
        lines = []
        for (first, second), group in groups.items():
            if len(group) == 1:
                third, c = group[0]
                i, j, k = ((first, second, third) if axes == "ij" else
                           (first, third, second) if axes == "ik" else (third, first, second))
                lines.append(f"value{k} += {float_literal(c)} * x{i} * y{j};")
            elif axes == "ij":
                product = f"xy{first}_{second}"
                lines.append(f"const float {product} = x{first} * y{second};")
                lines.extend(f"value{k} += {float_literal(c)} * {product};" for k, c in group)
            else:
                product = f"weighted{first}_{second}"
                outer, inner = ("x", "y") if axes == "ik" else ("y", "x")
                i, c = group[0]
                lines.append(f"float {product} = {float_literal(c)} * {inner}{i};")
                lines.extend(f"{product} += {float_literal(c)} * {inner}{i};" for i, c in group[1:])
                lines.append(f"value{second} += {outer}{first} * {product};")
        return lines

    lines = []
    for group, members in enumerate(classes.values()):
        (first, second), entries, orientation = members[0]
        if len(members) == len(entries) == 1:
            third, c = entries[0]
            i, j, k = ((first, second, third) if axis == "ij" else
                       (first, third, second) if axis == "ik" else (third, first, second))
            lines.append(f"value{k} += {float_literal(c)} * x{i} * y{j};")
            continue
        name = f"basis{group}"
        if axis == "ij":
            lines.append(f"float {name} = x{first} * y{second};")
            for (i, j), _, sign in members[1:]:
                update = "+=" if sign == orientation else "-="
                lines.append(f"{name} {update} x{i} * y{j};")
            lines += [f"value{k} += {float_literal(c)} * {name};" for k, c in entries]
        else:
            outer, inner = ("x", "y") if axis == "ik" else ("y", "x")
            i, c = entries[0]
            lines.append(f"float {name} = {float_literal(c)} * {inner}{i};")
            lines += [f"{name} += {float_literal(c)} * {inner}{i};" for i, c in entries[1:]]
            for (i, k), _, sign in members:
                update = "+=" if sign == orientation else "-="
                lines.append(f"value{k} {update} {outer}{i} * {name};")
    return lines


def packed_paths(specs, weight_numel, tile):
    offset = 0
    for spec in specs:
        if (spec["weight_offset"] != offset or spec["channels"] % tile
                or spec.get("weight_stride", 1) != 1):
            return False
        offset += spec["channels"]
    return offset == weight_numel


@lru_cache(maxsize=128)
def narrow_packed_tile(op):
    widest = max(spec["channels"] for spec in op.generated_specs)
    if widest > 8:
        return None
    tile = 4 if widest <= 4 else 8
    if op.weight_numel >= 2 * tile and packed_paths(op.generated_specs, op.weight_numel, tile):
        return tile
    return None


def make_forward_source(op, phi_aligned, with_bias=False, *,
                        vector_projection=True, radial_width=0, edge_row_budget=32):
    specs = op.generated_specs
    widest = max(spec["channels"] for spec in specs)
    max_out = max(spec["d3"] for spec in specs)
    channel_tile = 16 if widest <= 16 else 32
    warp_rows = 32
    if widest <= 8:
        compact = 4 if widest <= 4 else 8
        angular_terms = max(len(spec["terms"]) for spec in specs)
        strided = any(spec.get("weight_stride", 1) != 1 for spec in specs)
        if compact == 4 and radial_width >= 64:
            # Longer stripes reduce receiver writes for expensive angular contractions.
            if angular_terms > 32 and edge_row_budget >= 128:
                warp_rows = 128
            elif strided and max_out <= 8 and edge_row_budget >= 64:
                warp_rows = 64
        # Short stripes need enough radial work to amortize their repeated loads.
        min_radial = max(2 * angular_terms - 1, 64 if compact == 8 else 1)
        short = (not strided and max_out <= 8 and angular_terms <= 8 * compact
                 and radial_width >= min_radial)
        packed_narrow = narrow_packed_tile(op) is not None
        if packed_narrow and angular_terms > 32:
            # Maintain a long receiver stripe for the more expensive CG paths.
            warp_rows = max(warp_rows, min(edge_row_budget, 512 // compact))
        if warp_rows > 32 or short or packed_narrow:
            channel_tile = compact
    # Narrow contiguous paths share a projection panel without padding each path.
    packed_tile = channel_tile if channel_tile < 16 or (
        phi_aligned and vector_projection and op.weight_numel >= 32
    ) else 32
    packed = packed_paths(specs, op.weight_numel, packed_tile)
    vector = packed and vector_projection and channel_tile >= 16
    if vector:
        columns = 64 if channel_tile == 16 else 128
        short_projection = phi_aligned and channel_tile == 32 and 0 < radial_width <= 64
        rows = 32 if short_projection else 64
        warp_columns = columns // (4 if short_projection else 2)
    else:
        # Every thread maps to one or more entries in the depth-8 projection tile.
        rows = max(warp_rows, min(128, 8 * channel_tile))
        columns = min(64, 4 * channel_tile) if packed else channel_tile
        warp_columns = channel_tile
    pairs = pair_weight_chunks(specs, channel_tile) if vector else []
    pair_kinds, pair_rows, column_offsets = {}, [], []
    unpaired_paths = set(range(len(specs))) if not vector else set()
    matched_paths = set()
    for first, second, matched in pairs:
        column_offsets.append(first[2])
        if second is not None:
            column_offsets.append(second[2])
        if matched:
            key = first[0], second[0]
            kind = pair_kinds.setdefault(key, len(pair_kinds))
            pair_rows.append(f"    {{{kind}, {first[1]}}},")
            matched_paths.update(key)
        else:
            pair_rows.append("    {-1, 0},")
            unpaired_paths.add(first[0])
            if second is not None:
                unpaired_paths.add(second[0])
    assert not matched_paths & unpaired_paths
    if vector:
        assert sorted(column_offsets) == list(range(0, op.weight_numel, channel_tile))
    counts = Counter((s["out_offset"], s["d3"], s["channels"]) for s in specs)
    chunks, path_rows, contractions, cases = 0, [], [], []
    for path, spec in enumerate(specs):
        x_offset, y_offset, out_offset = (spec[key] for key in ("x_offset", "y_offset", "out_offset"))
        d1, d2, d3, channels = (spec[key] for key in ("d1", "d2", "d3", "channels"))
        path_rows.append(
            f"    {{{chunks}, {channels}, {spec['weight_offset']}, {spec.get('weight_stride', 1)}}},"
        )
        chunks += (channels + channel_tile - 1) // channel_tile
        terms = spec["terms"]
        # Multiply the radial weight into the shortest axis.
        weight_on_output = d3 <= min(d1, d2)
        weight_on_x = not weight_on_output and d1 <= d2
        x_load = " * w" if weight_on_x else ""
        y_load = " * w" if not (weight_on_output or weight_on_x) else ""
        lines = [f"const float x{i} = a[{i}]{x_load};" for i in sorted({i for i, _, _, _ in terms})]
        lines += [f"const float y{j} = b[{j}]{y_load};" for j in sorted({j for _, j, _, _ in terms})]
        lines += [f"float value{k} = 0.0f;" for k in range(d3)]
        lines += contraction_terms(terms, vector or min(d1, d2) >= 3)
        update = " * w" if weight_on_output else ""
        lines += [f"sum[{k}] += value{k}{update};" for k in range(d3)]
        body = indent("\n".join(lines), "    ")
        contractions.append(f"""__device__ __forceinline__ void contract_{path}(
    const float* a, const float* b, float w, float* sum) {{
{body}
}}
""")
        add = str(counts[(out_offset, d3, channels)] > 1).lower()
        if path in unpaired_paths:
            cases.append(f"""    case {path}:
        accumulate<CacheEdges, Cols + WeightPadding, {x_offset}, {y_offset}, {out_offset},
                   {d1}, {d3}, {add}, contract_{path}>(
            x, y, src, dst, rowptr, shared.weight, out,
            edge_begin, begin, end, col, u, warp_scratch, weight_bias);
        break;""")

    pair_cases = []
    for (first, second), kind in pair_kinds.items():
        a, b = specs[first], specs[second]
        terms = a["terms"] + [(i, j, k + a["d3"], c) for i, j, k, c in b["terms"]]
        unique_i = sorted({i for i, _, _, _ in terms})
        unique_j = sorted({j for _, j, _, _ in terms})
        lines = [f"const float x{i} = a[{i}];" for i in unique_i]
        lines += [f"const float y{j} = b[{j}];" for j in unique_j]
        lines += [f"float value{k} = 0.0f;" for k in range(a["d3"] + b["d3"])]
        lines += contraction_terms(terms, True)
        lines += [f"sum0[{k}] += value{k} * w0;" for k in range(a["d3"])]
        lines += [f"sum1[{k}] += value{k + a['d3']} * w1;" for k in range(b["d3"])]
        body = indent("\n".join(lines), "    ")
        contractions.append(f"""__device__ __forceinline__ void contract_pair_{kind}(
    const float* a, const float* b, float w0, float w1, float* sum0, float* sum1) {{
{body}
}}
""")
        add0 = str(counts[(a["out_offset"], a["d3"], a["channels"])] > 1).lower()
        add1 = str(counts[(b["out_offset"], b["d3"], b["channels"])] > 1).lower()
        pair_cases.append(f"""            case {kind}:
                accumulate_pair<CacheEdges, Cols + WeightPadding, {a['x_offset']}, {a['y_offset']},
                    {a['out_offset']}, {b['out_offset']}, {a['d1']}, {a['d3']}, {b['d3']},
                    {add0}, {add1}, contract_pair_{kind}>(
                    x, y, src, dst, rowptr,
                    shared.weight, out, edge_begin, begin, end, col, u, warp_scratch);
                break;""")

    if vector:
        full_panels, tail = divmod(op.weight_numel, columns)
        panels = full_panels + tail // 64 + (tail % 64) // 32 + (tail % 32 != 0)
    else:
        chunks_per_panel = columns // channel_tile
        panels = (chunks + chunks_per_panel - 1) // chunks_per_panel
    phi_vector = (2 if vector and rows == 32 else 4) if phi_aligned else 1
    constants = f"""
using NodeOffset = std::make_unsigned_t<Index>;
constexpr int InputDim = {op.in1_dim};
constexpr int EdgeDim = {op.in2_dim};
constexpr int OutputDim = {op.out_dim};
constexpr int WeightNumel = {op.weight_numel};
constexpr int EdgeRows = {rows};
constexpr int Columns = {columns};
constexpr int ChannelTile = {channel_tile};
constexpr int WarpColumns = {warp_columns};
constexpr int Depth = 8;
constexpr int PhiVector = {phi_vector};
constexpr int NumChunks = {chunks};
constexpr int NumPanels = {panels};
constexpr int NumPaths = {len(specs)};
constexpr int NumPairKinds = {len(pair_kinds)};
constexpr int MaxOutputDim = {max_out};
constexpr bool PackedPaths = {str(packed).lower()};
constexpr bool WithBias = {str(with_bias).lower()};
#define VECTOR_PROJECTION {int(vector)}
"""
    mma = (VECTORIZED_MMA if vector else
           ("\nusing ScalarMma = BaseMma;\n" if packed else STRIDED_MMA) + SCALAR_TILE)
    path_table = (
        "struct Path { int first_chunk, channels, weight_offset, weight_stride; };\n"
        "__device__ const Path paths[NumPaths] = {\n" + "\n".join(path_rows) + "\n};\n"
    )
    if vector:
        path_table += (
            "struct Pair { int kind, channel; };\n"
            "__device__ const Pair pairs[] = {\n" + "\n".join(pair_rows) + "\n};\n"
            "__device__ const int column_offsets[NumChunks] = {\n    "
            + ", ".join(map(str, column_offsets)) + "\n};\n"
        )
    source = forward_cuda("\n".join(cases), "\n".join(pair_cases))
    scalar_mma = "" if vector else BASE_MMA.format(warp_rows=warp_rows)
    return CUDA_HEADER + constants + scalar_mma + mma + path_table + "\n".join(contractions) + source


def run(op, x, y, phi, projection, graph, *, bias=None):
    if x.dtype != torch.float32:
        raise ValueError("UVU weight forward currently requires FP32")
    arch = get_cuda_arch(x.device)
    radial_width = phi.shape[1]
    phi_aligned = radial_width % 4 == 0 and phi.data_ptr() % 16 == 0
    # Keep small unaligned radial widths on scalar tiles.
    vector_projection = projection.data_ptr() % 16 == 0 and (phi_aligned or radial_width >= 32)
    edge_row_budget = 32
    compact = narrow_packed_tile(op)
    if compact is not None:
        properties = get_device_properties(x.device)
        panels = (op.weight_numel + 4 * compact - 1) // (4 * compact)
        rows_per_block = phi.shape[0] * panels // (4 * properties.multi_processor_count)
        edge_row_budget = 128 if rows_per_block >= 128 else 64 if rows_per_block >= 64 else 32
    elif radial_width >= 64:
        properties = get_device_properties(x.device)
        working_set = 4 * (phi.numel() + y.numel() + x.numel() + projection.numel()
                           + x.shape[0] * op.out_dim)
        # Long stripes trade parallelism for reuse. Limit their working set and keep six CTA waves.
        if working_set <= getattr(properties, "L2_cache_size", 0) // 2:
            rows_per_block = phi.shape[0] * len(op.generated_specs) // (6 * properties.multi_processor_count)
            edge_row_budget = 128 if rows_per_block >= 128 else 64 if rows_per_block >= 64 else 32
    key = (arch, phi_aligned, vector_projection, x.device.index, bias is not None,
           radial_width, edge_row_budget)
    extensions = getattr(op, "weight_forward_extensions", None)
    if extensions is None:
        extensions = op.weight_forward_extensions = {}
    forward = extensions.get(key)
    if forward is None:
        extension = load_cuda_extension(
            "lunaeq_uvuconv_weight_forward_dynamic_shared",
            make_forward_source(
                op, phi_aligned, bias is not None,
                vector_projection=vector_projection, radial_width=radial_width,
                edge_row_budget=edge_row_budget,
            ),
            arch=arch,
            use_fast_math=False, index_bits=op.index_bits, minimal_headers=True,
            compact_native=op.index_bits == 32,
        )
        forward = extension.configure(x.device.index)
        extensions[key] = forward
    return forward(x, y, phi, projection, graph.src, graph.dst, graph.dst_rowptr, bias)
