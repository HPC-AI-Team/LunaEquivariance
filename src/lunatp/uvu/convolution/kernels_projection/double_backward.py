"""UVU convolution with projected weights: double-backward CUDA and native launch."""

from collections import defaultdict
from textwrap import indent

import torch

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension
from .....utils.precision import float_literal
from .....utils.streams import STREAM_SOURCE
from ....utils.layout import build_signed_ij_classes


def double_backward_header(projection_direction, radial_columns, affine, channel_tile, paired):
    producer_thread = "(threadIdx.x % ThreadMap::kThreads)" if paired else "threadIdx.x"
    mma_thread = "(threadIdx.x % Threads)" if paired else "threadIdx.x"
    return (
        r'''
#include <torch/extension.h>
#include <type_traits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/threadblock/default_mma_core_simt.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>
#include <cutlass/arch/memory_sm80.h>

using RowMajor = cutlass::layout::RowMajor;
using ColumnMajor = cutlass::layout::ColumnMajor;
template<int M, int N, int K>
using Shape = cutlass::gemm::GemmShape<M, N, K>;

'''
        rf'''constexpr bool ProjectionDirection = {str(projection_direction).lower()};
constexpr bool RadialAffine = {str(affine).lower()};
constexpr int RadialColumns = {radial_columns};
'''
        r'''constexpr int RadialWarpColumns = RadialColumns < 32 ? 8 : RadialColumns / 4;
constexpr int TerminalWarpExtent = 8 * RadialColumns / RadialWarpColumns;
// Each producer operand must cover all 256 CTA threads.
constexpr int TerminalReduction = 256 / RadialColumns < 8 ? 8 : 256 / RadialColumns;

// Each SIMT multiply-add evaluates a projected value and its direction,
// or only the direction for a terminal gradient.
template<bool KeepValue>
struct alignas(8) Directional {
    float value, direction;

    CUTLASS_HOST_DEVICE Directional(float value_ = 0.f, float direction_ = 0.f)
        : value(value_), direction(direction_) {}
};

template<bool KeepValue>
struct DirectionalProduct {
    Directional<KeepValue> a, b;

    CUTLASS_HOST_DEVICE Directional<KeepValue> operator+(Directional<KeepValue> c) const {
        if constexpr (KeepValue) c.value = fmaf(a.value, b.value, c.value);
        if constexpr (ProjectionDirection)
            c.direction = fmaf(a.direction, b.value, fmaf(a.value, b.direction, c.direction));
        else
            c.direction = fmaf(a.direction, b.value, c.direction);
        return c;
    }
};

template<bool KeepValue>
CUTLASS_HOST_DEVICE DirectionalProduct<KeepValue> operator*(
    Directional<KeepValue> a, Directional<KeepValue> b
) {
    return {a, b};
}

CUTLASS_DEVICE void copy_radial_float(float* destination, const float* source, bool valid) {
    cutlass::arch::cp_async_zfill<4, cutlass::arch::CacheOperation::Always>(destination, source, valid);
}

// CUTLASS pipelines the operand tiles. A producer supplies either a dense
// projection value or a CG contraction without giving it a global address.
template<class ThreadMap, class Element_, class Producer, bool ContiguousK, int TileK>
struct ProjectionIterator {
    using Element = Element_;
    using Fragment = cutlass::Array<Element,
        ThreadMap::Iterations::kCount * ThreadMap::kElementsPerAccess>;
    static_assert(ThreadMap::kElementsPerAccess == 1);

    Producer produce;
    cutlass::PitchLinearCoord origin;
    uint32_t reduction, base = 0;
    bool enabled = true;

    CUTLASS_DEVICE ProjectionIterator(Producer produce_, int reduction_)
        : produce(produce_), origin(ThreadMap::initial_offset(''' + producer_thread + r''')), reduction(reduction_) {}
    CUTLASS_DEVICE void clear_mask(bool clear) { enabled = enabled && !clear; }
    CUTLASS_DEVICE ProjectionIterator& operator++() { base += TileK; return *this; }

    template<class TensorRef>
    CUTLASS_DEVICE void copy(TensorRef destination, int stage) const {
        #pragma unroll
        for (int s = 0; s < ThreadMap::Iterations::kStrided; ++s) {
            #pragma unroll
            for (int c = 0; c < ThreadMap::Iterations::kContiguous; ++c) {
                const int contiguous = origin.contiguous() + c * ThreadMap::Delta::kContiguous;
                const int strided = origin.strided() + s * ThreadMap::Delta::kStrided;
                const int local_k = ContiguousK ? contiguous : strided;
                const int outer = ContiguousK ? strided : contiguous;
                const uint32_t k = base + local_k;
                if constexpr (ContiguousK)
                    produce.copy(&destination.at({outer, stage * TileK + local_k}),
                                 outer, k, enabled && k < reduction);
                else
                    produce.copy(&destination.at({stage * TileK + local_k, outer}),
                                 outer, k, enabled && k < reduction);
            }
        }
    }

    CUTLASS_DEVICE void load(Fragment& fragment) const {
        #pragma unroll
        for (int s = 0; s < ThreadMap::Iterations::kStrided; ++s) {
            #pragma unroll
            for (int c = 0; c < ThreadMap::Iterations::kContiguous; ++c) {
                const int contiguous = origin.contiguous() + c * ThreadMap::Delta::kContiguous;
                const int strided = origin.strided() + s * ThreadMap::Delta::kStrided;
                const uint32_t k = base + (ContiguousK ? contiguous : strided);
                const int outer = ContiguousK ? strided : contiguous;
                fragment[s * ThreadMap::Iterations::kContiguous + c] =
                    enabled && k < reduction ? produce(outer, int(k)) : Element(0.f);
            }
        }
    }
};

// Rebind the SIMT iterators while aligning transpose padding to whole lane accesses.
// The depth 8 policy preserves the original operand lanes for every radial tile.
template<class Tile, class Warp, class ElementA_, class ElementB_>
struct AlignedProjectionCore : cutlass::gemm::threadblock::DefaultMmaCore<
    Tile, Warp, Shape<1, 1, 1>, float, RowMajor, float, ColumnMajor, float,
    RowMajor, cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd> {
    using Base = cutlass::gemm::threadblock::DefaultMmaCore<
        Tile, Warp, Shape<1, 1, 1>, float, RowMajor, float, ColumnMajor, float,
        RowMajor, cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd>;
    using ElementA = ElementA_;
    using ElementB = ElementB_;
    using LaneCore = cutlass::gemm::threadblock::DefaultMmaCore<
        Shape<Tile::kM, Tile::kN, 8>, Shape<Warp::kM, Warp::kN, 8>, Shape<1, 1, 1>,
        ElementA, RowMajor, ElementB, ColumnMajor, ElementA, RowMajor,
        cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd>;
    using LanePolicy = typename LaneCore::MmaPolicy::Operator::Policy;
    static constexpr int LaneM = LanePolicy::LaneMmaShape::kM;
    static constexpr int LaneN = LanePolicy::LaneMmaShape::kN;
    static constexpr int RawPaddingM = cutlass::gemm::threadblock::detail::simt_transpose_padding(
        32, Tile::kK, cutlass::sizeof_bits<ElementA>::value);
    static constexpr int RawPaddingN = cutlass::gemm::threadblock::detail::simt_transpose_padding(
        32, Tile::kK, cutlass::sizeof_bits<ElementB>::value);
    static constexpr int PaddingM = (RawPaddingM + LaneM - 1) / LaneM * LaneM;
    static constexpr int PaddingN = (RawPaddingN + LaneN - 1) / LaneN * LaneN;
    using SmemIteratorA = cutlass::transform::threadblock::RegularTileIterator<
        cutlass::MatrixShape<Tile::kM, Tile::kK>, ElementA, ColumnMajor, 1,
        typename Base::SmemIteratorA::ThreadMap>;
    using SmemIteratorB = cutlass::transform::threadblock::RegularTileIterator<
        cutlass::MatrixShape<Tile::kK, Tile::kN>, ElementB, RowMajor, 0,
        typename Base::SmemIteratorB::ThreadMap>;
    using WarpOperator = cutlass::gemm::warp::MmaSimt<
        Warp, ElementA, ColumnMajor, ElementB, RowMajor, ElementA, RowMajor, LanePolicy>;
    using MmaPolicy = cutlass::gemm::threadblock::MmaPolicy<
        WarpOperator, cutlass::MatrixShape<PaddingM, 0>,
        cutlass::MatrixShape<0, PaddingN>, Base::WarpCount::kK>;
};

template<class Tile, class Warp, class LayoutA, class LayoutB, bool KeepValue,
         class Element_ = Directional<KeepValue>, class ElementB_ = Element_>
struct ProjectionMma {
    using Element = Element_;
    using ElementB = ElementB_;
    using DefaultCore = cutlass::gemm::threadblock::DefaultMmaCore<
        Tile, Warp, Shape<1, 1, 1>, Element, LayoutA, ElementB, LayoutB, Element,
        RowMajor, cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd>;
    using Core = std::conditional_t<std::is_same_v<LayoutA, RowMajor>
        && std::is_same_v<LayoutB, ColumnMajor> && sizeof(Element) == 8,
        AlignedProjectionCore<Tile, Warp, Element, ElementB>, DefaultCore>;
    using Base = cutlass::gemm::threadblock::MmaBase<Tile, typename Core::MmaPolicy, KeepValue ? 3 : 2>;
    using Storage = typename Base::SharedStorage;
    using WarpMma = typename Core::MmaPolicy::Operator;
    using Fragment = typename WarpMma::FragmentC;
    static constexpr int Threads = Core::kThreads;
    static_assert(Tile::kM * Tile::kK % Threads == 0 && Tile::kN * Tile::kK % Threads == 0,
                  "SIMT producer tiles must evenly cover all CTA threads");
    static constexpr int Rows = Tile::kM;
    static constexpr int Cols = Tile::kN;

    template<class IteratorA, class IteratorB>
    using BasePipeline = cutlass::gemm::threadblock::MmaPipelined<
        Tile, IteratorA, typename Core::SmemIteratorA, IteratorB, typename Core::SmemIteratorB,
        Element, RowMajor, typename Core::MmaPolicy>;

    template<class IteratorA, class IteratorB>
    struct Mma : BasePipeline<IteratorA, IteratorB> {
        using Pipeline = BasePipeline<IteratorA, IteratorB>;
        using Pipeline::Pipeline;
        using FragmentC = typename Pipeline::FragmentC;
        using WarpOperator = typename Pipeline::Operator;

        CUTLASS_DEVICE void operator()(int iterations, FragmentC& accum,
            typename Pipeline::IteratorA a, typename Pipeline::IteratorB b,
            const FragmentC& initial, Storage& shared) {
            this->prologue(a, b, iterations);
            this->gmem_wait();
            accum = initial;
            typename WarpOperator::FragmentA warp_a[2];
            typename WarpOperator::FragmentB warp_b[2];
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
    // Addressed operands retain one more in-flight tile in the existing W slot.
    template<class IteratorA, class IteratorB>
    struct AddressedMma : Base {
        using WarpOperator = typename Base::Operator;
        using FragmentC = typename WarpOperator::FragmentC;
        using WarpCount = typename Base::WarpCount;
        static_assert(Base::kStages == 3 && WarpCount::kK == 1);

        CUTLASS_DEVICE AddressedMma(Storage& shared, int thread, int warp, int lane)
            : Base(shared, thread, warp, lane) {
            const int warp_mn = warp % (WarpCount::kM * WarpCount::kN);
            const int warp_k = warp / (WarpCount::kM * WarpCount::kN);
            this->warp_tile_iterator_A_.add_tile_offset(
                {warp_mn % WarpCount::kM, Base::kWarpGemmIterations * warp_k});
            this->warp_tile_iterator_B_.add_tile_offset(
                {Base::kWarpGemmIterations * warp_k, warp_mn / WarpCount::kM});
        }

        CUTLASS_DEVICE void operator()(int iterations, FragmentC& accum,
            IteratorA a, IteratorB b, const FragmentC& initial, Storage& shared) {
            auto copy_stage = [&](int stage) {
                a.copy(shared.operand_A_ref(), stage);
                b.copy(shared.operand_B_ref(), stage);
                cutlass::arch::cp_async_fence();
                ++a;
                ++b;
            };
            copy_stage(0);
            if (iterations > 1) {
                copy_stage(1);
                cutlass::arch::cp_async_wait<1>();
            } else {
                cutlass::arch::cp_async_wait<0>();
            }
            __syncthreads();
            accum = initial;
            typename WarpOperator::FragmentA warp_a[2];
            typename WarpOperator::FragmentB warp_b[2];
            this->warp_tile_iterator_A_.set_kgroup_index(0);
            this->warp_tile_iterator_B_.set_kgroup_index(0);
            this->warp_tile_iterator_A_.load(warp_a[0]);
            this->warp_tile_iterator_B_.load(warp_b[0]);
            ++this->warp_tile_iterator_A_;
            ++this->warp_tile_iterator_B_;
            WarpOperator mma;
            constexpr int WarpSteps = Base::kWarpGemmIterations;
            int read_stage = 0, write_stage = 2;
            for (; iterations > 1; --iterations) {
                #pragma unroll
                for (int k = 0; k < WarpSteps; ++k) {
                    if (k == 0 && iterations > 2) {
                        copy_stage(write_stage);
                        write_stage = write_stage + 1 == 3 ? 0 : write_stage + 1;
                    }
                    if (k + 1 == WarpSteps) {
                        if (iterations > 2) cutlass::arch::cp_async_wait<1>();
                        else cutlass::arch::cp_async_wait<0>();
                        __syncthreads();
                        if (++read_stage == 3) {
                            this->warp_tile_iterator_A_.add_tile_offset({0, -3 * WarpSteps});
                            this->warp_tile_iterator_B_.add_tile_offset({-3 * WarpSteps, 0});
                            read_stage = 0;
                        }
                    }
                    const int next = (k + 1) % 2;
                    this->warp_tile_iterator_A_.set_kgroup_index((k + 1) % WarpSteps);
                    this->warp_tile_iterator_B_.set_kgroup_index((k + 1) % WarpSteps);
                    this->warp_tile_iterator_A_.load(warp_a[next]);
                    this->warp_tile_iterator_B_.load(warp_b[next]);
                    ++this->warp_tile_iterator_A_;
                    ++this->warp_tile_iterator_B_;
                    mma(accum, warp_a[k % 2], warp_b[k % 2], accum);
                }
            }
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
                mma(accum, warp_a[k % 2], warp_b[k % 2], accum);
            }
        }
    };

    template<bool Reset = true, class ProduceA, class ProduceB>
    CUTLASS_DEVICE static void multiply(Storage& shared, Fragment& result,
                                       int reduction, ProduceA a, ProduceB b) {
        using IteratorA = ProjectionIterator<typename Core::IteratorThreadMapA, Element,
            ProduceA, std::is_same_v<LayoutA, RowMajor>, Tile::kK>;
        using IteratorB = ProjectionIterator<typename Core::IteratorThreadMapB, ElementB,
            ProduceB, std::is_same_v<LayoutB, ColumnMajor>, Tile::kK>;
        using Pipeline = std::conditional_t<KeepValue,
            AddressedMma<IteratorA, IteratorB>, Mma<IteratorA, IteratorB>>;
        Pipeline mma(shared, ''' + mma_thread + r''', ''' + mma_thread + r''' / 32, threadIdx.x % 32);
        if constexpr (Reset) result.clear();
        if (reduction == 0) return;
        mma((reduction - 1) / Tile::kK + 1, result,
            IteratorA(a, reduction), IteratorB(b, reduction), result, shared);
    }

    template<class Consume>
    CUTLASS_DEVICE static void store(Fragment const& result, Consume consume) {
        using Iterator = typename WarpMma::IteratorC;
        using Policy = typename Iterator::Policy;
        const int warp = ''' + mma_thread + r''' / 32;
        const auto lane = Policy::get_lane_layout().inverse(threadIdx.x % 32);
        const int row = (warp % (Tile::kM / Warp::kM)) * Warp::kM
                        + lane.row() * Policy::LaneMmaShape::kM;
        const int col = (warp / (Tile::kM / Warp::kM)) * Warp::kN
                        + lane.column() * Policy::LaneMmaShape::kN;
        #pragma unroll
        for (int m = 0; m < Iterator::ThreadShape::kRow; ++m) {
            #pragma unroll
            for (int n = 0; n < Iterator::ThreadShape::kColumn; ++n) {
                consume(row + (m / Policy::LaneMmaShape::kM) * Iterator::Delta::kRow
                            + m % Policy::LaneMmaShape::kM,
                        col + (n / Policy::LaneMmaShape::kN) * Iterator::Delta::kColumn
                            + n % Policy::LaneMmaShape::kN,
                        result[m * Iterator::ThreadShape::kColumn + n]);
            }
        }
    }
};

'''
        rf'''constexpr int ChannelTile = {channel_tile};
'''
        r'''
CUTLASS_DEVICE unsigned channel_mask() {
    constexpr unsigned mask = 0xffffffffu >> (32 - ChannelTile);
    return mask << (threadIdx.x % 32 / ChannelTile * ChannelTile);
}

using RadialMma = ProjectionMma<Shape<64, 2 * ChannelTile, 8>,
    Shape<32, ChannelTile, 8>, RowMajor, RowMajor, true,
    Directional<true>, std::conditional_t<ProjectionDirection, Directional<true>, float>>;
using PhiMma = ProjectionMma<Shape<64, RadialColumns, TerminalReduction>,
    Shape<TerminalWarpExtent, RadialWarpColumns, TerminalReduction>, RowMajor, ColumnMajor, false,
    float>;
using PhiOnlyMma = ProjectionMma<Shape<64, RadialColumns, TerminalReduction>,
    Shape<TerminalWarpExtent, RadialWarpColumns, TerminalReduction>, RowMajor, ColumnMajor, false,
    std::conditional_t<ProjectionDirection, Directional<false>, float>>;

struct GraphPair { int first, second, kind; };

struct WeightTile {
    int path, channel, count, offset, stride;
};
'''
    )


CUDA_INPUTS = r"""
struct Inputs {
    const float *x, *y, *phi, *projection, *g, *rx, *ry, *rphi, *rprojection;
    const float *bias, *rbias;
    const int *src, *dst;
    Index edges;
    int embedding;
};

struct GraphOutputs {
    float *x, *y, *g;
};

CUTLASS_DEVICE void assume_radial_layout(Inputs const& in) {
    __builtin_assume(in.embedding % RadialColumns == 0);
    __builtin_assume(in.projection != nullptr);
}

CUTLASS_DEVICE void assume_full_directions(Inputs const& in) {
    assume_radial_layout(in);
    __builtin_assume(in.phi != nullptr);
    __builtin_assume(in.rx != nullptr && in.ry != nullptr);
    __builtin_assume(in.rphi != nullptr);
    if constexpr (ProjectionDirection) __builtin_assume(in.rprojection != nullptr);
    else __builtin_assume(in.rprojection == nullptr);
}

"""

def double_backward_kernels(terminal_pairs, paired):
    terminal_thread = "(threadIdx.x % ProjectionGradientMma::Threads)" if paired else "threadIdx.x"
    angular_owner = "        if (group == 0)\n" if paired else ""
    park_parameters = restore_parameters = save_parameters = ""
    if paired:
        park_parameters = r'''    constexpr int TailFields = (sizeof(TerminalStorage) - sizeof(ProjectionGradientMma::Storage))
                               / (Threads * sizeof(float));
    constexpr int Fields = ProjectionGradientMma::Fragment::kElements;
    constexpr int ParkedFields = Fields > TailFields ? std::min<int>(TailFields, Fields / 2) : 0;
    const int thread = threadIdx.x % Threads;
    auto* parked = reinterpret_cast<volatile float*>(
        reinterpret_cast<unsigned char*>(&shared) + sizeof(ProjectionGradientMma::Storage));
    // Keep cold parameter accumulators in the tail of the inactive work tile
    // while the first radial group produces the shared angular contraction.
    #pragma unroll
    for (int i = 0; i < ParkedFields; ++i)
        parked[i * Threads + thread] = 0.f;
'''
        restore_parameters = r'''        // The producer barrier also publishes the parked fragment.
        #pragma unroll
        for (int i = 0; i < ParkedFields; ++i)
            param[i] = parked[i * Threads + thread];
'''
        save_parameters = r'''        if (cursor + EdgeRows < edge_end) {
            #pragma unroll
            for (int i = 0; i < ParkedFields; ++i)
                parked[i * Threads + thread] = param[i];
        }
'''
    terminal_rows = "PhiMma::Rows" if paired else "EdgeRows"
    terminal_fields = f'''        ProjectionGradientMma::Storage projection;
        PhiMma::Storage phi;
        cutlass::AlignedBuffer<float, {terminal_rows} * PhiMma::Cols> result;
'''
    if paired:
        terminal_mapping = r'''union alignas(16) TerminalStorage {
''' + terminal_fields + r'''};

constexpr int TerminalAngularBytes = 2 * AngularValuePlane * sizeof(float);

// Each group keeps the same radial tile and shares the edge contraction.
template<bool Full>
__global__ __launch_bounds__(ProjectionGradientMma::Threads * 2, 1) void terminal_double_backward(
    Inputs in, Index edge_chunk, float* phi, float* projection, float* bias
) {
    if constexpr (Full) assume_full_directions(in);
    const Index block = blockIdx.x;
    constexpr int Threads = ProjectionGradientMma::Threads;
    const int group = threadIdx.x / Threads;
    const int radial_tiles = (in.embedding - 1) / PhiMma::Cols + 1;
    const int radial_groups = radial_tiles / 2;
    const int panel = block % TerminalPanels;
    const Index split = block / (Index(TerminalPanels) * radial_groups);
    const int first_radial = (block / TerminalPanels % radial_groups * 2 + group) * PhiMma::Cols;
    const int radial_cols = Full ? PhiMma::Cols : min(PhiMma::Cols, in.embedding - first_radial);
'''
        terminal_storage = r'''    __shared__ TerminalStorage first_storage;
    extern __shared__ __align__(16) unsigned char angular_bytes[];
    auto& shared = group == 0 ? first_storage : *reinterpret_cast<TerminalStorage*>(
        angular_bytes + TerminalAngularBytes);
'''
        terminal_launch = r'''    if (hphi && hprojection) {
        const int64_t radial_tiles = (phi.size(1) - 1) / PhiMma::Cols + 1;
        const dim3 terminal_grid(static_cast<unsigned int>(
            int64_t(TerminalPanels) * (radial_tiles / 2) * splits));
        terminal_double_backward<false><<<terminal_grid,
            2 * ProjectionGradientMma::Threads, TerminalAngularBytes + sizeof(TerminalStorage), stream>>>(
            in, static_cast<Index>(edge_chunk), output_ptr(hphi), output_ptr(hprojection), output_ptr(hbias));
'''
        terminal_capability = r'''bool prepare_paired_terminal(torch::Tensor const& x) {
    const c10::cuda::CUDAGuard guard(x.device());
    constexpr int Threads = ProjectionGradientMma::Threads;
    constexpr int StaticBytes = sizeof(TerminalStorage);
    static_assert(StaticBytes == PhiMma::Rows * PhiMma::Cols * sizeof(float));
    constexpr int DynamicBytes = TerminalAngularBytes + StaticBytes;
    int shared_per_sm = 0, threads_per_sm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared_per_sm,
        cudaDevAttrMaxSharedMemoryPerMultiprocessor, x.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&threads_per_sm,
        cudaDevAttrMaxThreadsPerMultiProcessor, x.get_device()));
    C10_CUDA_CHECK(cudaFuncSetAttribute(terminal_double_backward<false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, DynamicBytes));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, terminal_double_backward<false>, Threads * 2, DynamicBytes));
    const int unpaired_limit = std::min(
        threads_per_sm / Threads, shared_per_sm / (StaticBytes + TerminalAngularBytes));
    return blocks > 0 && 2 * blocks >= unpaired_limit;
}

'''
        terminal_binding = '    m.def("prepare_paired_terminal", &prepare_paired_terminal);\n'
    else:
        terminal_mapping = r'''// The weight contraction is produced once and consumed by both terminal GEMMs.
// Each block owns a range of edges, weight columns and radial features.
template<bool Full>
__global__ __launch_bounds__(ProjectionGradientMma::Threads, 2) void terminal_double_backward(
    Inputs in, Index edge_chunk, float* phi, float* projection, float* bias
) {
    if constexpr (Full) assume_full_directions(in);
    const Index block = blockIdx.x;
    const int radial_tiles = (in.embedding - 1) / PhiMma::Cols + 1;
    const int panel = block % TerminalPanels;
    const Index split = block / (Index(TerminalPanels) * radial_tiles);
    const int first_radial = (block / TerminalPanels % radial_tiles) * PhiMma::Cols;
    const int radial_cols = Full ? PhiMma::Cols : min(PhiMma::Cols, in.embedding - first_radial);
'''
        terminal_storage = r'''    __shared__ union {
''' + terminal_fields + r'''    } shared;
    extern __shared__ __align__(16) unsigned char angular_bytes[];
'''
        terminal_launch = r'''    if (hphi && hprojection) {
        constexpr int AngularBytes = 2 * PhiMma::Rows * TerminalColumns * sizeof(float);
        static thread_local int configured = -1;
        if (configured != x.get_device()) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(terminal_double_backward<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, AngularBytes));
            C10_CUDA_CHECK(cudaFuncSetAttribute(terminal_double_backward<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, AngularBytes));
            configured = x.get_device();
        }
        const int64_t radial_tiles = (phi.size(1) - 1) / PhiMma::Cols + 1;
        const dim3 terminal_grid(static_cast<unsigned int>(int64_t(TerminalPanels) * radial_tiles * splits));
        auto* destination = output_ptr(hprojection);
        if (full)
            terminal_double_backward<true><<<terminal_grid, ProjectionGradientMma::Threads, AngularBytes, stream>>>(
                in, static_cast<Index>(edge_chunk), output_ptr(hphi), destination, output_ptr(hbias));
        else
            terminal_double_backward<false><<<terminal_grid, ProjectionGradientMma::Threads, AngularBytes, stream>>>(
                in, static_cast<Index>(edge_chunk), output_ptr(hphi), destination, output_ptr(hbias));
'''
        terminal_capability = terminal_binding = ""
    return (
        r'''struct RadialPhiInput {
    Inputs const& in;
    Index first_edge;

    CUTLASS_DEVICE void copy(Directional<true>* output, int row, uint32_t k, bool valid_k) const {
        const Index edge = first_edge + row;
        const bool valid = valid_k && edge < in.edges;
        const Index offset = valid ? edge * in.embedding + k : 0;
        copy_radial_float(&output->value, in.phi + offset, valid);
        copy_radial_float(&output->direction,
            in.rphi ? in.rphi + offset : in.phi, valid && in.rphi);
    }
};

template<bool HasProjectionDirection>
struct RadialProjectionInput {
    using Element = std::conditional_t<HasProjectionDirection, Directional<true>, float>;
    Inputs const& in;
    Index column = 0;
    bool valid_column;

    CUTLASS_DEVICE RadialProjectionInput(Inputs const& in_, int first_tile) : in(in_) {
        using ThreadMap = typename RadialMma::Core::IteratorThreadMapB;
        static_assert(ThreadMap::Iterations::kContiguous == 1);
        const int col = ThreadMap::initial_offset(threadIdx.x).contiguous();
        const auto pair = graph_pairs[first_tile / 2];
        const int index = col / ChannelTile ? pair.second : pair.first;
        valid_column = index >= 0;
        if (valid_column) {
            const auto tile = weight_tiles[index];
            const int lane = col % ChannelTile;
            valid_column = DenseWeightTiles || lane < tile.count;
            if (valid_column)
                column = tile.offset + (DenseWeightTiles ? lane : lane * tile.stride);
        }
    }

    CUTLASS_DEVICE void copy(Element* output, int, uint32_t k, bool valid_k) const {
        const bool valid = valid_k && valid_column;
        const Index offset = valid ? Index(k) * WeightDim + column : 0;
        if constexpr (HasProjectionDirection) {
            copy_radial_float(&output->value, in.projection + offset, valid);
            copy_radial_float(&output->direction,
                in.rprojection ? in.rprojection + offset : in.projection,
                valid && in.rprojection);
        } else {
            copy_radial_float(output, in.projection + offset, valid);
        }
    }
};

template<bool Full, bool NeedGradOut = true>
__global__ __launch_bounds__(RadialMma::Threads, 4) void graph_double_backward(Inputs in, GraphOutputs out) {
    if constexpr (!NeedGradOut) out.g = nullptr;
    if constexpr (Full) {
        assume_full_directions(in);
        __builtin_assume(out.x != nullptr && out.y != nullptr);
        if constexpr (NeedGradOut) __builtin_assume(out.g != nullptr);
    }
    const Index block = blockIdx.x;
    const Index edge_tiles = (in.edges - 1) / RadialMma::Rows + 1;
    const Index first_edge = (block % edge_tiles) * RadialMma::Rows;
    constexpr int PanelTiles = RadialMma::Cols / ChannelTile;
    const int first_tile = (block / edge_tiles) * PanelTiles;
    __shared__ union {
        RadialMma::Storage operands;
        cutlass::AlignedBuffer<Directional<true>, RadialMma::Rows * RadialMma::Cols> weights;
    } shared;
    RadialMma::Fragment result;
    RadialMma::multiply(shared.operands, result, in.embedding,
        RadialPhiInput{in, first_edge}, RadialProjectionInput<ProjectionDirection>{in, first_tile});
    __syncthreads();
    RadialMma::store(result, [&](int row, int col, Directional<true> weight) {
        shared.weights.data()[row * RadialMma::Cols + col] = weight;
    });
    __syncthreads();
    const int group = threadIdx.x / ChannelTile;
    constexpr int EdgesPerGroup = RadialMma::Rows / (RadialMma::Threads / ChannelTile);
    contract_graph_pair<NeedGradOut>(in, out, graph_pairs[first_tile / 2], first_edge,
                                    group * EdgesPerGroup, shared.weights.data());
}


constexpr int WeightRows = RadialColumns;
constexpr int WeightWarpRows = RadialWarpColumns;
constexpr int WeightWarpCols = TerminalWarpExtent * ChannelTile / 32;
constexpr int WeightCols = 2 * ChannelTile;
constexpr int WeightParts = WeightCols / TerminalSpan;
constexpr int WeightPanels = (NumTiles + WeightParts - 1) / WeightParts;
using WeightCore = cutlass::gemm::threadblock::DefaultMmaCore<
    Shape<WeightRows, WeightCols, TerminalReduction>,
    Shape<WeightWarpRows, WeightWarpCols, TerminalReduction>, Shape<1, 1, 1>,
    float, ColumnMajor, float, RowMajor, float, RowMajor,
    cutlass::arch::OpClassSimt, 2, cutlass::arch::OpMultiplyAdd>;
using WeightWarpMma = WeightCore::MmaPolicy::Operator;
constexpr int WeightReduction = WeightCore::Shape::kK;
constexpr int PhiPlane = WeightReduction * WeightRows;
constexpr int AngularStride = WeightCols + 4;
constexpr int AngularPlane = WeightReduction * AngularStride;

struct alignas(16) WeightStage {
    float phi[2][PhiPlane];
    float angular[2][AngularPlane];
};

union WeightStorage {
    WeightStage stage[2];
    float result[WeightRows * WeightCols];
};

CUTLASS_DEVICE void copy_phi_vector(float* output, const float* input) {
    const unsigned address = __cvta_generic_to_shared(output);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(address), "l"(input) : "memory");
}

CUTLASS_DEVICE void load_weight_stage(WeightStage& stage, Inputs const& in,
    Index edge, Index edge_end, int radial, int rows, int first_tile) {
    const int thread = threadIdx.x;
    if (WeightRows == 128 || thread < WeightReduction * WeightRows / 4) {
        const int phi_edge = thread / (WeightRows / 4);
        const int feature = 4 * (thread % (WeightRows / 4));
        const Index offset = (edge + phi_edge) * in.embedding + radial + feature;
        const float* inputs[] = {in.phi, in.rphi};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float* input = inputs[i];
            float* output = stage.phi[i] + phi_edge * WeightRows + feature;
            if (input && edge + phi_edge < edge_end && feature + 3 < rows
                && (reinterpret_cast<uintptr_t>(input + offset) & 15) == 0) {
                copy_phi_vector(output, input + offset);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    output[k] = input && edge + phi_edge < edge_end && feature + k < rows
                        ? __ldg(input + offset + k) : 0.f;
                }
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    #pragma unroll 1
    for (int item = thread; item < WeightReduction * WeightCols; item += WeightCore::kThreads) {
        const int angular_edge = item / WeightCols, col = item % WeightCols;
        const int tile = first_tile + col / TerminalSpan;
        const int target = angular_edge * AngularStride + col;
        const auto q = tile < NumTiles && edge + angular_edge < edge_end
            ? edge_contraction(in, edge + angular_edge, weight_tiles[tile],
                               col % TerminalSpan, in.rphi != nullptr)
            : Directional<false>{};
        stage.angular[0][target] = q.value;
        stage.angular[1][target] = q.direction;
    }
}

template<bool Atomic>
__global__ void projection_double_backward(Inputs in, Index edge_chunk, float* output) {
    const Index block = blockIdx.x;
    const int embedding_tiles = (in.embedding - 1) / WeightRows + 1;
    const Index split = block / (Index(WeightPanels) * embedding_tiles);
    const Index first_edge = split * edge_chunk;
    const Index edge_end = first_edge + min(edge_chunk, in.edges - first_edge);
    const int first_row = (block / WeightPanels % embedding_tiles) * WeightRows;
    const int rows = min(WeightRows, in.embedding - first_row);
    const int first_tile = WeightParts * (block % WeightPanels);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warp_m = warp % (WeightRows / WeightWarpRows), warp_n = warp / (WeightRows / WeightWarpRows);

    __shared__ WeightStorage storage;
    WeightWarpMma mma;
    WeightWarpMma::FragmentC result;
    result.clear();
    load_weight_stage(storage.stage[0], in, first_edge, edge_end, first_row, rows, first_tile);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    int current = 0;
    for (int64_t cursor = first_edge; cursor < edge_end; cursor += WeightReduction, current ^= 1) {
        const Index edge = Index(cursor);
        if (cursor + WeightReduction < edge_end)
            load_weight_stage(storage.stage[current ^ 1], in, Index(cursor + WeightReduction),
                              edge_end, first_row, rows, first_tile);
        auto& stage = storage.stage[current];
        WeightWarpMma::IteratorA a({stage.phi[0], ColumnMajor(WeightRows)}, lane);
        WeightWarpMma::IteratorB b({stage.angular[0], RowMajor(AngularStride)}, lane);
        a.add_tile_offset({warp_m, 0});
        b.add_tile_offset({0, warp_n});
        #pragma unroll 2
        for (int k = 0; k < WeightReduction; ++k) {
            WeightWarpMma::FragmentA a0, ar;
            WeightWarpMma::FragmentB b0, br;
            a.load(a0);
            a.load_with_pointer_offset(ar, PhiPlane);
            b.load(b0);
            b.load_with_pointer_offset(br, AngularPlane);
            mma(result, a0, br, result);
            mma(result, ar, b0, result);
            ++a;
            ++b;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }

    WeightWarpMma::IteratorC writer({storage.result, RowMajor(WeightCols)}, lane);
    writer.add_tile_offset({warp_m, warp_n});
    writer.store(result);
    __syncthreads();
    for (int i = threadIdx.x; i < WeightRows * WeightCols; i += WeightCore::kThreads) {
        const int row = i / WeightCols, col = i % WeightCols;
        const int tile_id = first_tile + col / TerminalSpan;
        if (row < rows && tile_id < NumTiles) {
            const auto tile = weight_tiles[tile_id];
            const int lane_col = col % TerminalSpan;
            if (lane_col < tile.count) {
                const Index offset = Index(first_row + row) * WeightDim + tile.offset + lane_col * tile.stride;
                if constexpr (Atomic) atomicAdd(output + offset, storage.result[i]);
                else output[offset] = storage.result[i];
            }
        }
    }
}

constexpr int TerminalColumns = WeightCols;
constexpr int TerminalParts = WeightParts;
constexpr int TerminalPanels = WeightPanels;
constexpr int AngularValuePlane = PhiMma::Rows * TerminalColumns;

// Q remains in one shared panel; only phi/rphi use the two async stages.
struct ProjectionGradientMma {
    using WarpMma = WeightWarpMma;
    using Fragment = typename WarpMma::FragmentC;
    static constexpr int Rows = WeightRows;
    static constexpr int Threads = WeightCore::kThreads;

    struct alignas(16) Stage {
        float phi[2][PhiPlane];
    };
    struct Storage {
        Stage stage[2];
    };

    template<bool Full>
    CUTLASS_DEVICE static void load_stage(
        Stage& stage, Inputs const& in, Index edge, int first, int rows,
        int radial, int radial_cols
    ) {
        if constexpr (Rows < 128) {
            if (''' + terminal_thread + r''' >= WeightReduction * Rows / 4) return;
        }
        const int row = ''' + terminal_thread + r''' / (Rows / 4);
        const int col = 4 * (''' + terminal_thread + r''' % (Rows / 4));
        const Index offset = (edge + first + row) * in.embedding + radial + col;
        const float* inputs[] = {in.phi, in.rphi};
        #pragma unroll
        for (int direction = 0; direction < 2; ++direction) {
            const auto* input = inputs[direction];
            auto* output = stage.phi[direction] + row * Rows + col;
            if (input && first + row < rows && (Full || col + 3 < radial_cols)
                && (reinterpret_cast<uintptr_t>(input + offset) & 15) == 0) {
                copy_phi_vector(output, input + offset);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    output[k] = input && first + row < rows && (Full || col + k < radial_cols)
                        ? __ldg(input + offset + k) : 0.f;
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    template<bool Full>
    CUTLASS_DEVICE static void multiply(
        Storage& shared, Fragment& result, Inputs const& in, const float* angular,
        Index edge, int rows, int radial, int radial_cols
    ) {
        const int warp = ''' + terminal_thread + r''' / 32, lane = threadIdx.x % 32;
        constexpr int WarpRows = Rows / WeightWarpRows;
        WarpMma mma;
        load_stage<Full>(shared.stage[0], in, edge, 0, rows, radial, radial_cols);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        for (int first = 0; first < rows; first += WeightReduction) {
            const int current = (first / WeightReduction) & 1;
            if (first + WeightReduction < rows)
                load_stage<Full>(shared.stage[current ^ 1], in, edge,
                    first + WeightReduction, rows, radial, radial_cols);
            typename WarpMma::IteratorA a(
                {shared.stage[current].phi[0], ColumnMajor(Rows)}, lane);
            typename WarpMma::IteratorB b(
                {const_cast<float*>(angular) + first * TerminalColumns, RowMajor(TerminalColumns)}, lane);
            a.add_tile_offset({warp % WarpRows, 0});
            b.add_tile_offset({0, warp / WarpRows});
            typename WarpMma::FragmentA a0[2], ar[2];
            typename WarpMma::FragmentB b0[2], br[2];
            a.load(a0[0]);
            a.load_with_pointer_offset(ar[0], PhiPlane);
            b.load(b0[0]);
            b.load_with_pointer_offset(br[0], AngularValuePlane);
            ++a;
            ++b;
            #pragma unroll
            for (int k = 0; k < WeightReduction; ++k) {
                if (k + 1 < WeightReduction) {
                    const int next = (k + 1) % 2;
                    a.load(a0[next]);
                    a.load_with_pointer_offset(ar[next], PhiPlane);
                    b.load(b0[next]);
                    b.load_with_pointer_offset(br[next], AngularValuePlane);
                    ++a;
                    ++b;
                }
                mma(result, a0[k % 2], br[k % 2], result);
                mma(result, ar[k % 2], b0[k % 2], result);
            }
            if (first + WeightReduction < rows) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
        }
    }

    template<class Consume>
    CUTLASS_DEVICE static void store(Fragment const& result, Consume consume) {
        using Iterator = typename WarpMma::IteratorC;
        using Policy = typename Iterator::Policy;
        const int warp = ''' + terminal_thread + r''' / 32;
        const auto lane = Policy::get_lane_layout().inverse(threadIdx.x % 32);
        constexpr int LaneRows = Policy::LaneMmaShape::kM;
        constexpr int LaneCols = Policy::LaneMmaShape::kN;
        const int row = (warp % (Rows / WeightWarpRows)) * WeightWarpRows + lane.row() * LaneRows;
        const int col = (warp / (Rows / WeightWarpRows)) * WeightWarpCols + lane.column() * LaneCols;
        #pragma unroll
        for (int m = 0; m < Iterator::ThreadShape::kRow; ++m) {
            #pragma unroll
            for (int n = 0; n < Iterator::ThreadShape::kColumn; ++n) {
                consume(row + (m / LaneRows) * Iterator::Delta::kRow + m % LaneRows,
                        col + (n / LaneCols) * Iterator::Delta::kColumn + n % LaneCols,
                        result[m * Iterator::ThreadShape::kColumn + n]);
            }
        }
    }
};
static_assert(ProjectionGradientMma::Threads == PhiMma::Threads);

CUTLASS_DEVICE int terminal_weight_column(int panel, int col) {
    if constexpr (DenseTerminalTiles) {
        const int weight = panel * TerminalColumns + col;
        return weight < WeightDim ? weight : -1;
    } else {
        const int index = panel * TerminalParts + col / TerminalSpan;
        if (index >= NumTiles) return -1;
        const auto tile = weight_tiles[index];
        const int lane = col % TerminalSpan;
        return lane < tile.count ? tile.offset + lane * tile.stride : -1;
    }
}

'''
        f"{terminal_pairs}\n"
        r'''
template<bool Full>
__global__ __launch_bounds__(PhiOnlyMma::Threads, 2) void phi_double_backward(Inputs in, float* output) {
    if constexpr (Full) {
        if constexpr (ProjectionDirection) assume_full_directions(in);
        else assume_radial_layout(in);
    }
    const Index block = blockIdx.x;
    const int radial_tiles = (in.embedding - 1) / PhiOnlyMma::Cols + 1;
    const Index first_edge = (block / radial_tiles) * PhiOnlyMma::Rows;
    const int first_radial = (block % radial_tiles) * PhiOnlyMma::Cols;
    const int radial_cols = Full ? PhiOnlyMma::Cols : min(PhiOnlyMma::Cols, in.embedding - first_radial);
    const int rows = int(min(Index(PhiOnlyMma::Rows), in.edges - first_edge));
    __shared__ PhiOnlyMma::Storage shared;
    PhiOnlyMma::Fragment result;
    result.clear();
    if constexpr (ProjectionDirection) {
        PhiOnlyMma::multiply<false>(shared, result, NumTiles * TerminalSpan,
            [&](int row, int k) -> Directional<false> {
                return edge_contraction(in, first_edge + row,
                    weight_tiles[k / TerminalSpan], k % TerminalSpan, true);
            },
            [&](int col, int k) -> Directional<false> {
                const int weight = terminal_weight_column(
                    k / TerminalColumns, k % TerminalColumns);
                if (!(Full || col < radial_cols) || weight < 0) return {};
                const Index offset = Index(first_radial + col) * WeightDim + weight;
                return {in.projection ? __ldg(in.projection + offset) : 0.f,
                        in.rprojection ? __ldg(in.rprojection + offset) : 0.f};
            });
    } else {
        extern __shared__ __align__(16) unsigned char angular_bytes[];
        auto* angular = reinterpret_cast<float*>(angular_bytes);
        for (int panel = 0; panel < TerminalPanels; ++panel) {
            produce_terminal_angular<false>(in, angular, first_edge, rows, panel, false);
            __syncthreads();
            PhiOnlyMma::multiply<false>(shared, result, TerminalColumns,
                [&](int row, int k) -> float {
                    return angular[row * TerminalColumns + k];
                },
                [&](int col, int k) -> float {
                    const int weight = terminal_weight_column(panel, k);
                    return (Full || col < radial_cols) && weight >= 0
                        ? __ldg(in.projection + Index(first_radial + col) * WeightDim + weight) : 0.f;
                });
            __syncthreads();
        }
    }
    PhiOnlyMma::store(result, [&](int row, int col, auto value) {
        if (row < rows && (Full || col < radial_cols)) {
            if constexpr (ProjectionDirection)
                output[(first_edge + row) * in.embedding + first_radial + col] = value.direction;
            else
                output[(first_edge + row) * in.embedding + first_radial + col] = value;
        }
    });
}

template<bool Full>
CUTLASS_DEVICE void accumulate_edge_features(
    float* output, const float* tile, Index edge, int rows, int first_radial,
    int radial_cols, int embedding
) {
    constexpr int Columns = PhiMma::Cols;
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (Full || (embedding % 4 == 0 && (reinterpret_cast<uintptr_t>(output) & 15) == 0)) {
        for (int i = ''' + terminal_thread + r'''; i < rows * Columns / 4; i += PhiMma::Threads) {
            const int row = i / (Columns / 4), col = 4 * (i % (Columns / 4));
            if (Full || col + 3 < radial_cols) {
                auto* address = reinterpret_cast<float4*>(
                    output + (edge + row) * embedding + first_radial + col);
                atomicAdd(address, reinterpret_cast<const float4*>(tile)[i]);
            }
        }
        return;
    }
    #endif
    for (int i = ''' + terminal_thread + r'''; i < rows * Columns; i += PhiMma::Threads) {
        const int row = i / Columns, col = i % Columns;
        if (Full || col < radial_cols)
            atomicAdd(output + (edge + row) * embedding + first_radial + col, tile[i]);
    }
}

template<bool Full>
CUTLASS_DEVICE void accumulate_projection(
    float* output, const ProjectionGradientMma::Fragment& result, float* scratch,
    int panel, int first_radial, int radial_cols
) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (DenseTerminalTiles) {
        constexpr int Rows = std::min(ProjectionGradientMma::Rows,
                                      PhiMma::Rows * PhiMma::Cols / TerminalColumns);
        const int first_weight = panel * TerminalColumns;
        #pragma unroll
        for (int begin = 0; begin < ProjectionGradientMma::Rows; begin += Rows) {
            ProjectionGradientMma::store(result, [&](int row, int col, float value) {
                if (row >= begin && row < begin + Rows)
                    scratch[(row - begin) * TerminalColumns + col] = value;
            });
            __syncthreads();
            for (int i = ''' + terminal_thread + r'''; i < Rows * TerminalColumns / 4; i += ProjectionGradientMma::Threads) {
                const int row = begin + i / (TerminalColumns / 4);
                const int weight = first_weight + 4 * (i % (TerminalColumns / 4));
                if ((Full || row < radial_cols) && weight + 3 < WeightDim) {
                    auto* address = reinterpret_cast<float4*>(
                        output + Index(first_radial + row) * WeightDim + weight);
                    atomicAdd(address, reinterpret_cast<const float4*>(scratch)[i]);
                }
            }
            __syncthreads();
        }
        return;
    }
    #endif
    ProjectionGradientMma::store(result, [&](int row, int col, float value) {
        const int weight = terminal_weight_column(panel, col);
        if ((Full || row < radial_cols) && weight >= 0)
            atomicAdd(output + Index(first_radial + row) * WeightDim + weight, value);
    });
}

''' + terminal_mapping + r'''    const Index edge_begin = Index(split) * edge_chunk;
    const Index edge_end = edge_begin + min(edge_chunk, in.edges - edge_begin);
    constexpr int EdgeRows = PhiMma::Rows;
    static_assert(ProjectionGradientMma::Rows == PhiMma::Cols);
''' + terminal_storage + r'''    auto* angular = reinterpret_cast<float*>(angular_bytes);
    ProjectionGradientMma::Fragment param;
    param.clear();
    const bool need_value = in.rphi || (ProjectionDirection && in.rprojection);
    float db = 0.f;
''' + park_parameters + r'''
    for (int64_t cursor = edge_begin; cursor < edge_end; cursor += EdgeRows) {
        const Index edge = Index(cursor);
        const int rows = int(min(Index(EdgeRows), edge_end - edge));
''' + angular_owner + r'''        db += produce_terminal_angular(in, angular, edge, rows, panel, need_value);
        __syncthreads();
''' + restore_parameters + r'''        ProjectionGradientMma::multiply<Full>(
            shared.projection, param, in, angular, edge, rows, first_radial, radial_cols);
        __syncthreads();

        PhiMma::Fragment radial;
        radial.clear();
        const float* projections[] = {in.projection, in.rprojection};
        #pragma unroll
        for (int direction = 0; direction < (ProjectionDirection ? 2 : 1); ++direction) {
            PhiMma::multiply<false>(shared.phi, radial, TerminalColumns,
                [&](int row, int k) -> float {
                    const int plane = direction ? 0 : AngularValuePlane;
                    return angular[plane + row * TerminalColumns + k];
                },
                [&](int col, int k) -> float {
                    const int weight = terminal_weight_column(panel, k);
                    return (Full || col < radial_cols) && weight >= 0
                        ? __ldg(projections[direction] + Index(first_radial + col) * WeightDim + weight) : 0.f;
                });
            __syncthreads();
        }
        PhiMma::store(radial, [&](int row, int col, float value) {
            shared.result.data()[row * PhiMma::Cols + col] = value;
        });
        __syncthreads();
        accumulate_edge_features<Full>(
            phi, shared.result.data(), edge, rows, first_radial, radial_cols, in.embedding);
        __syncthreads();
''' + save_parameters + r'''    }
    // The directional angular tile is shared by all radial slabs.
    if (RadialAffine && bias && first_radial == 0)
        accumulate_bias(bias, panel, db);
    accumulate_projection<Full>(
        projection, param, shared.result.data(), panel, first_radial, radial_cols);
}

__global__ void bias_double_backward(Inputs in, float* bias) {
    const Index edge = Index(blockIdx.x) / TerminalPanels * PhiMma::Rows;
    const int panel = blockIdx.x % TerminalPanels;
    const int rows = int(min(Index(PhiMma::Rows), in.edges - edge));
    accumulate_bias(bias, panel, produce_terminal_angular<false, false>(in, nullptr, edge, rows, panel, false));
}

const float* input_ptr(std::optional<torch::Tensor> const& tensor) {
    return tensor ? tensor->data_ptr<float>() : nullptr;
}

float* output_ptr(std::optional<torch::Tensor> const& tensor) {
    return tensor ? tensor->data_ptr<float>() : nullptr;
}

void run_double_backward(
    torch::Tensor x, torch::Tensor y, torch::Tensor phi, torch::Tensor projection,
    torch::Tensor g, std::optional<torch::Tensor> rx, std::optional<torch::Tensor> ry,
    std::optional<torch::Tensor> rphi, std::optional<torch::Tensor> rprojection,
    std::optional<torch::Tensor> bias, std::optional<torch::Tensor> rbias,
    torch::Tensor src, torch::Tensor dst, std::optional<torch::Tensor> hx,
    std::optional<torch::Tensor> hy, std::optional<torch::Tensor> hphi,
    std::optional<torch::Tensor> hprojection, std::optional<torch::Tensor> hg,
    std::optional<torch::Tensor> hbias,
    int64_t edge_chunk, int splits
) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const Inputs in{x.data_ptr<float>(), y.data_ptr<float>(), phi.data_ptr<float>(),
        projection.data_ptr<float>(), g.data_ptr<float>(), input_ptr(rx), input_ptr(ry),
        input_ptr(rphi), input_ptr(rprojection), input_ptr(bias), input_ptr(rbias),
        src.data_ptr<int>(), dst.data_ptr<int>(),
        static_cast<Index>(src.numel()), static_cast<int>(phi.size(1))};
    const bool full = in.embedding % RadialColumns == 0 && rx && ry && rphi
        && ProjectionDirection == rprojection.has_value();
    DerivativeStream* graph_lane = nullptr;
    cudaStream_t graph_stream = stream;
    if ((hx || hy || hg) && (hphi || hprojection)) {
        graph_lane = &derivative_stream(x.get_device(), stream);
        graph_stream = graph_lane->stream;
        C10_CUDA_CHECK(cudaEventRecord(graph_lane->ready, stream));
        C10_CUDA_CHECK(cudaStreamWaitEvent(graph_stream, graph_lane->ready, 0));
    }
''' + terminal_launch + r'''    } else {
        if constexpr (RadialAffine) {
            if (hbias) {
                const dim3 grid(((src.numel() - 1) / PhiMma::Rows + 1) * TerminalPanels);
                bias_double_backward<<<grid, PhiMma::Threads, 0, stream>>>(in, output_ptr(hbias));
            }
        }
        if (hphi) {
            constexpr int AngularBytes = ProjectionDirection ? 0
                : PhiOnlyMma::Rows * TerminalColumns * sizeof(float);
            if constexpr (!ProjectionDirection) {
                static thread_local int configured_phi = -1;
                if (configured_phi != x.get_device()) {
                    C10_CUDA_CHECK(cudaFuncSetAttribute(phi_double_backward<true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, AngularBytes));
                    C10_CUDA_CHECK(cudaFuncSetAttribute(phi_double_backward<false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, AngularBytes));
                    configured_phi = x.get_device();
                }
            }
            const dim3 phi_grid(static_cast<unsigned int>(
                ((src.numel() - 1) / PhiOnlyMma::Rows + 1)
                * ((phi.size(1) - 1) / PhiOnlyMma::Cols + 1)));
            if (ProjectionDirection ? full : in.embedding % RadialColumns == 0)
                phi_double_backward<true><<<phi_grid, PhiOnlyMma::Threads, AngularBytes, stream>>>(in, output_ptr(hphi));
            else
                phi_double_backward<false><<<phi_grid, PhiOnlyMma::Threads, AngularBytes, stream>>>(in, output_ptr(hphi));
        }
        if (hprojection) {
            const dim3 projection_grid(static_cast<unsigned int>(
                ((phi.size(1) - 1) / WeightRows + 1) * WeightPanels * splits));
            if (splits > 1)
                projection_double_backward<true><<<projection_grid, WeightCore::kThreads, 0, stream>>>(
                    in, static_cast<Index>(edge_chunk), output_ptr(hprojection));
            else
                projection_double_backward<false><<<projection_grid, WeightCore::kThreads, 0, stream>>>(
                    in, static_cast<Index>(edge_chunk), output_ptr(hprojection));
        }
    }
    if (hx || hy || hg) {
        const GraphOutputs out{output_ptr(hx), output_ptr(hy), output_ptr(hg)};
        const dim3 graph_grid(static_cast<unsigned int>(
            ((src.numel() - 1) / RadialMma::Rows + 1)
            * ((NumTiles + RadialMma::Cols / ChannelTile - 1) / (RadialMma::Cols / ChannelTile))));
        if (full && hx && hy) {
            if (hg)
                graph_double_backward<true><<<graph_grid, RadialMma::Threads, 0, graph_stream>>>(in, out);
            else
                graph_double_backward<true, false><<<graph_grid, RadialMma::Threads, 0, graph_stream>>>(in, out);
        } else {
            if (hg)
                graph_double_backward<false><<<graph_grid, RadialMma::Threads, 0, graph_stream>>>(in, out);
            else
                graph_double_backward<false, false><<<graph_grid, RadialMma::Threads, 0, graph_stream>>>(in, out);
        }
    }
    if (graph_lane) {
        C10_CUDA_CHECK(cudaEventRecord(graph_lane->done, graph_stream));
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream, graph_lane->done, 0));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

''' + terminal_capability + r'''PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_double_backward", &run_double_backward);
''' + terminal_binding + r'''}
'''
    )


def contraction_case(path, spec):
    d1, d2, d3 = spec["d1"], spec["d2"], spec["d3"]
    terms = spec["terms"]
    lines = [
        f"case {path}: {{",
        f"    const NodeOffset x = xb + {spec['x_offset']} + u * {d1};",
        f"    const Index y = yb + {spec['y_offset']};",
        f"    const NodeOffset g = gb + {spec['out_offset']} + u * {d3};",
    ]
    for j in range(d2):
        lines.extend((
            f"    const float y{j} = __ldg(in.y + y + {j});",
            f"    const float ry{j} = in.ry ? __ldg(in.ry + y + {j}) : 0.f;",
        ))
    for k in range(d3):
        lines.append(f"    const float g{k} = __ldg(in.g + g + {k});")
    lines.append("    float q = 0.f, rq = 0.f;")
    for i in range(d1):
        lines.extend((
            "    {",
            f"        const float x_value = __ldg(in.x + x + {i});",
            "        float yz = 0.f, ryz = 0.f;",
        ))
        for ii, j, k, coefficient in terms:
            if ii == i:
                literal = float_literal(coefficient)
                lines.extend((
                    f"        yz = fmaf({literal} * g{k}, y{j}, yz);",
                    f"        ryz = fmaf({literal} * g{k}, ry{j}, ryz);",
                ))
        lines.extend((
            "        if (need_value) q = fmaf(x_value, yz, q);",
            f"        if (in.rx) rq = fmaf(__ldg(in.rx + x + {i}), yz, rq);",
            "        if (in.ry) rq = fmaf(x_value, ryz, rq);",
            "    }",
        ))
    lines.extend(("    return {q, rq};", "}"))
    return "\n".join(lines)


def graph_path_pairs(specs, channel_tile):
    tiles = [(path, channel, min(channel_tile, spec["channels"] - channel))
             for path, spec in enumerate(specs) for channel in range(0, spec["channels"], channel_tile)]
    remaining = list(range(len(tiles)))
    pairs = []
    for fields in (("x_offset", "d1", "y_offset", "d2"), ("x_offset", "d1")):
        groups = defaultdict(list)
        for index in remaining:
            path, channel, count = tiles[index]
            groups[(*(specs[path][field] for field in fields), channel, count)].append(index)
        remaining = []
        for group in groups.values():
            pairs.extend(zip(group[::2], group[1::2]))
            if len(group) % 2:
                remaining.append(group[-1])
    pairs.extend(zip(remaining[::2], remaining[1::2]))
    if len(remaining) % 2:
        pairs.append((remaining[-1], None))
    assert sorted(index for pair in pairs for index in pair if index is not None) == list(range(len(tiles)))
    kinds, descriptors = [], []
    for first, second in pairs:
        a = tiles[first]
        b = tiles[second] if second is not None else None
        key = a[0], b[0] if b is not None else None, b is not None and a[1] == b[1]
        if key not in kinds:
            kinds.append(key)
        descriptors.append((first, second if second is not None else -1, kinds.index(key)))
    return kinds, descriptors


def graph_pair_case(kind, paths, specs):
    first, second, same_channel = paths
    members = [(0, specs[first])]
    if second is not None:
        members.append((1, specs[second]))
    xgroups, ygroups, ggroups = {}, {}, {}
    maps = []
    for member, spec in members:
        xkey = spec["x_offset"], spec["d1"], 0 if same_channel else member
        ykey = spec["y_offset"], spec["d2"]
        gkey = spec["out_offset"], spec["d3"], 0 if same_channel else member
        for groups, key in ((xgroups, xkey), (ygroups, ykey), (ggroups, gkey)):
            if key not in groups:
                groups[key] = []
            groups[key].append(member)
        maps.append((member, spec, list(xgroups).index(xkey), list(ygroups).index(ykey),
                     list(ggroups).index(gkey)))

    def active(members):
        return " || ".join(f"active{member}" for member in members)

    lines = [f"case {kind}: {{", "    int receiver = -1;"]
    for member, _ in members:
        lines.extend((
            f"    float bias{member} = 0.f, rbias{member} = 0.f;",
            f"    if (RadialAffine && active{member}) {{",
            f"        const Index b = tile{member}.offset + lane * tile{member}.stride;",
            f"        bias{member} = __ldg(in.bias + b);",
            f"        if (in.rbias) rbias{member} = __ldg(in.rbias + b);",
            "    }",
        ))
    for group, ((offset, dim, _), owners) in enumerate(ggroups.items()):
        lines += [f"    float dg{group}_{k} = 0.f, cached_g{group}_{k} = 0.f;" for k in range(dim)]

    def flush(padding):
        result = []
        for group, ((offset, dim, _), owners) in enumerate(ggroups.items()):
            result += [f"{padding}if ({active(owners)}) {{",
                       f"{padding}    const NodeOffset gb = NodeOffset(receiver) * OutputDim + {offset} + u{owners[0]} * {dim};"]
            result += [f"{padding}    atomicAdd(out.g + gb + {k}, dg{group}_{k});" for k in range(dim)]
            result += [f"{padding}}}"]
        return result

    lines += ["    #pragma unroll 1", "    for (int irow = 0; irow < EdgesPerGroup; ++irow) {",
              "        const int row = first_row + irow;", "        const Index edge = first_edge + row;",
              "        if (edge >= in.edges) break;", "        const int source = __ldg(in.src + edge);",
              "        const int dst = __ldg(in.dst + edge);",
              "        if constexpr (!NeedGradOut) {",
              "            if (receiver != dst) {", "                if (out.x || out.y) {"]
    for group, ((offset, dim, _), owners) in enumerate(ggroups.items()):
        lines += [f"                    const NodeOffset gb{group} = NodeOffset(dst) * OutputDim + {offset} + u{owners[0]} * {dim};"]
        lines += [f"                    cached_g{group}_{k} = ({active(owners)}) ? __ldg(in.g + gb{group} + {k}) : 0.f;"
                  for k in range(dim)]
    lines += ["                }", "                receiver = dst;", "            }", "        }",
              "        if (out.g && receiver != dst) {", "            if (receiver >= 0) {"]
    lines += flush("                ")
    lines += ["            }"]
    for group, ((_, dim, _), _) in enumerate(ggroups.items()):
        lines += [f"            dg{group}_{k} = 0.f;" for k in range(dim)]
    lines += ["            receiver = dst;", "        }"]
    for group, ((offset, dim, _), owners) in enumerate(xgroups.items()):
        lines += [f"        const NodeOffset xb{group} = NodeOffset(source) * InputDim + {offset} + u{owners[0]} * {dim};"]
        for i in range(dim):
            lines += [f"        const float x{group}_{i} = ({active(owners)}) ? __ldg(in.x + xb{group} + {i}) : 0.f;",
                      f"        const float rx{group}_{i} = in.rx && ({active(owners)}) ? __ldg(in.rx + xb{group} + {i}) : 0.f;",
                      f"        float dx{group}_{i} = 0.f;"]
    for group, ((offset, dim), owners) in enumerate(ygroups.items()):
        lines += [f"        const Index yb{group} = edge * EdgeDim + {offset};"]
        for j in range(dim):
            lines += [f"        const float y{group}_{j} = ({active(owners)}) ? __ldg(in.y + yb{group} + {j}) : 0.f;",
                      f"        const float ry{group}_{j} = in.ry && ({active(owners)}) ? __ldg(in.ry + yb{group} + {j}) : 0.f;",
                      f"        float dy{group}_{j} = 0.f;"]
    for member, spec, xgroup, ygroup, ggroup in maps:
        d1, d2, d3 = spec["d1"], spec["d2"], spec["d3"]
        lines += [f"        if (active{member}) {{",
                  f"            auto w = weights[row * RadialMma::Cols + {member} * ChannelTile + lane];",
                  f"            if (RadialAffine) {{ w.value += bias{member}; w.direction += rbias{member}; }}"]
        for i in range(d1):
            lines += [f"            const float drx{i} = in.rx ? w.value * rx{xgroup}_{i} : 0.f;",
                      f"            const float tx{i} = (in.rphi || (ProjectionDirection && in.rprojection) || (RadialAffine && in.rbias)) ? fmaf(w.direction, x{xgroup}_{i}, drx{i}) : drx{i};"]
        for j in range(d2):
            lines += [f"            const float dry{j} = in.ry ? w.value * ry{ygroup}_{j} : 0.f;",
                      f"            const float ty{j} = (in.rphi || (ProjectionDirection && in.rprojection) || (RadialAffine && in.rbias)) ? fmaf(w.direction, y{ygroup}_{j}, dry{j}) : dry{j};"]
        lines += ["            if (out.x || out.y) {",
                  f"                const NodeOffset gb = NodeOffset(dst) * OutputDim + {spec['out_offset']} + u{member} * {d3};"]
        lines += [f"                const float g{k} = NeedGradOut ? __ldg(in.g + gb + {k}) : cached_g{ggroup}_{k};" for k in range(d3)]
        classes = build_signed_ij_classes(spec["terms"], spec_y_offset=0, y_name_base=0)
        for group in classes:
            expression = " + ".join(
                f"{float_literal(coefficient)} * g{k}"
                for _, _, k, coefficient in group.members[0].terms
            )
            lines += ["                {", f"                    const float cg = {expression};",
                      "                    if (out.x) {"]
            for item in group.members:
                value = "cg" if item.relative_sign > 0 else "-cg"
                lines += [f"                        dx{xgroup}_{item.i_idx} = fmaf({value}, ty{item.j_name}, dx{xgroup}_{item.i_idx});"]
            lines += ["                    }", "                    if (out.y) {"]
            for item in group.members:
                value = "cg" if item.relative_sign > 0 else "-cg"
                lines += [f"                        dy{ygroup}_{item.j_name} = fmaf({value}, tx{item.i_idx}, dy{ygroup}_{item.j_name});"]
            lines += ["                    }", "                }"]
        lines += ["            }", "            if (out.g) {"]
        products = {}
        for i, j, k, coefficient in spec["terms"]:
            products.setdefault((i, j), []).append((k, coefficient))
        for (i, j), outputs in products.items():
            lines += ["                {", f"                    float product = tx{i} * y{ygroup}_{j};",
                      f"                    if (in.ry) product = fmaf(x{xgroup}_{i}, dry{j}, product);"]
            for k, coefficient in outputs:
                lines += [f"                    dg{ggroup}_{k} = fmaf({float_literal(coefficient)}, product, dg{ggroup}_{k});"]
            lines += ["                }"]
        lines += ["            }", "        }"]
    lines += ["        if (out.x) {"]
    for group, ((offset, dim, _), owners) in enumerate(xgroups.items()):
        condition = " || ".join(f"tile{owner}.count == ChannelTile" for owner in owners)
        if 1 < dim <= 32:
            values = ", ".join(f"dx{group}_{i}" for i in range(dim))
            lines += [f"            if ((DenseWeightTiles || {condition}) && 4 * (irow + 1) >= {dim}) {{",
                      "                __syncwarp(channel_mask());",
                      f"                const float values[] = {{{values}}};",
                      f"                publish_warp(out.x + NodeOffset(source) * InputDim + {offset} + tile{owners[0]}.channel * {dim}, scratch, lane, values);",
                      f"            }} else if ({active(owners)}) {{"]
        else:
            lines += [f"            if ({active(owners)}) {{"]
        lines += [f"                atomicAdd(out.x + xb{group} + {i}, dx{group}_{i});" for i in range(dim)]
        lines += ["            }"]
    lines += ["        }", "        if (out.y) {", "            #pragma unroll",
              "            for (int delta = ChannelTile / 2; delta > 0; delta /= 2) {"]
    for group, ((_, dim), _) in enumerate(ygroups.items()):
        lines += [f"                dy{group}_{j} += __shfl_down_sync(channel_mask(), dy{group}_{j}, delta, ChannelTile);" for j in range(dim)]
    lines += ["            }", "            if (lane == 0) {"]
    for group, ((_, dim), _) in enumerate(ygroups.items()):
        lines += [f"                atomicAdd(out.y + yb{group} + {j}, dy{group}_{j});" for j in range(dim)]
    lines += ["            }", "        }", "    }", "    if (out.g && receiver >= 0) {"]
    lines += flush("        ")
    lines += ["    }", "    break;", "}"]
    return "\n".join(lines)


def terminal_pair_case(path, spec, *, direction_plane, cache_grad_out):
    d1, d2, d3 = spec["d1"], spec["d2"], spec["d3"]
    lines = [f"case {path}: {{", "    int previous_source = -1, previous_dst = -1;"]
    if cache_grad_out:
        lines += [f"    float g{k} = 0.f;" for k in range(d3)]
    lines += [f"    float xg{j} = 0.f, rxg{j} = 0.f;" for j in range(d2)]
    lines += [
        "    #pragma unroll 1",
        "    for (int r = 0; r < RowsPerGroup; ++r) {",
        "        const int row = first_row + r;",
        "        if (row >= rows) break;",
        "        const Index edge = first_edge + row;",
        "        const int src = __ldg(in.src + edge), dst = __ldg(in.dst + edge);",
    ]
    receiver_base = f"            const NodeOffset gb = NodeOffset(dst) * OutputDim + {spec['out_offset']} + u * {d3};"
    if cache_grad_out:
        lines += ["        if (dst != previous_dst) {", receiver_base]
        lines += [f"            g{k} = __ldg(in.g + gb + {k});" for k in range(d3)]
        lines += ["        }"]
    lines += [
        "        if (src != previous_source || dst != previous_dst) {",
        "            previous_source = src;",
        "            previous_dst = dst;",
        f"            const NodeOffset xb = NodeOffset(src) * InputDim + {spec['x_offset']} + u * {d1};",
    ]
    if not cache_grad_out:
        lines += [receiver_base]
        lines += [f"            const float g{k} = __ldg(in.g + gb + {k});" for k in range(d3)]
    lines += [f"            xg{j} = rxg{j} = 0.f;" for j in range(d2)]
    for i in range(d1):
        lines += [
            "            {",
            f"                const float x = __ldg(in.x + xb + {i});",
            f"                const float rx = in.rx ? __ldg(in.rx + xb + {i}) : 0.f;",
        ]
        classes = build_signed_ij_classes(
            [term for term in spec["terms"] if term[0] == i],
            spec_y_offset=0, y_name_base=0,
        )
        for group in classes:
            expression = " + ".join(
                f"{float_literal(coefficient)} * g{k}"
                for _, _, k, coefficient in group.members[0].terms
            )
            lines += ["                {", f"                    const float h = {expression};"]
            for member in group.members:
                value = "h" if member.relative_sign > 0 else "-h"
                j = member.j_name
                lines += [
                    f"                    xg{j} = fmaf({value}, x, xg{j});",
                    f"                    if (in.rx) rxg{j} = fmaf({value}, rx, rxg{j});",
                ]
            lines += ["                }"]
        lines += ["            }"]
    lines += [
        "        }",
        f"        const Index yb = edge * EdgeDim + {spec['y_offset']};",
        "        float q = 0.f, rq = 0.f;",
    ]
    for j in range(d2):
        lines += [
            f"        const float y{j} = __ldg(in.y + yb + {j});",
            f"        if (need_value) q = fmaf(xg{j}, y{j}, q);",
            f"        if (in.rx) rq = fmaf(rxg{j}, y{j}, rq);",
            f"        if (in.ry) rq = fmaf(xg{j}, __ldg(in.ry + yb + {j}), rq);",
        ]
    lines += [
        "        if constexpr (PublishValue)",
        "            angular[row * TerminalColumns + group % TerminalParts * TerminalSpan + lane] = q;",
        "        if constexpr (PublishDirection)",
        f"            angular[{direction_plane} + row * TerminalColumns + group % TerminalParts * TerminalSpan + lane] = rq;",
        "        if constexpr (RadialAffine) sum_rq += rq;",
        "    }",
        "    break;",
        "}",
    ]
    return "\n".join(lines)


def make_terminal_angular(specs, *, projection_direction, warp_size):
    direction_plane = "AngularValuePlane" if projection_direction else "(PublishValue ? AngularValuePlane : 0)"
    # Bound the live receiver and two angular fragments in the terminal CTA.
    cache_grad_out = all(2 * spec["d2"] + spec["d3"] <= warp_size for spec in specs)
    cases = indent("\n".join(
        terminal_pair_case(path, spec, direction_plane=direction_plane, cache_grad_out=cache_grad_out)
        for path, spec in enumerate(specs)
    ), "    ")
    return f"""
CUTLASS_DEVICE void accumulate_bias(float* output, int panel, float gradient) {{
    const int column = terminal_weight_column(panel, threadIdx.x % TerminalColumns);
    if (column >= 0) atomicAdd(output + column, gradient);
}}

template<bool PublishValue = true, bool PublishDirection = true>
CUTLASS_DEVICE float produce_terminal_angular(
    Inputs const& in, float* angular, Index first_edge, int rows,
    int panel, bool need_value
) {{
    const int group = threadIdx.x / TerminalSpan, lane = threadIdx.x % TerminalSpan;
    constexpr int RowsPerGroup = PhiMma::Rows / (ProjectionGradientMma::Threads / TerminalColumns);
    const int first_row = group / TerminalParts * RowsPerGroup;
    const int index = panel * TerminalParts + group % TerminalParts;
    const bool present = index < NumTiles;
    const WeightTile tile = present ? weight_tiles[index] : WeightTile{{}};
    const bool active = present && (DenseTerminalTiles || lane < tile.count);
    // Valid lanes write their angular terms in the path consumer below.
    const int initialized = active ? max(0, min(RowsPerGroup, rows - first_row)) : 0;
    for (int r = initialized; r < RowsPerGroup; ++r) {{
        const int row = first_row + r;
        if constexpr (PublishValue)
            angular[row * TerminalColumns + group % TerminalParts * TerminalSpan + lane] = 0.f;
        if constexpr (PublishDirection)
            angular[{direction_plane} + row * TerminalColumns + group % TerminalParts * TerminalSpan + lane] = 0.f;
    }}
    if (!active) return 0.f;
    const int u = tile.channel + lane;
    float sum_rq = 0.f;
    switch (tile.path) {{
{cases}
    }}
    return sum_rq;
}}
"""


def make_contractions(specs, graph_kinds):
    contraction_cases = indent("\n".join(contraction_case(path, spec) for path, spec in enumerate(specs)), "    ")
    graph_cases = indent("\n".join(graph_pair_case(kind, pair, specs)
                                 for kind, pair in enumerate(graph_kinds)), "    ")
    graph_source = f"""
template<bool NeedGradOut>
CUTLASS_DEVICE void contract_graph_pair(
    Inputs const& in, GraphOutputs const& out, GraphPair pair,
    Index first_edge, int first_row, Directional<true>* weights
) {{
    const int lane = threadIdx.x % ChannelTile;
    const auto tile0 = weight_tiles[pair.first];
    const auto tile1 = pair.second >= 0 ? weight_tiles[pair.second] : WeightTile{{0, 0, 0, 0, 1}};
    const bool active0 = DenseWeightTiles || lane < tile0.count;
    const bool active1 = pair.second >= 0 && (DenseWeightTiles || lane < tile1.count);
    const int u0 = tile0.channel + lane, u1 = tile1.channel + lane;
    constexpr int EdgesPerGroup = RadialMma::Rows / (RadialMma::Threads / ChannelTile);
    // The warp no longer needs the consumed prefix of its projection stripe.
    float* scratch = reinterpret_cast<float*>(weights + first_row * RadialMma::Cols);
    switch (pair.kind) {{
{graph_cases}
    }}
}}
"""
    return f"""// q is the edge weight gradient; rq differentiates its x and y operands.
// Neither result is written outside the CUTLASS operand tile.
CUTLASS_DEVICE Directional<false> edge_contraction(
    Inputs const& in, Index edge, WeightTile tile, int lane, bool need_value
) {{
    if (edge >= in.edges || (!DenseWeightTiles && lane >= tile.count)) return {{}};
    const int u = tile.channel + lane;
    const NodeOffset xb = NodeOffset(__ldg(in.src + edge)) * InputDim;
    const Index yb = edge * EdgeDim;
    const NodeOffset gb = NodeOffset(__ldg(in.dst + edge)) * OutputDim;
    switch (tile.path) {{
{contraction_cases}
    }}
    return {{}};
}}

template<int Components>
CUTLASS_DEVICE void publish_warp(float* output, float* scratch, int lane, const float (&values)[Components]) {{
    static_assert(Components > 1 && Components <= MaxPublishComponents);
    #pragma unroll
    for (int i = 0; i < Components; ++i) scratch[lane * Components + i] = values[i];
    __syncwarp(channel_mask());
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((reinterpret_cast<uintptr_t>(output) & 15) == 0) {{
        #pragma unroll
        for (int i = lane; i < ChannelTile * Components / 4; i += ChannelTile)
            atomicAdd(reinterpret_cast<float4*>(output) + i, reinterpret_cast<float4*>(scratch)[i]);
    }} else
    #endif
    {{
        #pragma unroll
        for (int i = lane; i < ChannelTile * Components; i += ChannelTile)
            atomicAdd(output + i, scratch[i]);
    }}
    __syncwarp(channel_mask());
}}

{graph_source}

"""


def terminal_span(op, channel_tile, radial_columns):
    if radial_columns < 64:
        return channel_tile
    return min(channel_tile, max(4, 1 << (op.max_channels - 1).bit_length()))


def make_source(op, *, warp_size, projection_direction=True, radial_columns=128,
                affine=False, channel_tile=32, paired=False):
    tiles = []
    dense = terminal_dense = True
    span = terminal_span(op, channel_tile, radial_columns)
    for path, spec in enumerate(op.generated_specs):
        stride = spec.get("weight_stride", 1)
        for channel in range(0, spec["channels"], channel_tile):
            count = min(channel_tile, spec["channels"] - channel)
            offset = spec["weight_offset"] + channel * stride
            dense = dense and offset == channel_tile * len(tiles) and count == channel_tile and stride == 1
            terminal_dense = terminal_dense and offset == span * len(tiles) and count == span and stride == 1
            tiles.append(f"    {{{path}, {channel}, {count}, {offset}, {stride}}},")
    storage = "__constant__ " if len(tiles) <= 1024 else "const "
    tile_data = "\n".join(tiles)
    constants = f"""
using NodeOffset = std::make_unsigned_t<Index>;
constexpr int InputDim = {op.in1_dim};
constexpr int EdgeDim = {op.in2_dim};
constexpr int OutputDim = {op.out_dim};
constexpr int MaxPublishComponents = {min(32, max(s['d1'] for s in op.generated_specs))};
constexpr int WeightDim = {op.weight_numel};
constexpr int NumTiles = {len(tiles)};
constexpr bool DenseWeightTiles = {str(dense).lower()};
constexpr int TerminalSpan = {span};
constexpr bool DenseTerminalTiles = {str(terminal_dense).lower()};
__device__ {storage}WeightTile weight_tiles[NumTiles] = {{
{tile_data}
}};
"""
    graph_kinds, graph_pairs = graph_path_pairs(op.generated_specs, channel_tile)
    graph_data = ",\n".join(f"    {{{first}, {second}, {kind}}}"
                            for first, second, kind in graph_pairs)
    constants += f"__device__ {storage}GraphPair graph_pairs[{len(graph_pairs)}] = {{\n{graph_data}\n}};\n"
    angular = make_terminal_angular(
        op.generated_specs, projection_direction=projection_direction, warp_size=warp_size,
    )
    kernels = double_backward_kernels(angular, paired)
    return (
        double_backward_header(projection_direction, radial_columns, affine, channel_tile, paired)
        + STREAM_SOURCE + constants + CUDA_INPUTS
        + make_contractions(op.generated_specs, graph_kinds) + kernels
    )


def run(
    op, x, y, phi, projection, grad_out, rx, ry, rphi, rprojection, graph, *,
    needs=(True, True, True, True, True), bias=None, rbias=None, bias_needs=(False,),
):
    if x.dtype != torch.float32:
        raise ValueError("UVU weight double backward currently requires FP32")
    if phi.shape[1] >= 2**31:
        raise OverflowError("UVU projection width exceeds the CUTLASS index range")
    values = (x, y, phi, projection, grad_out)
    directions = (rx, ry, rphi, rprojection)
    active = tuple(value is not None for value in directions)
    edges = phi.shape[0]
    affine = bias is not None
    radial_live = [any(active[:i] + active[i + 1 :]) for i in range(len(needs))]
    if rbias is not None:
        radial_live[0] = radial_live[1] = radial_live[4] = True
    live = tuple(need and edges > 0 and enabled for need, enabled in zip(needs, radial_live))
    need_hbias = affine and bias_needs[0]
    live_hbias = need_hbias and edges > 0 and (rx is not None or ry is not None)
    hbias = torch.zeros_like(bias, memory_format=torch.contiguous_format) if need_hbias else None
    both_terminals = live[2] and live[3]
    radial_dim = phi.shape[1]
    radial_columns = min(128, max(16, 1 << (radial_dim - 1).bit_length()))
    channel_tile = min(32, max(8, 1 << (op.max_channels - 1).bit_length()))
    terminal_parts = 2 * channel_tile // terminal_span(op, channel_tile, radial_columns)
    if both_terminals:
        edge_chunk = max(512, 2 * radial_dim)
        radial_tiles = (radial_dim + 127) // 128
        target_blocks = 2 * get_device_properties(x.device).multi_processor_count
        minimum_panels = (op.weight_numel + 2 * channel_tile - 1) // (2 * channel_tile)
        if ((edges + edge_chunk - 1) // edge_chunk) * minimum_panels * radial_tiles < target_blocks:
            # Use more edge splits if the fused terminals cannot fill the SMs.
            tiles = sum((spec["channels"] + channel_tile - 1) // channel_tile for spec in op.generated_specs)
            blocks_per_split = ((tiles + terminal_parts - 1) // terminal_parts) * radial_tiles
            if ((edges + edge_chunk - 1) // edge_chunk) * blocks_per_split < target_blocks:
                edge_rows = 64
                target_rows = target_blocks * edge_rows
                chunks = (edges * blocks_per_split + target_rows - 1) // target_rows
                edge_chunk = min(edge_chunk, max(1, chunks) * edge_rows)
    else:
        edge_chunk = max(256, 2 * radial_dim, (edges + 63) // 64)
    splits = (edges + edge_chunk - 1) // edge_chunk if live[3] else 1
    outputs = tuple(
        (torch.empty_like(value, memory_format=torch.contiguous_format)
         if enabled and ((i == 2 and not both_terminals) or (i == 3 and splits == 1 and not both_terminals))
         else torch.zeros_like(value, memory_format=torch.contiguous_format))
        if need else None
        for i, (value, need, enabled) in enumerate(zip(values, needs, live))
    )
    result = (*outputs, hbias) if affine else outputs
    if not any(live) and not live_hbias:
        return result

    # Projection splits reduce into the output. Bound the split grid as well as tensor offsets.
    terminal_blocks = ((radial_dim + 127) // 128) * projection.shape[1] * splits if live[3] else 0
    largest = max(edges * radial_dim, projection.numel(), terminal_blocks, edge_chunk)
    index_bits = 64 if largest >= 2**31 else op.index_bits
    arch = get_cuda_arch(x.device)
    projection_direction = rprojection is not None
    paired = False
    radial_tiles = (radial_dim + radial_columns - 1) // radial_columns
    edge_rows = 64
    if both_terminals and radial_columns == 128 and radial_tiles % 2 == 0 and edges // edge_rows >= 4 * splits:
        tiles = sum((spec["channels"] + channel_tile - 1) // channel_tile for spec in op.generated_specs)
        paired_blocks = ((tiles + terminal_parts - 1) // terminal_parts) * (radial_tiles // 2) * splits
        device = get_device_properties(x.device)
        shared_values = 2 * edge_rows * radial_columns + 4 * edge_rows * channel_tile
        paired = (
            10 * paired_blocks >= 9 * device.multi_processor_count
            and 4 * shared_values <= device.shared_memory_per_block_optin
        )
    key = arch, index_bits, projection_direction, radial_columns, affine, channel_tile, paired
    extensions = getattr(op, "weight_double_backward_extensions", None)
    if extensions is None:
        extensions = {}
        op.weight_double_backward_extensions = extensions
    ext = extensions.get(key)
    if ext is None:
        base_name = (
            "lunatp_uvuconv_weight_double_backward_receiver_inputs"
            + ("" if projection_direction else "_frozen_projection") + ("_affine" if affine else "")
        )
        warp_size = get_device_properties(x.device).warp_size
        for use_pair in (True, False) if paired else (False,):
            ext = load_cuda_extension(
                base_name + ("_paired_radial" if use_pair else ""),
                make_source(op, warp_size=warp_size, projection_direction=projection_direction,
                            radial_columns=radial_columns,
                            affine=affine, channel_tile=channel_tile, paired=use_pair), arch=arch,
                use_fast_math=False, index_bits=index_bits, minimal_headers=True,
                compact_native=index_bits == 32,
            )
            if not use_pair or ext.prepare_paired_terminal(x):
                break
        extensions[key] = ext
    ext.run_double_backward(
        *values, *directions, bias, rbias, graph.src, graph.dst,
        *(out if enabled else None for out, enabled in zip(outputs, live)),
        hbias if live_hbias else None,
        edge_chunk, splits,
    )
    return result
