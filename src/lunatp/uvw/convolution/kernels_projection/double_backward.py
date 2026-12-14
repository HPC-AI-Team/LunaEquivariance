"""UVW convolution with projected weights: double-backward CUDA and native launch."""

from collections import defaultdict
from functools import lru_cache
from math import gcd
from textwrap import indent

import torch

from .utils import channel_index, forward_shards, forward_stats, weight_specs

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension, shared_memory_budget
from .....utils.precision import float_literal
from .....utils.streams import STREAM_SOURCE
from ....uvu.convolution.kernels.utils import FORWARD_SPLIT_EDGES
from ....utils.layout import build_signed_ij_classes

RECEIVER_EDGE_TILE = 32
RECEIVER_RADIAL_TILE = 16
RECEIVER_WINDOW_EDGES = 2 * RECEIVER_EDGE_TILE
TERMINAL_RADIAL_COLUMNS = 128


def warp_mma_loop(*, addressed):
    if addressed:
        prologue = """            WarpOperator mma;
            constexpr int WarpSteps = Base::kWarpGemmIterations;
            int read_stage = 0, write_stage = 2;
"""
        before_load = """                    if (k == 0 && iterations > 2) {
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
"""
        after_load = ""
        mma = "mma"
        final_comment = ""
    else:
        prologue = """            typename Pipeline::FragmentA next_a;
            typename Pipeline::FragmentB next_b;
            constexpr int WarpSteps = Pipeline::kWarpGemmIterations;
"""
        before_load = """                    if (k == WarpSteps - 1) {
                        this->smem_iterator_A_.store(this->transform_A_(next_a));
                        this->smem_iterator_B_.store(this->transform_B_(next_b));
                        this->gmem_wait();
                        this->advance_smem_stages();
                    }
"""
        after_load = """                    if (k == 0) {
                        next_a.clear();
                        next_b.clear();
                        a.load(next_a);
                        b.load(next_b);
                        ++a;
                        ++b;
                    }
"""
        mma = "this->warp_mma"
        final_comment = "            // The final tile has no following shared stage or warp fragment.\n"
    return f"""            typename WarpOperator::FragmentA warp_a[2];
            typename WarpOperator::FragmentB warp_b[2];
            this->warp_tile_iterator_A_.set_kgroup_index(0);
            this->warp_tile_iterator_B_.set_kgroup_index(0);
            this->warp_tile_iterator_A_.load(warp_a[0]);
            this->warp_tile_iterator_B_.load(warp_b[0]);
            ++this->warp_tile_iterator_A_;
            ++this->warp_tile_iterator_B_;
{prologue}            for (; iterations > 1; --iterations) {{
                #pragma unroll
                for (int k = 0; k < WarpSteps; ++k) {{
{before_load}                    const int next = (k + 1) % 2;
                    this->warp_tile_iterator_A_.set_kgroup_index((k + 1) % WarpSteps);
                    this->warp_tile_iterator_B_.set_kgroup_index((k + 1) % WarpSteps);
                    this->warp_tile_iterator_A_.load(warp_a[next]);
                    this->warp_tile_iterator_B_.load(warp_b[next]);
                    ++this->warp_tile_iterator_A_;
                    ++this->warp_tile_iterator_B_;
{after_load}                    {mma}(accum, warp_a[k % 2], warp_b[k % 2], accum);
                }}
            }}
{final_comment}            #pragma unroll
            for (int k = 0; k < WarpSteps; ++k) {{
                if (k + 1 < WarpSteps) {{
                    const int next = (k + 1) % 2;
                    this->warp_tile_iterator_A_.set_kgroup_index(k + 1);
                    this->warp_tile_iterator_B_.set_kgroup_index(k + 1);
                    this->warp_tile_iterator_A_.load(warp_a[next]);
                    this->warp_tile_iterator_B_.load(warp_b[next]);
                    ++this->warp_tile_iterator_A_;
                    ++this->warp_tile_iterator_B_;
                }}
                {mma}(accum, warp_a[k % 2], warp_b[k % 2], accum);
            }}
"""


def double_backward_header(projection_direction, radial_columns, graph_rows, input_adjoint, with_bias):
    return (
        r'''
#include <torch/extension.h>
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
        rf'''#define INPUT_ADJOINT {int(input_adjoint)}
constexpr bool BiasAdjoint = {str(with_bias).lower()};
constexpr bool ProjectionDirection = {str(projection_direction).lower()};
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
        : produce(produce_), origin(ThreadMap::initial_offset(threadIdx.x)), reduction(reduction_) {}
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

template<class WarpMma, int Rows, int WarpRows, int WarpCols, class Consume>
CUTLASS_DEVICE void store_warp_fragment(const typename WarpMma::FragmentC& result, Consume consume) {
    using Iterator = typename WarpMma::IteratorC;
    using Policy = typename Iterator::Policy;
    constexpr int LaneRows = Policy::LaneMmaShape::kM;
    constexpr int LaneCols = Policy::LaneMmaShape::kN;
    const int warp = threadIdx.x / 32;
    const auto lane = Policy::get_lane_layout().inverse(threadIdx.x % 32);
    const int row = (warp % (Rows / WarpRows)) * WarpRows + lane.row() * LaneRows;
    const int col = (warp / (Rows / WarpRows)) * WarpCols + lane.column() * LaneCols;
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
'''
        + warp_mma_loop(addressed=False)
        + r'''        }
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
'''
        + warp_mma_loop(addressed=True)
        + r'''        }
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
        Pipeline mma(shared, threadIdx.x, threadIdx.x / 32, threadIdx.x % 32);
        if constexpr (Reset) result.clear();
        if (reduction == 0) return;
        mma((reduction - 1) / Tile::kK + 1, result,
            IteratorA(a, reduction), IteratorB(b, reduction), result, shared);
    }

    template<class Consume>
    CUTLASS_DEVICE static void store(Fragment const& result, Consume consume) {
        store_warp_fragment<WarpMma, Tile::kM, Warp::kM, Warp::kN>(result, consume);
    }
};

constexpr int ChannelTile = 32;
'''
        rf'''constexpr int GraphRows = {graph_rows};
'''
        r'''using RadialMma = ProjectionMma<Shape<GraphRows, 64, 8>, Shape<GraphRows / 2, 32, 8>, RowMajor, RowMajor, true,
    std::conditional_t<INPUT_ADJOINT, float, Directional<true>>,
    std::conditional_t<ProjectionDirection && !INPUT_ADJOINT, Directional<true>, float>>;
using PhiMma = ProjectionMma<Shape<64, RadialColumns, TerminalReduction>,
    Shape<TerminalWarpExtent, RadialWarpColumns, TerminalReduction>, RowMajor, ColumnMajor, false,
    float>;
struct GraphPair { int first, second, kind; };

struct WeightTile {
    int path, channel, count, offset, stride;
};
'''
    )


CUDA_INPUTS = r"""
struct Inputs {
    const float *x, *y, *phi, *projection, *g, *rx, *ry, *rphi, *rprojection;
    const int *src, *dst;
    Index edges;
    int embedding;
    const float* bias;
};

struct GraphOutputs {
    float *x, *y, *g;
};

CUTLASS_DEVICE void assume_radial_layout(Inputs const& in) {
    __builtin_assume(in.embedding == RadialColumns);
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

def double_backward_kernels(terminal_pairs, publication_size):
    return (
        r'''struct RadialPhiInput {
    Inputs const& in;
    Index first_edge;

    template<class Element>
    CUTLASS_DEVICE void copy(Element* output, int row, uint32_t k, bool valid_k) const {
        const Index edge = first_edge + row;
        const bool valid = valid_k && edge < in.edges;
        const Index offset = valid ? edge * in.embedding + k : 0;
        if constexpr (INPUT_ADJOINT) {
            copy_radial_float(output, in.phi + offset, valid);
        } else {
            copy_radial_float(&output->value, in.phi + offset, valid);
            copy_radial_float(&output->direction,
                in.rphi ? in.rphi + offset : in.phi, valid && in.rphi);
        }
    }
};

template<bool HasProjectionDirection>
struct RadialProjectionInput {
    using Element = std::conditional_t<HasProjectionDirection && !INPUT_ADJOINT, Directional<true>, float>;
    Inputs const& in;
    Index column = 0;
    bool valid_column;

    CUTLASS_DEVICE static Index weight_column(int col, int first_tile) {
        const auto pair = graph_pairs[first_tile / 2];
        const int index = col / ChannelTile ? pair.second : pair.first;
        if (index < 0) return -1;
        const auto tile = weight_tiles[index];
        const int lane = col % ChannelTile;
        return DenseWeightTiles || lane < tile.count ? tile.offset + lane * tile.stride : -1;
    }

    CUTLASS_DEVICE RadialProjectionInput(Inputs const& in_, int first_tile) : in(in_) {
        using ThreadMap = typename RadialMma::Core::IteratorThreadMapB;
        static_assert(ThreadMap::Iterations::kContiguous == 1);
        const Index w = weight_column(ThreadMap::initial_offset(threadIdx.x).contiguous(), first_tile);
        valid_column = w >= 0;
        column = valid_column ? w : 0;
    }

    CUTLASS_DEVICE void copy(Element* output, int, uint32_t k, bool valid_k) const {
        const bool valid = valid_k && valid_column;
        const Index offset = valid ? Index(k) * WeightDim + column : 0;
        if constexpr (INPUT_ADJOINT) {
            copy_radial_float(output, in.rprojection + offset, valid);
        } else if constexpr (HasProjectionDirection) {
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
    if constexpr (INPUT_ADJOINT) {
        in.rx = in.ry = in.rphi = nullptr;
        __builtin_assume(in.rprojection != nullptr && out.x != nullptr && out.y != nullptr);
    }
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
'''
        f'    __shared__ cutlass::AlignedBuffer<float, {publication_size}> publication;\n'
        r'''    RadialMma::Fragment result;
    RadialMma::multiply(shared.operands, result, in.embedding,
        RadialPhiInput{in, first_edge}, RadialProjectionInput<ProjectionDirection>{in, first_tile});
    __syncthreads();
    RadialMma::store(result, [&](int row, int col, auto weight) {
        auto& slot = shared.weights.data()[row * RadialMma::Cols + col];
        if constexpr (INPUT_ADJOINT) {
            if constexpr (BiasAdjoint) {
                const Index w = RadialProjectionInput<true>::weight_column(col, first_tile);
                if (w >= 0) weight += __ldg(in.bias + w);
            }
            slot = Directional<true>{0.f, weight};
        } else {
            slot = weight;
        }
    });
    __syncthreads();
    const int warp = threadIdx.x / 32;
    constexpr int EdgesPerWarp = RadialMma::Rows / (RadialMma::Threads / 32);
    contract_graph_pair<NeedGradOut>(in, out, graph_pairs[first_tile / 2], first_edge,
                        warp * EdgesPerWarp, shared.weights.data(), publication.data());
}


constexpr int WeightRows = RadialColumns;
constexpr int WeightWarpRows = RadialWarpColumns;
constexpr int WeightWarpCols = TerminalWarpExtent;
constexpr int WeightCols = 2 * ChannelTile;
constexpr int WeightPanels = (NumTiles + 1) / 2;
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

template<bool Full>
CUTLASS_DEVICE void load_projection_phi_packet(
    float (&plane)[2][PhiPlane], const Inputs& in, Index offset,
    int target, bool valid_row, int col, int radial_cols
) {
    const float* inputs[] = {in.phi, in.rphi};
    #pragma unroll
    for (int direction = 0; direction < 2; ++direction) {
        const auto* input = inputs[direction];
        auto* output = plane[direction] + target;
        if (input && valid_row && (Full || col + 3 < radial_cols)
            && (reinterpret_cast<uintptr_t>(input + offset) & 15) == 0) {
            copy_phi_vector(output, input + offset);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                output[k] = input && valid_row && (Full || col + k < radial_cols)
                    ? __ldg(input + offset + k) : 0.f;
        }
    }
}

CUTLASS_DEVICE void load_weight_stage(WeightStage& stage, Inputs const& in,
    Index edge, Index edge_end, int radial, int rows, int first_tile) {
    const int thread = threadIdx.x;
    if (WeightRows == 128 || thread < WeightReduction * WeightRows / 4) {
        const int phi_edge = thread / (WeightRows / 4);
        const int feature = 4 * (thread % (WeightRows / 4));
        const Index offset = (edge + phi_edge) * in.embedding + radial + feature;
        load_projection_phi_packet<false>(stage.phi, in, offset, phi_edge * WeightRows + feature,
                                          edge + phi_edge < edge_end, feature, rows);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    #pragma unroll 1
    for (int item = thread; item < WeightReduction * WeightCols; item += WeightCore::kThreads) {
        const int angular_edge = item / WeightCols, col = item % WeightCols;
        const int tile = first_tile + col / ChannelTile;
        const int target = angular_edge * AngularStride + col;
        const auto q = tile < NumTiles && edge + angular_edge < edge_end
            ? edge_contraction(in, edge + angular_edge, weight_tiles[tile],
                               col % ChannelTile, in.rphi != nullptr)
            : Directional<false>{};
        stage.angular[0][target] = q.value;
        stage.angular[1][target] = q.direction;
    }
}

#if !INPUT_ADJOINT
__global__ void projection_double_backward(Inputs in, float* output) {
    const Index block = blockIdx.x;
    const Index edge_end = in.edges;
    const int first_row = (block / WeightPanels) * WeightRows;
    const int rows = min(WeightRows, in.embedding - first_row);
    const int first_tile = 2 * (block % WeightPanels);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warp_m = warp % (WeightRows / WeightWarpRows), warp_n = warp / (WeightRows / WeightWarpRows);

    __shared__ WeightStorage storage;
    WeightWarpMma mma;
    WeightWarpMma::FragmentC result;
    result.clear();
    load_weight_stage(storage.stage[0], in, 0, edge_end, first_row, rows, first_tile);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    int current = 0;
    for (int64_t cursor = 0; cursor < edge_end; cursor += WeightReduction, current ^= 1) {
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
        const int tile_id = first_tile + col / ChannelTile;
        if (row < rows && tile_id < NumTiles) {
            const auto tile = weight_tiles[tile_id];
            const int lane_col = col % ChannelTile;
            if (lane_col < tile.count) {
                const Index offset = Index(first_row + row) * WeightDim
                                     + tile.offset + lane_col * tile.stride;
                output[offset] = storage.result[i];
            }
        }
    }
}

#endif

constexpr int TerminalColumns = 2 * ChannelTile;
constexpr int TerminalPanels = (NumTiles + 1) / 2;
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
            if (threadIdx.x >= WeightReduction * Rows / 4) return;
        }
        const int row = threadIdx.x / (Rows / 4);
        const int col = 4 * (threadIdx.x % (Rows / 4));
        const Index offset = (edge + first + row) * in.embedding + radial + col;
        load_projection_phi_packet<Full>(stage.phi, in, offset, row * Rows + col,
                                         first + row < rows, col, radial_cols);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    template<bool Full>
    CUTLASS_DEVICE static void multiply(
        Storage& shared, Fragment& result, Inputs const& in, const float* angular,
        Index edge, int rows, int radial, int radial_cols
    ) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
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
        store_warp_fragment<WarpMma, Rows, WeightWarpRows, WeightWarpCols>(result, consume);
    }
};
static_assert(ProjectionGradientMma::Threads == PhiMma::Threads);

CUTLASS_DEVICE int terminal_weight_column(int panel, int col) {
    if constexpr (DenseWeightTiles) {
        const int weight = panel * TerminalColumns + col;
        return weight < WeightDim ? weight : -1;
    } else {
        const int index = panel * 2 + col / ChannelTile;
        if (index >= NumTiles) return -1;
        const auto tile = weight_tiles[index];
        const int lane = col % ChannelTile;
        return lane < tile.count ? tile.offset + lane * tile.stride : -1;
    }
}

'''
        f"{terminal_pairs}\n"
        r'''
template<bool Full, bool KeepBaseAngular>
CUTLASS_DEVICE void add_radial_panel(
    PhiMma::Storage& shared, PhiMma::Fragment& result, Inputs const& in,
    const float* angular, int panel, int first_radial, int radial_cols
) {
    const float* projections[] = {in.projection, in.rprojection};
    #pragma unroll
    for (int direction = INPUT_ADJOINT; direction < (ProjectionDirection ? 2 : 1); ++direction) {
        PhiMma::multiply<false>(shared, result, TerminalColumns,
            [&](int row, int k) -> float {
                const int plane = KeepBaseAngular && direction == 0 ? AngularValuePlane : 0;
                return angular[plane + row * TerminalColumns + k];
            },
            [&](int col, int k) -> float {
                const int weight = terminal_weight_column(panel, k);
                return (Full || col < radial_cols) && weight >= 0
                    ? __ldg(projections[direction] + Index(first_radial + col) * WeightDim + weight) : 0.f;
            });
        __syncthreads();
    }
}

template<bool Full>
__global__ __launch_bounds__(PhiMma::Threads, 2) void phi_double_backward(Inputs in, float* output) {
    if constexpr (INPUT_ADJOINT) {
        in.rx = in.ry = in.rphi = nullptr;
        __builtin_assume(in.rprojection != nullptr);
    }
    if constexpr (Full) {
        if constexpr (ProjectionDirection) assume_full_directions(in);
        else assume_radial_layout(in);
    }
    const Index block = blockIdx.x;
    const int radial_tiles = Full ? 1 : (in.embedding - 1) / PhiMma::Cols + 1;
    const Index first_edge = (block / radial_tiles) * PhiMma::Rows;
    const int first_radial = Full ? 0 : (block % radial_tiles) * PhiMma::Cols;
    const int radial_cols = Full ? PhiMma::Cols : min(PhiMma::Cols, in.embedding - first_radial);
    const int rows = int(min(Index(PhiMma::Rows), in.edges - first_edge));
    __shared__ PhiMma::Storage shared;
    extern __shared__ __align__(16) unsigned char angular_bytes[];
    auto* angular = reinterpret_cast<float*>(angular_bytes);
    PhiMma::Fragment result;
    result.clear();
    for (int panel = int(blockIdx.z); panel < TerminalPanels; panel += int(gridDim.z)) {
        produce_terminal_angular<ProjectionDirection>(
            in, angular, first_edge, rows, panel, ProjectionDirection);
        __syncthreads();
        add_radial_panel<Full, ProjectionDirection>(shared, result, in, angular, panel, first_radial, radial_cols);
    }
    PhiMma::store(result, [&](int row, int col, float value) {
        if (row < rows && (Full || col < radial_cols)) {
            float* target = output + (first_edge + row) * in.embedding + first_radial + col;
            if (gridDim.z == 1) *target = value;
            else atomicAdd(target, value);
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
        for (int i = threadIdx.x; i < rows * Columns / 4; i += PhiMma::Threads) {
            const int row = i / (Columns / 4), col = 4 * (i % (Columns / 4));
            if (Full || col + 3 < radial_cols) {
                auto* address = Full
                    ? reinterpret_cast<float4*>(output + edge * Columns) + i
                    : reinterpret_cast<float4*>(output + (edge + row) * embedding + first_radial + col);
                atomicAdd(address, reinterpret_cast<const float4*>(tile)[i]);
            }
        }
        return;
    }
    #endif
    for (int i = threadIdx.x; i < rows * Columns; i += PhiMma::Threads) {
        const int row = i / Columns, col = i % Columns;
        if (Full || col < radial_cols)
            atomicAdd(output + (edge + row) * embedding + first_radial + col, tile[i]);
    }
}

template<bool Full>
CUTLASS_DEVICE void accumulate_projection(
    float* output, const ProjectionGradientMma::Fragment& result, float* scratch,
    int panel, int first_radial, int radial_cols, bool accumulate
) {
    if (!accumulate) {
        ProjectionGradientMma::store(result, [&](int row, int col, float value) {
            const int weight = terminal_weight_column(panel, col);
            if ((Full || row < radial_cols) && weight >= 0)
                output[Index(first_radial + row) * WeightDim + weight] = value;
        });
        return;
    }
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (DenseWeightTiles) {
        constexpr int Rows = PhiMma::Rows * PhiMma::Cols / TerminalColumns;
        const int first_weight = panel * TerminalColumns;
        #pragma unroll
        for (int begin = 0; begin < ProjectionGradientMma::Rows; begin += Rows) {
            ProjectionGradientMma::store(result, [&](int row, int col, float value) {
                if (row >= begin && row < begin + Rows)
                    scratch[(row - begin) * TerminalColumns + col] = value;
            });
            __syncthreads();
            for (int i = threadIdx.x; i < Rows * TerminalColumns / 4; i += ProjectionGradientMma::Threads) {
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

// The weight contraction is produced once and consumed by both terminal GEMMs.
// Each block owns a range of edges, weight columns and radial features.
template<bool Full>
__global__ __launch_bounds__(ProjectionGradientMma::Threads, 2) void terminal_double_backward(
    Inputs in, Index edge_chunk, float* phi, float* projection, bool accumulate
) {
    if constexpr (Full) assume_full_directions(in);
    const Index block = blockIdx.x;
    const int radial_tiles = Full ? 1 : (in.embedding - 1) / PhiMma::Cols + 1;
    const int panel = block % TerminalPanels;
    const Index split = block / (Index(TerminalPanels) * radial_tiles);
    const int first_radial = Full ? 0 : (block / TerminalPanels % radial_tiles) * PhiMma::Cols;
    const int radial_cols = Full ? PhiMma::Cols : min(PhiMma::Cols, in.embedding - first_radial);
    const Index edge_begin = Index(split) * edge_chunk;
    const Index edge_end = edge_begin + min(edge_chunk, in.edges - edge_begin);
    constexpr int EdgeRows = PhiMma::Rows;
    static_assert(ProjectionGradientMma::Rows == PhiMma::Cols);
    __shared__ union {
        ProjectionGradientMma::Storage projection;
        PhiMma::Storage phi;
        cutlass::AlignedBuffer<float, EdgeRows * PhiMma::Cols> result;
    } shared;
    extern __shared__ __align__(16) unsigned char angular_bytes[];
    auto* angular = reinterpret_cast<float*>(angular_bytes);
    ProjectionGradientMma::Fragment param;
    param.clear();
    const bool need_value = in.rphi || (phi && ProjectionDirection);

    for (int64_t cursor = edge_begin; cursor < edge_end; cursor += EdgeRows) {
        const Index edge = Index(cursor);
        const int rows = int(min(Index(EdgeRows), edge_end - edge));
        produce_terminal_angular(in, angular, edge, rows, panel, need_value);
        __syncthreads();
        ProjectionGradientMma::multiply<Full>(
            shared.projection, param, in, angular, edge, rows, first_radial, radial_cols);
        __syncthreads();

        if (phi) {
            PhiMma::Fragment radial;
            radial.clear();
            add_radial_panel<Full, true>(shared.phi, radial, in, angular, panel, first_radial, radial_cols);
            PhiMma::store(radial, [&](int row, int col, float value) {
                shared.result.data()[row * PhiMma::Cols + col] = value;
            });
            __syncthreads();
            accumulate_edge_features<Full>(
                phi, shared.result.data(), edge, rows, first_radial, radial_cols, in.embedding);
            __syncthreads();
        }
    }
    accumulate_projection<Full>(
        projection, param, shared.result.data(), panel, first_radial, radial_cols, accumulate);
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
    torch::Tensor src, torch::Tensor dst, std::optional<torch::Tensor> hx,
    std::optional<torch::Tensor> hy, std::optional<torch::Tensor> hphi,
    std::optional<torch::Tensor> hprojection, std::optional<torch::Tensor> hg,
    int64_t edge_chunk, int splits, std::optional<torch::Tensor> bias
) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const Inputs in{x.data_ptr<float>(), y.data_ptr<float>(), phi.data_ptr<float>(),
        projection.data_ptr<float>(), g.data_ptr<float>(), input_ptr(rx), input_ptr(ry),
        input_ptr(rphi), input_ptr(rprojection), src.data_ptr<int>(), dst.data_ptr<int>(),
        static_cast<Index>(src.numel()), static_cast<int>(phi.size(1)), input_ptr(bias)};
    const bool full = in.embedding == RadialColumns && rx && ry && rphi
        && ProjectionDirection == rprojection.has_value();
    DerivativeStream* graph_lane = nullptr;
    cudaStream_t graph_stream = stream;
    if ((hx || hy || hg) && (hphi || hprojection)) {
        graph_lane = &derivative_stream(x.get_device(), stream);
        graph_stream = graph_lane->stream;
        C10_CUDA_CHECK(cudaEventRecord(graph_lane->ready, stream));
        C10_CUDA_CHECK(cudaStreamWaitEvent(graph_stream, graph_lane->ready, 0));
    }
    #if !INPUT_ADJOINT
    if (hprojection && !hphi && splits == 1) {
        const dim3 grid(static_cast<unsigned int>(((phi.size(1) - 1) / WeightRows + 1) * WeightPanels));
        projection_double_backward<<<grid, WeightCore::kThreads, 0, stream>>>(in, output_ptr(hprojection));
    } else if (hprojection) {
        constexpr int AngularBytes = 2 * PhiMma::Rows * TerminalColumns * sizeof(float) + TerminalCgBytes;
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
                in, static_cast<Index>(edge_chunk), output_ptr(hphi), destination, splits > 1);
        else
            terminal_double_backward<false><<<terminal_grid, ProjectionGradientMma::Threads, AngularBytes, stream>>>(
                in, static_cast<Index>(edge_chunk), output_ptr(hphi), destination, splits > 1);
    } else
    #endif
    if (hphi) {
        constexpr int AngularBytes = (ProjectionDirection ? 2 : 1) * PhiMma::Rows * TerminalColumns * sizeof(float) + TerminalCgBytes;
        static thread_local int configured_phi = -1;
        if (configured_phi != x.get_device()) {
            if constexpr (!INPUT_ADJOINT)
                C10_CUDA_CHECK(cudaFuncSetAttribute(phi_double_backward<true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, AngularBytes));
            C10_CUDA_CHECK(cudaFuncSetAttribute(phi_double_backward<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, AngularBytes));
            configured_phi = x.get_device();
        }
        const int64_t phi_blocks = ((src.numel() - 1) / PhiMma::Rows + 1)
            * ((phi.size(1) - 1) / PhiMma::Cols + 1);
        const int phi_splits = int(std::min<int64_t>(TerminalPanels,
            std::max<int64_t>(1, std::min<int64_t>(16, (1024 + phi_blocks - 1) / phi_blocks))));
        const dim3 phi_grid(static_cast<unsigned int>(phi_blocks), 1, phi_splits);
        if constexpr (!INPUT_ADJOINT) {
            if (ProjectionDirection ? full : in.embedding == RadialColumns)
                phi_double_backward<true><<<phi_grid, PhiMma::Threads, AngularBytes, stream>>>(in, output_ptr(hphi));
            else
                phi_double_backward<false><<<phi_grid, PhiMma::Threads, AngularBytes, stream>>>(in, output_ptr(hphi));
        } else {
            phi_double_backward<false><<<phi_grid, PhiMma::Threads, AngularBytes, stream>>>(in, output_ptr(hphi));
        }
    }
    if (hx || hy || hg) {
        const GraphOutputs out{output_ptr(hx), output_ptr(hy), output_ptr(hg)};
        const dim3 graph_grid(static_cast<unsigned int>(
            ((src.numel() - 1) / RadialMma::Rows + 1)
            * ((NumTiles + RadialMma::Cols / ChannelTile - 1) / (RadialMma::Cols / ChannelTile))));
        if constexpr (INPUT_ADJOINT) {
            graph_double_backward<false, false><<<graph_grid, RadialMma::Threads, 0, graph_stream>>>(in, out);
        } else if (full && hx && hy) {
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_double_backward", &run_double_backward);
}
'''
    )


def contraction_case(path, spec):
    d1, d2, d3 = spec["d1"], spec["d2"], spec["d3"]
    terms = spec["terms"]
    lines = [
        f"case {path}: {{",
        f"    const Index x = xb + {spec['x_offset']} + {channel_index(spec, 'x', 'u')} * {d1};",
        f"    const Index y = yb + {spec['y_offset']} + {channel_index(spec, 'y', 'u')} * {d2};",
        f"    const Index g = gb + {spec['out_offset']} + {channel_index(spec, 'out', 'u')} * {d3};",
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


def graph_path_pairs(specs):
    tiles = [(path, channel, min(32, spec["channels"] - channel))
             for path, spec in enumerate(specs) for channel in range(0, spec["channels"], 32)]
    remaining = list(range(len(tiles)))
    pairs = []
    for fields in (("x_offset", "d1", "y_offset", "d2", "edge_channels", "out_channels"),
                   ("x_offset", "d1", "edge_channels", "out_channels")):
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


def graph_pair_case(kind, paths, specs, *, early_grad_out, coalesce_grad_out):
    first, second, same_channel = paths
    members = [(0, specs[first])]
    if second is not None:
        members.append((1, specs[second]))
    xgroups, ygroups, ggroups = {}, {}, {}
    maps = []
    for member, spec in members:
        xkey = spec["x_offset"], spec["d1"], (spec["edge_channels"] * spec["out_channels"], 0 if same_channel else member)
        if early_grad_out and spec["edge_channels"] == 1:
            # All packed (u, w) lanes read and differentiate the same edge feature.
            ykey = spec["y_offset"], spec["d2"], (1, 0, 0)
        else:
            ykey = spec["y_offset"], spec["d2"], (
                spec["edge_channels"], spec["out_channels"], 0 if same_channel else member,
            )
        gkey = spec["out_offset"], spec["d3"], (spec["out_channels"], 0 if same_channel else member)
        for groups, key in ((xgroups, xkey), (ygroups, ykey), (ggroups, gkey)):
            if key not in groups:
                groups[key] = []
            groups[key].append(member)
        maps.append((member, spec, list(xgroups).index(xkey), list(ygroups).index(ykey),
                     list(ggroups).index(gkey)))

    def active(members):
        return " || ".join(f"active{member}" for member in members)

    member_specs = dict(members)

    def coordinate(owners, axis):
        owner = owners[0]
        return channel_index(member_specs[owner], axis, f"u{owner}")

    lines = [f"case {kind}: {{", "    int receiver = -1;"]
    for group, ((offset, dim, _), owners) in enumerate(ggroups.items()):
        lines += [f"    float dg{group}_{k} = 0.f, cached_g{group}_{k} = 0.f;" for k in range(dim)]

    def flush(padding):
        result = []
        for group, ((offset, dim, _), owners) in enumerate(ggroups.items()):
            channels = member_specs[owners[0]]["out_channels"]
            if coalesce_grad_out and 16 <= channels < 32 and 1 < dim <= 13:
                result += [
                    f"{padding}{{",
                    f"{padding}    const int w = {coordinate(owners, 'out')};",
                ]
                for k in range(dim):
                    result += [
                        f"{padding}    const float duplicate{k} = "
                        f"__shfl_down_sync(0xffffffffu, dg{group}_{k}, {channels});",
                        f"{padding}    if (lane < {channels})",
                        f"{padding}        scratch[w * {dim} + {k}] = lane < {32 - channels}"
                        f" ? dg{group}_{k} + duplicate{k} : dg{group}_{k};",
                    ]
                result += [
                    f"{padding}    __syncwarp();",
                    f"{padding}    float* values = out.g + Index(receiver) * OutputDim + {offset};",
                    f"{padding}    #pragma unroll",
                    f"{padding}    for (int i = lane; i < {channels * dim}; i += ChannelTile)",
                    f"{padding}        atomicAdd(values + i, scratch[i]);",
                    f"{padding}    __syncwarp();",
                    f"{padding}}}",
                ]
                continue
            result += [f"{padding}if ({active(owners)}) {{",
                       f"{padding}    const Index gb = Index(receiver) * OutputDim + {offset} + {coordinate(owners, 'out')} * {dim};"]
            result += [f"{padding}    atomicAdd(out.g + gb + {k}, dg{group}_{k});" for k in range(dim)]
            result += [f"{padding}}}"]
        return result

    lines += ["    #pragma unroll 1", "    for (int irow = 0; irow < EdgesPerWarp; ++irow) {",
              "        const int row = first_row + irow;", "        const Index edge = first_edge + row;",
              "        if (edge >= in.edges) break;", "        const int source = __ldg(in.src + edge);",
              "        const int dst = __ldg(in.dst + edge);",
              "        if constexpr (!NeedGradOut) {",
              "            if (receiver != dst) {", "                if (out.x || out.y) {"]
    for group, ((offset, dim, _), owners) in enumerate(ggroups.items()):
        lines += [f"                    const Index gb{group} = Index(dst) * OutputDim + {offset} + {coordinate(owners, 'out')} * {dim};"]
        lines += [f"                    cached_g{group}_{k} = ({active(owners)}) ? __ldg(in.g + gb{group} + {k}) : 0.f;"
                  for k in range(dim)]
    lines += ["                }", "                receiver = dst;", "            }", "        }",
              "        if (out.g && receiver != dst) {", "            if (receiver >= 0) {"]
    lines += flush("                ")
    lines += ["            }"]
    for group, ((_, dim, _), _) in enumerate(ggroups.items()):
        lines += [f"            dg{group}_{k} = 0.f;" for k in range(dim)]
    lines += ["            receiver = dst;", "        }"]
    for axis, groups, base in (("x", xgroups, "Index(source) * InputDim"), ("y", ygroups, "edge * EdgeDim")):
        for group, ((offset, dim, _), owners) in enumerate(groups.items()):
            lines.append(f"        const Index {axis}b{group} = {base} + {offset} + {coordinate(owners, axis)} * {dim};")
            for i in range(dim):
                lines.extend((
                    f"        const float {axis}{group}_{i} = ({active(owners)}) ? __ldg(in.{axis} + {axis}b{group} + {i}) : 0.f;",
                    f"        const float r{axis}{group}_{i} = in.r{axis} && ({active(owners)}) ? __ldg(in.r{axis} + {axis}b{group} + {i}) : 0.f;",
                    f"        float d{axis}{group}_{i} = 0.f;",
                ))
    for member, spec, xgroup, ygroup, ggroup in maps:
        d1, d2, d3 = spec["d1"], spec["d2"], spec["d3"]
        lines += [f"        if (active{member}) {{",
                  f"            const auto w = weights[row * RadialMma::Cols + {member} * ChannelTile + lane];"]
        for i in range(d1):
            lines += [f"            const float drx{i} = in.rx ? w.value * rx{xgroup}_{i} : 0.f;",
                      f"            const float tx{i} = (in.rphi || (ProjectionDirection && in.rprojection)) ? fmaf(w.direction, x{xgroup}_{i}, drx{i}) : drx{i};"]
        ty_lines = []
        ty_target = ty_lines if early_grad_out else lines
        for j in range(d2):
            lines.append(f"            const float dry{j} = in.ry ? w.value * ry{ygroup}_{j} : 0.f;")
            ty_target.append(
                f"            const float ty{j} = (in.rphi || (ProjectionDirection && in.rprojection)) "
                f"? fmaf(w.direction, y{ygroup}_{j}, dry{j}) : dry{j};"
            )

        xy_lines = [
            "            if (out.x || out.y) {",
            f"                const Index gb = Index(dst) * OutputDim + {spec['out_offset']} + "
            f"{channel_index(spec, 'out', f'u{member}')} * {d3};",
        ]
        xy_lines += [f"                const float g{k} = NeedGradOut ? __ldg(in.g + gb + {k}) : cached_g{ggroup}_{k};" for k in range(d3)]
        classes = build_signed_ij_classes(spec["terms"], spec_y_offset=0, y_name_base=0)
        for group in classes:
            expression = " + ".join(
                f"{float_literal(coefficient)} * g{k}"
                for _, _, k, coefficient in group.members[0].terms
            )
            xy_lines += ["                {", f"                    const float cg = {expression};",
                      "                    if (out.x) {"]
            for item in group.members:
                value = "cg" if item.relative_sign > 0 else "-cg"
                xy_lines += [f"                        dx{xgroup}_{item.i_idx} = fmaf({value}, ty{item.j_name}, dx{xgroup}_{item.i_idx});"]
            xy_lines += ["                    }", "                    if (out.y) {"]
            for item in group.members:
                value = "cg" if item.relative_sign > 0 else "-cg"
                xy_lines += [f"                        dy{ygroup}_{item.j_name} = fmaf({value}, tx{item.i_idx}, dy{ygroup}_{item.j_name});"]
            xy_lines += ["                    }", "                }"]
        xy_lines += ["            }"]
        g_lines = ["            if (out.g) {"]
        products = {}
        for i, j, k, coefficient in spec["terms"]:
            products.setdefault((i, j), []).append((k, coefficient))
        for (i, j), outputs in products.items():
            g_lines += ["                {", f"                    float product = tx{i} * y{ygroup}_{j};",
                      f"                    if (in.ry) product = fmaf(x{xgroup}_{i}, dry{j}, product);"]
            for k, coefficient in outputs:
                g_lines += [f"                    dg{ggroup}_{k} = fmaf({float_literal(coefficient)}, product, dg{ggroup}_{k});"]
            g_lines += ["                }"]
        g_lines += ["            }"]
        if early_grad_out:
            lines += g_lines + ty_lines + xy_lines
        else:
            lines += xy_lines + g_lines
        lines += ["        }"]
    for axis, groups in (("x", xgroups), ("y", ygroups)):
        lines.append(f"        if (out.{axis}) {{")
        for group, ((_, dim, _), owners) in enumerate(groups.items()):
            owner = owners[0]
            spec = member_specs[owner]
            outputs = spec["out_channels"]
            span = outputs * spec["edge_channels"] if axis == "x" else outputs
            uniform = span % 32 == 0 or (axis == "y" and early_grad_out and spec["edge_channels"] == 1)
            coalesce_x = axis == "x" and coalesce_grad_out and 16 <= span < 32 and 1 < dim <= 13
            if not uniform:
                key = coordinate(owners, axis) if axis == "x" else f"u{owner} / {outputs}"
                lines.extend((f"            const int key{group} = {key};",
                              f"            const int previous{group} = __shfl_up_sync(0xffffffffu, key{group}, 1);"))
            if coalesce_x:
                lines.extend((
                    f"            const int first_x{group} = __shfl_sync(0xffffffffu, key{group}, 0);",
                    f"            const int last_x{group} = __shfl_sync(0xffffffffu, key{group}, 31);",
                ))
            condition = "lane == 0" if uniform else f"lane == 0 || previous{group} != key{group}"
            for i in range(dim):
                value = f"value{group}_{i}"
                lines.extend((f"            float {value} = d{axis}{group}_{i};",
                              "            #pragma unroll",
                              "            for (int delta = 16; delta > 0; delta /= 2) {"))
                if uniform:
                    lines.append(f"                {value} += __shfl_down_sync(0xffffffffu, {value}, delta);")
                else:
                    lines.extend((f"                const float other = __shfl_down_sync(0xffffffffu, {value}, delta);",
                                  f"                const int key = __shfl_down_sync(0xffffffffu, key{group}, delta);",
                                  f"                if (lane + delta < 32 && key == key{group}) {value} += other;"))
                lines.extend(("            }", f"            if (({active(owners)}) && ({condition}))"))
                if coalesce_x:
                    lines.append(f"                scratch[(key{group} - first_x{group}) * {dim} + {i}] = {value};")
                else:
                    lines.append(f"                atomicAdd(out.{axis} + {axis}b{group} + {i}, {value});")
            if coalesce_x:
                segments = 1 + (span - gcd(span, 32) + 31) // span
                lines.extend((
                    "            __syncwarp();",
                    f"            const int values_x{group} = (last_x{group} - first_x{group} + 1) * {dim};",
                    f"            float* output_x{group} = out.x + xb{group} + (first_x{group} - key{group}) * {dim};",
                    "            #pragma unroll",
                    f"            for (int i = lane; i < {segments * dim}; i += ChannelTile)",
                    f"                if (i < values_x{group}) atomicAdd(output_x{group} + i, scratch[i]);",
                    "            __syncwarp();",
                ))
        lines.append("        }")
    lines += ["    }", "    if (out.g && receiver >= 0) {"]
    lines += flush("        ")
    lines += ["    }", "    break;", "}"]
    return "\n".join(lines)


def terminal_pair_case(path, spec, *, direction_plane):
    d1, d2, d3 = spec["d1"], spec["d2"], spec["d3"]
    lines = [f"case {path}: {{", "    int previous_source = -1, previous_dst = -1;"]
    lines += [f"    float g{k} = 0.f;" for k in range(d3)]
    lines += [f"    float xg{j} = 0.f, rxg{j} = 0.f;" for j in range(d2)]
    lines += [
        "    #pragma unroll 1",
        "    for (int r = 0; r < RowsPerWarp; ++r) {",
        "        const int row = first_row + r;",
        "        if (row >= rows) break;",
        "        const Index edge = first_edge + row;",
        "        const int src = __ldg(in.src + edge), dst = __ldg(in.dst + edge);",
        "        if (dst != previous_dst) {",
        f"            const Index gb = Index(dst) * OutputDim + {spec['out_offset']} + {channel_index(spec, 'out', 'u')} * {d3};",
    ]
    lines += [f"            g{k} = __ldg(in.g + gb + {k});" for k in range(d3)]
    lines += [
        "        }",
        "        if (src != previous_source || dst != previous_dst) {",
        "            previous_source = src;",
        "            previous_dst = dst;",
        f"            const Index xb = Index(src) * InputDim + {spec['x_offset']} + {channel_index(spec, 'x', 'u')} * {d1};",
    ]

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
        f"        const Index yb = edge * EdgeDim + {spec['y_offset']} + {channel_index(spec, 'y', 'u')} * {d2};",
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
        "            angular[row * TerminalColumns + warp % 2 * ChannelTile + lane] = q;",
        f"        angular[{direction_plane} + row * TerminalColumns + warp % 2 * ChannelTile + lane] = rq;",
        "    }",
        "    break;",
        "}",
    ]
    return "\n".join(lines)



def terminal_angular_kernel(cases, direction_plane, *, components=None):
    if components is None:
        setup = ""
        arguments = "int rows,\n    int panel, bool need_value\n"
        zero_value = "    if constexpr (PublishValue)\n            angular[row * TerminalColumns + warp % 2 * ChannelTile + lane] = 0.f;"
        tail = "    if (!DenseWeightTiles && lane >= tile.count) return;\n"
    else:
        setup = f"""    constexpr int DirectionPlane = {direction_plane};
    constexpr int Planes = (ProjectionDirection || PublishValue) ? 2 : 1;
    constexpr int CgPlane = 2 * PhiMma::Rows * {components};
    float* cg = angular + Planes * PhiMma::Rows * TerminalColumns;
    produce_terminal_cg<PublishValue>(in, cg, first_edge, rows, panel);
    __syncthreads();
"""
        arguments = "int rows, int panel, bool need_value"
        direction_plane = "DirectionPlane"
        zero_value = "    if constexpr (PublishValue) angular[row * TerminalColumns + warp % 2 * ChannelTile + lane] = 0.f;"
        tail = ""
    return f"""
template<bool PublishValue = true>
CUTLASS_DEVICE void produce_terminal_angular(
    Inputs const& in, float* angular, Index first_edge, {arguments}) {{
{setup}    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int RowsPerWarp = PhiMma::Rows / (ProjectionGradientMma::Threads / 64);
    const int first_row = warp / 2 * RowsPerWarp;
    const int index = panel * 2 + warp % 2;
    for (int r = 0; r < RowsPerWarp; ++r) {{
        const int row = first_row + r;
    {zero_value}
        angular[{direction_plane} + row * TerminalColumns + warp % 2 * ChannelTile + lane] = 0.f;
    }}
    if (index >= NumTiles) return;
    const WeightTile tile = weight_tiles[index];
{tail}    const int u = tile.channel + lane;
    switch (tile.path) {{
{cases}
    }}
}}
"""


def make_shared_terminal_angular(specs, *, projection_direction):
    """Reuse each CG product over a complete 32-column output-channel chunk."""
    components = max(spec["d3"] for spec in specs)
    producer, consumer = [], []
    for path, spec in enumerate(specs):
        d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
        lines = [f"case {path}: {{",
                 f"    const Index xb = Index(__ldg(in.src + edge)) * InputDim + {spec['x_offset']} + {channel_index(spec, 'x', 'tile.channel')} * {d1};",
                 f"    const Index yb = edge * EdgeDim + {spec['y_offset']} + {channel_index(spec, 'y', 'tile.channel')} * {d2};"]
        for i in range(d1):
            lines += [f"    const float x{i} = __ldg(in.x + xb + {i});",
                      f"    const float rx{i} = in.rx ? __ldg(in.rx + xb + {i}) : 0.f;"]
        for j in range(d2):
            lines += [f"    const float y{j} = __ldg(in.y + yb + {j});",
                      f"    const float ry{j} = in.ry ? __ldg(in.ry + yb + {j}) : 0.f;"]
        lines += [f"    float z{o} = 0.f, rz{o} = 0.f;" for o in range(d3)]
        for i,j,o,c in spec["terms"]:
            literal = float_literal(c)
            lines += [f"    if constexpr (NeedValue) z{o} = fmaf({literal} * x{i}, y{j}, z{o});",
                      f"    if (in.rx) rz{o} = fmaf({literal} * rx{i}, y{j}, rz{o});",
                      f"    if (in.ry) rz{o} = fmaf({literal} * x{i}, ry{j}, rz{o});"]
        for o in range(d3):
            lines += [f"    if constexpr (NeedValue) cg[(row * 2 + part) * {components} + {o}] = z{o};",
                      f"    cg[CgPlane + (row * 2 + part) * {components} + {o}] = rz{o};"]
        lines += ["    break;", "}"]
        producer.append("\n".join(lines))
        lines = [f"case {path}: {{", "    int previous_dst = -1;"]
        lines += [f"    float g{o} = 0.f;" for o in range(d3)]
        lines += ["    #pragma unroll 1", "    for (int r = 0; r < RowsPerWarp; ++r) {",
                  "        const int row = first_row + r;", "        if (row >= rows) break;",
                  "        const Index edge = first_edge + row;", "        const int dst = __ldg(in.dst + edge);",
                  "        if (dst != previous_dst) {", "            previous_dst = dst;",
                  f"            const Index gb = Index(dst) * OutputDim + {spec['out_offset']} + {channel_index(spec, 'out', 'u')} * {d3};"]
        lines += [f"            g{o} = __ldg(in.g + gb + {o});" for o in range(d3)]
        lines += ["        }", "        float q = 0.f, rq = 0.f;"]
        for o in range(d3):
            lines += [f"        if (need_value) q = fmaf(cg[(row * 2 + warp % 2) * {components} + {o}], g{o}, q);",
                      f"        rq = fmaf(cg[CgPlane + (row * 2 + warp % 2) * {components} + {o}], g{o}, rq);"]
        lines += ["        if constexpr (PublishValue)", "            angular[row * TerminalColumns + warp % 2 * ChannelTile + lane] = q;",
                  "        angular[DirectionPlane + row * TerminalColumns + warp % 2 * ChannelTile + lane] = rq;",
                  "    }", "    break;", "}"]
        consumer.append("\n".join(lines))
    direction = "AngularValuePlane" if projection_direction else "(PublishValue ? AngularValuePlane : 0)"
    return f"""
template<bool NeedValue>
CUTLASS_DEVICE void produce_terminal_cg(Inputs const& in, float* cg, Index first_edge, int rows, int panel) {{
    constexpr int CgPlane = 2 * PhiMma::Rows * {components};
    const int row = threadIdx.x / 2, part = threadIdx.x % 2;
    if (row < rows && panel * 2 + part < NumTiles) {{
        const WeightTile tile = weight_tiles[panel * 2 + part];
        const Index edge = first_edge + row;
        switch (tile.path) {{
{indent(chr(10).join(producer), '        ')}
        }}
    }}
}}
""" + terminal_angular_kernel(indent(chr(10).join(consumer), "    "), direction, components=components)


def make_terminal_angular(specs, *, projection_direction):
    if all(spec["out_channels"] % 32 == 0 for spec in specs):
        return make_shared_terminal_angular(specs, projection_direction=projection_direction)
    direction_plane = "AngularValuePlane" if projection_direction else "(PublishValue ? AngularValuePlane : 0)"
    cases = indent("\n".join(terminal_pair_case(path, spec, direction_plane=direction_plane)
                             for path, spec in enumerate(specs)), "    ")
    return terminal_angular_kernel(cases, direction_plane)


def make_contractions(specs, graph_kinds, *, early_grad_out, coalesce_grad_out, publication_stride):
    contraction_cases = indent("\n".join(contraction_case(path, spec) for path, spec in enumerate(specs)), "    ")
    graph_cases = indent("\n".join(graph_pair_case(kind, pair, specs, early_grad_out=early_grad_out, coalesce_grad_out=coalesce_grad_out)
                                 for kind, pair in enumerate(graph_kinds)), "    ")
    graph_source = f"""
template<bool NeedGradOut>
CUTLASS_DEVICE void contract_graph_pair(
    Inputs const& in, GraphOutputs const& out, GraphPair pair,
    Index first_edge, int first_row, const Directional<true>* weights,
    float* publish_scratch
) {{
    const int lane = threadIdx.x % ChannelTile;
    const auto tile0 = weight_tiles[pair.first];
    const auto tile1 = pair.second >= 0 ? weight_tiles[pair.second] : WeightTile{{0, 0, 0, 0, 1}};
    const bool active0 = DenseWeightTiles || lane < tile0.count;
    const bool active1 = pair.second >= 0 && (DenseWeightTiles || lane < tile1.count);
    const int u0 = tile0.channel + lane, u1 = tile1.channel + lane;
    constexpr int EdgesPerWarp = RadialMma::Rows / (RadialMma::Threads / 32);
    float* scratch = publish_scratch + threadIdx.x / 32 * {publication_stride};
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
    const Index xb = Index(__ldg(in.src + edge)) * InputDim;
    const Index yb = edge * EdgeDim;
    const Index gb = Index(__ldg(in.dst + edge)) * OutputDim;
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
    __syncwarp();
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
    __syncwarp();
}}

{graph_source}

"""


def make_source(op, *, projection_direction=True, radial_columns=128, graph_rows=64, input_adjoint=False, with_bias=False):
    tiles = []
    dense = True
    for path, spec in enumerate(weight_specs(op.meta)):
        stride = spec.get("weight_stride", 1)
        for channel in range(0, spec["channels"], 32):
            count = min(32, spec["channels"] - channel)
            offset = spec["weight_offset"] + channel * stride
            dense = dense and offset == 32 * len(tiles) and count == 32 and stride == 1
            tiles.append(f"    {{{path}, {channel}, {count}, {offset}, {stride}}},")
    storage = "__constant__ " if len(tiles) <= 1024 else "const "
    tile_data = "\n".join(tiles)
    constants = f"""
constexpr int InputDim = {op.meta['in1_dim']};
constexpr int EdgeDim = {op.meta['in2_dim']};
constexpr int OutputDim = {op.meta['out_dim']};
constexpr int MaxPublishComponents = {min(32, max(s['d1'] for s in weight_specs(op.meta)))};
constexpr int TerminalCgBytes = {4 * max(s['d3'] for s in weight_specs(op.meta)) if all(s['out_channels'] % 32 == 0 for s in weight_specs(op.meta)) else 0} * PhiMma::Rows * sizeof(float);
constexpr int WeightDim = {op.meta['weight_numel']};
constexpr int NumTiles = {len(tiles)};
constexpr bool DenseWeightTiles = {str(dense).lower()};
__device__ {storage}WeightTile weight_tiles[NumTiles] = {{
{tile_data}
}};
"""
    graph_kinds, graph_pairs = graph_path_pairs(weight_specs(op.meta))
    graph_data = ",\n".join(f"    {{{first}, {second}, {kind}}}"
                            for first, second, kind in graph_pairs)
    constants += f"__device__ {storage}GraphPair graph_pairs[{len(graph_pairs)}] = {{\n{graph_data}\n}};\n"
    # The smaller high-angular tile can retire x/y operands before bringing in g.
    specs = weight_specs(op.meta)
    early_grad_out = graph_rows == 32 and any(spec["d3"] >= 7 for spec in specs)
    coalesce_grad_out = (
        early_grad_out and dense and all(spec["edge_channels"] == 1 for spec in specs)
    )
    publish_items = max((
        spec["out_channels"] * spec["d3"] for spec in specs
        if coalesce_grad_out and 16 <= spec["out_channels"] < 32 and 1 < spec["d3"] <= 13
    ), default=0)
    source_publish_items = max((
        3 * spec["d1"] for spec in specs
        if coalesce_grad_out and 16 <= spec["edge_channels"] * spec["out_channels"] < 32
        and 1 < spec["d1"] <= 13
    ), default=0)
    publish_items = max(publish_items, source_publish_items)
    if publish_items:
        constants += f"constexpr int ReceiverPublishItems = {publish_items};\n"
    publication_stride = "ReceiverPublishItems" if publish_items else "ChannelTile * MaxPublishComponents"
    publication_size = ("RadialMma::Threads / 32 * ReceiverPublishItems" if publish_items
                        else "RadialMma::Threads * MaxPublishComponents")
    kernels = double_backward_kernels(
        make_terminal_angular(specs, projection_direction=projection_direction), publication_size,
    )
    return (
        double_backward_header(projection_direction, radial_columns, graph_rows, input_adjoint, with_bias)
        + STREAM_SOURCE + constants + CUDA_INPUTS
        + make_contractions(specs, graph_kinds, early_grad_out=early_grad_out,
                            coalesce_grad_out=coalesce_grad_out, publication_stride=publication_stride)
        + kernels
    )


# For each receiver and input channel pair, H=P g and rH=rP g
# feed the input and radial gradients. The same angular tile contributes
# phi Q and its direction to S and rS, then feeds the remaining outputs.
def moment_header(
    meta, radial, radial_tile, tiles, components, edge_components, warps, node_group, *,
    need_projection, compact_projection, projection_direction, feature_directions,
    cooperative=False, window_tasks=False, columns=32, input_components=None, radial_config=None,
):
    radial_config = radial_config or {}
    tile_table = ",\n".join(tiles)
    cooperative_header = "#include <cooperative_groups.h>\n\n" if cooperative else ""
    receiver_group = "" if node_group is None else f"constexpr int NodeGroup = {node_group};\n"
    bounded_constants = "" if input_components is None else f"""constexpr int InputComponents = {input_components};
constexpr bool ComputeFeatures = true;
constexpr bool ComputeWeights = true;
"""
    shard_inputs = "" if input_components is None else """#ifdef SHARD_RECEIVERS
    const int32_t* node_order;
    int64_t tasks, split_nodes;
    int split_shift;
#endif
"""
    return f"""{radial_config.get("full_radial", "")}
#include <torch/extension.h>

{cooperative_header}#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

constexpr int Hidden = {radial};
{radial_config.get("bias_constants", "")}constexpr bool NeedProjection = {str(need_projection).lower()};
constexpr bool CompactProjection = {str(compact_projection).lower()};
constexpr bool ProjectionDirection = {str(projection_direction).lower()};
constexpr bool FeatureDirections = {str(feature_directions).lower()};
constexpr int Warps = {warps};
constexpr int Threads = Warps * 32;
{receiver_group}constexpr int RadialTile = {radial_tile};
constexpr int EdgeComponents = {edge_components};
{bounded_constants}constexpr int EdgeRows = {RECEIVER_WINDOW_EDGES if window_tasks else 32};
constexpr int Columns = {columns};
constexpr int DxRows = EdgeRows + 1;
constexpr int Components = {components};
constexpr int InputDim = {meta["in1_dim"]};
constexpr int EdgeDim = {meta["in2_dim"]};
constexpr int OutputDim = {meta["out_dim"]};
constexpr int WeightDim = {meta["weight_numel"]};
constexpr int Pairs = {len(tiles)};

struct Inputs {{
    const float *x, *y, *phi, *p, *g, *rx, *ry, *rphi, *rp;
    const int* src;
    const EdgeIndex* rowptr;
    Index nodes;
{shard_inputs}{radial_config.get("bias_inputs", "")}}};

struct Outputs {{
    float *x, *y, *phi, *p, *g;
{radial_config.get("bias_outputs", "")}}};

struct MomentTile {{ int path, u, v; }};
__device__ const MomentTile moment_tiles[] = {{
{tile_table}
}};

"""

STREAMING_RECEIVER_ORDER = r"""    const Index first_node = block / Pairs;
    const auto tile = moment_tiles[block % Pairs];"""


# Schedule the same path and input panel across adjacent CSR windows.
# The prefix assigns one extra slot for each receiver and absorbs all
# row alignment without building a separate task tensor.
STREAMING_WINDOW_ORDER = r"""    constexpr Index Band = 32;
    const Index total = input.nodes + input.rowptr[input.nodes] / EdgeRows;
    const Index band = block / (Band * Pairs);
    const Index group_start = band * Band;
    const Index group = min(Band, total - group_start);
    const Index ticket = block - band * Band * Pairs;
    const Index slot = group_start + ticket % group;
    const auto tile = moment_tiles[ticket / group];
    // Prefixing every node with one slot avoids a separate graph-sized map.
    // The residual row alignment can produce one empty slot, skipped below.
    Index first_node = 0, upper = input.nodes - 1;
    while (first_node < upper) {
        const Index mid = first_node + (upper - first_node + 1) / 2;
        const Index prefix = mid + __ldg(input.rowptr + mid) / EdgeRows;
        if (prefix <= slot) first_node = mid;
        else upper = mid - 1;
    }
    const Index begin = __ldg(input.rowptr + first_node);
    const Index end = __ldg(input.rowptr + first_node + 1);
    const Index window = slot - first_node - begin / EdgeRows;
    const int64_t edge = int64_t(begin) + int64_t(window) * EdgeRows;
    if (edge >= end) return;
    const Index tile_begin = static_cast<Index>(edge);
    const Index tile_end = tile_begin + min(Index(EdgeRows), end - tile_begin);"""


def moment_partition_sum(value, *, streaming):
    step = "stride" if streaming else "offset"
    lines = [f"            {v}[m] += __shfl_down_sync(0xffffffffu, {v}[m], {step});"
             for v in (value, "r" + value)]
    if streaming:
        direction = int(value == "h")
        lines[direction] = "            if constexpr (ProjectionDirection)\n    " + lines[direction]
    return f"""    #pragma unroll
    for (int {step} = 16; {step} >= RadialLanes; {step} /= 2) {{
        #pragma unroll
        for (int m = 0; m < D3; ++m) {{
{chr(10).join(lines)}
        }}
    }}
"""


def projected_receiver_moment(storage=None):
    streaming = storage is None
    if streaming:
        signature = "template<int D3, int W>\n__device__ void make_h(PairTile& tile, const Storage& shared, int lane)"
        radial, gradient = "RadialTile", "shared"
        projection, p, rp = "float2 p = tile.projection.read(k, w)", "p.x", "p.y"
        direction = "if constexpr"
        store = "            tile.h[k][m] = make_float2(h[m], rh[m]);"
    else:
        template = storage["pair_shared_params"]
        pair, receiver = storage["pair_type"], storage["shared_type"]
        signature = (
            f"template<int D3, int W{template}>\n"
            f"__device__ void contract_receiver({pair}& tile, const {receiver}& storage, int lane)"
        )
        radial, gradient = "Hidden", "storage"
        projection, p, rp = "Coefficient p = tile.projection[k][w]", "p.first()", "p.second()"
        direction = "if"
        store = " {\n            tile.moment[k][m].set(h[m], rh[m]);\n        }"
    loop_body = "\n" + store if streaming else store
    return f"""{signature} {{
    const int k = lane % RadialLanes, group = lane / RadialLanes;
    float h[D3]{{}}, rh[D3]{{}};
    if (k < {radial}) {{
        #pragma unroll 2
        for (int w = group; w < W; w += Partitions) {{
            const {projection};
            #pragma unroll
            for (int m = 0; m < D3; ++m) {{
                const float g = {gradient}.g[w][m];
                h[m] = fmaf({p}, g, h[m]);
                {direction} (ProjectionDirection) rh[m] = fmaf({rp}, g, rh[m]);
            }}
        }}
    }}
{moment_partition_sum("h", streaming=streaming)}    if (group == 0 && k < {radial}) {{
        #pragma unroll
        for (int m = 0; m < D3; ++m){loop_body}
    }}
}}

"""


def weighted_edge_moments(storage=None, *, first_order=False):
    streaming = storage is None
    if streaming:
        signature = ("template<int D3>\n__device__ void make_s(const Inputs& in, PairTile& tile, "
                     "const Storage& shared, int rows, int lane)")
        radial = "RadialTile"
        phi = "const float2 phi = shared.phi[k][row];"
        angular = "const float2 q = tile.angle[row][m];"
        values = "phi.x", "phi.y", "q.x", "q.y"
        direction = "if constexpr"
        initial = "    float s[D3]{}, rs[D3]{};\n"
        publish = moment_partition_sum("s", streaming=True) + """    if (group == 0 && k < RadialTile) {
        #pragma unroll
        for (int m = 0; m < D3; ++m)
            tile.s[k][m] = make_float2(s[m], rs[m]);
    }
"""
    else:
        template = storage["pair_shared_params"]
        pair, receiver = storage["pair_type"], storage["shared_type"]
        signature = (
            f"template<int D3{template}>\n"
            f"__device__ void aggregate_edges(const Inputs& in, const {pair}& tile,\n"
            f"                                const {receiver}& storage, int rows, int lane,\n"
            "                                float (&s)[D3], float (&rs)[D3])"
        )
        radial = "Hidden"
        phi = "const auto p = storage.phi[k][row];\n            const float phi = p.first(), rphi = p.second();"
        angular = "const auto qrq = tile.angular[row][m];\n                const float q = qrq.first(), rq = qrq.second();"
        values = "phi", "rphi", "q", "rq"
        direction = "if"
        initial = publish = ""
    phi_value, phi_direction, q, rq = values
    accumulate = (
        "                rs[m] = fmaf(phi, q, rs[m]);"
        if first_order else
        f"""                {direction} (ProjectionDirection) s[m] = fmaf({phi_value}, {q}, s[m]);
                rs[m] = fmaf({phi_value}, {rq}, rs[m]);
                if (FeatureDirections || in.rphi) rs[m] = fmaf({phi_direction}, {q}, rs[m]);"""
    )
    return f"""{signature} {{
    const int k = lane % RadialLanes, group = lane / RadialLanes;
{initial}    if (k < {radial}) {{
        #pragma unroll 2
        for (int row = group; row < rows; row += Partitions) {{
            {phi}
            #pragma unroll
            for (int m = 0; m < D3; ++m) {{
                {angular}
{accumulate}
            }}
        }}
    }}
{publish}}}

"""


def streaming_receiver_moments(cases, projection_packets, window_tasks=False):
    streaming_edge_arguments = ", Index first_edge, Index last_edge,\n                        " if window_tasks else ", "
    streaming_edge_begin = "first_edge" if window_tasks else "in.rowptr[node]"
    streaming_edge_end = "last_edge" if window_tasks else "in.rowptr[node + 1]"
    if window_tasks:
        load_angles = r'''        constexpr int EdgeLanes = EdgeRows / 32;
        Index xb[EdgeLanes]{}, yb[EdgeLanes]{};
        if (active) {
            #pragma unroll
            for (int lane_edge = 0; lane_edge < EdgeLanes; ++lane_edge) {
                const int row = lane + 32 * lane_edge;
                if (row >= rows) continue;
                const Index edge = first + row;
                const Index source = __ldg(in.src + edge);
                xb[lane_edge] = source * InputDim + X0 + u * D1;
                yb[lane_edge] = edge * EdgeDim + Y0 + v * D2;
                float q[D3]{}, rq[D3]{};
                angle(in, xb[lane_edge], yb[lane_edge], q, rq);
                #pragma unroll
                for (int m = 0; m < D3; ++m)
                    tile.angle[row][m] = make_float2(q[m], rq[m]);
            }
        }
        float h[EdgeLanes][D3]{}, rh[EdgeLanes][D3]{};
'''
        project_angles = r'''            if (active) {
                #pragma unroll
                for (int lane_edge = 0; lane_edge < EdgeLanes; ++lane_edge) {
                    const int row = lane + 32 * lane_edge;
                    if (row >= rows) continue;
                    #pragma unroll 2
                    for (int k = 0; k < columns; ++k) {
                        const float2 phi = shared.phi[k][row];
                        #pragma unroll
                        for (int m = 0; m < D3; ++m) {
                            const float2 value = tile.h[k][m];
                            float& direction = rh[lane_edge][m];
                            h[lane_edge][m] = fmaf(phi.x, value.x, h[lane_edge][m]);
                            if (FeatureDirections || in.rphi) direction = fmaf(phi.y, value.x, direction);
                            if constexpr (ProjectionDirection)
                                direction = fmaf(phi.x, value.y, direction);
                        }
'''
        publish_edge_gradients = r'''        if (active) {
            #pragma unroll
            for (int lane_edge = 0; lane_edge < EdgeLanes; ++lane_edge) {
                const int row = lane + 32 * lane_edge;
                if (row < rows) edge_gradient(in, out, xb[lane_edge], yb[lane_edge],
                    h[lane_edge], rh[lane_edge], tile.dy[row]);
            }
        }
'''
        shared_storage = r'''    extern __shared__ __align__(16) unsigned char shared_bytes[];
    Storage& shared = *reinterpret_cast<Storage*>(shared_bytes);
'''
    else:
        load_angles = r'''        Index xb = 0, yb = 0;
        if (active && lane < rows) {
            const Index edge = first + lane;
            const Index source = __ldg(in.src + edge);
            xb = source * InputDim + X0 + u * D1;
            yb = edge * EdgeDim + Y0 + v * D2;
            float q[D3]{}, rq[D3]{};
            angle(in, xb, yb, q, rq);
            #pragma unroll
            for (int m = 0; m < D3; ++m)
                tile.angle[lane][m] = make_float2(q[m], rq[m]);
        }
        float h[D3]{}, rh[D3]{};
'''
        project_angles = r'''            if (active && lane < rows) {
                #pragma unroll 2
                for (int k = 0; k < columns; ++k) {
                    const float2 phi = shared.phi[k][lane];
                    #pragma unroll
                    for (int m = 0; m < D3; ++m) {
                        const float2 value = tile.h[k][m];
                        h[m] = fmaf(phi.x, value.x, h[m]);
                        if (FeatureDirections || in.rphi) rh[m] = fmaf(phi.y, value.x, rh[m]);
                        if constexpr (ProjectionDirection)
                            rh[m] = fmaf(phi.x, value.y, rh[m]);
'''
        publish_edge_gradients = r'''        if (active && lane < rows) edge_gradient(in, out, xb, yb, h, rh, tile.dy[lane]);
'''
        shared_storage = r'''    __shared__ Storage shared;
'''
    return (
        r'''template<int Bytes>
__device__ void copy_radial(float* dst, const float* src) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::
        "r"(addr), "l"(src), "n"(Bytes) : "memory");
}

'''
        rf'''constexpr bool ProjectionPackets = {str(projection_packets).lower()};
'''
        r'''
template<bool Packets>
struct ProjectionPanel;

template<>
struct ProjectionPanel<false> {
    float2 values[RadialTile][Columns + 1];

    __device__ __forceinline__ float2 read(int k, int w) const {
        return values[k][w];
    }

    template<int W>
    __device__ void stage(const Inputs& in, Index start, int base_k, int columns, int lane) {
        for (int i = lane; i < RadialTile * W; i += 32) {
            const int k = i / W, w = i % W;
            const Index address = Index(base_k + k) * WeightDim + start + w;
            values[k][w] = k < columns ? make_float2(
                __ldg(in.p + address), ProjectionDirection ? __ldg(in.rp + address) : 0.f
            ) : make_float2(0.f, 0.f);
        }
    }
};

template<>
struct ProjectionPanel<true> {
    alignas(16) float values[ProjectionDirection ? 2 : 1][RadialTile][Columns];

    __device__ __forceinline__ static int projection_column(int k, int w) {
        return w ^ ((k & 7) * 4);
    }

    __device__ __forceinline__ float2 read(int k, int w) const {
        const int col = projection_column(k, w);
        return make_float2(values[0][k][col], ProjectionDirection ? values[1][k][col] : 0.f);
    }

    template<int W>
    __device__ void stage(const Inputs& in, Index start, int base_k, int columns, int lane) {
        const Index start_k = Index(base_k) * WeightDim + start;
        if constexpr (W % 4 == 0 && WeightDim % 4 == 0) {
            if ((reinterpret_cast<uintptr_t>(in.p + start_k) & 15) == 0 &&
                (!ProjectionDirection || (reinterpret_cast<uintptr_t>(in.rp + start_k) & 15) == 0)) {
                for (int i = lane; i < RadialTile * (W / 4); i += 32) {
                    const int k = i / (W / 4), w = (i % (W / 4)) * 4;
                    const Index address = start_k + Index(k) * WeightDim + w;
                    const int col = projection_column(k, w);
                    if (k < columns) {
                        copy_radial<16>(values[0][k] + col, in.p + address);
                        if constexpr (ProjectionDirection)
                            copy_radial<16>(values[1][k] + col, in.rp + address);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            values[0][k][col + j] = 0.f;
                            if constexpr (ProjectionDirection) values[1][k][col + j] = 0.f;
                        }
                    }
                }
                return;
            }
        }
        for (int i = lane; i < RadialTile * W; i += 32) {
            const int k = i / W, w = i % W;
            const int col = projection_column(k, w);
            const Index address = start_k + Index(k) * WeightDim + w;
            if (k < columns) {
                copy_radial<4>(values[0][k] + col, in.p + address);
                if constexpr (ProjectionDirection)
                    copy_radial<4>(values[1][k] + col, in.rp + address);
            } else {
                values[0][k][col] = 0.f;
                if constexpr (ProjectionDirection) values[1][k][col] = 0.f;
            }
        }
    }
};

struct PairTile {
    ProjectionPanel<ProjectionPackets> projection;
    float2 h[RadialTile][Components];
    float2 s[RadialTile][Components];
    float2 angle[EdgeRows][Components];
    float dy[EdgeRows][EdgeComponents];
};

struct Storage {
    PairTile pairs[Warps];
    float g[Columns][Components];
    float2 phi[RadialTile][EdgeRows + 1];
};

constexpr int RadialLanes = RadialTile <= 4 ? 4 : RadialTile <= 8 ? 8 : 16;
constexpr int Partitions = 32 / RadialLanes;

'''
        + projected_receiver_moment()
        + weighted_edge_moments()
        + r'''template<int D1, int D2, int D3, int U, int V, int W, int X0, int Y0, int G0, int P0,
         class Angle, class EdgeGradient>
__device__ void moments(const Inputs& in, const Outputs& out, Storage& shared, Index node,
'''
        rf'''                        MomentTile task{streaming_edge_arguments}Angle angle, EdgeGradient edge_gradient) {{
'''
        r'''    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int u = task.u + warp, v = task.v, uv = u * V + v;
    const bool active = u < U;
    const int pairs = min(Warps, U - task.u);
    auto& tile = shared.pairs[warp];
'''
        rf'''    const Index begin = {streaming_edge_begin}, end = {streaming_edge_end}, base_g = node * OutputDim + G0;
'''
        r'''    if (begin == end) return;
    for (int i = tid; i < W * D3; i += Threads)
        shared.g[i / D3][i % D3] = __ldg(in.g + base_g + i);
    __syncthreads();
    float hg[D3]{}, g[D3]{};
    if (active && lane < W) {
        #pragma unroll
        for (int m = 0; m < D3; ++m) g[m] = shared.g[lane][m];
    }

    for (int64_t offset = begin; offset < end; offset += EdgeRows) {
        const Index first = Index(offset);
        const int rows = min(Index(EdgeRows), end - first);
'''
        + load_angles
        + r'''
        for (int base_k = 0; base_k < Hidden; base_k += RadialTile) {
            const int columns = min(RadialTile, Hidden - base_k);
            const Index start_p = P0 + uv * W;
            if constexpr (ProjectionPackets) {
                if (active) tile.projection.template stage<W>(in, start_p, base_k, columns, lane);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            for (int i = tid; i < rows * RadialTile; i += Threads) {
                const int row = i / RadialTile, k = i % RadialTile;
                const Index address = (first + row) * Hidden + base_k + k;
                float2& target = shared.phi[k][row];
                if (k < columns) {
                    copy_radial<4>(&target.x, in.phi + address);
                    if (FeatureDirections || in.rphi)
                        copy_radial<4>(&target.y, in.rphi + address);
                    else
                        target.y = 0.f;
                } else {
                    target = make_float2(0.f, 0.f);
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            if constexpr (ProjectionPackets)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            if (active) {
                if constexpr (!ProjectionPackets)
                    tile.projection.template stage<W>(in, start_p, base_k, columns, lane);
                __syncwarp();
                make_h<D3, W>(tile, shared, lane);
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

'''
        + project_angles
        + r'''                    }
                }
            }
            if (active) {
                make_s<D3>(in, tile, shared, rows, lane);
                __syncwarp();
            }
            for (int i = tid; i < rows * columns; i += Threads) {
                const int row = i / columns, k = i % columns;
                float dphi = 0.f;
                for (int pair = 0; pair < pairs; ++pair) {
                    const auto& peer = shared.pairs[pair];
                    #pragma unroll
                    for (int m = 0; m < D3; ++m) {
                        const float2 q = peer.angle[row][m], value = peer.h[k][m];
                        dphi = fmaf(q.y, value.x, dphi);
                        if constexpr (ProjectionDirection) dphi = fmaf(q.x, value.y, dphi);
                    }
                }
                atomicAdd(out.phi + (first + row) * Hidden + base_k + k, dphi);
            }
            if (active && lane < W) {
                #pragma unroll 2
                for (int k = 0; k < columns; ++k) {
                    const float2 p = tile.projection.read(k, lane);
                    float dp = 0.f;
                    #pragma unroll
                    for (int m = 0; m < D3; ++m) {
                        const float2 s = tile.s[k][m];
                        hg[m] = fmaf(s.y, p.x, hg[m]);
                        if constexpr (ProjectionDirection) hg[m] = fmaf(s.x, p.y, hg[m]);
                        if constexpr (NeedProjection) dp = fmaf(s.y, g[m], dp);
                    }
                    if constexpr (NeedProjection)
                        atomicAdd(out.p + Index(base_k + k) * WeightDim + P0 + uv * W + lane, dp);
                }
            }
            __syncthreads();
        }

'''
        + publish_edge_gradients
        + r'''        __syncthreads();
        for (int i = tid; i < rows * D2; i += Threads) {
            const int row = i / D2, j = i % D2;
            float dy = 0.f;
            for (int pair = 0; pair < pairs; ++pair) dy += shared.pairs[pair].dy[row][j];
            atomicAdd(out.y + (first + row) * EdgeDim + Y0 + v * D2 + j, dy);
        }
        __syncthreads();
    }
    if (active && lane < W) {
        #pragma unroll
        for (int m = 0; m < D3; ++m)
            tile.angle[lane][m].x = hg[m];
    }
    __syncthreads();
    for (int i = tid; i < W * D3; i += Threads) {
        const int w = i / D3, m = i % D3;
        float dg = 0.f;
        for (int pair = 0; pair < pairs; ++pair)
            dg += shared.pairs[pair].angle[w][m].x;
        atomicAdd(out.g + base_g + i, dg);
    }
}

__global__ __launch_bounds__(Threads, 3) void moment_double_backward(Inputs input, Outputs output) {
    const Index block = blockIdx.x;
'''
        rf'''{STREAMING_WINDOW_ORDER if window_tasks else STREAMING_RECEIVER_ORDER}
'''
        + shared_storage
        + r'''    switch (tile.path) {
'''
        f"{cases}\n"
        r'''    }
}

'''
    )

MOMENT_OUTPUT_SIZES = r"""struct OutputSizes {
    int64_t x, y, phi, p, g;
};

__device__ void clear_values(float* output, int64_t size, int64_t first, int64_t stride) {
    for (int64_t i = first; i < size; i += stride)
        output[i] = 0.f;
}

"""


MOMENT_TENSOR_POINTERS = r"""const float* ptr_in(const std::optional<torch::Tensor>& t) {
    return t ? t->data_ptr<float>() : nullptr;
}
float* ptr_out(const std::optional<torch::Tensor>& t) {
    return t ? t->data_ptr<float>() : nullptr;
}

"""


def moment_launch(
    *, sharded=False, with_bias=False, radial_tiles=None, shared=0, opt_in=False,
    window_tasks=False, cooperative=False, receiver_groups=False,
):
    arguments = ""
    inputs = ""
    outputs = ""
    tasks = ""
    clear_bias = ""
    if cooperative:
        arguments = ", int resident_blocks"
    if sharded:
        arguments += ",\n    const torch::Tensor& node_order, int64_t split_nodes, int split_shift"
        tasks = "    const int64_t tasks = x.size(0) + split_nodes * ((int64_t(1) << split_shift) - 1);\n"
        inputs = ", node_order.data_ptr<int32_t>(), tasks, split_nodes, split_shift"
    if with_bias:
        arguments += ",\n    const torch::Tensor& bias, std::optional<torch::Tensor> rbias, const torch::Tensor& dbias"
        inputs += ", bias.data_ptr<float>(), ptr_in(rbias)"
        outputs = ", dbias.data_ptr<float>()"
        clear_bias = "    clear_values(output.bias, WeightDim, first, stride);\n"
    if receiver_groups:
        arguments += ", int group_size"
    clear = "" if cooperative else f"""__global__ void clear_moment_outputs(Outputs output, OutputSizes sizes) {{
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    clear_values(output.x, sizes.x, first, stride);
    clear_values(output.y, sizes.y, first, stride);
    clear_values(output.phi, sizes.phi, first, stride);
    clear_values(output.p, sizes.p, first, stride);
    clear_values(output.g, sizes.g, first, stride);
{clear_bias}}}

"""
    count = "size" if cooperative else "count"
    io_qualifier = "" if cooperative else "const "
    binding = f"""void run_moments(
    torch::Tensor x, torch::Tensor y, torch::Tensor phi, torch::Tensor p, torch::Tensor g,
    std::optional<torch::Tensor> rx, std::optional<torch::Tensor> ry, std::optional<torch::Tensor> rphi,
    std::optional<torch::Tensor> rp, torch::Tensor src, torch::Tensor rowptr,
    std::optional<torch::Tensor> hx, std::optional<torch::Tensor> hy, std::optional<torch::Tensor> hphi,
    std::optional<torch::Tensor> hp, std::optional<torch::Tensor> hg{arguments}
) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
{tasks}    {io_qualifier}Inputs input{{x.data_ptr<float>(), y.data_ptr<float>(), phi.data_ptr<float>(), p.data_ptr<float>(),
        g.data_ptr<float>(), ptr_in(rx), ptr_in(ry), ptr_in(rphi), ptr_in(rp),
        src.data_ptr<int>(), rowptr.data_ptr<EdgeIndex>(), static_cast<Index>(x.size(0)){inputs}}};
    {io_qualifier}Outputs output{{ptr_out(hx), ptr_out(hy), ptr_out(hphi), ptr_out(hp), ptr_out(hg){outputs}}};
    const auto {count} = [] (const std::optional<torch::Tensor>& value) -> int64_t {{
        return value ? value->numel() : 0;
    }};
    {'OutputSizes' if cooperative else 'const OutputSizes'} sizes{{{count}(hx), {count}(hy), {count}(hphi), {count}(hp), {count}(hg)}};
"""
    configure = ""
    exports = '    m.def("run_moments", &run_moments);\n'
    if cooperative:
        body = r"""    Index tasks = ((x.size(0) - 1) / NodeGroup + 1) * Pairs;
    bool cooperative = sizeof(Index) == sizeof(int) && resident_blocks > 0;
    if (cooperative) {
        const dim3 blocks(static_cast<unsigned int>(std::min<int64_t>(tasks, resident_blocks)));
        void* arguments[] = {&input, &output, &sizes, &tasks, &cooperative};
        C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(moment_double_backward), blocks, dim3(Threads), arguments, 0, stream));
    } else {
        const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(tasks, 65535)));
        clear_moment_outputs<<<grid, 256, 0, stream>>>(output, sizes);
        moment_double_backward<<<grid, Threads, 0, stream>>>(input, output, sizes, tasks, cooperative);
    }
"""
        exports += '    m.def("resident_moment_blocks", &resident_moment_blocks);\n'
    else:
        group_extent = "tasks" if sharded else "x.size(0)"
        groups = f"({group_extent} - 1) / NodeGroup + 1"
        blocks = f"({groups}) * Pairs"
        group_setup = ""
        group_arguments = ""
        if receiver_groups:
            group_setup = f"    const Index groups = ({group_extent} - 1) / group_size + 1;\n"
            group_arguments = ", groups, group_size"
            blocks = "groups * Pairs"
        radial_grid = f", {radial_tiles}" if radial_tiles is not None else ""
        stage = ""
        if window_tasks:
            blocks = "(x.size(0) + phi.size(0) / EdgeRows) * Pairs"
            stage = r"""static thread_local int configured = -1;
    if (configured != x.get_device()) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(moment_double_backward,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Storage)));
        configured = x.get_device();
    }
"""
            shared = "sizeof(Storage)"
        elif receiver_groups:
            configure_shared = f"""    C10_CUDA_CHECK(cudaFuncSetAttribute(moment_double_backward,
        cudaFuncAttributeMaxDynamicSharedMemorySize, {shared}));
""" if opt_in else ""
            configure = f"""
std::pair<int, int> configure(const torch::Tensor& input) {{
    const c10::cuda::CUDAGuard guard(input.device());
{configure_shared}    int active, sms;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, moment_double_backward, Threads, {shared}));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, input.get_device()));
    return {{active * sms, Pairs}};
}}
"""
            exports = '    m.def("configure", &configure);\n' + exports
        body = f"""    const int64_t largest_output = std::max({{sizes.x, sizes.y, sizes.phi, sizes.p, sizes.g}});
    const dim3 clear_grid(static_cast<unsigned int>(std::min<int64_t>((largest_output + 255) / 256, 4096)));
    clear_moment_outputs<<<clear_grid, 256, 0, stream>>>(output, sizes);
{group_setup}    const dim3 grid(static_cast<unsigned int>({blocks}){radial_grid});
{stage}    moment_double_backward<<<grid, Threads, {shared}, stream>>>(input, output{group_arguments});
"""
    header = "" if cooperative else MOMENT_OUTPUT_SIZES + clear
    return f"""{header}{MOMENT_TENSOR_POINTERS}{binding}{body}    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
{configure}PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
{exports}}}
"""


def cooperative_moment_launch(cases):
    return (
        MOMENT_OUTPUT_SIZES
        + r'''__device__ void clear_gradients(const Outputs& output, const OutputSizes& sizes, int64_t first, int64_t stride) {
    clear_values(output.x, sizes.x, first, stride);
    clear_values(output.y, sizes.y, first, stride);
    clear_values(output.phi, sizes.phi, first, stride);
    clear_values(output.p, sizes.p, first, stride);
    clear_values(output.g, sizes.g, first, stride);
}

__global__ void clear_moment_outputs(Outputs output, OutputSizes sizes) {
    clear_gradients(output, sizes, int64_t(blockIdx.x) * blockDim.x + threadIdx.x,
                    int64_t(gridDim.x) * blockDim.x);
}

__global__ __launch_bounds__(Threads, CompactProjection ? 5 : 4) void moment_double_backward(
    Inputs input, Outputs output, OutputSizes sizes, Index tasks, bool cooperative
) {
    if (cooperative) {
        clear_gradients(output, sizes, int64_t(blockIdx.x) * blockDim.x + threadIdx.x,
                        int64_t(gridDim.x) * blockDim.x);
        cooperative_groups::this_grid().sync();
    }
    __shared__ Storage shared;
    for (Index ticket = blockIdx.x; ticket < tasks; ticket += gridDim.x) {
        constexpr int ReceiverBand = 64;
        const Index groups = (input.nodes - 1) / NodeGroup + 1;
        const Index band_begin = (ticket / (Pairs * ReceiverBand)) * ReceiverBand;
        const int within = ticket % (Pairs * ReceiverBand);
        const int band_size = min(Index(ReceiverBand), groups - band_begin);
        const Index first_node = (band_begin + within % band_size) * NodeGroup;
        const ReceiverGroup receivers{first_node, min(first_node + NodeGroup, input.nodes)};
        const auto tile = moment_tiles[within / band_size];
        switch (tile.path) {
'''
        f"{cases}\n"
        r'''        }
        __syncthreads();
    }
}

int resident_moment_blocks(int device) {
    if (sizeof(Index) != sizeof(int)) return 0;
    const c10::cuda::CUDAGuard guard(device);
    int capable = 0, active = 0, multiprocessors = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&capable, cudaDevAttrCooperativeLaunch, device));
    if (!capable) return 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, moment_double_backward, Threads, 0));
    return active * multiprocessors;
}

'''
        + moment_launch(cooperative=True)
    )

def streaming_moment_case(path, spec, window_tasks=False):
    d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
    loads = []
    angle = []
    backward = [*(f"float hx{i} = 0.f;" for i in range(d1)),
                *(f"float hy{j} = 0.f;" for j in range(d2))]
    for i in range(d1):
        loads.extend((
            f"const float x{i} = __ldg(in.x + xb + {i});",
            f"const float rx{i} = (FeatureDirections || in.rx) ? __ldg(in.rx + xb + {i}) : 0.f;",
        ))
    for j in range(d2):
        loads.extend((
            f"const float y{j} = __ldg(in.y + yb + {j});",
            f"const float ry{j} = (FeatureDirections || in.ry) ? __ldg(in.ry + yb + {j}) : 0.f;",
        ))
    for i, j, m, coeff in spec["terms"]:
        c = float_literal(coeff)
        angle.extend((
            f"q[{m}] = fmaf({c} * x{i}, y{j}, q[{m}]);",
            f"if (FeatureDirections || in.ry) rq[{m}] = fmaf({c} * x{i}, ry{j}, rq[{m}]);",
            f"if (FeatureDirections || in.rx) rq[{m}] = fmaf({c} * rx{i}, y{j}, rq[{m}]);",
        ))
        backward.extend((
            f"hx{i} = fmaf({c} * y{j}, rh[{m}], fmaf({c} * ry{j}, h[{m}], hx{i}));",
            f"hy{j} = fmaf({c} * x{i}, rh[{m}], fmaf({c} * rx{i}, h[{m}], hy{j}));",
        ))
    backward.extend(f"atomicAdd(out.x + xb + {i}, hx{i});" for i in range(d1))
    backward.extend(f"dy[{j}] = hy{j};" for j in range(d2))
    dims = ", ".join(str(spec[key]) for key in ("d1", "d2", "d3", "in_channels", "edge_channels",
                                                "out_channels", "x_offset", "y_offset", "out_offset",
                                                "weight_offset"))
    angle = indent("\n".join((*loads, *angle)), "            ")
    backward = indent("\n".join((*loads, *backward)), "            ")
    window = " tile_begin, tile_end," if window_tasks else ""
    return f"""    case {path}:
        moments<{dims}>(input, output, shared, first_node, tile,{window}
            [] (const Inputs& in, Index xb, Index yb, float* q, float* rq) {{
{angle}
            }},
            [] (const Inputs& in, const Outputs& out, Index xb, Index yb,
                const float* h, const float* rh, float* dy) {{
{backward}
            }});
        break;"""


def make_moment_source(
    op, radial, specs, need_projection=True, projection_direction=True,
    feature_directions=True, stream_radial=False, cooperative=False,
    *, window_tasks=False, device,
):
    if not stream_radial:
        compact_projection = (
            not projection_direction and not need_projection and 8 <= radial <= 16
            and all(spec["in_channels"] % 4 == 0 for spec in specs)
        )
        return make_bounded_moment_source(
            op, radial, specs, shard_receivers=False,
            need_projection=need_projection, projection_direction=projection_direction,
            feature_directions=feature_directions, compact_projection=compact_projection, cooperative=cooperative,
            resident_blocks=4, device=device,
        )

    components = max(spec["d3"] for spec in specs)
    edge_components = max(spec["d2"] for spec in specs)
    launch = moment_launch(window_tasks=window_tasks)
    radial_tile = 16
    edge_rows = RECEIVER_WINDOW_EDGES if window_tasks else 32
    pair_bytes = 8 * radial_tile * (33 + 2 * components) + edge_rows * (8 * components + 4 * edge_components)
    shared_bytes = 4 * 32 * components + 8 * radial_tile * (edge_rows + 1)
    budget = device.shared_memory_per_block
    if window_tasks:
        budget = shared_memory_budget(device, 2)
    warps = 4 if 4 * pair_bytes + shared_bytes <= budget else 2
    tiles = [f"    {{{path}, {u}, {v}}}" for path, spec in enumerate(specs)
             for v in range(spec["edge_channels"])
             for u in range(0, spec["in_channels"], warps)]
    header = moment_header(
        op.meta, radial, radial_tile, tiles, components, edge_components, warps, 1,
        need_projection=need_projection, compact_projection=False,
        projection_direction=projection_direction, feature_directions=feature_directions,
        cooperative=False, window_tasks=window_tasks,
    )
    cases = "\n".join(streaming_moment_case(i, spec, window_tasks) for i, spec in enumerate(specs))
    projection_packets = radial >= 192 and all(s["out_channels"] % 4 == 0 for s in specs)
    return header + streaming_receiver_moments(cases, projection_packets, window_tasks) + launch


@lru_cache(maxsize=128)
def receiver_group_size(nodes, tiles, resident, groups):
    def cost(group):
        blocks = ((nodes + group - 1) // group) * tiles
        waves = (blocks + resident - 1) // resident
        return waves * group

    return min(groups, key=cost)


@lru_cache(maxsize=128)
def bounded_receiver_group(nodes, tasks, edges, tiles, resident, radial, mixed, with_bias):
    # A larger mixed group reuses a full warp's radial panel. For short
    # panels, only the affine path benefits from grouping more receivers.
    radial_lanes = min(RECEIVER_EDGE_TILE, 1 << (radial + with_bias - 1).bit_length())
    full_panel = radial_lanes == RECEIVER_EDGE_TILE and 4 * radial >= 3 * radial_lanes
    reuse_panel = mixed and full_panel
    candidates = (12, 8) if reuse_panel else (8,) if with_bias else ()
    panel = RECEIVER_EDGE_TILE if reuse_panel else RECEIVER_RADIAL_TILE
    # Budget more conservatively when each block can see very different row lengths.
    work = edges * (max(radial, panel) if tasks > nodes else panel)
    budget = nodes * panel * RECEIVER_EDGE_TILE * (24 if reuse_panel else 12)
    for group in candidates:
        blocks = ((tasks + group - 1) // group) * tiles
        if work * group <= budget and blocks >= resident:
            return group
    return 4


def receiver_min_neighbors(radial):
    return max(RECEIVER_RADIAL_TILE, (3 * radial + 1) // 2)


def run_edge(
    op, x, y, phi, projection, grad_out, rx, ry, rphi, rprojection, graph, *,
    needs=(True, True, True, True, True), bias=None,
):
    if x.dtype != torch.float32:
        raise ValueError("UVW weight double backward currently requires FP32")
    if phi.shape[1] >= 2**31:
        raise OverflowError("UVW projection width exceeds the CUTLASS index range")
    values = (x, y, phi, projection, grad_out)
    directions = (rx, ry, rphi, rprojection)
    active = tuple(value is not None for value in directions)
    edges = phi.shape[0]
    live = tuple(need and edges > 0 and any(active[:i] + active[i + 1 :])
                 for i, need in enumerate(needs))
    radial_dim = phi.shape[1]
    edge_chunk = max(512, 2 * radial_dim)
    splits = (edges + edge_chunk - 1) // edge_chunk if live[3] else 1
    if not any(live):
        return tuple(torch.zeros_like(value, memory_format=torch.contiguous_format) if need else None
                     for value, need in zip(values, needs))

    # Each split accumulates directly into the returned projection gradient.
    terminal_blocks = ((radial_dim + 127) // 128) * projection.shape[1] * splits if live[3] else 0
    largest = max(edges * radial_dim, projection.numel(), terminal_blocks, edge_chunk)
    index_bits = 64 if largest >= 2**31 else op.index_bits
    arch = get_cuda_arch(x.device)
    projection_direction = rprojection is not None
    specs = op.meta["generated_specs"]
    radial_only = live[2] and not live[3] and not projection_direction
    full_radial = (
        radial_only and 3 * TERMINAL_RADIAL_COLUMNS <= 4 * radial_dim <= 4 * TERMINAL_RADIAL_COLUMNS
        and edges >= RECEIVER_RADIAL_TILE * x.shape[0]
        and all(s["out_channels"] >= RECEIVER_EDGE_TILE
                and max(s["d1"], s["d2"], s["d3"]) <= 5 for s in specs)
    )
    # For dense low-angular work, a full radial tile avoids producing the
    # same angular adjoint twice. Use fewer graph rows to cover more CTAs.
    radial_limit = TERMINAL_RADIAL_COLUMNS // (2 if radial_only and not full_radial else 1)
    radial_columns = min(radial_limit, max(16, 1 << (radial_dim - 1).bit_length()))
    # Short accumulator tiles help small radial and angular contractions.
    # The larger tile reuses projection and graph data across more edge rows.
    small_graph = radial_dim <= 32 and all(
        max(spec["d1"], spec["d2"], spec["d3"]) <= 5 for spec in op.meta["generated_specs"]
    )
    shorter_angular_tile = (
        64 <= radial_dim <= radial_columns and any(s["d3"] >= 7 for s in specs)
    )
    if shorter_angular_tile:
        # The larger edge tile amortizes angular work when its weights
        # and publication scratch still allow five resident blocks.
        properties = get_device_properties(x.device)
        angular = sum(s["in_channels"] * s["edge_channels"] * len(s["terms"]) for s in specs)
        projection = sum(s["in_channels"] * s["edge_channels"] * s["out_channels"] * s["d3"]
                         for s in specs)
        tile_bytes = 64 * 64 * 2 * 4 + 128 * max(s["d1"] for s in specs) * 4
        shorter_angular_tile = not (
            3 * angular >= projection
            and tile_bytes <= shared_memory_budget(properties, 5)
        )
    graph_rows = 32 if small_graph or shorter_angular_tile or full_radial else 64
    input_adjoint = projection_direction and not any(active[:3]) and live == (True, True, True, False, False)
    key = arch, index_bits, projection_direction, radial_columns, graph_rows, input_adjoint, bias is not None
    extensions = getattr(op, "weight_double_backward_extensions", None)
    if extensions is None:
        extensions = {}
        op.weight_double_backward_extensions = extensions
    # Receiver moments amortize the shared projection over neighboring edges.
    min_neighbors = receiver_min_neighbors(radial_dim)
    eligible = (
        index_bits == 32 and all(live[:3]) and live[4]
        and all(max(s["d1"], s["d2"], s["d3"]) <= 3 and 16 <= s["out_channels"] <= 32 for s in specs)
    )
    wide_angular_stream = (
        index_bits == 32 and all(live) and all(active)
        and all(max(s["d1"], s["d2"], s["d3"]) <= 7 and 16 <= s["out_channels"] <= 32 for s in specs)
    )
    window_tasks = False
    if wide_angular_stream and 2 * radial_dim >= 3 * radial_columns:
        max_degree, _ = forward_stats(graph)
        longest_row = max(edges // max(1, x.shape[0]), max_degree)
        # A second window can split long rows. Short rows use one receiver CTA.
        window_tasks = longest_row > RECEIVER_WINDOW_EDGES and any(
            max(s["d1"], s["d2"], s["d3"]) > 3 for s in specs
        )
    launch_slots = x.shape[0] + (edges // RECEIVER_WINDOW_EDGES if window_tasks else 0)
    stream_radial = (
        (eligible or wide_angular_stream) and radial_dim >= TERMINAL_RADIAL_COLUMNS
        and edges >= min_neighbors * x.shape[0]
        and launch_slots * sum(((s["in_channels"] + 1) // 2) * s["edge_channels"] for s in specs) < 2**31
    )
    use_moments = stream_radial or (
        eligible and small_graph and edges >= min_neighbors * x.shape[0]
    )
    cooperative = (
        use_moments and not stream_radial and not live[3] and not active[3] and 8 <= radial_dim <= 17
    )
    outputs = tuple(
        (torch.empty_like(value, memory_format=torch.contiguous_format)
         if enabled and (use_moments or (i == 3 and splits == 1))
         else torch.zeros_like(value, memory_format=torch.contiguous_format))
        if need else None
        for i, (value, need, enabled) in enumerate(zip(values, needs, live))
    )
    if use_moments:
        feature_directions = all(active[:3])
        moment_key = (
            "moments", radial_dim, live[3], active[3], feature_directions, stream_radial,
            x.device, stream_radial and window_tasks,
        )
        ext = extensions.get(moment_key)
        if ext is None:
            ext = load_cuda_extension(
                "lunatp_uvwconv_weight_double_backward_moments",
                make_moment_source(op, radial_dim, weight_specs(op.meta),
                                   live[3], active[3], feature_directions, stream_radial, cooperative,
                                   window_tasks=stream_radial and window_tasks,
                                   device=get_device_properties(x.device)),
                arch=arch, index_bits=index_bits, use_fast_math=False, minimal_headers=True,
            )
            if cooperative:
                launch_config = (ext.resident_moment_blocks(x.get_device()),)
            elif stream_radial:
                launch_config = ()
            else:
                launch_config = ext.configure(x)
            ext = ext, launch_config
            extensions[moment_key] = ext
        ext, launch_config = ext
        if stream_radial or cooperative:
            launch_args = launch_config
        else:
            resident, tiles = launch_config
            groups = (4, 5) if live[3] and RECEIVER_RADIAL_TILE // 2 <= radial_dim <= RECEIVER_RADIAL_TILE else (4,)
            launch_args = (receiver_group_size(x.shape[0], tiles, resident, groups),)
        ext.run_moments(
            *values, *directions, graph.src, graph.dst_rowptr,
            *(out if enabled else None for out, enabled in zip(outputs, live)),
            *launch_args,
        )
        return outputs
    ext = extensions.get(key)
    if ext is None:
        ext = load_cuda_extension(
            "lunatp_uvwconv_weight_double_backward_receiver_inputs"
            + ("" if projection_direction else "_frozen_projection"),
            make_source(op, projection_direction=projection_direction,
                        radial_columns=radial_columns, graph_rows=graph_rows, input_adjoint=input_adjoint, with_bias=bias is not None),
            arch=arch,
            use_fast_math=False, index_bits=index_bits, minimal_headers=True,
        )
        extensions[key] = ext
    ext.run_double_backward(
        *values, *directions, graph.src, graph.dst,
        *(out if enabled else None for out, enabled in zip(outputs, live)),
        edge_chunk, splits, bias,
    )
    return outputs


@lru_cache(maxsize=64)
def receiver_projection_specs_supported(op):
    meta = op.meta
    specs = meta["generated_specs"]
    if not specs:
        return False
    offset = 0
    for spec in specs:
        if (
            spec["edge_channels"] != 1
            or not (8 <= spec["out_channels"] <= 32 and spec["out_channels"] % 8 == 0)
            or spec["in_channels"] % 2 != 0
            or not all(1 <= spec[key] <= 13 for key in ("d1", "d2", "d3"))
            or spec["weight_offset"] != offset
            or len(spec["terms"]) > 217
            or len({term[3] for term in spec["terms"]}) > 128
        ):
            return False
        offset += spec["in_channels"] * spec["out_channels"]
    return offset == meta["weight_numel"]


def receiver_projection_tables(specs):
    terms, coefficients, ranges, paths, tasks = [], [], [], [], []
    max_terms, max_coefficients, max_ranges = 0, 0, 0
    for path, spec in enumerate(specs):
        d1, d2, d3 = (spec[key] for key in ("d1", "d2", "d3"))
        groups = [[] for _ in range(d1 + d2 + d3)]
        dictionary = {}
        for i, j, m, value in spec["terms"]:
            c = dictionary.setdefault(value, len(dictionary))
            groups[m].append(c << 8 | j << 4 | i)
            groups[d3 + i].append(c << 8 | m << 4 | j)
            groups[d3 + d1 + j].append(c << 8 | m << 4 | i)
        if len(dictionary) > 128:
            raise ValueError("CG coefficient table does not fit in a 128-thread tile")
        term_start, coefficient_start, range_start = len(terms), len(coefficients), len(ranges)
        for group in groups:
            begin = len(terms) - term_start
            terms.extend(group)
            ranges.append((begin, len(terms) - term_start))
        coefficients.extend(dictionary)
        term_count = len(terms) - term_start
        max_terms = max(max_terms, term_count)
        max_coefficients = max(max_coefficients, len(dictionary))
        max_ranges = max(max_ranges, len(groups))
        paths.append((spec["x_offset"], spec["y_offset"], spec["out_offset"], spec["weight_offset"],
                      d1, d3, spec["out_channels"], d2, term_start, term_count,
                      coefficient_start, len(dictionary), range_start,
                      ((1 << 32) + d1 + d2 - 1) // (d1 + d2)))
        tasks.extend((path, u) for u in range(0, spec["in_channels"], 2))
    costs = [
        5 * spec["d3"] * 64 * spec["out_channels"]
        + 16 * (8 * spec["d3"] * 64 + 7 * len(spec["terms"]))
        for spec in specs
    ]
    tasks.sort(key=lambda task: costs[task[0]], reverse=True)
    tables = {"packed_terms": ", ".join(map(str, terms)),
              "packed_coefficients": ", ".join(map(float_literal, coefficients)),
              "max_cg_terms": max_terms, "max_cg_coefficients": max_coefficients,
              "max_cg_ranges": max_ranges}
    for name, records in (("packed_ranges", ranges), ("paths", paths), ("tasks", tasks)):
        tables[name] = "\n".join("    {" + ", ".join(map(str, row)) + "}," for row in records)
    return tables


RECEIVER_TASK_ORDER = r"""    const Index first = (block % shard_count) * Shard;
    const Index end = first + min(Index(Shard), in.nodes - first);
    const Task task = tasks[block / shard_count];"""


# Keep the edge and receiver working set local to 128 receivers while
# processing the same task and shard pairs as the original grid.
RECEIVER_BANDED_TASK_ORDER = r"""    const Index ReceiverBand = 128 / Shard;
    Index shard = block % shard_count;
    Index task_id = block / shard_count;
    if (!TiledRadial && shard_count > ReceiverBand) {
        const Index band = block / (NumTasks * ReceiverBand);
        const Index band_begin = band * ReceiverBand;
        const Index band_size = min(ReceiverBand, shard_count - band_begin);
        const Index ticket = block - band * NumTasks * ReceiverBand;
        shard = band_begin + ticket % band_size;
        task_id = ticket / band_size;
    }
    const Index first = shard * Shard;
    const Index end = first + min(Index(Shard), in.nodes - first);
    const Task task = tasks[task_id];"""


def receiver_projection_cuda(
    meta, tables, max_angular, max_channels, tiled_radial, radial_tile, receivers, edge_tile, frozen, dispatch, *,
    with_bias, split_outputs,
):
    def bias_code(code):
        return code if with_bias else ""

    def bias_on_first_radial_tile(code, spaces):
        if not with_bias:
            return ""
        if not tiled_radial:
            return code
        padding = " " * spaces
        return f"{padding}if (radial_begin == 0) {{\n{indent(code.rstrip(), '    ')}\n{padding}}}\n"

    bias_moments = bias_on_first_radial_tile(r"""            // Add this edge window's angular terms to the receiver sum.
            for (int c = tid; c < Columns; c += Threads) {
                const int r = c / D3, m = c % D3;
                const int rows = min(Index(EdgeTile), Index(smem.end[r]) - smem.start[r] - window);
                float4 sum = window == 0 ? float4{} : smem.bias_moment[c];
                #pragma unroll 1
                for (int e = 0; e < rows; ++e) {
                    const float4 q = load_angular(&smem.angular[r][e][m]);
                    sum.x += q.x; sum.y += q.z; sum.z += q.y; sum.w += q.w;
                }
                smem.bias_moment[c] = sum;
            }
""", 12)
    if with_bias and split_outputs:
        bias_moments = "            if constexpr (ComputeWeights) {\n" + indent(bias_moments, "    ") + "            }\n"
    radial_argument = ", int radial_begin" if with_bias and tiled_radial else ""
    radial_forward = ", radial_begin" if radial_argument else ""
    grad_out = "                        atomicAdd(out.g + address, dg[j]);\n"
    seed = "        float value[InputGroup][2]{}, direction[InputGroup][2]{};\n"
    if with_bias:
        bias_seed = "smem.bias_adjoint[column]"
        if tiled_radial:
            bias_seed = f"radial_begin == 0 ? {bias_seed} : make_float4(0.f, 0.f, 0.f, 0.f)"
        seed = (
            f"        const float4 bias = {bias_seed};\n"
            "        float value[InputGroup][2] = {{bias.x, bias.x}, {bias.y, bias.y}};\n"
            "        float direction[InputGroup][2] = {{bias.z, bias.z}, {bias.w, bias.w}};\n"
        )
        value = "                        float value = dg[j];\n"
        moment = "                        const float4 b = smem.bias_moment[c];\n"
        contraction = r"""                        value = fmaf(smem.projection[0][0][w][Radial], b.z, value);
                        value = fmaf(smem.projection[0][1][w][Radial], b.x, value);
                        value = fmaf(smem.projection[1][0][w][Radial], b.w, value);
                        value = fmaf(smem.projection[1][1][w][Radial], b.y, value);
"""
        if tiled_radial:
            grad_out = value + bias_on_first_radial_tile(moment + contraction, 24)
        else:
            grad_out = moment + value + contraction
        grad_out += "                        atomicAdd(out.g + address, value);\n"

    if split_outputs:
        storage_header = r'''template<bool ComputeWeights>
struct ReceiverStorage {
    float param_grad[ComputeWeights && !FrozenProjection ? InputGroup : 1]
                    [ComputeWeights && !FrozenProjection ? Radial * MaxChannels : 1];
'''
    else:
        storage_header = r'''struct Storage {
    float param_grad[FrozenProjection ? 1 : InputGroup][FrozenProjection ? 1 : Radial * MaxChannels];
'''
    storage_template = "template<class Storage>\n" if split_outputs else ""
    storage_parameter = ", class Storage" if split_outputs else ""
    role_parameters = "bool ComputeFeatures, bool ComputeWeights, " if split_outputs else ""
    role_arguments = "ComputeFeatures, ComputeWeights" if split_outputs else "true, true"
    zero_projection_grad = "ComputeWeights && !FrozenProjection" if split_outputs else "!FrozenProjection"
    weight_guard = "if constexpr (ComputeWeights) " if split_outputs else ""
    if split_outputs:
        shared_receiver = "    auto& smem = *reinterpret_cast<ReceiverStorage<ComputeWeights>*>(shared_bytes);\n"
    else:
        shared_receiver = "    Storage& smem = *reinterpret_cast<Storage*>(shared_bytes);\n"

    def feature_code(code, spaces):
        if not split_outputs:
            return code
        padding = " " * spaces
        return f"{padding}if constexpr (ComputeFeatures) {{\n{indent(code, '    ')}{padding}}}\n"

    build_receiver_features = feature_code(
        f"        build_features<D3, W>(smem{radial_forward});\n"
        "        __syncthreads();\n",
        8,
    )

    return (
        rf'''
// Receiver-first dP and dg. Only the returned tensors use global writes.
constexpr int Radial = {radial_tile};
constexpr bool FrozenProjection = {str(frozen).lower()};
constexpr int Threads = 192;
constexpr int Warps = Threads / 32;
constexpr int Receivers = {receivers};
constexpr int InputGroup = 2;
'''
        rf'''constexpr bool TiledRadial = {str(tiled_radial).lower()};
constexpr int EdgeTile = {edge_tile};
constexpr int MaxAngular = {max_angular};
constexpr int MaxChannels = {max_channels};
constexpr int MaxColumns = Receivers * MaxAngular;
constexpr int InputDim = {meta["in1_dim"]};
constexpr int EdgeDim = {meta["in2_dim"]};
constexpr int OutputDim = {meta["out_dim"]};
constexpr int WeightDim = {meta["weight_numel"]};
'''
        r'''
struct Inputs {
    const float *x, *y, *phi, *p, *g;
    const float *rx, *ry, *rphi, *rp;
    const int* src;
    const EdgeIndex* rowptr;
    Index nodes;
    int shard;
    int radial;
'''
        + bias_code("    const float *bias, *rbias;\n")
        + r'''};

struct Outputs {
    float* p;
    float* g;
    float* phi;
    float* x;
    float* y;
'''
        + bias_code("    float* bias;\n")
        + r'''};

struct PackedRange {
    uint16_t begin, end;
};
struct Path {
    int x, y, g, p, input_components, angular, channels, edge_components;
    int term_start, term_count, coefficient_start, coefficient_count, range_start;
    uint32_t edge_divisor;
};
struct Task {
    int path, u;
};

'''
        rf'''__device__ const uint16_t packed_terms[] = {{{tables["packed_terms"]}}};
__device__ const float packed_coefficients[] = {{{tables["packed_coefficients"]}}};
__device__ const PackedRange packed_ranges[] = {{
{tables["packed_ranges"]}
}};
__device__ const Path paths[] = {{
{tables["paths"]}
}};
__device__ const Task tasks[] = {{
{tables["tasks"]}
'''
        r'''};
constexpr int NumTasks = sizeof(tasks) / sizeof(tasks[0]);

'''
        + storage_header
        + rf'''    uint16_t cg_terms[{tables["max_cg_terms"]}];
    float cg_coefficients[{tables["max_cg_coefficients"]}];
    PackedRange cg_ranges[{tables["max_cg_ranges"]}];
'''
        r'''    float projection[InputGroup][FrozenProjection ? 1 : 2][MaxChannels][Radial + 1];
    alignas(16) float4 moments[Radial * MaxColumns];
    alignas(16) float4 angular[Receivers][EdgeTile][MaxAngular];
    float feature_grad[MaxChannels][MaxColumns];
'''
        + bias_code(r"""    float4 bias_adjoint[MaxColumns], bias_moment[MaxColumns];
    float bias_gradient[InputGroup][MaxChannels];
""")
        + r'''    EdgeIndex start[Receivers], end[Receivers];
};
__device__ __forceinline__ int moment_index(int column, int k) {
    // The stripe separates the banks used at a fixed k in each angular tile.
    const int stripe = ((column ^ (column >> 2)) & 1) * 8 + (column & 2) * 8 + (column & 4);
    return column * Radial + (k ^ (stripe & (Radial - 1)));
}

__device__ __forceinline__ float4 load_angular(const float4* address) {
    float4 pair;
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(address));
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(pair.x), "=f"(pair.y), "=f"(pair.z), "=f"(pair.w) : "r"(shared) : "memory");
    return pair;
}

__device__ __forceinline__ int vector_moment_index(int column, int k) {
    return column * Radial + (k ^ (column & 7));
}

__device__ __forceinline__ float2 load_tangent_pair(const float4* address) {
    float2 tangent;
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(address)) + 2 * sizeof(float);
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];"
        : "=f"(tangent.x), "=f"(tangent.y) : "r"(shared) : "memory");
    return tangent;
}

'''
        + storage_template
        + r'''__device__ EdgeIndex receiver_rows(const Inputs& in, Storage& smem, Index node, Index node_end) {
    const int tid = threadIdx.x;
    if (tid < Receivers) {
        const Index n = node + tid;
        const bool valid = n < node_end;
        smem.start[tid] = valid ? __ldg(in.rowptr + n) : 0;
        smem.end[tid] = valid ? __ldg(in.rowptr + n + 1) : 0;
    }
    __syncthreads();

    EdgeIndex max_rows = 0;
    #pragma unroll
    for (int r = 0; r < Receivers; ++r)
        max_rows = max(max_rows, smem.end[r] - smem.start[r]);
    return max_rows;
}

'''
        + storage_template
        + r'''__device__ void cache_cg(Storage& smem, Path path) {
    const int tid = threadIdx.x;
    for (int i = tid; i < path.term_count; i += Threads)
        smem.cg_terms[i] = __ldg(packed_terms + path.term_start + i);
    if (tid < path.coefficient_count)
        smem.cg_coefficients[tid] = __ldg(packed_coefficients + path.coefficient_start + tid);
    if (tid < path.angular + path.input_components + path.edge_components)
        smem.cg_ranges[tid] = packed_ranges[path.range_start + tid];
}

'''
        + f"template<int D3{storage_parameter}>\n"
        + r'''__device__ void build_q(const Inputs& in, Storage& smem, Path path, int u, Index first) {
    for (int i = threadIdx.x; i < Receivers * EdgeTile * D3; i += Threads) {
        const int m = i % D3, row = i / D3 % EdgeTile, r = i / (D3 * EdgeTile);
        const Index edge = Index(smem.start[r]) + first + row;
        if (edge >= smem.end[r]) continue;
        const Index source = __ldg(in.src + edge);
        const Index xb = source * InputDim + path.x + u * path.input_components;
        const Index yb = edge * EdgeDim + path.y;
        const PackedRange range = smem.cg_ranges[m];
        float q[InputGroup]{}, rq[InputGroup]{};
        for (int t = range.begin; t < range.end; ++t) {
            const unsigned term = smem.cg_terms[t];
            const int ix = term & 15, iy = term >> 4 & 15;
            const float coefficient = smem.cg_coefficients[term >> 8];
            const float y = __ldg(in.y + yb + iy), ry = __ldg(in.ry + yb + iy);
            #pragma unroll
            for (int u = 0; u < InputGroup; ++u) {
                const Index at = xb + u * path.input_components + ix;
                const float x = coefficient * __ldg(in.x + at);
                const float rx = coefficient * __ldg(in.rx + at);
                q[u] = fmaf(x, y, q[u]);
                rq[u] = fmaf(rx, y, rq[u]);
                rq[u] = fmaf(x, ry, rq[u]);
            }
        }
        smem.angular[r][row][m] = make_float4(q[0], rq[0], q[1], rq[1]);
    }
}

'''
        + f"template<int D3, int W{storage_parameter}>\n"
        + r'''__device__ void load_receiver_gradient(const Inputs& in, Storage& smem, Path path, Index node,
                               Index node_end, Index first) {
    constexpr int Columns = Receivers * D3;
    const int tid = threadIdx.x;
    for (int i = tid; i < W * Columns; i += Threads) {
        const int w = i / Columns, c = i % Columns, r = c / D3;
        const Index receiver = node + r;
        const bool active = receiver < node_end && Index(smem.start[r]) + first < smem.end[r];
        smem.feature_grad[w][c] = active ? __ldg(in.g + receiver * OutputDim + path.g + w * D3 + c % D3) : 0.f;
    }
    __syncthreads();

}

'''
        + f"template<int D3, int W{storage_parameter}>\n"
        + r'''__device__ void build_features(Storage& smem'''
        + radial_argument
        + r''') {
    constexpr int Columns = Receivers * D3;
    constexpr int ColTiles = (Columns + 7) / 8;
'''
        + bias_on_first_radial_tile(r"""    for (int c = threadIdx.x; c < Columns; c += Threads) {
        float4 adjoint{};
        #pragma unroll 2
        for (int w = 0; w < W; ++w) {
            const float g = smem.feature_grad[w][c];
            adjoint.x = fmaf(smem.projection[0][0][w][Radial], g, adjoint.x);
            adjoint.y = fmaf(smem.projection[1][0][w][Radial], g, adjoint.y);
            adjoint.z = fmaf(smem.projection[0][1][w][Radial], g, adjoint.z);
            adjoint.w = fmaf(smem.projection[1][1][w][Radial], g, adjoint.w);
        }
        smem.bias_adjoint[c] = adjoint;
    }
""", 4)
        + r'''    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int tile = warp; tile < Radial / 16 * ColTiles; tile += Warps) {
        const int k0 = tile / ColTiles * 16 + lane % 8;
        const int c0 = tile % ColTiles * 8 + lane / 8;
        float h[InputGroup][2][2]{}, rh[InputGroup][2][2]{};
        #pragma unroll 3
        for (int w = 0; w < W; ++w) {
            const float g0 = c0 < Columns ? smem.feature_grad[w][c0] : 0.f;
            const float g1 = c0 + 4 < Columns ? smem.feature_grad[w][c0 + 4] : 0.f;
            #pragma unroll
            for (int u = 0; u < InputGroup; ++u) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float p = smem.projection[u][0][w][k0 + 8 * k];
                    const float rp = FrozenProjection ? 0.f : smem.projection[u][1][w][k0 + 8 * k];
                    h[u][k][0] = fmaf(p, g0, h[u][k][0]);
                    h[u][k][1] = fmaf(p, g1, h[u][k][1]);
                    rh[u][k][0] = fmaf(rp, g0, rh[u][k][0]);
                    rh[u][k][1] = fmaf(rp, g1, rh[u][k][1]);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = c0 + 4 * j;
                if (c < Columns) {
                    const int at = vector_moment_index(c, k0 + 8 * k);
                    smem.moments[at] = make_float4(h[0][k][j], h[1][k][j], rh[0][k][j], rh[1][k][j]);
                }
            }
        }
    }
}

template<bool ComputeFeatures, bool ComputeWeights, int D3, class Storage>
__device__ __forceinline__ void consume_angular(
    const Inputs& in, const Outputs& out, Storage& smem, Index first, int radial_begin, int radial_count,
    float (&s)[InputGroup][D3], float (&rs)[InputGroup][D3], bool last_window, bool pair_edges
) {
    constexpr int FreeGroups = Threads / Radial - Receivers;
    const int tid = threadIdx.x;
    bool paired = FreeGroups >= Receivers && pair_edges;
    int receiver = (tid >> paired) / Radial;
    if constexpr (Receivers == 2 && FreeGroups == 1) {
        const EdgeIndex rows0 = smem.end[0] - smem.start[0];
        const EdgeIndex rows1 = smem.end[1] - smem.start[1];
        const EdgeIndex large = max(rows0, rows1), small = min(rows0, rows1);
        if (large >= 8 && large - small >= small) {
            const int heavy = rows1 > rows0;
            paired = tid < 2 * Radial;
            receiver = paired ? heavy : 1 - heavy;
        }
    }
    const int r = receiver, k = (tid >> paired) % Radial;
    const int part = tid & int(paired), edge_step = 1 + int(paired);
    if (r >= Receivers) return;
    const Index begin = Index(smem.start[r]) + first;
    const int rows = int(min(Index(EdgeTile), Index(smem.end[r]) - begin));

    if (rows > 0 && k < radial_count) {
        float h[InputGroup][D3], rh[InputGroup][D3];
        if constexpr (ComputeFeatures) {
        #pragma unroll
            for (int m = 0; m < D3; ++m) {
                const auto moment = load_angular(&smem.moments[vector_moment_index(r * D3 + m, k)]);
                h[0][m] = moment.x;
                h[1][m] = moment.y;
                rh[0][m] = moment.z;
                rh[1][m] = moment.w;
            }
        }

        const int stride = TiledRadial ? in.radial : Radial;
        for (int row = part; row < rows; row += edge_step) {
            const Index offset = (begin + row) * stride + radial_begin + k;
            const float phi = ComputeWeights ? __ldg(in.phi + offset) : 0.f;
            const float rphi = ComputeWeights ? __ldg(in.rphi + offset) : 0.f;
            float dphi = 0.f;
        #pragma unroll
            for (int m = 0; m < D3; ++m) {
                const float4 angular = load_angular(&smem.angular[r][row][m]);
            #pragma unroll
                for (int u = 0; u < InputGroup; ++u) {
                    const float q = u == 0 ? angular.x : angular.z;
                    const float rq = u == 0 ? angular.y : angular.w;
                    if constexpr (ComputeWeights) {
                        if constexpr (!FrozenProjection) s[u][m] = fmaf(phi, q, s[u][m]);
                        rs[u][m] = fmaf(phi, rq, rs[u][m]);
                        rs[u][m] = fmaf(rphi, q, rs[u][m]);
                    }
                    if constexpr (ComputeFeatures) {
                        dphi = fmaf(h[u][m], rq, dphi);
                        if constexpr (!FrozenProjection) dphi = fmaf(rh[u][m], q, dphi);
                    }
                }
            }
            if constexpr (ComputeFeatures) atomicAdd(out.phi + offset, dphi);
        }
    }
    if constexpr (ComputeWeights) {
        // The radial lane is the last reader of its projected cotangent.
        if (last_window) {
            #pragma unroll
            for (int m = 0; m < D3; ++m) {
                const int at = vector_moment_index(r * D3 + m, k);
                float4 moment = make_float4(s[0][m], s[1][m], rs[0][m], rs[1][m]);
                if (paired) {
                    moment.x += __shfl_xor_sync(0xffffffff, moment.x, 1);
                    moment.y += __shfl_xor_sync(0xffffffff, moment.y, 1);
                    moment.z += __shfl_xor_sync(0xffffffff, moment.z, 1);
                    moment.w += __shfl_xor_sync(0xffffffff, moment.w, 1);
                }
                if (part == 0) smem.moments[at] = moment;
            }
        }
    }
}

'''
        + f"template<int D3{storage_parameter}>\n"
        + r'''__device__ void build_input_cotangent(const Inputs& in, Storage& smem, Index first,
                                     int radial_begin, int radial_count) {
    constexpr int EdgeTiles = EdgeTile / 8;
    constexpr int ColTiles = (D3 + 7) / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int stride = TiledRadial ? in.radial : Radial;
    const bool aligned = stride % 4 == 0 && ((reinterpret_cast<uintptr_t>(in.phi)
                         | reinterpret_cast<uintptr_t>(in.rphi)) & 15) == 0;
    for (int tile = warp; tile < Receivers * EdgeTiles * ColTiles; tile += Warps) {
        const int receiver = tile / (EdgeTiles * ColTiles);
        const int row = tile / ColTiles % EdgeTiles * 8 + lane / 8;
        const int m = tile % ColTiles * 8 + lane % 8;
        const Index edge = Index(smem.start[receiver]) + first + row;
        const Index end = smem.end[receiver];
        if (edge >= end || m >= D3) continue;
        const int column = receiver * D3 + m;
        const Index offset = edge * stride + radial_begin;
        const bool second = edge + 4 < end;
'''
        + seed
        + r'''        #pragma unroll 1
        for (int k0 = 0; k0 < radial_count; k0 += 4) {
            float p[2][4]{}, rp[2][4]{};
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (j == 0 || second) {
                    const Index at = offset + j * 4 * stride + k0;
                    if (aligned && k0 + 4 <= radial_count) {
                        asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
                            : "=f"(p[j][0]), "=f"(p[j][1]), "=f"(p[j][2]), "=f"(p[j][3])
                            : "l"(in.phi + at));
                        asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
                            : "=f"(rp[j][0]), "=f"(rp[j][1]), "=f"(rp[j][2]), "=f"(rp[j][3])
                            : "l"(in.rphi + at));
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) if (k0 + k < radial_count) {
                            p[j][k] = __ldg(in.phi + at + k);
                            rp[j][k] = __ldg(in.rphi + at + k);
                        }
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int at = vector_moment_index(column, k0 + k);
                const float4 moment = load_angular(&smem.moments[at]);
                #pragma unroll
                for (int u = 0; u < InputGroup; ++u) {
                    const float h = u == 0 ? moment.x : moment.y;
                    const float rh = FrozenProjection ? 0.f : (u == 0 ? moment.z : moment.w);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        value[u][j] = fmaf(p[j][k], h, value[u][j]);
                        direction[u][j] = fmaf(p[j][k], rh, direction[u][j]);
                        direction[u][j] = fmaf(rp[j][k], h, direction[u][j]);
                    }
                }
            }
        }
        smem.angular[receiver][row][m] = make_float4(value[0][0], direction[0][0],
                                                     value[1][0], direction[1][0]);
        if (second) {
            smem.angular[receiver][row + 4][m] = make_float4(value[0][1], direction[0][1],
                                                             value[1][1], direction[1][1]);
        }
    }
}

'''
        + storage_template
        + r'''__device__ void publish_inputs(const Inputs& in, const Outputs& out, Storage& smem,
                               Path path, int u, Index first) {
    const int dimensions = path.input_components + path.edge_components;
    for (int i = threadIdx.x; i < Receivers * EdgeTile * dimensions; i += Threads) {
        // The reciprocal quotient is exact over the receiver tile.
        const int edge_slot = __umulhi(static_cast<unsigned int>(i), path.edge_divisor);
        const int c = i - edge_slot * dimensions;
        const int row = edge_slot % EdgeTile, r = edge_slot / EdgeTile;
        const Index edge = Index(smem.start[r]) + first + row;
        if (edge >= smem.end[r]) continue;
        const Index source = __ldg(in.src + edge);
        const Index xb = source * InputDim + path.x + u * path.input_components;
        const Index yb = edge * EdgeDim + path.y;
        const bool is_x = c < path.input_components;
        const float* value = is_x ? in.y + yb : in.x + xb;
        const float* direction = is_x ? in.ry + yb : in.rx + xb;
        const int input_step = is_x ? 0 : path.input_components;
        const PackedRange range = smem.cg_ranges[path.angular + c];
        float result[InputGroup]{};
        for (int i = range.begin; i < range.end; ++i) {
            const unsigned term = smem.cg_terms[i];
            const int other = term & 15, angular = term >> 4 & 15;
            const float coefficient = smem.cg_coefficients[term >> 8];
            const float4 moment = load_angular(&smem.angular[r][row][angular]);
            #pragma unroll
            for (int u = 0; u < InputGroup; ++u) {
                const float m = coefficient * (u == 0 ? moment.x : moment.z);
                const float rm = coefficient * (u == 0 ? moment.y : moment.w);
                const int at = other + u * input_step;
                result[u] = fmaf(rm, __ldg(value + at), result[u]);
                result[u] = fmaf(m, __ldg(direction + at), result[u]);
            }
        }
        if (is_x) {
            atomicAdd(out.x + xb + c, result[0]);
            atomicAdd(out.x + xb + path.input_components + c, result[1]);
        } else {
            atomicAdd(out.y + yb + (c - path.input_components), result[0] + result[1]);
        }
    }
}

'''
        + f"template<{role_parameters}int D3, int W{storage_parameter}>\n"
        + r'''__device__ void receiver_projection(const Inputs& in, const Outputs& out, Storage& smem,
                                    Path path, int u, Index first, Index node_end, bool split, int radial_begin) {
    constexpr int Columns = Receivers * D3;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int radial_count = TiledRadial ? min(Radial, in.radial - radial_begin) : Radial;
    for (int i = tid; i < InputGroup * Radial * W; i += Threads) {
        const int input_slot = i / (Radial * W);
        const int k = i / W % Radial, w = i % W;
        const Index address = Index(radial_begin + k) * WeightDim + path.p + (u + input_slot) * W + w;
        smem.projection[input_slot][0][w][k] = k < radial_count ? __ldg(in.p + address) : 0.f;
        if constexpr (!FrozenProjection)
            smem.projection[input_slot][1][w][k] = k < radial_count ? __ldg(in.rp + address) : 0.f;
'''
        + f"        if constexpr ({zero_projection_grad})\n"
        + r'''            smem.param_grad[input_slot][moment_index(w, k)] = 0.f;
    }
'''
        + bias_on_first_radial_tile(r"""    for (int i = tid; i < InputGroup * W; i += Threads) {
        const int pair = i / W, w = i % W;
        const int bias_address = path.p + (u + pair) * W + w;
        smem.projection[pair][0][w][Radial] = __ldg(in.bias + bias_address);
        smem.projection[pair][1][w][Radial] = in.rbias ? __ldg(in.rbias + bias_address) : 0.f;
        smem.bias_gradient[pair][w] = 0.f;
    }
""", 4)
        + r'''    cache_cg(smem, path);
    __syncthreads();

    for (Index node = first; node < node_end; node += Receivers) {
        const EdgeIndex max_rows = receiver_rows(in, smem, node, node_end);
        if (max_rows == 0) {
            __syncthreads();
            continue;
        }
        load_receiver_gradient<D3, W>(in, smem, path, node, node_end, 0);
'''
        + build_receiver_features
        + r'''        const bool pair_edges = max_rows >= 6;
        // The projected cotangent is shared by every window of this receiver.
        float s[InputGroup][D3]{}, rs[InputGroup][D3]{};
        for (Index window = 0; window < max_rows; window += EdgeTile) {
'''
        + feature_code(r'''            build_input_cotangent<D3>(in, smem, window, radial_begin, radial_count);
            __syncthreads();
            publish_inputs(in, out, smem, path, u, window);
            __syncthreads();
''', 12)
        + rf'''            build_q<D3>(in, smem, path, u, window);
            __syncthreads();
            consume_angular<{role_arguments}, D3>(in, out, smem, window, radial_begin, radial_count, s, rs, window + EdgeTile >= max_rows, pair_edges);
'''
        + bias_moments
        + r'''            __syncthreads();
        }

'''
        + f"        {weight_guard}{{\n"
        + r'''            constexpr int FeatureTiles = (Columns + 15) / 16;
            for (int tile = warp; tile < W / 8 * FeatureTiles; tile += Warps) {
                const int w = tile / FeatureTiles * 8 + lane % 8;
                const int c0 = tile % FeatureTiles * 16 + lane / 8;
                float dg[4]{};
                #pragma unroll 4
                for (int k = 0; k < Radial; ++k) {
                    const float p0 = smem.projection[0][0][w][k];
                    const float p1 = smem.projection[1][0][w][k];
                    const float rp0 = FrozenProjection ? 0.f : smem.projection[0][1][w][k];
                    const float rp1 = FrozenProjection ? 0.f : smem.projection[1][1][w][k];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = c0 + 4 * j;
                        if (c < Columns) {
                            const int at = vector_moment_index(c, k);
                            const float4 moment = load_angular(&smem.moments[at]);
                            dg[j] = fmaf(p0, moment.z, dg[j]);
                            if constexpr (!FrozenProjection) dg[j] = fmaf(rp0, moment.x, dg[j]);
                            dg[j] = fmaf(p1, moment.w, dg[j]);
                            if constexpr (!FrozenProjection) dg[j] = fmaf(rp1, moment.y, dg[j]);
                        }
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c0 + 4 * j;
                    const int r = c / D3;
                    if (c < Columns && node + r < node_end
                        && smem.start[r] < smem.end[r]) {
                        const Index address = (node + r) * OutputDim + path.g + w * D3 + c % D3;
'''
        + grad_out
        + r'''                    }
                }
            }

'''
        + bias_on_first_radial_tile(r"""            for (int w = tid; w < W; w += Threads) {
                float gb0 = smem.bias_gradient[0][w], gb1 = smem.bias_gradient[1][w];
                #pragma unroll 1
                for (int c = 0; c < Columns; ++c) {
                    const float g = smem.feature_grad[w][c];
                    const float4 b = smem.bias_moment[c];
                    gb0 = fmaf(b.z, g, gb0);
                    gb1 = fmaf(b.w, g, gb1);
                }
                smem.bias_gradient[0][w] = gb0;
                smem.bias_gradient[1][w] = gb1;
            }
""", 12)
        + r'''            constexpr int ParamTiles = W / 8;
            constexpr int ParamRadial = Radial < 32 ? Radial : 32;
            for (int tile = warp; tile < (FrozenProjection ? 0 : Radial / ParamRadial * ParamTiles); tile += Warps) {
                const int k0 = tile / ParamTiles * ParamRadial + lane % 8;
                const int w0 = tile % ParamTiles * 8 + lane / 8;
                float dp[InputGroup][ParamRadial / 8][2];
                #pragma unroll
                for (int i = 0; i < ParamRadial / 8; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int at = moment_index(w0 + 4 * j, k0 + 8 * i);
                        #pragma unroll
                        for (int u = 0; u < InputGroup; ++u) dp[u][i][j] = smem.param_grad[u][at];
                    }
                }
                #pragma unroll 4
                for (int c = 0; c < Columns; ++c) {
                    const float g0 = smem.feature_grad[w0][c];
                    const float g1 = smem.feature_grad[w0 + 4][c];
                    #pragma unroll
                    for (int i = 0; i < ParamRadial / 8; ++i) {
                        const int at = vector_moment_index(c, k0 + 8 * i);
                        const float2 tangent = load_tangent_pair(&smem.moments[at]);
                        #pragma unroll
                        for (int u = 0; u < InputGroup; ++u) {
                            const float rs = u == 0 ? tangent.x : tangent.y;
                            dp[u][i][0] = fmaf(rs, g0, dp[u][i][0]);
                            dp[u][i][1] = fmaf(rs, g1, dp[u][i][1]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < ParamRadial / 8; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int at = moment_index(w0 + 4 * j, k0 + 8 * i);
                        #pragma unroll
                        for (int u = 0; u < InputGroup; ++u) smem.param_grad[u][at] = dp[u][i][j];
                    }
                }
            }
            __syncthreads();
        }
    }
'''
        + ("    if constexpr (ComputeWeights) {\n" if split_outputs else "")
        + bias_on_first_radial_tile(r"""    for (int i = tid; i < InputGroup * W; i += Threads)
        atomicAdd(out.bias + path.p + u * W + i, smem.bias_gradient[i / W][i % W]);
""", 4)
        + r'''    for (int i = tid; i < (FrozenProjection ? 0 : InputGroup * Radial * W); i += Threads) {
        const int input_slot = i / (Radial * W);
        const int k = i / W % Radial, w = i % W;
        if (k >= radial_count) continue;
        float* dst = out.p + Index(radial_begin + k) * WeightDim + path.p + (u + input_slot) * W + w;
        const float value = smem.param_grad[input_slot][moment_index(w, k)];
        if (split) atomicAdd(dst, value);
        else *dst = value;
    }
'''
        + ("    }\n" if split_outputs else "")
        + "}\n\n"
        + ("template<bool ComputeFeatures, bool ComputeWeights>\n" if split_outputs else "")
        + r'''__global__ __launch_bounds__(Threads, 2) void receiver_projection_double_backward(
    Inputs in, Outputs out
) {
    const Index block = blockIdx.x;
    const Index Shard = in.shard;
    const Index shard_count = (in.nodes - 1) / Shard + 1;
'''
        rf'''{RECEIVER_TASK_ORDER if tiled_radial else RECEIVER_BANDED_TASK_ORDER}
'''
        r'''    const Path path = paths[task.path];
    // Every feature output is a sum over radial slabs. Projection gradients
    // from different slabs write to disjoint columns of the radial reduction.
    const int radial_begin = TiledRadial ? blockIdx.y * Radial : 0;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
'''
        + shared_receiver
        + r'''    switch (path.channels * 16 + path.angular) {
'''
        f"{dispatch}\n"
        r'''    }
}
'''
    )


def receiver_projection_launch(with_bias, split_outputs):
    bias_arguments = ""
    bias_inputs = ""
    bias_outputs = ""
    if with_bias:
        bias_arguments = ",\n    torch::Tensor bias, std::optional<torch::Tensor> rbias, torch::Tensor dbias"
        bias_inputs = ", bias.data_ptr<float>(), rbias ? rbias->data_ptr<float>() : nullptr"
        bias_outputs = ", dbias.data_ptr<float>()"
    if split_outputs:
        launch = """        if constexpr (TiledRadial) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(receiver_projection_double_backward<true, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ReceiverStorage<false>)));
            C10_CUDA_CHECK(cudaFuncSetAttribute(receiver_projection_double_backward<false, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ReceiverStorage<true>)));
        } else {
            C10_CUDA_CHECK(cudaFuncSetAttribute(receiver_projection_double_backward<true, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ReceiverStorage<true>)));
        }
        configured = x.get_device();
    }
    if constexpr (TiledRadial) {
        receiver_projection_double_backward<true, false><<<grid, Threads, sizeof(ReceiverStorage<false>), stream>>>(in, out);
        receiver_projection_double_backward<false, true><<<grid, Threads, sizeof(ReceiverStorage<true>), stream>>>(in, out);
    } else {
        receiver_projection_double_backward<true, true><<<grid, Threads, sizeof(ReceiverStorage<true>), stream>>>(in, out);
    }
"""
    else:
        launch = """        C10_CUDA_CHECK(cudaFuncSetAttribute(receiver_projection_double_backward,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Storage)));
        configured = x.get_device();
    }
    receiver_projection_double_backward<<<grid, Threads, sizeof(Storage), stream>>>(in, out);
"""
    return f"""
void run_receiver_projection(
    int shard, torch::Tensor x, torch::Tensor y, torch::Tensor phi, torch::Tensor p, torch::Tensor g,
    torch::Tensor rx, torch::Tensor ry, torch::Tensor rphi, std::optional<torch::Tensor> rp,
    torch::Tensor src, torch::Tensor rowptr, std::optional<torch::Tensor> dp, torch::Tensor dg, torch::Tensor dphi, torch::Tensor dx, torch::Tensor dy{bias_arguments}
) {{
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const Inputs in{{x.data_ptr<float>(), y.data_ptr<float>(), phi.data_ptr<float>(), p.data_ptr<float>(),
        g.data_ptr<float>(), rx.data_ptr<float>(), ry.data_ptr<float>(), rphi.data_ptr<float>(),
        rp ? rp->data_ptr<float>() : nullptr, src.data_ptr<int>(), rowptr.data_ptr<EdgeIndex>(), static_cast<Index>(x.size(0)),
        shard, static_cast<int>(phi.size(1)){bias_inputs}}};
    const Outputs out{{dp ? dp->data_ptr<float>() : nullptr, dg.data_ptr<float>(), dphi.data_ptr<float>(), dx.data_ptr<float>(), dy.data_ptr<float>(){bias_outputs}}};
    const dim3 grid(static_cast<unsigned int>(((x.size(0) - 1) / shard + 1) * NumTasks),
                    TiledRadial ? static_cast<unsigned int>((phi.size(1) + Radial - 1) / Radial) : 1);
    static thread_local int configured = -1;
    if (configured != x.get_device()) {{
{launch}    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("run_receiver_projection", &run_receiver_projection);
}}
"""

def make_receiver_projection_source(
    op, *, tiled_radial=False, radial_tile=64, with_bias=False, frozen=False, layout=(2, 32, False),
):
    specs = op.meta["generated_specs"]
    if not receiver_projection_specs_supported(op):
        raise ValueError("receiver projection requires contiguous V=1 UVW paths")
    tables = receiver_projection_tables(specs)
    max_angular = max(spec["d3"] for spec in specs)
    max_channels = max(spec["out_channels"] for spec in specs)
    receivers, edge_tile, split_outputs = layout
    role_parameters = "ComputeFeatures, ComputeWeights, " if split_outputs else ""
    dispatch = "\n".join(
        f"    case {w * 16 + d}: receiver_projection<{role_parameters}{d}, {w}>(in, out, smem, path, task.u, "
        f"first, end, shard_count > 1, radial_begin); break;"
        for d, w in sorted({(spec["d3"], spec["out_channels"]) for spec in specs})
    )
    source = receiver_projection_cuda(
        op.meta, tables, max_angular, max_channels, tiled_radial, radial_tile, receivers, edge_tile, frozen, dispatch,
        with_bias=with_bias, split_outputs=split_outputs,
    )
    headers = (
        "#include <cuda_runtime.h>\n#include <cstdint>\n"
        "#include <torch/extension.h>\n#include <c10/cuda/CUDAGuard.h>\n"
        "#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAException.h>\n"
    )
    launch = receiver_projection_launch(with_bias, split_outputs)
    return headers + source[1:] + "\n" + launch


def receiver_projection_layout(specs, radial_tile, with_bias, frozen, device):
    angular = max(s["d3"] for s in specs)
    width = max(s["out_channels"] for s in specs)
    # P, dP and the compact CG tables persist across receiver windows.
    projection = (8 if frozen else 16) * (radial_tile + 1)
    parameter = 0 if frozen else 8 * radial_tile
    persistent = width * (projection + parameter + 8 * with_bias) + 2048

    def shared(receivers, edges):
        columns = receivers * angular
        return persistent + columns * (16 * (radial_tile + edges + 2 * with_bias) + 4 * width) + 8 * receivers

    limit = device.shared_memory_per_block_optin
    budget = shared_memory_budget(device, 2)
    both_receivers = shared(2, 32)
    if both_receivers > budget >= shared(1, 48):
        return 1, 48, False
    if both_receivers <= limit:
        return 2, 32, not frozen and both_receivers > budget and 2 * persistent >= budget
    if shared(1, 48) <= limit:
        return 1, 48, False
    return None


def receiver_shard(nodes, radial, specs, tiled_radial, radial_tile, sms, split_outputs):
    tiles = sum(spec["in_channels"] // 2 for spec in specs)
    if tiled_radial:
        tiles *= (radial + radial_tile - 1) // radial_tile
    def cost(group):
        blocks = ((nodes + group - 1) // group) * tiles
        waves = (blocks + 2 * sms - 1) // (2 * sms)
        if split_outputs:
            waves += (blocks + sms - 1) // sms
        return (group + 2) * waves

    groups = (16, 8, 4, 2) if tiled_radial else (32, 16, 8, 4, 2)
    return min(groups, key=cost)


def run_receiver_projection(op, x, y, phi, projection, grad_out, rx, ry, rphi, rprojection,
                            graph, *, needs, bias=None, rbias=None):
    values = (x, y, phi, projection, grad_out, rx, ry, rphi, rprojection)
    specs = op.meta["generated_specs"]
    radial = phi.shape[1]
    with_bias = bias is not None
    frozen = tuple(needs) == (True, True, True, False, True) and rprojection is None and not with_bias and radial <= 64
    radial_tile = 16 if radial <= 16 else 32 if radial <= 32 else 64
    # The receiver traversal would repeat feature gradients across radial
    # tiles. The edge kernels keep all of those contributions together.
    layout = None
    if (
        (tuple(needs) == (True,) * 5 or frozen)
        and x.is_cuda and x.shape[0] > 0 and phi.shape[0] > 0 and 16 <= radial <= radial_tile
        and op.index_bits == 32 and graph.src.dtype == graph.dst_rowptr.dtype == torch.int32
        and all(t is not None and t.dtype == torch.float32 and t.device == x.device
                and t.is_contiguous() and t.numel() < 2**31 for t in (values[:-1] if frozen else values))
        and graph.src.device == graph.dst_rowptr.device == x.device
        and graph.src.numel() == phi.shape[0]
        and graph.dst_rowptr.numel() == x.shape[0] + 1
        and graph.src.is_contiguous() and graph.dst_rowptr.is_contiguous()
        and receiver_projection_specs_supported(op)
    ):
        properties = get_device_properties(x.device)
        layout = receiver_projection_layout(specs, radial_tile, with_bias, frozen, properties)
        angular = max(s["d3"] for s in specs)
        receiver_work = (
            radial <= 32 and angular > 7
            or 32 < radial <= 64 and (angular >= 11 or frozen or layout is not None and layout[0] == 1)
        )
        if not receiver_work:
            layout = None
    if layout is not None:
        arch = get_cuda_arch(x.device)
        # Banded receiver traversal pays off when the reused projection panel
        # occupies a substantial fraction of a CTA's shared memory.
        projection_bytes = 2 * radial_tile * max(s["out_channels"] for s in specs) * torch.float32.itemsize
        full_tile = (
            radial == radial_tile and layout[0] > 1 and not layout[-1]
            and 4 * projection_bytes >= properties.shared_memory_per_block
        )
        tiled_radial = not full_tile
        shard = receiver_shard(
            x.shape[0], radial, specs, tiled_radial, radial_tile, properties.multi_processor_count, layout[-1],
        )
        if ((x.shape[0] + shard - 1) // shard) * sum(s["in_channels"] for s in specs) >= 2**31:
            if with_bias:
                return None
            return run_edge(op, *values, graph, needs=needs)
        key = ("all_receiver_gradients_ieee_fp32_uv_joint_t192_cost_order_packed_angular_packed_moments",
               arch, 32, tiled_radial, radial_tile, with_bias, frozen, layout)
        extensions = getattr(op, "weight_double_backward_extensions", None)
        if extensions is None:
            extensions = {}
            op.weight_double_backward_extensions = extensions
        ext = extensions.get(key)
        if ext is None:
            ext = load_cuda_extension(
                "lunatp_uvwconv_weight_double_backward_projection_receiver_angles8_receiver_tiles_ieee_fp32_uv_joint_t192_cost_order_packed_angular_packed_moments",
                make_receiver_projection_source(
                    op, tiled_radial=tiled_radial, radial_tile=radial_tile, with_bias=with_bias, frozen=frozen, layout=layout,
                ),
                arch=arch, index_bits=32, use_fast_math=False, minimal_headers=True,
                compact_native=with_bias,
            )
            extensions[key] = ext
        dp = None if frozen else torch.zeros_like(projection)
        dg = torch.zeros_like(grad_out)
        dphi = torch.zeros_like(phi)
        dx, dy = torch.zeros_like(x), torch.zeros_like(y)
        if with_bias:
            db = torch.zeros_like(bias)
            ext.run_receiver_projection(shard, *values, graph.src, graph.dst_rowptr,
                                        dp, dg, dphi, dx, dy, bias, rbias, db)
            return dx, dy, dphi, dp, dg, db
        ext.run_receiver_projection(shard, *values, graph.src, graph.dst_rowptr, dp, dg, dphi, dx, dy)
        return dx, dy, dphi, dp, dg
    if with_bias:
        return None
    return run_edge(op, *values, graph, needs=needs)


def bounded_receiver_moments(storage, radial, adjoint, *, first_order=False):
    return (
        r'''#ifdef SHARD_RECEIVERS
struct ReceiverRow {
    Index node;
    EdgeIndex begin, end;
};

struct ReceiverGroup {
    Index index, count;
    int slots;
};

__device__ __forceinline__ ReceiverRow striped_receiver_row(
    const Inputs& in, ReceiverGroup group, int row_slot) {
    const int64_t column = row_slot & 1 ? group.count - 1 - group.index : group.index;
    const int64_t task = int64_t(row_slot) * group.count + column;
    if (task >= in.tasks) return {-1, 0, 0};

    const int64_t parts = int64_t(1) << in.split_shift;
    const bool split = task < in.split_nodes * parts;
    const int64_t rank = split ? task % in.split_nodes : task - in.split_nodes * (parts - 1);
    const Index node = __ldg(in.node_order + rank);
    const EdgeIndex begin = __ldg(in.rowptr + node), end = __ldg(in.rowptr + node + 1);
    if (!split) return {node, begin, end};

    const int64_t degree = int64_t(end) - begin;
    const int64_t windows = (degree + EdgeRows - 1) / EdgeRows;
'''
        rf'''    const int64_t chunk = max(int64_t({FORWARD_SPLIT_EDGES}),
'''
        r'''                              ((windows + parts - 1) >> in.split_shift) * EdgeRows);
    const int64_t offset = (task / in.split_nodes) * chunk;
    if (offset >= degree) return {node, end, end};
    return {node, EdgeIndex(begin + offset), EdgeIndex(begin + min(offset + chunk, degree))};
}
#else
struct ReceiverGroup { Index first, last; };
#endif

template<bool Compact, bool KeepDirection>
struct ProjectionPlanes;

template<bool KeepDirection>
struct ProjectionPlanes<false, KeepDirection> {
    float2 value;
    __device__ __forceinline__ void set(float x, float y) { value = make_float2(x, y); }
    __device__ __forceinline__ void add(float x, float y) { value.x += x; value.y += y; }
    __device__ __forceinline__ float first() const { return value.x; }
    __device__ __forceinline__ float second() const { return value.y; }
};

template<bool KeepDirection>
struct ProjectionPlanes<true, KeepDirection> {
    float value;
    __device__ __forceinline__ void set(float x, float y) { value = KeepDirection ? y : x; }
    __device__ __forceinline__ void add(float x, float y) { value += KeepDirection ? y : x; }
    __device__ __forceinline__ float first() const { return KeepDirection ? 0.f : value; }
    __device__ __forceinline__ float second() const { return KeepDirection ? value : 0.f; }
};

using Coefficient = ProjectionPlanes<CompactProjection, false>;
using EdgeValue = ProjectionPlanes<FirstOrder, false>;

'''
        rf'''{storage["pair_template"]}struct PairTile {{
    Coefficient projection[Hidden][{storage["tile_columns"]} + 1];
    // Receiver coefficients are dead before the weight epilogue reads moments.
    Coefficient moment[ComputeFeatures || ComputeWeights ? Hidden : 1][{storage["tile_components"]}];
    EdgeValue angular[EdgeRows][{storage["tile_components"]}];
    float dy[ComputeFeatures ? EdgeRows : 1][ComputeFeatures ? {storage["tile_edge_components"]} : 1];
}};

{storage["storage_template"]}struct Storage {{
    {storage["pair_storage"]} pairs[Warps];
    float g[{storage["tile_columns"]}][{storage["tile_components"]}];
{adjoint["phi_storage"]}    float dx[ComputeFeatures ? Warps : 1][ComputeFeatures ? {storage["tile_input_components"]} : 1][DxRows];
'''
        r'''};

constexpr int RadialLanes = Hidden <= 4 ? 4 : Hidden <= 8 ? 8 : Hidden <= 16 ? 16 : 32;
constexpr int Partitions = 32 / RadialLanes;

'''
        + projected_receiver_moment(storage)
        + weighted_edge_moments(storage, first_order=first_order)
        + rf'''template<int D3{storage["pair_param"]}>
__device__ void store_moments({storage["pair_type"]}& tile, int lane, float (&s)[D3], float (&rs)[D3]) {{
'''
        r'''    const int k = lane % RadialLanes, group = lane / RadialLanes;
'''
        + moment_partition_sum("s", streaming=False)
        + r'''    if (group == 0 && k < Hidden) {
        #pragma unroll
        for (int m = 0; m < D3; ++m) {
            tile.moment[k][m].set(CompactProjection ? rs[m] : s[m], rs[m]);
        }
    }
}

template<int D1, int D2, int D3, int U, int V, int W, int X0, int Y0, int G0, int P0, class Contract>
'''
        rf'''__device__ void moments(const Inputs& in, const Outputs& out, {storage["moment_storage"]}& storage, ReceiverGroup receivers,{radial["radial_arg"]}MomentTile task, Contract contract) {{
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
{radial["radial_count"]}    const int u = task.u + warp, v = task.v, uv = u * V + v;
    constexpr int Panels = (W + 31) / 32;
{adjoint["dgrad_pack"]}    const Index projection_base = P0 + uv * W;
    const bool active = u < U;
    const int pairs = U % Warps == 0 ? Warps : min(Warps, U - task.u);
    {storage["pair_reference"]}& tile = storage.pairs[warp];
'''
        r'''    float dp_by_k[Panels][NeedProjection ? Hidden : 1]{};

    if (active) {
        for (int i = lane; i < Hidden * W; i += 32) {
            const int k = i / W, w = i % W;
'''
        rf'''{radial["load_bias_projection"]}{radial["check_radial_projection"]}            const Index address = Index({radial["radial_offset"]}k) * WeightDim + projection_base + w;
'''
        r'''            tile.projection[k][w].set(__ldg(in.p + address),
                                                       ProjectionDirection ? __ldg(in.rp + address) : 0.f);
        }
    }

    // Spread the sorted heavy prefix across CTAs and split at edge tile boundaries.
#ifdef SHARD_RECEIVERS
    for (int row_slot = 0; row_slot < receivers.slots; ++row_slot) {
        const auto [node, begin, end] = striped_receiver_row(in, receivers, row_slot);
#else
    for (Index node = receivers.first; node < receivers.last; ++node) {
        const Index begin = in.rowptr[node], end = in.rowptr[node + 1];
#endif
        if (begin == end) continue;
        const Index base_g = node * OutputDim + G0;
        for (int i = tid; i < W * D3; i += Threads)
            storage.g[i / D3][i % D3] = __ldg(in.g + base_g + i);
        __syncthreads();
        if (active && ComputeFeatures) {
            contract_receiver<D3, W>(tile, storage, lane);
            __syncwarp();
        }
        float s[D3]{}, rs[D3]{};

        for (int64_t offset = begin; offset < end; offset += EdgeRows) {
            const Index first = Index(offset);
            const int rows = min(Index(EdgeRows), end - first);
            for (int i = tid; i < rows * Hidden; i += Threads) {
                const int row = i / Hidden, k = i % Hidden;
'''
        rf'''{radial["load_bias_radial"]}{radial["check_radial_edge"]}                const Index address = {radial["edge_index"]}(first + row) * {radial["projection_stride"]} + {radial["radial_offset"]}k;
'''
        r'''                storage.phi[k][row].set(__ldg(in.phi + address),
                                        (!FirstOrder && (FeatureDirections || in.rphi)) ? __ldg(in.rphi + address) : 0.f);
            }
            __syncthreads();
            if (active && lane < rows) {
                const Index edge = first + lane;
                const Index xb = Index(__ldg(in.src + edge)) * InputDim + X0 + u * D1;
                const Index yb = edge * EdgeDim + Y0 + v * D2;
                float h[D3]{}, rh[D3]{}, q[D3]{}, rq[D3]{};
                if constexpr (ComputeFeatures) {
                    #pragma unroll 2
                    for (int k = 0; k < Hidden; ++k) {
                        const auto p = storage.phi[k][lane];
                        const float phi = p.first(), rphi = p.second();
                        #pragma unroll
                        for (int m = 0; m < D3; ++m) {
                            const Coefficient h_coeff = tile.moment[k][m];
                            h[m] = fmaf(phi, h_coeff.first(), h[m]);
                            if (!FirstOrder && (FeatureDirections || in.rphi)) rh[m] = fmaf(rphi, h_coeff.first(), rh[m]);
                            if (ProjectionDirection) rh[m] = fmaf(phi, h_coeff.second(), rh[m]);
                        }
                    }
                }
                contract(in, out, xb, yb, h, rh, q, rq, tile.dy[ComputeFeatures ? lane : 0], storage.dx[ComputeFeatures ? warp : 0], lane);
                #pragma unroll
                for (int m = 0; m < D3; ++m) {
                    tile.angular[lane][m].set(q[m], rq[m]);
                }
            }
            __syncthreads();
            if constexpr (ComputeFeatures) {
                for (int i = tid; i < rows * pairs * D1; i += Threads) {
                    const int row = i / (pairs * D1);
                    const int pair = i / D1 % pairs, m = i % D1;
                    const Index source = __ldg(in.src + first + row);
                    const Index xb = source * InputDim + X0 + (task.u + pair) * D1;
                    atomicAdd(out.x + xb + m, storage.dx[pair][m][row]);
                }
            }
            if constexpr (ComputeWeights) {
                if (active) aggregate_edges<D3>(in, tile, storage, rows, lane, s, rs);
            }

            if constexpr (ComputeFeatures) {
                {
'''
        rf'''                    constexpr int KTile = ({radial["projection_dim"]} + 1) / 2;
                    constexpr int RowTile = Threads / KTile;
                    const int k = tid % KTile;
                    if (tid < RowTile * KTile{radial["dphi_tail"]}) for (int r = tid / KTile; r < rows; r += 2 * RowTile) {{
                        const int next_r = r + RowTile, next_k = k + KTile;
                        const bool two_rows = next_r < rows, two_k = next_k < {radial["dphi_limit"]};
                        float f00 = 0.f, f01 = 0.f, f10 = 0.f, f11 = 0.f;
                        for (int pair = 0; pair < pairs; ++pair) {{
                            const {storage["pair_reference"]}& t = storage.pairs[pair];
'''
        r'''                            #pragma unroll
                            for (int m = 0; m < D3; ++m) {
                                const auto q = t.angular[r][m];
                                const float q0 = FirstOrder ? q.first() : q.second();
                                float q1 = 0.f;
                                if (two_rows) {
                                    const auto next_q = t.angular[next_r][m];
                                    q1 = FirstOrder ? next_q.first() : next_q.second();
                                }
                                const float h0 = t.moment[k][m].first(), h1 = two_k ? t.moment[next_k][m].first() : 0.f;
                                f00 = fmaf(q0, h0, f00);
                                f01 = fmaf(q0, h1, f01);
                                f10 = fmaf(q1, h0, f10);
                                f11 = fmaf(q1, h1, f11);
                                if (ProjectionDirection) {
                                    const float q0 = t.angular[r][m].first();
                                    const float q1 = two_rows ? t.angular[next_r][m].first() : 0.f;
                                    const float h0 = t.moment[k][m].second(), h1 = two_k ? t.moment[next_k][m].second() : 0.f;
                                    f00 = fmaf(q0, h0, f00);
                                    f01 = fmaf(q0, h1, f01);
                                    f10 = fmaf(q1, h0, f10);
                                    f11 = fmaf(q1, h1, f11);
                                }
                            }
                        }
'''
        rf'''                        atomicAdd(out.phi + {radial["edge_index"]}(first + r) * {radial["projection_stride"]} + {radial["radial_offset"]}k, f00);
                        if (two_k) atomicAdd(out.phi + {radial["edge_index"]}(first + r) * {radial["projection_stride"]} + {radial["radial_offset"]}next_k, f01);
                        if (two_rows) {{
                            atomicAdd(out.phi + {radial["edge_index"]}(first + next_r) * {radial["projection_stride"]} + {radial["radial_offset"]}k, f10);
                            if (two_k) atomicAdd(out.phi + {radial["edge_index"]}(first + next_r) * {radial["projection_stride"]} + {radial["radial_offset"]}next_k, f11);
'''
        r'''                        }
                    }
                }
                for (int i = tid; i < rows * D2; i += Threads) {
                    const int row = i / D2, j = i % D2;
                    float result = 0.f;
                    for (int pair = 0; pair < pairs; ++pair) result += storage.pairs[pair].dy[row][j];
                    atomicAdd(out.y + (first + row) * EdgeDim + Y0 + v * D2 + j, result);
                }
            }
            __syncthreads();
        }

        if constexpr (ComputeWeights) {
            if (active) {
                store_moments<D3>(tile, lane, s, rs);
                __syncwarp();
            }
            // Reuse the edge angular storage to reduce dg across input channels.
            #pragma unroll
            for (int panel = 0; panel < Panels; ++panel) {
                const int first_w = panel * 32;
                const int panel_columns = min(32, W - first_w);
                const int w = first_w + lane;
                if (active && w < W) {
                    float hg[D3]{}, old_g[D3];
                    #pragma unroll
                    for (int m = 0; m < D3; ++m)
                        old_g[m] = storage.g[w][m];
                    #pragma unroll
                    for (int k = 0; k < Hidden; ++k) {
                        const float p = tile.projection[k][w].first();
                        const float rp = ProjectionDirection ? tile.projection[k][w].second() : 0.f;
                        float dp = NeedProjection ? dp_by_k[panel][k] : 0.f;
                        #pragma unroll
                        for (int m = 0; m < D3; ++m) {
                            const Coefficient moment = tile.moment[k][m];
                            const float rs = CompactProjection ? moment.first() : moment.second();
                            if constexpr (!FirstOrder) {
                                hg[m] = fmaf(rs, p, hg[m]);
                                if (ProjectionDirection) hg[m] = fmaf(moment.first(), rp, hg[m]);
                            }
                            if (NeedProjection) dp = fmaf(rs, old_g[m], dp);
                        }
                        if (NeedProjection) dp_by_k[panel][k] = dp;
                    }
'''
        rf'''{adjoint["dgrad_save"]}                }}
{adjoint["dgrad_reduce_one"]}            }}
{adjoint["dgrad_reduce_all"]}        }}
'''
        r'''    }

    #pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        const int w = panel * 32 + lane;
        if (active && NeedProjection && w < W) {
            #pragma unroll
'''
        rf'''{radial["store_projection"]}
{radial["store_bias_gradient"]}        }}
'''
        r'''    }
}

'''
    )

def bounded_moment_entry(cases, min_blocks, shared_decl, radial_grid):
    return (
        rf'''__global__ __launch_bounds__(Threads, {min_blocks}) void moment_double_backward(
    Inputs input, Outputs output, Index groups, int group_size
) {{
'''
        r'''    const Index block = blockIdx.x;
    constexpr int ReceiverBand = 64;
    const Index band_begin = (block / (Pairs * ReceiverBand)) * ReceiverBand;
    const int within = block % (Pairs * ReceiverBand);
    const int band_size = min(Index(ReceiverBand), groups - band_begin);
    const Index group = band_begin + within % band_size;
#ifdef SHARD_RECEIVERS
    const ReceiverGroup receivers{group, groups, group_size};
#else
    const Index first_node = group * group_size;
    const ReceiverGroup receivers{first_node, min(first_node + group_size, input.nodes)};
#endif
    const auto tile = moment_tiles[within / band_size];
'''
        rf'''{radial_grid}    {shared_decl}
    switch (tile.path) {{
{cases}
'''
        r'''    }
}

'''
    )

def bounded_moment_case(path, spec, *, path_storage=False, tiled=False, first_order=False):
    d1, d2, d3 = [spec[s] for s in ("d1", "d2", "d3")]
    lines = []
    for i in range(d1):
        lines.append(f"const float x{i} = __ldg(in.x + xb + {i});")
        if not first_order:
            lines.append(f"const float rx{i} = (FeatureDirections || in.rx) ? __ldg(in.rx + xb + {i}) : 0.f;")
        lines.append(f"float hx{i} = 0.f;")
    for j in range(d2):
        lines.append(f"const float y{j} = __ldg(in.y + yb + {j});")
        if not first_order:
            lines.append(f"const float ry{j} = (FeatureDirections || in.ry) ? __ldg(in.ry + yb + {j}) : 0.f;")
        lines.append(f"float hy{j} = 0.f;")
    for i, j, m, coefficient in spec["terms"]:
        c = float_literal(coefficient)
        lines.append(f"q[{m}] = fmaf({c} * x{i}, y{j}, q[{m}]);")
        if first_order:
            lines.append(f"hx{i} = fmaf({c} * y{j}, h[{m}], hx{i});")
            lines.append(f"hy{j} = fmaf({c} * x{i}, h[{m}], hy{j});")
        else:
            lines.extend((
                f"if (FeatureDirections || in.rx) rq[{m}] = fmaf({c} * rx{i}, y{j}, rq[{m}]);",
                f"if (FeatureDirections || in.ry) rq[{m}] = fmaf({c} * x{i}, ry{j}, rq[{m}]);",
                f"if constexpr (ComputeFeatures) hx{i} = fmaf({c} * y{j}, rh[{m}], fmaf({c} * ry{j}, h[{m}], hx{i}));",
                f"if constexpr (ComputeFeatures) hy{j} = fmaf({c} * x{i}, rh[{m}], fmaf({c} * rx{i}, h[{m}], hy{j}));",
            ))
    lines.extend(f"if constexpr (ComputeFeatures) dx[{i}][row] = hx{i};" for i in range(d1))
    lines.extend(f"if constexpr (ComputeFeatures) dy[{j}] = hy{j};" for j in range(d2))
    dims = ", ".join(str(spec[key]) for key in ("d1", "d2", "d3", "in_channels", "edge_channels", "out_channels",
                                                       "x_offset", "y_offset", "out_offset", "weight_offset"))
    body = indent("\n".join(lines), "            ")
    if path_storage:
        storage = f"*reinterpret_cast<Storage<{d1}, {d2}, {d3}, {spec['out_channels']}>*>(shared)"
    else:
        storage = "shared"
    radial_arg = "radial_first, " if tiled else ""
    return f"""    case {path}:
        moments<{dims}>(input, output, {storage}, receivers, {radial_arg}tile,
            [] (const Inputs& in, const Outputs& out, Index xb, Index yb,
                           const float* h, const float* rh, float* q, float* rq, float* dy, float (*dx)[DxRows], int row) {{
{body}
            }});
        break;"""

def bounded_storage_parameters(path_storage):
    if path_storage:
        return {
            "pair_template": "template<int D2, int D3, int W> ",
            "storage_template": "template<int D1, int D2, int D3, int W> ",
            "tile_columns": "W",
            "tile_components": "D3",
            "tile_edge_components": "D2",
            "tile_input_components": "D1",
            "pair_storage": "PairTile<D2, D3, W>",
            "pair_shared_params": ", class Pair, class Shared",
            "pair_param": ", class Pair",
            "pair_type": "Pair",
            "shared_type": "Shared",
            "moment_storage": "Storage<D1, D2, D3, W>",
            "pair_reference": "auto",
            "shared_decl": "extern __shared__ __align__(16) unsigned char shared[];",
        }
    return {
        "pair_template": "",
        "storage_template": "",
        "tile_columns": "Columns",
        "tile_components": "Components",
        "tile_edge_components": "EdgeComponents",
        "tile_input_components": "InputComponents",
        "pair_storage": "PairTile",
        "pair_shared_params": "",
        "pair_param": "",
        "pair_type": "PairTile",
        "shared_type": "Storage",
        "moment_storage": "Storage",
        "pair_reference": "PairTile",
        "shared_decl": "__shared__ Storage shared;",
    }


def bounded_radial_parameters(radial, with_bias, tiled):
    projection_dim = "ProjectionDim" if with_bias and not tiled else "Hidden"
    values = {
        "projection_dim": projection_dim,
        "projection_stride": projection_dim,
        "dphi_limit": projection_dim,
        "dphi_tail": "",
        "edge_index": "",
        "radial_offset": "",
        "radial_arg": "\n                        ",
        "full_radial": "",
        "radial_count": "",
        "radial_grid": "",
        "check_radial_projection": "",
        "check_radial_edge": "",
    }
    bias_index = "k == ProjectionDim"
    bias_gradient = ""
    if tiled:
        projection_limit = "projection_count" if with_bias else "radial_count"
        count = "FullRadial + 1" if with_bias else "FullRadial"
        values.update(
            projection_stride="FullRadial",
            dphi_limit=projection_limit,
            dphi_tail=f" && k < {projection_limit}",
            edge_index="Index",
            radial_offset="radial_first + ",
            radial_arg=" int radial_first, ",
            full_radial=f"constexpr int FullRadial = {radial};\n",
            radial_count=f"    const int radial_count = min(Hidden, {count} - radial_first);\n",
            radial_grid="    const int radial_first = blockIdx.y * Hidden;\n",
            check_radial_projection="            if (k >= radial_count) { tile.projection[k][w].set(0.f, 0.f); continue; }\n",
            check_radial_edge="                if (k >= radial_count) { storage.phi[k][row].set(0.f, 0.f); continue; }\n",
        )
        bias_index = "radial_first + k == FullRadial"
        store = """            for (int k = 0; k < Hidden; ++k) if (k < radial_count)
                atomicAdd(out.p + Index(radial_first + k) * WeightDim + projection_base + w, dp_by_k[panel][k]);"""
        if with_bias:
            values["radial_count"] += "    const int projection_count = min(Hidden, FullRadial - radial_first);\n"
            store = """            for (int k = 0; k < Hidden; ++k) if (k < radial_count) {
                if (radial_first + k == FullRadial)
                    atomicAdd(out.bias + projection_base + w, dp_by_k[panel][k]);
                else
                    atomicAdd(out.p + Index(radial_first + k) * WeightDim + projection_base + w, dp_by_k[panel][k]);
            }"""
    else:
        store = f"""            for (int k = 0; k < {projection_dim}; ++k)
                atomicAdd(out.p + Index(k) * WeightDim + projection_base + w, dp_by_k[panel][k]);"""
        if with_bias:
            bias_gradient = "        atomicAdd(out.bias + projection_base + w, dp_by_k[panel][ProjectionDim]);\n"

    bias_projection = f"""            if ({bias_index}) {{
                const Index b = projection_base + w;
                tile.projection[k][w].set(__ldg(in.bias + b), in.rbias ? __ldg(in.rbias + b) : 0.f);
                continue;
            }}
""" if with_bias else ""
    bias_radial = f"""                if ({bias_index}) {{
                    storage.phi[k][row].set(1.f, 0.f);
                    continue;
                }}
""" if with_bias else ""
    values.update(
        store_projection=store,
        store_bias_gradient=bias_gradient,
        load_bias_projection=bias_projection,
        load_bias_radial=bias_radial,
        bias_constants=f"constexpr int ProjectionDim = {radial};\n" if with_bias and not tiled else "",
        bias_inputs="    const float *bias, *rbias;\n" if with_bias else "",
        bias_outputs="    float* bias;\n" if with_bias else "",
    )
    return values


def bounded_launch_layout(specs, hidden, columns, components, edge_components, input_components, path_storage,
                          compact_projection, device, *, first_order=False):
    plane_bytes = 4 if compact_projection else 8
    edge_bytes = 4 if first_order else 8
    moment_components = components if first_order else 2 * components
    pair_bytes = (
        plane_bytes * hidden * (columns + 1 + moment_components) + edge_bytes * 32 * components
        + 4 * input_components * 33 + 4 * 32 * edge_components
    )
    shared_bytes = 4 * columns * components + edge_bytes * hidden * 33
    reserve = device.shared_memory_per_multiprocessor - device.shared_memory_per_block_optin
    shared_limit = device.shared_memory_per_block - (2 * reserve if columns <= 32 else 0)
    warps = next(w for w in (4, 2, 1) if w * pair_bytes + shared_bytes <= shared_limit)
    if not path_storage:
        return warps, 0

    def path_bytes(spec, w):
        d1, d2, d3, columns = (spec[k] for k in ("d1", "d2", "d3", "out_channels"))
        pair = plane_bytes * hidden * (columns + 1 + d3) + edge_bytes * 32 * d3 + 4 * 32 * d2
        gradients = (columns * d3 + 1) // 2 * 8
        dx = (w * d1 * 33 + 1) // 2 * 8
        return w * pair + gradients + edge_bytes * hidden * 33 + dx

    # Leave room for two CTAs and their driver-reserved space.
    path_budget = min(device.shared_memory_per_block_optin, device.shared_memory_per_multiprocessor // 2 - 2 * reserve)
    for w in (4, 2):
        if w <= warps:
            break
        size = max(path_bytes(spec, w) for spec in specs)
        if size <= path_budget:
            return w, size
    return warps, 0


def bounded_receiver_adjoint_parameters(pack_grad_out, *, first_order=False):
    storage = "    EdgeValue phi[Hidden][EdgeRows + 1];\n"
    if first_order:
        return dict(phi_storage=storage, dgrad_pack="", dgrad_save="",
                    dgrad_reduce_one="", dgrad_reduce_all="            __syncthreads();\n")
    one_panel = """                __syncthreads();
                for (int i = tid; i < panel_columns * D3; i += Threads) {
                    const int column = i / D3, m = i % D3;
                    float hg = 0.f;
                    for (int pair = 0; pair < pairs; ++pair)
                        hg += storage.pairs[pair].angular[column][m].first();
                    atomicAdd(out.g + base_g + first_w * D3 + i, hg);
                }
                __syncthreads();
"""
    if not pack_grad_out:
        return {
            "phi_storage": storage,
            "dgrad_pack": "",
            "dgrad_save": """                    {
                        #pragma unroll
                        for (int m = 0; m < D3; ++m)
                            tile.angular[lane][m].value.x = hg[m];
                    }
""",
            "dgrad_reduce_one": one_panel,
            "dgrad_reduce_all": "",
        }
    return {
        "phi_storage": """    union {
        EdgeValue phi[Hidden][EdgeRows + 1];
        float receiver_adjoint[2 * Hidden * (EdgeRows + 1)];
    };
""",
        "dgrad_pack": """    // Both edge scratch buffers are dead before publishing the receiver adjoint.
    constexpr bool PackGradOut = Panels > 1 &&
        (Panels - 2) * Warps * 32 * D3 <= 2 * Hidden * (EdgeRows + 1);
""",
        "dgrad_save": """                    #pragma unroll
                    for (int m = 0; m < D3; ++m) {
                        if constexpr (PackGradOut) {
                            if (panel == 0)
                                tile.angular[lane][m].value.x = hg[m];
                            else if (panel == 1)
                                tile.angular[lane][m].value.y = hg[m];
                            else
                                storage.receiver_adjoint[((panel - 2) * Warps + warp) * 32 * D3 + lane * D3 + m] = hg[m];
                        } else {
                            tile.angular[lane][m].value.x = hg[m];
                        }
                    }
""",
        "dgrad_reduce_one": (
            "                if constexpr (!PackGradOut) {\n"
            + indent(one_panel, "    ")
            + "                }\n"
        ),
        "dgrad_reduce_all": """            if constexpr (PackGradOut) {
                __syncthreads();
                for (int i = tid; i < W * D3; i += Threads) {
                    const int panel = i / (32 * D3), column = i / D3 % 32, m = i % D3;
                    float hg = 0.f;
                    for (int pair = 0; pair < pairs; ++pair) {
                        if (panel < 2) {
                            const auto contribution = storage.pairs[pair].angular[column][m];
                            hg += panel == 0 ? contribution.first() : contribution.second();
                        } else {
                            hg += storage.receiver_adjoint[((panel - 2) * Warps + pair) * 32 * D3 + column * D3 + m];
                        }
                    }
                    atomicAdd(out.g + base_g + i, hg);
                }
                __syncthreads();
            }
""",
    }


def make_bounded_moment_source(
    op, radial, specs, *, shard_receivers, with_bias=False, path_storage=False, radial_tile=None,
    pack_grad_out=False, need_projection=True, projection_direction=True, feature_directions=True,
    compact_projection=False, cooperative=False, resident_blocks=3, first_order=False, device,
):
    tiled = radial_tile is not None
    hidden = radial_tile if tiled else radial + int(with_bias)
    components = max(spec["d3"] for spec in specs)
    edge_components = max(spec["d2"] for spec in specs)
    input_components = max(spec["d1"] for spec in specs)
    columns = (max(s["out_channels"] for s in specs) + 31) // 32 * 32
    warps, shared = bounded_launch_layout(
        specs, hidden, columns, components, edge_components, input_components, path_storage,
        compact_projection, device, first_order=first_order,
    )
    tiles = [f"    {{{path}, {u}, {v}}}" for path, spec in enumerate(specs)
             for v in range(spec["edge_channels"])
             for u in range(0, spec["in_channels"], warps)]
    radial_tiles = (radial + with_bias + radial_tile - 1) // radial_tile if tiled else None
    opt_in = shared > device.shared_memory_per_block
    launch = moment_launch(
        sharded=shard_receivers, with_bias=with_bias, radial_tiles=radial_tiles, shared=shared, opt_in=opt_in,
        receiver_groups=True,
    )
    min_blocks = "2" if opt_in else f"CompactProjection ? 5 : {resident_blocks}"

    storage = bounded_storage_parameters(bool(shared))
    radial_config = bounded_radial_parameters(radial, with_bias, tiled)
    adjoint = bounded_receiver_adjoint_parameters(pack_grad_out, first_order=first_order)
    cases = "\n".join(
        bounded_moment_case(i, spec, path_storage=bool(shared), tiled=tiled, first_order=first_order)
        for i, spec in enumerate(specs)
    )
    header = moment_header(
        op.meta, hidden, hidden - with_bias if tiled else radial, tiles, components, edge_components,
        warps, 2 if cooperative else None, columns=columns, input_components=input_components, radial_config=radial_config,
        need_projection=need_projection, projection_direction=projection_direction, feature_directions=feature_directions,
        compact_projection=compact_projection, cooperative=cooperative,
    )
    header += f"constexpr bool FirstOrder = {str(first_order).lower()};\n\n"
    moments = bounded_receiver_moments(storage, radial_config, adjoint, first_order=first_order)
    if cooperative:
        return header + moments + cooperative_moment_launch(cases)
    if shard_receivers:
        header = "#define SHARD_RECEIVERS\n" + header
    return (
        header
        + moments
        + bounded_moment_entry(cases, min_blocks, storage["shared_decl"], radial_config["radial_grid"])
        + launch
    )


def run(op, x, y, phi, projection, grad_out, rx, ry, rphi, rprojection, graph, *,
        needs=(True, True, True, True, True), bias=None, rbias=None):
    values = (x, y, phi, projection, grad_out)
    directions = (rx, ry, rphi, rprojection)
    specs = op.meta["generated_specs"]
    radial = phi.shape[1]
    with_bias = bias is not None
    columns, components = receiver_moment_dimensions(op)
    wide_output = columns > RECEIVER_EDGE_TILE
    wide_radial = (
        RECEIVER_EDGE_TILE <= radial
        and radial + with_bias <= 65535 * RECEIVER_RADIAL_TILE
        and phi.shape[0] >= RECEIVER_RADIAL_TILE * x.shape[0]
        and wide_output
    )
    wide = wide_radial or (
        radial + with_bias <= 20 and phi.shape[0] >= 8 * x.shape[0] and wide_output
    )
    narrow_angular = (
        RECEIVER_RADIAL_TILE // 2 <= radial <= RECEIVER_RADIAL_TILE
        and phi.shape[0] >= RECEIVER_RADIAL_TILE * x.shape[0]
        and 0 < columns <= RECEIVER_RADIAL_TILE
        and 7 < components <= RECEIVER_RADIAL_TILE
    )
    frozen_projection = (
        not with_bias and (wide or narrow_angular) and radial <= RECEIVER_EDGE_TILE
        and rprojection is None and tuple(needs) == (True, True, True, False, True)
    )
    required = (*values, *(directions[:3] if frozen_projection else directions))
    max_columns = 128 if wide else RECEIVER_EDGE_TILE
    max_components = RECEIVER_RADIAL_TILE if narrow_angular else 7
    narrow = short_moments = False
    if not with_bias and 0 < radial <= RECEIVER_EDGE_TILE and phi.shape[0] >= 4 * x.shape[0]:
        narrow = bool(specs) and all(s["out_channels"] < RECEIVER_RADIAL_TILE for s in specs)
        # Narrow projections underfill the edge GEMM. For wider projections,
        # use receiver moments when the radial panel is mostly occupied and
        # the graph falls below the regular receiver schedule's degree threshold.
        radial_lanes = max(4, 1 << (radial - 1).bit_length())
        short_moments = narrow or (
            4 * radial >= 3 * radial_lanes
            and phi.shape[0] < receiver_min_neighbors(radial) * x.shape[0]
        )
    if not (
        (tuple(needs) == (True,) * 5 or frozen_projection)
        and x.is_cuda and x.shape[0] > 0 and phi.shape[0] > 0
        and (8 <= radial or (short_moments and narrow))
        and (radial <= RECEIVER_EDGE_TILE - with_bias or wide_radial)
        and op.index_bits == 32 and graph.src.dtype == graph.dst_rowptr.dtype == torch.int32
        and graph.src.device == graph.dst_rowptr.device == x.device
        and graph.src.is_contiguous() and graph.dst_rowptr.is_contiguous()
        and all(t is not None and t.dtype == torch.float32 and t.device == x.device
                and t.is_contiguous() and t.numel() < 2**31 for t in required)
        and specs and all(max(s["d1"], s["d2"], s["d3"]) <= max_components
                          and 1 <= s["out_channels"] <= max_columns for s in specs)
        and (wide or with_bias or short_moments or any(max(s["d1"], s["d2"], s["d3"]) > 3 for s in specs))
    ):
        return run_receiver_projection(op, *values, *directions, graph, needs=needs,
                                       bias=bias, rbias=rbias)
    result = run_bounded_moments(
        op, values, directions, graph, bias=bias, rbias=rbias, wide=wide, wide_radial=wide_radial,
        projection_grad=not frozen_projection, shard_receivers=narrow_angular,
    )
    if result is None:
        return run_receiver_projection(op, *values, *directions, graph, needs=needs, bias=bias, rbias=rbias)
    return result


def run_bounded_moments(op, values, directions, graph, *, bias, rbias=None,
                        first_order=False, wide=False, wide_radial=False, projection_grad=True, shard_receivers=False):
    x, _, phi, _, _ = values
    with_bias = bias is not None
    radial = phi.shape[1]
    specs = op.meta["generated_specs"]
    mixed = any(s["edge_channels"] > 1 for s in specs)
    shards = ()
    node_tasks = x.shape[0]
    if first_order or mixed or with_bias or wide or shard_receivers:
        node_order, split_nodes, split_shift = forward_shards(graph, phi.shape[0], x.shape[0])
        if node_order is not None:
            if not first_order:
                split_shift = min(split_shift, 2)
            shards = (node_order, split_nodes, split_shift)
            node_tasks += split_nodes * ((1 << split_shift) - 1)
    # The wide receiver GEMM already reuses a full projection panel on
    # regular graphs with enough independent receiver tiles.
    if (first_order and projection_grad and wide and not shards and radial <= RECEIVER_RADIAL_TILE
            and node_tasks >= 4 * get_device_properties(x.device).multi_processor_count
            and all(spec["edge_channels"] == 1 and spec["out_channels"] >= 2 * RECEIVER_EDGE_TILE
                    and max(spec["d1"], spec["d2"], spec["d3"]) <= 7 for spec in specs)):
        return None
    extensions = getattr(op, "weight_double_backward_extensions", None)
    if extensions is None:
        extensions = op.weight_double_backward_extensions = {}
    key = (
        "bounded_moments", radial, wide, wide_radial, bool(shards), with_bias, x.device,
        first_order, projection_grad,
    )
    entry = extensions.get(key)
    if entry is None:
        source = make_bounded_moment_source(
            op, radial, weight_specs(op.meta), shard_receivers=bool(shards),
            with_bias=with_bias, path_storage=wide, radial_tile=RECEIVER_RADIAL_TILE if wide_radial else None,
            pack_grad_out=wide and not first_order, device=get_device_properties(x.device),
            first_order=first_order, feature_directions=not first_order, need_projection=projection_grad,
            projection_direction=not first_order and projection_grad,
            compact_projection=first_order or not projection_grad,
        )
        native = load_cuda_extension(
            "lunatp_uvwconv_weight_first_moments" if first_order else
            "lunatp_uvwconv_weight_double_backward_bounded_moments",
            source, arch=get_cuda_arch(x.device), index_bits=32, use_fast_math=False, minimal_headers=True,
            compact_native=with_bias,
        )
        resident, tiles = native.configure(x)
        entry = extensions[key] = (native, resident, tiles)
    native, resident, tiles = entry
    if not resident:
        return None
    if first_order:
        groups = (4, 8, 12, 16) if ((node_tasks + 3) // 4) * tiles >= resident else (4, 2, 1)
        group = receiver_group_size(node_tasks, tiles, resident, groups)
    elif wide:
        group = 16
    elif mixed or with_bias:
        group = bounded_receiver_group(
            x.shape[0], node_tasks, phi.shape[0], tiles, resident, radial, mixed, with_bias,
        )
    else:
        group = 4
    if ((node_tasks + group - 1) // group) * tiles >= 2**31:
        return None
    inputs = values[:4] if first_order else values
    outputs = tuple(
        torch.empty_like(t, memory_format=torch.contiguous_format) if i != 3 or projection_grad else None
        for i, t in enumerate(inputs)
    )
    grad_outputs = (*outputs, None) if first_order else outputs
    if with_bias:
        dbias = torch.empty_like(bias, memory_format=torch.contiguous_format)
        bias_args = bias, rbias, dbias
        outputs += (dbias,)
    else:
        bias_args = ()
    native.run_moments(*values, *directions, graph.src, graph.dst_rowptr,
                       *grad_outputs, *shards, *bias_args, group)
    return outputs


@lru_cache(maxsize=128)
def receiver_moment_dimensions(op):
    specs = op.meta["generated_specs"]
    columns = max((spec["out_channels"] for spec in specs), default=0)
    components = max((max(spec["d1"], spec["d2"], spec["d3"]) for spec in specs), default=0)
    return columns, components


def run_first_moments(op, x, y, phi, projection, g, graph, bias=None, *, projection_grad=True):
    radial = phi.shape[1]
    hidden = radial + (bias is not None)
    if (op.index_bits != 32 or hidden > RECEIVER_EDGE_TILE or radial < RECEIVER_RADIAL_TILE // 2
            or not x.shape[0] or y.shape[0] < 8 * x.shape[0]
            or graph.src.dtype != torch.int32 or graph.dst_rowptr.dtype != torch.int32):
        return None
    columns, components = receiver_moment_dimensions(op)
    if not 0 < columns <= 4 * RECEIVER_EDGE_TILE or components > RECEIVER_EDGE_TILE // 2:
        return None
    wide = columns > RECEIVER_EDGE_TILE
    # Keep a complete radial panel in shared memory and use degree-balanced
    # receiver groups when the scalar tiles have more projection or CG work.
    affine_angular = bias is not None and components > 3
    narrow_angular = columns <= RECEIVER_EDGE_TILE // 4 and components >= RECEIVER_EDGE_TILE // 4
    short_frozen = not projection_grad and wide and hidden <= RECEIVER_RADIAL_TILE
    if not (narrow_angular or short_frozen
            or projection_grad and (wide or hidden > RECEIVER_RADIAL_TILE or affine_angular)):
        return None
    values = x, y, phi, projection, g
    return run_bounded_moments(
        op, values, (None,) * 4, graph, bias=bias, first_order=True, wide=wide,
        projection_grad=projection_grad,
    )
