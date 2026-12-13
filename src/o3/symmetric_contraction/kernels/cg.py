"""Plan and generate the shared Clebsch–Gordan traversal."""

import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import accumulate, groupby
from string import Template
from typing import NamedTuple

from . import cg_emit
from ..couplings import (
    balanced_associations, cache_first_couplings, compact_right_pairs, orient_pair_families,
    prepare_basis_selection, recouple_terminals, retain_pair_couplings, reuse_primitive_prefixes,
    select_bases, select_reassociated_pair_basis,
)
from .cg_emit import (
    ENTER, ROOT, symmetric_edges, coefficients_by_magnitude, depth_first_lifetimes,
    device_jet_products, factor_common_operand, product_adjoint, product_seeds, projection_constant_bytes,
    weight_projection_kernel,
)
from .segmented import (
    TARGET_WARPS, TERMS_PER_SLICE, balanced_cuts, channel_tile_work, split_static_pairs, staged_second_geometry,
)
from .utils import (
    CACHE_ACCESS_COST, CGPreparation, CUDA_COMPONENT, CUDA_STREAM_EVENT, REVERSE_STATIC_WORK_LIMIT, SHARED_RESERVE, array,
    cg_block_rows, cg_path_limits, cg_rows, component_layout, cuda_sm_query, cuda_store, cuda_stream_events,
    local_components, reachable_cg_spines, shared_memory_budget,
)


REGISTER_GROUP_WORK = 360
PROJECTED_VALUE_GROUP_WORK = 1024
PROJECTED_REVERSE_GROUP_WORK = 2 * PROJECTED_VALUE_GROUP_WORK
PAIR_WORKSPACE_COUNT = 2


@dataclass(frozen=True)
class _CGLayout:
    source: str
    partitions: float
    static_scope: bool
    register_waves: bool
    staged_primals: bool
    pair_bytes_per_atom: int


def plan_contraction(meta, order, preparation):
    dag = meta["cg_dag"]
    nodes = dag["nodes"]
    if any(node["kind"] != "input" and nodes[node["right_id"]]["kind"] != "input" for node in nodes):
        return None
    limits = cg_path_limits(meta)
    graph, factors = preparation.factored
    recoupled = preparation.recouple(limits)
    if order == 3:
        from .triple_backward import plan_register_windows

        layout = plan_register_windows(meta, preparation, graph, factors, limits, recoupled)
        if layout is not None:
            return layout
    terminal_degree = max((root["degree"] for root in dag["roots"]), default=0)
    widths = (*meta["input_channels"], *meta["output_channels"])
    register_words = min(255, meta.get("regs_per_multiprocessor", 65536) // 256)
    retained_words = 2 * (meta["input_dim"] + len(meta["output_offsets"]))
    if (recoupled is None and order >= 3 and order == terminal_degree
            and meta["use_reduced_cg"] and meta.get("element_size", 4) == 4
            and all(width == meta["channels"] for width in widths)
            and 4 * retained_words > register_words):
        recoupled = preparation.recouple(limits, minimum_degree=terminal_degree, work_budget=85)
        if recoupled is not None:
            meta = dict(meta, compact_terminal_pairs=True)
    if recoupled is not None:
        input_components = meta["input_dim"]
        if order == 3 and meta["use_reduced_cg"]:
            rotated = reuse_primitive_prefixes(
                graph, limits, meta.get("warp_size", 32), meta.get("source_dtype", "float64"), tail_only=True,
            )
            if rotated is not graph:
                rotated_plan = recouple_terminals(rotated, factors, limits, input_components)
                if rotated_plan is not None:
                    graph, recoupled = rotated, rotated_plan
        associate = partial(balanced_associations, recoupled, graph, factors, limits, input_components,
                            paired_prefix=False, paired_chains=True, minimum_degree=3 if order == 3 else 4)
        initial_plan, initial_options = associate(budget=4, diverse=False)
        sample = partial(prepare_basis_selection, original=graph, factors=factors, limits=limits,
                         input_components=input_components, cost_cap=64, account_alternative_uses=True)
        initial_basis, release_initial = sample(initial_plan, alternatives=initial_options)

        def plan_basis(select, cost_power):
            return prepare_basis(select((cost_power,))[0])

        def prepare_basis(selected):
            chosen_graph, chosen_factors, chosen_limits, chosen_weights = selected[:4]
            chosen_graph, pairs = compact_right_pairs(chosen_graph, selected.pairs, input_components)
            chosen_graph, pairs = cache_first_couplings(
                chosen_graph, pairs, input_components, meta["input_channels"], add_missing=True
            )
            chosen_graph, pairs = pack_reusable_prefixes(
                chosen_graph, pairs, chosen_limits, meta["input_channels"], input_components
            )
            chosen_graph, chosen_weights = orient_pair_families(
                chosen_graph, chosen_weights, chosen_limits, input_components, explore=True
            )
            return chosen_graph, chosen_factors, chosen_limits, chosen_weights, pairs

        def basis_work(candidate):
            structure, scalar, channels, weights, pairs = candidate
            schedule = depth_first_plan(meta, channels, structure, scalar, weights, 384)
            if schedule is None:
                return float("inf")
            visits, support, _, _ = schedule
            staged = sum(len(pair.block["coefficients"]) * pair.limit for pair in pairs)
            return staged + sum(visits_at_width * width for visits_at_width, width in zip(visits, support, strict=True))

        plan = plan_basis(initial_basis, 1.5)
        if not any(pair.left >= input_components for pair in plan[-1]):
            alternative = plan_basis(initial_basis, 2.25)
            release_initial()
            if (not any(pair.left >= input_components for pair in alternative[-1])
                    and basis_work(alternative) < basis_work(plan)):
                plan = alternative
            return emit_cg_layout(meta, *plan, order=order)

        expanded, choices = associate(budget=8, diverse=True)
        expanded_basis, release_expanded = sample(expanded, alternatives=choices)

        uniform_channels = len(set((*meta["input_channels"], *meta["output_channels"]))) == 1

        def improves(new, old):
            if uniform_channels:
                return all(a < b for a, b in zip(new, old, strict=True))
            # On partial channel tiles, productive arithmetic and staged loads
            # can offset one another. Each staged value is written and read once.
            return sum(new) + new[2] < sum(old) + old[2]

        def select_layout(preferred, alternative, incumbent=None):
            score = contraction_work(meta, preferred)
            alt_score = contraction_work(meta, alternative)
            try_alternative = improves(alt_score, score)
            if incumbent is not None and not (improves(score, incumbent)
                    or (try_alternative and improves(alt_score, incumbent))):
                return preferred, score, None
            layout = emit_cg_layout(meta, *preferred, order=order)
            if try_alternative:
                candidate = emit_cg_layout(meta, *alternative, order=order)
                if candidate is not None and (layout is None or candidate.partitions >= layout.partitions):
                    return alternative, alt_score, candidate
            return preferred, score, layout

        plan, score, layout = select_layout(plan, plan_basis(expanded_basis, 1.5))
        paired_inputs = any(pair.left >= input_components and pair.right >= input_components for pair in plan[-1])
        full_tiles = meta["channels"] % 32 == 0 and all(pair.limit == meta["channels"] for pair in plan[-1])
        if plan[-1] and (not uniform_channels or (paired_inputs and full_tiles)):
            stronger, stronger_score, candidate = select_layout(
                plan_basis(initial_basis, 2.25), plan_basis(expanded_basis, 2.25), score
            )
            if (candidate is not None and (layout is None or candidate.partitions >= layout.partitions)
                    and improves(stronger_score, score)):
                plan, score, layout = stronger, stronger_score, candidate
        release_expanded()
        if not meta["use_reduced_cg"]:
            release_initial()
            return layout
        final_basis = plan_basis(initial_basis, 4.0) if order == 3 else None
        release_initial()

        def pair_tiles(candidate):
            return sum((pair.limit + 31) // 32 for pair in candidate[-1])

        has_five_leaves = any(root["degree"] - len(factors[root["selected_basis_id"]][0]) == 5
                              for root in graph["roots"])
        prefix_options = ((4, False, initial_options), (8, True, choices)) if has_five_leaves else ()
        for budget, diverse, previous in prefix_options:
            balanced, options = associate(budget=budget, diverse=diverse, paired_prefix=True)
            if options == previous:
                continue
            selections = select_bases(balanced, graph, factors, limits, input_components,
                                      cost_powers=(1.5, 2.25), cost_cap=64, alternatives=options,
                                      account_alternative_uses=True)
            for selected in selections:
                alternative = prepare_basis(selected)
                if pair_tiles(alternative) > pair_tiles(plan):
                    continue
                alt_score = contraction_work(meta, alternative)
                if not improves(alt_score, score):
                    continue
                candidate = emit_cg_layout(meta, *alternative, order=order)
                if candidate is not None:
                    plan, score, layout = alternative, alt_score, candidate
        if final_basis is not None:
            proposed = contraction_work(meta, final_basis)
            if (pair_tiles(final_basis) <= pair_tiles(plan)
                    and all(a <= b for a, b in zip(proposed, score, strict=True))
                    and 8 * sum(proposed) <= 7 * sum(score)):
                candidate = emit_cg_layout(meta, *final_basis, order=order)
                if candidate is not None:
                    layout = candidate
        return layout
    return emit_cg_layout(meta, graph, factors, limits, None, (), order=order)


def make_cg_source(meta, order, preparation, *, select_source=None):
    """Build the shared CG traversal and offer its layout to the stage selector."""
    layout = None
    tried_cg = False
    if select_source is not None:
        has_dag = "cg_dag" in meta
        work = (1 << (order - 1)) * meta["num_paths"] * meta["input_dim"] if has_dag else 0
        tried_cg = has_dag and meta.get("use_reduced_cg") and not 8192 < work <= REVERSE_STATIC_WORK_LIMIT
        if tried_cg:
            layout = plan_contraction(meta, order, preparation)
        preferred = layout is not None and (
            work > REVERSE_STATIC_WORK_LIMIT or layout.static_scope or layout.register_waves
        )
        source = select_source(layout if preferred else None)
        if source is not None:
            return source

    if "cg_dag" not in meta:
        meta = dict(meta, cg_dag=preparation.graph)
    if not tried_cg:
        layout = plan_contraction(meta, order, preparation)
    if layout is None:
        graph, factors = preparation.factored
        args = meta, graph, factors, cg_path_limits(meta), None, ()
        layout = emit_cg_layout(*args, order=order, shared_memory_limit=meta.get("shared_memory_per_block_optin"))
        if layout is None:
            layout = emit_cg_layout(*args, order=order, global_workspace=True)
    if layout is None:
        raise RuntimeError("No shared CG layout fits the device limits")
    return layout.source


def make_original_weight_source(preparation, order):
    meta = preparation.meta
    element_size = meta["element_size"]
    words_per_element = element_size // 4
    if meta.get("cg_dag") is not None:
        if len(preparation.graph["roots"]) > REGISTER_GROUP_WORK:
            return None
    elif "binary" not in meta and not 0 < len(meta.get("terms", ())) <= REGISTER_GROUP_WORK:
        return None
    graph = preparation.graph
    widths = (*meta["input_channels"], *meta["output_channels"])
    full_width = all(width == meta["channels"] for width in widths)
    projected_layout = (order == 0 and words_per_element == 1) or (order == 2 and full_width)
    compact_basis = 2 * len(graph["roots"]) <= meta["num_paths"]
    forward_register_windows = order == 0 and full_width and meta["num_elements"] * element_size <= 16
    resident_warps = 16 if forward_register_windows else 8
    spill_weights = materialize_original_weights(meta, graph["weight_members"], order, resident_warps=resident_warps)
    if order == 1 and words_per_element == 1 and full_width and compact_basis:
        registers = meta.get("regs_per_multiprocessor", 64 * 1024)
        input_work = 2 * meta["input_dim"] + len(meta["output_offsets"]) + meta["num_elements"]
        live_words = (input_work + meta["num_paths"]) * words_per_element + 32
        if live_words * (16 * 32) > registers:
            prepared = CGPreparation(dict(meta, cg_dag=graph, element_size=element_size))
            source = prepared.segmented("backward", recouple_cubic=True, retain_features=False)
            if source is not None:
                return source
    private_reverse = order == 2 and materialize_original_weights(meta, graph["weight_members"], order, resident_warps=16)
    if projected_layout and compact_basis and (spill_weights or private_reverse):
        # The compact second derivative uses complete channel tiles. Shorter
        # supports keep the direct walk so inactive paths do not occupy a window.
        stage = "forward" if order == 0 else "double_backward"
        projected = CGPreparation(dict(meta, cg_dag=graph, element_size=element_size,
                                       forward_register_windows=forward_register_windows))
        if order == 2:
            geometry = staged_second_geometry(projected.meta, len(graph["roots"]) * meta["channels"])
            if geometry is not None:
                source = projected.segmented(stage, allow_recoupling=False, staged_geometry=geometry)
                if source is not None:
                    return source
        if private_reverse:
            source = projected.segmented(stage, allow_recoupling=False, register_second=True)
            if source is not None:
                return source
        if spill_weights:
            if order == 2:
                source = projected.segmented(stage, allow_recoupling=False, resident_second=True)
                if source is not None:
                    return source
            for threads in (64, 32) if order == 0 else (32,):
                source = projected.segmented(stage, allow_recoupling=False, requested_threads=threads,
                                             grouped_geometry=order == 0)
                if source is not None:
                    return source
    layout = dict(meta, cg_dag=graph, element_size=element_size, raw_register_weights=True)
    factored, factors = preparation.factored
    limits = cg_path_limits(layout)
    if order == 3:
        stride = meta["channels"]
        regular = (element_size == 4 and full_width and compact_basis
                   and all(width == stride for width in meta["path_channels"])
                   and all(offset == path * stride for path, offset in enumerate(meta["path_offsets"])))
        # Keep a static projected walk only while its private planes leave
        # register room for sixteen resident warps.
        registers = meta.get("regs_per_multiprocessor", 64 * 1024)
        planes = 5 * meta["input_dim"] + 3 * len(meta["output_offsets"]) + 2 * meta["num_elements"]
        short_projected = regular and (planes + 32) * (16 * 32) <= registers
        if spill_weights or short_projected:
            projected = dict(layout, raw_register_weights=False, projected_weight_windows=True)
            result = emit_cg_layout(projected, factored, factors, limits, None, (), order=order)
            if result is not None:
                source = result.source
                if "constexpr int BAND_LEVELS =" in source:
                    return source
                if (short_projected and "constexpr int HAS_PROJECTION = 1;" in source
                        and result.static_scope):
                    return cg_emit.overwrite_projected_weight_gradients(source)
    result = emit_cg_layout(layout, factored, factors, limits, None, (), order=order)
    if result is None:
        return None
    source = result.source
    if order == 1 and full_width and words_per_element > 1 and isinstance(source, str):
        if "constexpr int HAS_PROJECTION = 1;" in source:
            stride = meta["channels"]
            rows = graph["weight_members"]
            contiguous = (all(width == stride for width in (*limits.values(), *meta["path_channels"]))
                          and all(offset == path * stride for path, offset in enumerate(meta["path_offsets"])))
            if contiguous and projection_constant_bytes(meta, rows) <= 48 * 1024:
                source = cg_emit.use_regular_weight_projection(source, first_reverse=True)
        source = cg_emit.shard_direct_weight_grid(source, meta.get("l2_cache_bytes", 0))
        source = cg_emit.fold_split_input_adjoints(source)
    return source


def materialize_original_weights(meta, projection, order, *, resident_warps=8):
    paths = {path for members in projection for path, _ in members}
    element_size = meta.get("element_size", 4)
    # The first-reverse inline walk keeps the primal and its adjoint together.
    regular_first = (order == 1 and element_size > 4 and not meta.get("use_reduced_cg", False)
                     and all(width == meta["channels"] for width in (*meta["input_channels"], *meta["output_channels"])))
    fields = 2 if order >= 2 or regular_first else 1
    words = len(paths) * fields * element_size // 4
    words_per_warp_lane = meta.get("regs_per_multiprocessor", 64 * 1024) // (resident_warps * 32)
    cache_share = meta.get("l2_cache_bytes", 0) // 32
    bytes_saved = (len(paths) - len(projection)) * meta["num_elements"] * meta["channels"] * element_size
    cache_pressure = regular_first and 0 < cache_share < bytes_saved
    return cache_pressure or words > min(255, words_per_warp_lane) - 32


ROOT_MIX_HEADER = """template<bool UnitAttribute = false>
__device__ __forceinline__ RootMix root_mix(Workspace ws, Parameters params, Root root, Index atom, int channel) {
"""
ROOT_MIX_BASE = "    const auto base = mix_weights<UnitAttribute>(params, atom, root.weight + channel);\n"
WARP_VALUE_ATTRS = Template("""    if constexpr (!REVERSE && NUM_ELEMENTS <= CHANNEL_TILE) {
        const Element attribute = atom < atoms && lane < NUM_ELEMENTS
            ? params.a[atom * NUM_ELEMENTS + lane] : Element(0);
        const unsigned warp_live = __ballot_sync(0xffffffffu, attribute != Element(0));
        const int tile_start = (threadIdx.x & 31) - lane;
        const unsigned live = (warp_live >> tile_start) & (0xffffffffu >> (32 - CHANNEL_TILE));
        const int first = __ffs(live) - 1;
        const Element mixed = __shfl_sync(0xffffffffu, attribute, max(0, first), CHANNEL_TILE);
        if (__popc(live) == 1) {
            params.active_element = first;
            params.active_value = mixed;
        }${cache_attrs}
    } else
""")

LANE_ATTRIBUTE_SCAN = """        int active = -1;
        Element value = 0;
        #pragma unroll$unroll
        for (int e = 0; e < NUM_ELEMENTS; ++e) {
            const Element a = params.a[atom * NUM_ELEMENTS + e];
            if (a != 0) {
                if (active < 0) {
                    active = e;
                    value = a;
                } else {
                    active = -1;
                    break;
                }
            }
        }
        params.active_element = active;
        params.active_value = value;
"""

TILE_ATTRIBUTE_SCAN = """        const int tile_start = (threadIdx.x & 31) - lane;
        const unsigned tile_mask = (0xffffffffu >> (32 - CHANNEL_TILE)) << tile_start;
        const Element* attributes = params.a + atom * NUM_ELEMENTS;
        int active = -1;
        Element value = 0;
        #pragma unroll 1
        for (int first = 0; first < NUM_ELEMENTS; first += CHANNEL_TILE) {
            const int e = first + lane;
            const Element a = e < NUM_ELEMENTS ? attributes[e] : Element(0);
            const unsigned live = __ballot_sync(tile_mask, a != Element(0));
            if (live == 0) continue;
            if (active >= 0 || (live & (live - 1))) {
                active = -1;
                break;
            }
            const int source = __ffs(live) - 1 - tile_start;
            active = first + source;
            value = __shfl_sync(tile_mask, a, source, CHANNEL_TILE);
        }
        params.active_element = active;
        params.active_value = value;
"""


FORWARD_WEIGHT_MIX = r"""template<bool UnitAttribute>
__device__ __forceinline__ Jet mix_forward_weights(Parameters params, Index weight) {
    if (UnitAttribute || params.active_element >= 0) {
        const auto* row = params.w + params.active_element * Index(WEIGHT_SIZE);
        const Element value = __ldg(row + weight);
        return {UnitAttribute ? value : value * params.active_value, 0, 0, 0};
    }
    Element value = 0;
    #pragma unroll
    for (int e = 0; e < NUM_ELEMENTS; ++e) {
        const Element a = params.active_attrs[e];
        const Element w = __ldg(params.w + e * Index(WEIGHT_SIZE) + weight);
        value = fma(a, a == 0 ? Element(0) : w, value);
    }
    return {value, 0, 0, 0};
}

"""

LINEAR_PAIR_OWNER = """    const Index stride = atoms * CHANNELS;
    const Index linear = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= stride) return;
    const Index atom = linear / CHANNELS;
    const int channel = linear % CHANNELS;
    const PairOwner owner{atom, channel, linear};
    const int group = first_group + blockIdx.y;
"""


PACKED_REGISTER_HELPER = """__device__ __forceinline__ Jet read_packed_jet(const PackedJet* packed, PairOwner owner, int component) {
    const auto p = packed[pair_address(owner, component, PAIR_COMPONENTS)];
    return unpack_jet(p);
}

"""

CONTRACT_WALK = """    const int cut = launch.cuts[window] + int(blockIdx.z) - prior;
    for (int group = CUTS[cut]; group < CUTS[cut + 1]; ++group)
        if (channel_begin < LIMITS[group])
            apply_group(group, params, atom, channel, valid && channel < LIMITS[group], jets, input_count, pair_values, pair_partial);
"""


COHORT_READY, COHORT_DONE = cuda_stream_events(
    "start", "finish", "$batch_stream", "worker", condition="parallel", spaces=12,
)
COHORT_FORK = Template("""            const bool parallel = ${batch_guard}PARALLEL_CONTRACT && launch_count > 2;
            const auto worker = parallel ? c10::cuda::getStreamFromPool(false, x.get_device()) : $batch_stream;
""" + COHORT_READY)
COHORT_JOIN = Template(COHORT_DONE)

CHOOSE_COHORT_STREAM = Template("""                const auto execution = parallel && (i & 1) ? worker : $batch_stream;
""")

BATCH_WORKSPACES = """        at::Tensor another_packed, another_partial;
        auto alternate_stream = stream;
"""


BATCH_READY, BATCH_OVERLAP_JOIN = cuda_stream_events(
    "buffers_ready", "alternate_done", "stream", "alternate_stream", condition="overlap_batches",
)
BATCH_OVERLAP_SETUP = """        const bool overlap_batches = another_packed.defined();
        auto* alternate_values = overlap_batches ? reinterpret_cast<PackedJet*>(another_packed.data_ptr<Element>()) : nullptr;
        auto* alternate_partial = another_partial.defined()
            ? reinterpret_cast<PackedJet*>(another_partial.data_ptr<Element>()) : nullptr;
""" + BATCH_READY


BATCH_OVERLAP_STREAM = """            const bool secondary = overlap_batches && ((first / batch) & 1);
            const auto batch_stream = secondary ? alternate_stream : stream;
            auto* batch_values = secondary ? alternate_values : pair_values;
            auto* batch_partial = secondary ? alternate_partial : pair_partial;
"""


SCALAR_WORKSPACE = """    __device__ __forceinline__ PackedJet* scalar_powers() const {
        return reinterpret_cast<PackedJet*>(storage + (PRIVATE_PLANES ? 0 : workspace_end())) + threadIdx.x;
    }
    __device__ __forceinline__ Jet scalar_power(int degree) const {
        const auto value = scalar_powers()[(degree - 1) * THREADS];
        return unpack_jet(value);
    }
"""

SCALAR_REGISTER_WORKSPACE = """    __device__ __forceinline__ Jet scalar_power(int degree) const {
        const auto base = input(CACHED_SCALAR_INPUT);
        auto value = base;
        for (int i = 1; i < degree; ++i) value = product(value, base);
        return value;
    }
"""

SCALAR_FACTOR = """    if (SCALAR_REPEATS && root.factor_begin < 0) {
        const Jet factor = scale(ws.scalar_power(root.factor_end), root.scale);
        return {base, factor, product(base, factor)};
    }
"""

SCALAR_ADJOINT = """    if (SCALAR_REPEATS && root.factor_begin < 0) {
        const int raw = ~root.factor_begin, degree = root.factor_end;
        const Jet other = scale(ws.scalar_power(degree - 1), root.scale * degree);
        ws.add_input(raw, adjoint_product(factor_seed, other));
        return adjoint_product(seed, m.factor);
    }
"""

SCALAR_INITIALIZE = """    if constexpr (SCALAR_REPEATS > 0) {
            const Jet x = ws.input(CACHED_SCALAR_INPUT);
        Jet value = x;
        #pragma unroll
        for (int p = 0; p < SCALAR_REPEATS; ++p) {
            ws.scalar_powers()[p * THREADS] = pack_jet(value.value, value.r, value.b, value.rb);
            if (p + 1 < SCALAR_REPEATS) value = product(value, x);
        }
    }
"""

BATCHED_PAIR_ALLOCATION = Template("""            constexpr Index nominal_budget = Index(4) << 30;
            const Index device_bytes = at::cuda::getCurrentDeviceProperties()->totalGlobalMem;
            const auto batch_for = [&](Index budget) {
                const Index owners = budget / (unit_cells * sizeof(PackedJet)) * owner_unit;
                return std::min(n, std::max<Index>(1, owners / CHANNELS));
            };
            const auto count_for = [&](Index capacity) { return 1 + (n - 1) / capacity; };
            const auto balanced = [&](Index count) { return 1 + (n - 1) / count; };
            const auto waves = [](Index count) { return (count + $rounding) / $workspaces; };

            const Index nominal_batch = batch_for(nominal_budget);
            const Index bounded_budget = std::clamp<Index>(device_bytes / 8, nominal_budget, Index(6) << 30);
            const bool overlap_single_batch = nominal_batch == n && $overlap_condition;
            const Index bounded_count = overlap_single_batch ? $workspaces : count_for(batch_for(bounded_budget));
            const Index bounded_batch = (overlap_single_batch || bounded_count < count_for(nominal_batch))
                ? balanced(bounded_count) : nominal_batch;
            if (bounded_count > 1)
                alternate_stream = c10::cuda::getStreamFromPool(false, x.get_device());

            // Failed speculative allocations can occupy a CUDA graph private pool.
            Index available = device_bytes;
            if (alternate_stream != stream && c10::cuda::CUDACachingAllocator::name() == "native") {
                using namespace c10::cuda::CUDACachingAllocator;
                const auto device = x.get_device();
                const Index limit = static_cast<Index>(getMemoryFraction(device) * device_bytes);
                constexpr auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
                const Index active = getDeviceStats(device).active_bytes[all].current;
                constexpr Index bytes_per_weight = BASIS_WEIGHT_SIZE * sizeof(Element);
                const Index projection = HAS_PROJECTION ? (3 + need_w + need_rw) * bytes_per_weight : 0;
                available = std::max<Index>(0, limit - active - projection);
            }

            const auto workspace_bytes = [&](Index count) {
                return padded_owners(count) / owner_unit * unit_cells * sizeof(PackedJet);
            };

            if (alternate_stream != stream) {
                const Index budget = std::min(device_bytes / 5, available / 2);
                const Index wide_count = $workspaces * waves(count_for(batch_for(budget)));
                const Index wide_batch = balanced(wide_count);
                if (waves(wide_count) < waves(bounded_count) && workspace_bytes(wide_batch) <= available / 2) {
                    try {
                        at::Tensor values, gradients, other_values, other_gradients;
                        allocate(wide_batch, values, gradients);
                        allocate(wide_batch, other_values, other_gradients);
                        packed = std::move(values);
                        partial = std::move(gradients);
                        another_packed = std::move(other_values);
                        another_partial = std::move(other_gradients);
                        batch = wide_batch;
                    } catch (const c10::OutOfMemoryError&) {
                        // Wider batches need both workspaces to reduce the number of waves.
                    }
                }
            }

            if (!packed.defined()) {
                batch = bounded_batch;
                try {
                    allocate(batch, packed, partial);
                } catch (const c10::OutOfMemoryError&) {
                    if (batch == nominal_batch) throw;
                    batch = nominal_batch;
                    allocate(batch, packed, partial);
                }
                const auto extra = workspace_bytes(batch);
                if (batch < n && alternate_stream != stream && extra <= std::min(device_bytes / 8, available / 2)) {
                    try {
                        allocate(batch, another_packed, another_partial);
                    } catch (const c10::OutOfMemoryError&) {
                        // Keep the already allocated serial workspace.
                    }
                }
            }
""")

DEFAULT_PAIR_ALLOCATION = """            const Index bytes_per_atom = unit_cells * CHANNELS / owner_unit * sizeof(PackedJet);
            batch = std::min(n, std::max<Index>(1, (Index(4) << 30) / bytes_per_atom));
            allocate(batch, packed, partial);
"""


PREFIX_OPERAND = Template("""            if ($condition) {
                const PackedJet* $side = packed + pair_address(owner, shape.$side - INPUT_COMPONENTS, PAIR_COMPONENTS);
                cache[c * 32] = $side[$column * 32];
                continue;
            }
""")

PREFIX_ADJOINT = Template("""                if ($condition) {
$declare_column                    partial[pair_address<true>(owner, $column, PAIR_PARTIALS)] =
                        pack_jet(value.value, value.r, value.b, value.rb);
                    continue;
                }
""")

LEFT_PREFIX_OPERAND = PREFIX_OPERAND.substitute(condition="c < shape.left_size", side="left", column="c")
RIGHT_PREFIX_OPERAND = PREFIX_OPERAND.substitute(
    condition="shape.right >= INPUT_COMPONENTS", side="right", column="(c - shape.left_size)",
)
LEFT_PREFIX_ADJOINT = PREFIX_ADJOINT.substitute(
    condition="c < shape.left_size", declare_column="", column="parent + c",
)
RIGHT_PREFIX_ADJOINT = PREFIX_ADJOINT.substitute(
    condition="shape.right >= INPUT_COMPONENTS", column="column",
    declare_column="                    const int column = CG_RIGHT_PREFIX_ADJOINTS[group_id] + c - shape.left_size;\n",
)


FIXED_OPERAND_DISPATCH = """    if constexpr (HAS_DIRECT_INPUT) {
        const auto node = CG_NODES[member.coupling];
        if (node.left >= 0 && node.right < 0 && !direct.left && direct.right && direct.write_right) {
            if constexpr (HAS_HOT_EDGES) {
                if (!HAS_COLD_EDGES || node.rows >= 0) {
                    combine_right_leaf<true, true, true>(
                        member, root, params, atom, channel, valid, jets, input_count, direct);
                    return;
                }
            }
            if constexpr (HAS_COLD_EDGES)
                combine_right_leaf<false, true, true>(
                    member, root, params, atom, channel, valid, jets, input_count, direct);
            return;
        }
    }
"""


LEAF_INDEX_LAYOUT = """struct LeafCloseTile { int left_first, left_end; };
struct LeafCloseRow { int component, offsets; };
struct LeafCloseEdge { int right; Element coefficient; };
struct LeafSeedEdge { int left, output; Element coefficient; };
"""

LEAF_END = """template<bool RawLeft>
__device__ __forceinline__ void close_right_leaf(
    Workspace ws, LeafMember member, Coupling cg, Root root, OperandView left_input
) {
    const int left_start = RawLeft ? ~cg.left : cg.left;
    for (int first = 0; first < cg.size; first += LEAF_CLOSE_TILE) {
        const int output = root.output + first;
        const auto tile = CG_LEAF_CLOSE_TILES[member.close_tile + first / LEAF_CLOSE_TILE];
        Element sums[LEAF_CLOSE_TILE]{};
        for (int j = tile.left_first; j < tile.left_end; ++j) {
            const auto row = CG_LEAF_CLOSE_LEFT[j];
            const int left = left_start + row.component;
            const Jet left_value = RawLeft ? ws.input(left) : left_input.read(row.component);
            Jet adjoint = RawLeft ? Jet{} : ws.adjoint.read(left);
            #pragma unroll
            for (int c = 0; c < LEAF_CLOSE_TILE; ++c) {
                const int begin = CG_LEAF_CLOSE_ROWS[row.offsets + c];
                const int end = CG_LEAF_CLOSE_ROWS[row.offsets + c + 1];
                if (begin == end) continue;
                const Jet seed = ws.output_seed(output + c);
                for (int i = begin; i < end; ++i) {
                    const auto edge = CG_LEAF_CLOSE_EDGES[i];
                    const Jet value = ws.value.read(member.slot + edge.right);
                    sums[c] = fma(edge.coefficient, product(left_value, value).output_direction(), sums[c]);
                    adjoint = adjoint + adjoint_product(scale(seed, edge.coefficient), value);
                }
            }
            if constexpr (RawLeft) ws.add_input(left, adjoint);
            else ws.adjoint.write(left, adjoint);
        }
        #pragma unroll
        for (int c = 0; c < LEAF_CLOSE_TILE; ++c)
            if (first + c < cg.size) ws.add_output(output + c, sums[c]);
    }
}

"""

LEAF_VALUE_INIT = """            for (int i = 0; i < member.width; ++i)
                ws.value.write(member.slot + i, Jet{});
"""

LEAF_SEED_GATHER = """            for (int c = 0; c < member.width; ++c) {
                const int row = member.seed_rows + c;
                Jet total{};
                for (int i = CG_LEAF_SEED_ROWS[row]; i < CG_LEAF_SEED_ROWS[row + 1]; ++i) {
                    const auto e = CG_LEAF_SEED_EDGES[i];
                    const int left = cg.left < 0 ? cg.left - e.left : cg.left + e.left;
                    const auto left_value = {left_value};
                    const Jet seed = ws.output_seed(root.output + e.output);
                    total = total + adjoint_product(scale(seed, e.coefficient), left_value);
                }
                ws.adjoint.write(member.slot + c, total);
                ws.value.write(member.slot + c, Jet{});
            }
"""

LEAF_CLOSE_TRANSPOSE = """            if (cg.left < 0) close_right_leaf<true>(ws, member, cg, root, left_input);
            else close_right_leaf<false>(ws, member, cg, root, left_input);
"""

LEAF_CLOSE_VALUE = """            const int rows = Constant ? cg.rows : ~cg.rows;
            for (int c = 0; c < cg.size; ++c) {
                Element dg = 0;
                for (int i = CG_ROWS[rows + c]; i < CG_ROWS[rows + c + 1]; ++i) {
                    const auto e = load_edge<Constant>(i);
                    const int left = cg.left < 0 ? cg.left - e.left : cg.left + e.left;
                    const auto value = ws.value.read(member.slot + e.right);
                    const auto left_value = {left_value};
                    dg = fma(e.coefficient, product(left_value, value).output_direction(), dg);
                }
                ws.add_output(root.output + c, dg);
            }
"""


DYNAMIC_WALK = r"""    const Workspace ws(jets, input_count);
    const auto group = CG_GROUPS[index];
    int event = group.pair_begin;
    const PairOwner owner{atom, channel, atom * CHANNELS + channel};
    const int channel_begin = blockIdx.y * CHANNEL_TILE;
    for (int i = group.begin; i < group.end; ++i) {
        const auto step = CG_STEPS[i];
        if (PAIR_COUNT && valid)
            while (event < step.event_end)
                apply_pair_event(ws, CG_PAIR_EVENTS[event++], pairs, pair_partial, owner);
        const auto operation = step.marker & 7u;
        if (RAGGED && (operation == 0 || operation >= 3) && unsigned(channel_begin) >= (step.marker >> 3)) {
            if (operation == 0) i = step.target - 1;
            continue;
        }
        if (operation == 1) {
            seed_root(CG_ROOTS[step.index], ws, params, atom, channel, valid);
        } else if (operation == 3) {
            const auto direct = direct_leaf_operands(pairs, pair_partial, owner, step.index, valid);
            fused_leaf(CG_NODES[step.index], CG_ROOTS[step.target], params, atom, channel, valid, jets, input_count, direct);
        } else if (HAS_LEAF_FAMILIES && operation == 4) {
            const auto member = CG_LEAF_MEMBERS[step.index];
            const auto direct = direct_leaf_operands(pairs, pair_partial, owner, member.coupling, valid);
            right_leaf_family(member, CG_ROOTS[step.target], params, atom, channel, valid, jets, input_count, direct);
        } else if (valid) {
            const auto cg = CG_NODES[step.index];
            if (operation == 0) calculate_coupling(cg, jets, input_count);
            else if constexpr (REVERSE) propagate_coupling(cg, jets, input_count);
        }
    }
    if (PAIR_COUNT && valid)
        while (event < group.pair_end)
            apply_pair_event(ws, CG_PAIR_EVENTS[event++], pairs, pair_partial, owner);"""


GLOBAL_WORKSPACE_SETUP = """    if (threadIdx.x == 0) {
        const Index block = (Index(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        const Index stride = (Index(launch.shared) + 15) / 16 * (16 / sizeof(Element));
        storage = workspace + block * stride;
    }
    __syncthreads();
"""

GLOBAL_WORKSPACE_BATCH = """        Index blocks_per_tile = 0;
        for (int i = 0; i < COHORT_COUNT; ++i)
            blocks_per_tile += Index(COHORTS[i].channel_tiles) * COHORTS[i].max_slices;
        const Index tile_bytes = Index(SHARED_BYTES) * blocks_per_tile;
        const Index workspace_tiles = std::max<Index>(1, (128 * 1024 * 1024) / std::max<Index>(1, tile_bytes));
        batch = std::min(batch, workspace_tiles * (THREADS / CHANNEL_TILE));
"""

GLOBAL_WORKSPACE_ALLOCATION = """                const Index workspace_elements = (Index(launch.shared) + 15) / 16 * (16 / sizeof(Element));
                auto workspace = at::empty({tiles * launch.channel_tiles * launch.slices * workspace_elements}, x.options());
"""

COUPLING_DISPATCH = Template(r"""__device__ $qualifier void $function($parameters) {
    if constexpr (HAS_HOT_EDGES) {
        if (!HAS_COLD_EDGES || cg.rows >= 0) {
            if (cg.left < 0) {
                if (PAIR_COUNT && cg.right < 0) $operation<true, true, true>($arguments);
                else $operation<true, true, false>($arguments);
            }
            else {
                if (PAIR_COUNT && cg.right < 0) $operation<false, true, true>($arguments);
                else $operation<false, true, false>($arguments);
            }
            return;
        }
    }
    if constexpr (HAS_COLD_EDGES) {
        if (cg.left < 0) {
            if (PAIR_COUNT && cg.right < 0) $operation<true, false, true>($arguments);
            else $operation<true, false, false>($arguments);
        }
        else {
            if (PAIR_COUNT && cg.right < 0) $operation<false, false, true>($arguments);
            else $operation<false, false, false>($arguments);
        }
    }
}""")


FUSED_LEAF_DISPATCH = COUPLING_DISPATCH.substitute(
    qualifier="$leaf_qualifier", function="fused_leaf", operation="fused_rows",
    parameters="\n    Coupling cg, Root root, Parameters params, Index atom, int channel, bool valid, "
               "PackedJet* jets, int input_count, DirectOperands direct\n",
    arguments="cg, root, params, atom, channel, valid, jets, input_count, direct",
)


CUDA_SOURCE = Template(r"""
#include <ATen/core/Tensor.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/_foreach_zero.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
$allocator_header#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>

${stream_event}namespace symmetric_cg_third {

using Element = $element_type;
using Index = int64_t;
using TwoFields = std::conditional_t<std::is_same_v<Element, float>, float2, double2>;
using FourFields = std::conditional_t<std::is_same_v<Element, float>, float4, double4>;
$constants
$packed_layout

struct PairOwner {
    Index atom;
    int channel;
    Index linear;
};

template<bool Partial = false>
__device__ __forceinline__ Index pair_address(PairOwner owner, int component, int width) {
    constexpr int rows = Partial ? PARTIAL_TILE_ROWS : VALUE_TILE_ROWS;
    if constexpr (rows > 0) {
        const int band = owner.channel / 32;
        const int base = Partial ? PARTIAL_TILE_BASES[band] : VALUE_TILE_BASES[band];
        return (owner.atom * rows + base + component) * 32 + owner.channel % 32;
    }
    return (owner.linear / 32 * width + component) * 32 + owner.linear % 32;
}

__device__ __forceinline__ bool pair_owner_live(PairOwner owner, Index atoms) {
    if constexpr (VALUE_TILE_ROWS || PARTIAL_TILE_ROWS)
        return owner.atom < atoms && owner.channel < CHANNELS;
    return owner.linear < atoms * CHANNELS;
}

__device__ __forceinline__ bool value_column_live(int channel, int column) {
    if constexpr (VALUE_TILE_ROWS > 0) return column < VALUE_TILE_COLUMNS[channel / 32];
    return true;
}

constexpr bool REVERSE = DERIVATIVE_ORDER > 0;
constexpr bool WRITE_OUTPUT = DERIVATIVE_ORDER != 1;
using BatchIndex = std::conditional_t<NARROW_BATCH, int, Index>;
$component
struct alignas(8) Edge { $edge_index left, right; Element coefficient; };
struct alignas($coupling_alignment) Coupling { $coupling_index value, left, right, size; int rows; };
struct Root { int value, weight, limit, output, size, factor_begin, factor_end; Element scale; };
struct LeafMember { int coupling, slot, width, flags$leaf_columns; };
${leaf_index_layout}struct alignas(16) Step { unsigned marker; int index, target, event_end; };
struct Group { int begin, end, pair_begin, pair_end; };
struct Pair { int offset, left, right, size, rows, limit, left_size, right_size, gradient_rows, user_begin, user_end; };
struct GroupPair { int index, slot, partial$group_pair_limit; };
struct PairGroup { int begin, end, limit; };
struct PairUser { int partial, limit; };
struct DirectOffsets { int left, right, left_adjoint, right_adjoint; };
$metadata
$weight_projection
struct Cohort { int cut, max_slices, slices, channel_tiles, shared, input_begin, input_count; };
static constexpr Cohort COHORTS[] = {
$cohorts
};

$storage_declaration

struct Plane {
    int offset;
    Element* local;
    __device__ __forceinline__ Element& operator[](int i) const {
        if constexpr (PRIVATE_PLANES || PRIVATE_OUTPUT_SEEDS) if (local) return local[offset / THREADS + i];
        return storage[threadIdx.x + offset + i * THREADS];
    }
};

template<int Fields>
struct InputPlane {
    int offset;
    Element* local;
    __device__ __forceinline__ TwoFields read(int i) const {
        if constexpr (PRIVATE_PLANES || PRIVATE_INPUT_ADJOINT) if (local) {
            const int index = offset / THREADS + Fields * i;
            return {local[index], Fields == 1 ? Element(0) : local[index + 1]};
        }
        const int lane = i * THREADS + threadIdx.x;
        if constexpr (Fields == 1) return {storage[offset + lane], 0};
        else return reinterpret_cast<TwoFields*>(storage + offset)[lane];
    }
    __device__ __forceinline__ void write(int i, Element value, Element direction) const {
        if constexpr (PRIVATE_PLANES || PRIVATE_INPUT_ADJOINT) if (local) {
            const int index = offset / THREADS + Fields * i;
            local[index] = value;
            if constexpr (Fields > 1) local[index + 1] = direction;
            return;
        }
        const int lane = i * THREADS + threadIdx.x;
        if constexpr (Fields == 1) storage[offset + lane] = value;
        else reinterpret_cast<TwoFields*>(storage + offset)[lane] = {value, direction};
    }
};

struct Jet {
    Element value, r, b, rb;

    __device__ __forceinline__ Element output_direction() const {
        if constexpr (DERIVATIVE_ORDER == 3) return rb;
        if constexpr (DERIVATIVE_ORDER == 2) return r;
        if constexpr (!REVERSE) return value;
        return 0;
    }
};


using PackedJet = std::conditional_t<DERIVATIVE_ORDER == 3, FourFields,
                                    std::conditional_t<DERIVATIVE_ORDER == 2, TwoFields, Element>>;
constexpr int JET_STORAGE_FIELDS = sizeof(PackedJet) / sizeof(Element);

$packed_loader

template<typename Pack>
__device__ __forceinline__ void store_packed(Pack* ptr, Pack value) {
$packed_store
}

template<typename Pack>
__device__ __forceinline__ Pack pack_fields(Element value, Element r, Element b, Element rb) {
    if constexpr (std::is_same_v<Pack, Element>) {
        return value;
    } else if constexpr (std::is_same_v<Pack, TwoFields>) {
        return {value, r};
    } else {
        return {value, r, b, rb};
    }
}

__device__ __forceinline__ PackedJet pack_jet(Element value, Element r, Element b, Element rb) {
    return pack_fields<PackedJet>(value, r, b, rb);
}

template<typename Pack>
__device__ __forceinline__ Jet unpack_jet(Pack value) {
    if constexpr (std::is_same_v<Pack, Element>) {
        return {value, 0, 0, 0};
    } else if constexpr (std::is_same_v<Pack, TwoFields>) {
        return {value.x, value.y, 0, 0};
    } else {
        return {value.x, value.y, value.z, value.w};
    }
}

__device__ __forceinline__ Jet operator+(Jet a, Jet b) {
    return {a.value + b.value, a.r + b.r, a.b + b.b, a.rb + b.rb};
}

__device__ __forceinline__ Jet product(Jet a, Jet b) {
    if constexpr (DERIVATIVE_ORDER <= 1) return {$product_1_0, 0, 0, 0};
    if constexpr (DERIVATIVE_ORDER == 2)
        return {$product_2_0, $product_2_1, 0, 0};
    return {$product_4_0, $product_4_1, $product_4_2,
            $product_4_3};
}

__device__ __forceinline__ Jet adjoint_product(Jet seed, Jet x) {
    if constexpr (DERIVATIVE_ORDER == 1) return {$adjoint_1_0, 0, 0, 0};
    if constexpr (DERIVATIVE_ORDER == 2)
        return {$adjoint_2_0, $adjoint_2_1, 0, 0};
    return {
        $adjoint_4_0,
        $adjoint_4_1, $adjoint_4_2, $adjoint_4_3
    };
}

template<bool RawOperand>
__device__ __forceinline__ TwoFields add_raw_adjoint(TwoFields old, Jet seed, Jet x) {
    if constexpr (DERIVATIVE_ORDER == 1) return {$accum_1_0, 0};
    if constexpr (DERIVATIVE_ORDER == 2) return {$accum_2_0, 0};
    if constexpr (RawOperand) return {$raw_accum_4_0, $raw_accum_4_1};
    return {$accum_4_0, $accum_4_1};
}

__device__ __forceinline__ Jet add_raw_product(Jet sum, Jet a, Jet b) {
    if constexpr (DERIVATIVE_ORDER <= 1) return {$raw_product_1_0, 0, 0, 0};
    if constexpr (DERIVATIVE_ORDER == 2) return {$raw_product_2_0, $raw_product_2_1, 0, 0};
    return {$raw_product_4_0, $raw_product_4_1, $raw_product_4_2, $raw_product_4_3};
}

__device__ __forceinline__ Jet scale(Jet v, Element c) {
    return {c * v.value, c * v.r, c * v.b, c * v.rb};
}

__device__ __forceinline__ Jet add_product(Jet sum, Jet a, Jet b) {
    if constexpr (DERIVATIVE_ORDER <= 1) return {fma(a.value, b.value, sum.value), 0, 0, 0};
    return $add_product;
}

struct JetPlane {
    PackedJet* base;
    __device__ __forceinline__ PackedJet* address(int component) const {
        return base + (1 + REVERSE) * component;
    }
    __device__ __forceinline__ Jet read(int i) const {
        const PackedJet v = *address(i);
        return unpack_jet(v);
    }
    __device__ __forceinline__ void write(int i, Jet value) const {
        *address(i) = pack_jet(value.value, value.r, value.b, value.rb);
    }
    __device__ __forceinline__ void add(int i, Jet value) const { write(i, read(i) + value); }
};

struct RawFeatures {
    const Element *x, *rx, *bx;
    Element *dx, *drx;
    BatchIndex atom;
    int channel;
    bool valid;
};

struct Workspace {
    InputPlane<RAW_INPUT_FIELDS> x;
    Plane bx;
    InputPlane<RAW_ADJOINT_FIELDS> dx;
    Plane g, bg, dg, da, dra;
    JetPlane value, adjoint;
    __device__ Workspace(PackedJet* jets, int input_count, Element* local = nullptr, Element* raw_grad = nullptr, Element* output_seeds = nullptr)
        : x{0, local}, bx{RAW_INPUT_FIELDS * input_lanes(input_count), local},
          dx{PRIVATE_INPUT_ADJOINT ? 0 : bx.offset + (DERIVATIVE_ORDER == 3) * input_lanes(input_count),
             PRIVATE_INPUT_ADJOINT ? raw_grad : local},
          g{PRIVATE_OUTPUT_SEEDS ? 0 : raw_end(input_count), PRIVATE_OUTPUT_SEEDS ? output_seeds : local},
          bg{g.offset + REVERSE * OUTPUT_COMPONENTS * THREADS, PRIVATE_OUTPUT_SEEDS ? output_seeds : local},
          dg{raw_end(input_count) + (PRIVATE_OUTPUT_SEEDS ? 0 : (REVERSE + (DERIVATIVE_ORDER == 3))
                 * OUTPUT_COMPONENTS * THREADS), local},
          da{$attribute_plane},
          dra{da.offset + REVERSE * NUM_ELEMENTS * THREADS, $attribute_base},
          value{jets}, adjoint{jets + REVERSE} {}
    __device__ __forceinline__ static int input_lanes(int count) {
        return (COMPACT_INPUT ? count : INPUT_COMPONENTS) * THREADS;
    }
    __device__ __forceinline__ static int raw_end(int count) {
        return (RAW_INPUT_FIELDS + (DERIVATIVE_ORDER == 3) + (PRIVATE_INPUT_ADJOINT ? 0 : RAW_ADJOINT_FIELDS)) * input_lanes(count);
    }
    __device__ __forceinline__ int workspace_end() const {
        return dra.offset + (DERIVATIVE_ORDER == 3) * NUM_ELEMENTS * THREADS;
    }
$scalar_workspace    __device__ __forceinline__ Jet input(int i) const {
        const auto primal = x.read(i);
        if constexpr (DERIVATIVE_ORDER <= 1) return {primal.x, 0, 0, 0};
        return {primal.x, primal.y, DERIVATIVE_ORDER == 3 ? bx[i] : Element(0), 0};
    }
    __device__ __forceinline__ Jet output_seed(int i) const {
        if constexpr (!REVERSE) return {};
        if constexpr (DERIVATIVE_ORDER == 1) return {g[i], 0, 0, 0};
        if constexpr (DERIVATIVE_ORDER == 2) return {0, g[i], 0, 0};
        return {0, bg[i], 0, g[i]};
    }
    __device__ __forceinline__ Jet read(int i) const {
        if (i >= 0) return value.read(i);
        return input(~i);
    }
    __device__ __forceinline__ void add_input(int i, Jet v) const {
        if constexpr (REVERSE) {
            const auto old = dx.read(i);
            dx.write(i, old.x + v.value, old.y + v.r);
        }
    }
    template<bool RawOperand = false>
    __device__ __forceinline__ void add_input_product(int i, Jet seed, Jet value) const {
        if constexpr (REVERSE) {
            const auto result = add_raw_adjoint<RawOperand>(dx.read(i), seed, value);
            dx.write(i, result.x, result.y);
        }
    }
    __device__ __forceinline__ void load_input(int i, Component c, RawFeatures raw) const {
        const bool use = raw.valid && c.contains(raw.channel);
        const auto j = c.index(raw.atom, INPUT_SIZE, raw.channel);
        x.write(i, use ? raw.x[j] : Element(0), use && raw.rx ? raw.rx[j] : Element(0));
        if constexpr (DERIVATIVE_ORDER == 3) bx[i] = use && raw.bx ? raw.bx[j] : Element(0);
        if constexpr (REVERSE) dx.write(i, 0, 0);
    }
    __device__ __forceinline__ void finish_input(int i, Component c, RawFeatures raw) const {
        if (c.contains(raw.channel)) {
            const auto j = c.index(raw.atom, INPUT_SIZE, raw.channel);
            const auto grad = dx.read(i);
            if (raw.dx) raw.dx[j] = grad.x;
            if constexpr (DERIVATIVE_ORDER == 3)
                if (raw.drx) raw.drx[j] = grad.y;
        }
    }
    __device__ __forceinline__ void add_output(int i, Element v) const {
        if constexpr (WRITE_OUTPUT) dg[i] += v;
    }
    template<bool Cached>
    __device__ __forceinline__ Jet right(int offset, int component) const {
        if constexpr (Cached) return value.read(~offset + component);
        else return input(offset + component);
    }
    template<bool Cached>
    __device__ __forceinline__ void add_right(int offset, int component, Jet adj) const {
        if constexpr (Cached) adjoint.add(~offset + component, adj);
        else add_input(offset + component, adj);
    }
    __device__ __forceinline__ void accumulate(int i, Jet v) const {
        if constexpr (REVERSE) {
            if (i >= 0) adjoint.add(i, v);
            else add_input(~i, v);
        }
    }
};

${replica_count}struct Parameters {
    const Element *w, *a, *rw, *ra, *bw, *ba;
    Element *dw, *drw, *da, *dra;
    int active_element = -1;
    Element active_value = 0;
$cached_attributes$replica_state};

__device__ __forceinline__ Jet read_parameter(
    const Element* original, const Element* r, const Element* b, Index index
) {
    return {__ldg(original + index), r ? __ldg(r + index) : Element(0), b ? __ldg(b + index) : Element(0), 0};
}

__device__ __forceinline__ void weight_reduction(Element* output, Index index, Element value) {
    if (output && value != 0) atomicAdd(output + index, value);
}

$coupling_kernels


template<bool UnitAttribute = false>
__device__ __forceinline__ Jet mix_weights(Parameters params, Index atom, Index weight) {
    if (UnitAttribute || params.active_element >= 0) {
        const Index index = params.active_element * Index(WEIGHT_SIZE) + weight;
        const auto value = read_parameter(params.w, params.rw, params.bw, index);
        if constexpr (UnitAttribute) return value;
        return scale(value, params.active_value);
    }
    Jet mixed{};
    #pragma unroll$element_unroll_width
    for (int e = 0; e < NUM_ELEMENTS; ++e) {
        const auto a = $attribute_jet;
        if (a.value != 0 || a.r != 0 || a.b != 0) {
            const auto w = read_parameter(params.w, params.rw, params.bw, e * Index(WEIGHT_SIZE) + weight);
            mixed = mixed + product(w, a);
        }
    }
    return mixed;
}

struct RootMix { Jet base, factor, mixed; };
$root_mix_spacing$root_mix_signature    if (root.factor_begin == root.factor_end) return {base, {}, $unfactored_weight};
$scalar_factor    Jet factor{root.scale, 0, 0, 0};
    for (int i = root.factor_begin; i < root.factor_end; ++i)
        factor = product(factor, ws.input(CG_SCALAR_FACTORS[i]));
    return {base, factor, product(base, factor)};
}$root_mix_suffix

__device__ __forceinline__ Jet root_parameter_adjoint(Workspace ws, Root root, RootMix m, Jet seed) {
    if constexpr (!REVERSE) return {};
    if (root.factor_begin == root.factor_end) return $unfactored_weight_adjoint;
    const auto factor_seed = adjoint_product(seed, m.base);
$scalar_adjoint    for (int i = root.factor_begin; i < root.factor_end; ++i) {
        Jet other{root.scale, 0, 0, 0};
        for (int j = root.factor_begin; j < root.factor_end; ++j)
            if (j != i) other = product(other, ws.input(CG_SCALAR_FACTORS[j]));
        ws.add_input(CG_SCALAR_FACTORS[i], adjoint_product(factor_seed, other));
    }
    return adjoint_product(seed, m.factor);
}

__device__ __forceinline__ Jet seed_component(
    Workspace ws, int output, Jet value, Jet mixed, Jet& weight_adjoint
) {
    ws.add_output(output, product(mixed, value).output_direction());
    if constexpr (!REVERSE) return {};
    const Jet seed = ws.output_seed(output);
    weight_adjoint = weight_adjoint + adjoint_product(seed, value);
    return adjoint_product(seed, mixed);
}

template<bool UnitAttribute = false>
__device__ __forceinline__ void parameter_gradients(
    Workspace ws, Parameters params, Index atom, Index weight, Jet weight_adjoint, bool enabled
) {
    if constexpr (!REVERSE) return;
    if (UnitAttribute || params.active_element >= 0) {
        const Index index = params.active_element * Index(WEIGHT_SIZE) + weight;
        if constexpr (UnitAttribute) {
            weight_reduction(params.dw, index, enabled ? weight_adjoint.value : Element(0));
            weight_reduction(params.drw, index, enabled ? weight_adjoint.r : Element(0));
        } else {
            const Element active = enabled ? params.active_value : Element(0);
            weight_reduction(params.dw, index, active * weight_adjoint.value);
            weight_reduction(params.drw, index, active * weight_adjoint.r);
        }
        return;
    }
    #pragma unroll$element_unroll_width
    for (int e = 0; e < NUM_ELEMENTS; ++e) {
        const Index index = e * Index(WEIGHT_SIZE) + weight;
        Jet grad_weight{};
        if (enabled) {
            const auto a = $attribute_jet;
            grad_weight = adjoint_product(weight_adjoint, a);
            if (params.da || params.dra) {
                const auto w = read_parameter(params.w, params.rw, params.bw, index);
                const auto grad_attr = adjoint_product(weight_adjoint, w);
                ws.da[e] += grad_attr.value;
                if constexpr (DERIVATIVE_ORDER == 3) ws.dra[e] += grad_attr.r;
            }
        }
        weight_reduction(params.dw, index, grad_weight.value);
        weight_reduction(params.drw, index, grad_weight.r);
    }
}

__device__ __forceinline__ void seed_root(
    Root root, Workspace ws, Parameters params, Index atom, int channel, bool valid
) {
    const bool enabled = valid && channel < root.limit;
    Jet weight_adjoint{};
    if (enabled) {
        const auto mix = root_mix(ws, params, root, atom, channel);
        for (int component = 0; component < root.size; ++component) {
            const int slot = root.value + (root.value < 0 ? -component : component);
            const int output = root.output + component;
            const auto value = ws.read(slot);
            ws.accumulate(slot, seed_component(ws, output, value, mix.mixed, weight_adjoint));
        }
        weight_adjoint = root_parameter_adjoint(ws, root, mix, weight_adjoint);
    }
    parameter_gradients(ws, params, atom, root.weight + channel, weight_adjoint, enabled);
}

struct DirectOperands {
    const PackedJet *left, *right;
    PackedJet *left_adjoint, *right_adjoint;
    bool write_left, write_right;
};

__device__ __forceinline__ void write_partial(PackedJet* output, int component, Jet grad) {
    if (output) store_packed(output + component * 32, pack_jet(grad.value, grad.r, grad.b, grad.rb));
}

struct OperandView {
    const PackedJet* base;
    int stride;
    __device__ __forceinline__ Jet read(int c) const {
        const auto v = $packed_operand_read;
        return unpack_jet(v);
    }
};

__device__ __forceinline__ OperandView make_operand(JetPlane value, const PackedJet* direct, int slot) {
    if (HAS_DIRECT_INPUT && direct) return {direct, 32};
    return {value.address(slot), 1 + REVERSE};
}

template<bool Raw, bool Constant, bool Cached>
__device__ __forceinline__ void fused_rows(
    Coupling cg, Root root, Parameters params, Index atom, int channel, bool valid, PackedJet* jets, int input_count, DirectOperands direct
) {
    const Workspace ws(jets, input_count);
    const bool enabled = valid && channel < root.limit;
    Jet weight_adjoint{};
    if (enabled) {
        const int left = Raw ? ~cg.left : cg.left;
        const int rows = Constant ? cg.rows : ~cg.rows;
        const auto mix = root_mix(ws, params, root, atom, channel);
        OperandView left_input{}, right_input{};
        if constexpr (!Raw) left_input = make_operand(ws.value, direct.left, left);
        if constexpr (Cached) right_input = make_operand(ws.value, direct.right, ~cg.right);
        for (int component = 0; component < cg.size; ++component) {
            const int first = CG_ROWS[rows + component], end = CG_ROWS[rows + component + 1];
            const int output = root.output + component;
            const Jet output_seed = ws.output_seed(output);
            const Jet seed = adjoint_product(output_seed, mix.mixed);
            Jet value{};
            for (int i = first; i < end; ++i) {
                const auto edge = load_edge<Constant>(i);
                const int lhs = left + edge.left;
                const auto a = Raw ? ws.input(lhs) : left_input.read(edge.left);
                const auto b = Cached ? right_input.read(edge.right) : ws.input(cg.right + edge.right);
                value = value + scale(product(a, b), edge.coefficient);
                if constexpr (REVERSE) {
                    const auto edge_seed = scale(seed, edge.coefficient);
                    const Jet lhs_grad = adjoint_product(edge_seed, b);
                    const Jet rhs_grad = adjoint_product(edge_seed, a);
                    if constexpr (Raw) ws.add_input(lhs, lhs_grad);
                    else if (direct.write_left) write_partial(direct.left_adjoint, edge.left, lhs_grad);
                    else ws.adjoint.add(lhs, lhs_grad);
                    if constexpr (!Cached) ws.add_input(cg.right + edge.right, rhs_grad);
                    else if (direct.write_right) write_partial(direct.right_adjoint, edge.right, rhs_grad);
                    else ws.adjoint.add(~cg.right + edge.right, rhs_grad);
                }
            }
            ws.add_output(output, product(mix.mixed, value).output_direction());
            weight_adjoint = weight_adjoint + adjoint_product(output_seed, value);
        }
        weight_adjoint = root_parameter_adjoint(ws, root, mix, weight_adjoint);
    }
    parameter_gradients(ws, params, atom, root.weight + channel, weight_adjoint, enabled);
}

""" + FUSED_LEAF_DISPATCH + r"""

__device__ __forceinline__ void load_pair(
    Workspace ws, GroupPair entry, const PackedJet* packed, PairOwner owner, bool direct_read
) {
    const auto pair = CG_PAIRS[entry.index];
    for (int c = 0; c < pair.size; ++c) {
        if (!direct_read) {
            const PackedJet v = $packed_load(packed + pair_address(owner, pair.offset + c, PAIR_COMPONENTS));
            ws.value.write(entry.slot + c, unpack_jet(v));
        }
        if constexpr (REVERSE) ws.adjoint.write(entry.slot + c, Jet{});
    }
}

__device__ __forceinline__ void save_pair_adjoint(
    Workspace ws, GroupPair entry, PackedJet* partial, PairOwner owner
) {
    if (!partial) return;
    const auto pair = CG_PAIRS[entry.index];
    for (int i = 0; i < pair.size; ++i) {
        const Jet adj = ws.adjoint.read(entry.slot + i);
        store_packed(partial + pair_address<true>(owner, entry.partial + i, PAIR_PARTIALS),
                     pack_jet(adj.value, adj.r, adj.b, adj.rb));
    }
}

__device__ __forceinline__ void apply_pair_event(
    Workspace ws, int event, const PackedJet* packed, PackedJet* partial, PairOwner owner
) {
    const int mode = HAS_DIRECT_INPUT ? CG_DIRECT_GROUP_PAIR[event >> 1] : 0;
    if (mode == 2) return;
    const auto pair = CG_GROUP_PAIRS[event >> 1];
$pair_limit_check    if (event & 1)
        load_pair(ws, pair, packed, owner, mode != 0);
    else if constexpr (REVERSE) save_pair_adjoint(ws, pair, partial, owner);
}

$leaf_end$fixed_template
__device__ __forceinline__ void combine_right_leaf(
    LeafMember member, Root root, Parameters params, Index atom, int channel, bool valid, PackedJet* jets, int input_count, DirectOperands direct
) {
    const Workspace ws(jets, input_count);
    const Coupling cg = CG_NODES[member.coupling];
    const OperandView left_input = cg.left >= 0 ? make_operand(ws.value, direct.left, cg.left) : OperandView{};
    OperandView right_input{};
    if constexpr (Cached) right_input = make_operand(ws.value, direct.right, ~cg.right);
    const bool enabled = valid && channel < root.limit;
    Jet weight_adjoint{};
    if (enabled) {
        if (member.flags & 1) {
$leaf_seed        }
        const auto mix = root_mix(ws, params, root, atom, channel);
        const auto load_right = [&](int c) {
            return $fixed_right_value;
        };
        const auto accumulate_right = [&](int c, Jet value) {
            if constexpr (REVERSE) {
                const Jet seed = ws.adjoint.read(member.slot + c);
                weight_adjoint = weight_adjoint + adjoint_product(seed, value);
                const Jet grad = adjoint_product(seed, mix.mixed);
                if ($fixed_write_right
                else ws.add_right<Cached>(cg.right, c, grad);
            }
            ws.value.add(member.slot + c, product(value, mix.mixed));
        };
        int c = 0;
        #pragma unroll 1
        for (; c + 1 < member.width; c += 2) {
            const Jet first = load_right(c);
            const Jet second = load_right(c + 1);
            accumulate_right(c, first);
            accumulate_right(c + 1, second);
        }
        if (c < member.width) accumulate_right(c, load_right(c));
        if (member.flags & 2) {
$leaf_close        }
        weight_adjoint = root_parameter_adjoint(ws, root, mix, weight_adjoint);
    }
    parameter_gradients(ws, params, atom, root.weight + channel, weight_adjoint, enabled);
}

template<bool Constant>
__device__ __forceinline__ void dispatch_right_leaf(
    LeafMember member, Root root, Parameters params, Index atom, int channel, bool valid, PackedJet* jets, int input_count, DirectOperands direct
) {
    if (PAIR_COUNT && CG_NODES[member.coupling].right < 0)
        combine_right_leaf<Constant, true>(member, root, params, atom, channel, valid, jets, input_count, direct);
    else
        combine_right_leaf<Constant, false>(member, root, params, atom, channel, valid, jets, input_count, direct);
}

__device__ $leaf_qualifier void right_leaf_family(
    LeafMember member, Root root, Parameters params, Index atom, int channel, bool valid, PackedJet* jets, int input_count, DirectOperands direct
) {
$fixed_operand_dispatch    if constexpr (HAS_HOT_EDGES) {
        if (!HAS_COLD_EDGES || CG_NODES[member.coupling].rows >= 0) {
            dispatch_right_leaf<true>(member, root, params, atom, channel, valid, jets, input_count, direct);
            return;
        }
    }
    if constexpr (HAS_COLD_EDGES)
        dispatch_right_leaf<false>(member, root, params, atom, channel, valid, jets, input_count, direct);
}

__device__ __forceinline__ DirectOperands direct_leaf_operands(
    const PackedJet* pairs, PackedJet* partial, PairOwner owner, int index, bool valid
) {
    DirectOperands direct{};
    if (HAS_DIRECT_INPUT && valid) {
        const auto offset = CG_DIRECT_COUPLING[index];
        if (offset.left >= 0) direct.left = pairs + pair_address(owner, offset.left, PAIR_COMPONENTS);
        if (offset.right >= 0) direct.right = pairs + pair_address(owner, offset.right, PAIR_COMPONENTS);
        direct.write_left = offset.left_adjoint >= 0;
        if (direct.write_left && partial)
            direct.left_adjoint = partial + pair_address<true>(owner, offset.left_adjoint, PAIR_PARTIALS);
        direct.write_right = offset.right_adjoint >= 0;
        if (direct.write_right && partial)
            direct.right_adjoint = partial + pair_address<true>(owner, offset.right_adjoint, PAIR_PARTIALS);
    }
    return direct;
}

$packed_register_helper$forward_weight_mix$register_walk

__device__ $walk_qualifier void apply_group(
    int index, Parameters params, Index atom, int channel, bool valid, PackedJet* jets, int input_count, const PackedJet* pairs, PackedJet* pair_partial
) {
$active_guard$register_dispatch
$dynamic_walk
}

${channel_windows}""" + cuda_store("ptr", "$store_exclusive", parameter="$store_parameter") + r"""

constexpr int MAX_COHORT_BATCH = 8;
struct CohortLaunch {
    int ends[MAX_COHORT_BATCH];
    int input_begins[MAX_COHORT_BATCH];
    int input_sizes[MAX_COHORT_BATCH];
    int cuts[MAX_COHORT_BATCH];
    int count, slices, channel_tiles, shared, resident;
};

__global__ $contract_bounds void contract(
    const Element* x, const Element* rx, const Element* bx, const Element* g, const Element* bg,
    Element* dx, Element* drx, Element* dg, Parameters params, Index atoms,
    const __grid_constant__ CohortLaunch launch, const PackedJet* pair_values, PackedJet* pair_partial$workspace_parameter
) {
${workspace_setup}    int window = 0;
    if constexpr (!STATIC_SCOPE)
        while (blockIdx.z >= launch.ends[window]) ++window;
    const int input_begin = STATIC_SCOPE ? 0 : launch.input_begins[window];
    const int input_count = STATIC_SCOPE ? $static_input_count : launch.input_sizes[window];
    const int prior = window ? launch.ends[window - 1] : 0;
$channel_begin
    const int lane = threadIdx.x % CHANNEL_TILE;
    const int channel = channel_begin + lane;
    const auto atom = BatchIndex(blockIdx.x) * (THREADS / CHANNEL_TILE) + int(threadIdx.x) / CHANNEL_TILE;
    const bool valid = atom < atoms && channel < CHANNELS;
$replica_offset    $contract_jets
    Element local_planes[PRIVATE_PLANES ? PRIVATE_PLANES : 1];
    Element input_adjoint[PRIVATE_INPUT_ADJOINT ? RAW_ADJOINT_FIELDS * INPUT_COMPONENTS : 1];
    Element output_seeds[PRIVATE_OUTPUT_SEEDS ? 2 * OUTPUT_COMPONENTS : 1];
    const RawFeatures raw{x, rx, bx, dx, drx, atom, channel, valid};
    const Workspace ws(jets, input_count, PRIVATE_PLANES ? local_planes : nullptr, input_adjoint, output_seeds);
$local_layouts$unroll$load_inputs
$unroll    for (int i = 0; i < OUTPUT_COMPONENTS; ++i) {
        const auto c = $output_layout[i];
        const bool use = valid && c.contains(channel);
        const auto j = c.index(atom, OUTPUT_SIZE, channel);
        if constexpr (REVERSE) ws.g[i] = use ? g[j] : Element(0);
        if constexpr (DERIVATIVE_ORDER == 3) ws.bg[i] = use && bg ? bg[j] : Element(0);
        if constexpr (WRITE_OUTPUT) ws.dg[i] = 0;
    }
    #pragma unroll$element_unroll_width
    for (int i = 0; i < NUM_ELEMENTS; ++i) {
        if ($attribute_init_guard) {
            if constexpr (REVERSE) ws.da[i] = 0;
            if constexpr (DERIVATIVE_ORDER == 3) ws.dra[i] = 0;
        }
    }
$warp_value_attrs    if (atom < atoms && !params.ra && !params.ba && !params.da && !params.dra) {
$attribute_scan    }
$scalar_initialize$contract_walk
    if (REVERSE && ${store_input_condition}valid && (dx || (DERIVATIVE_ORDER == 3 && drx)))
$unroll        $input_loop {
$store_input_component            const auto c = $input_layout[$input_index];
            if (c.contains(channel)) {
                const auto j = c.index(atom, INPUT_SIZE, channel);
                const auto grad = ws.dx.read(i);
                if (dx) store(dx + j, grad.x$store_argument);
                if constexpr (DERIVATIVE_ORDER == 3)
                    if (drx) store(drx + j, grad.y$store_argument);
            }
        }
$clear_unreachable    if (WRITE_OUTPUT && valid && dg)
$unroll        for (int i = 0; i < OUTPUT_COMPONENTS; ++i) {
            const auto c = $output_layout[i];
            if (c.contains(channel))
                store(dg + c.index(atom, OUTPUT_SIZE, channel), ws.dg[i]$store_argument);
        }
    if (REVERSE && (params.da || (DERIVATIVE_ORDER == 3 && params.dra))) {
        // Rejoin lanes that skipped a ragged group before the first reduction.
        __syncwarp();
        #pragma unroll$element_unroll_width
        for (int e = 0; e < NUM_ELEMENTS; ++e) {
            Element a = ws.da[e], ra = DERIVATIVE_ORDER == 3 ? ws.dra[e] : Element(0);
            #pragma unroll
            for (int offset = CHANNEL_TILE / 2; offset; offset /= 2) {
                a += __shfl_down_sync(0xffffffffu, a, offset, CHANNEL_TILE);
                ra += __shfl_down_sync(0xffffffffu, ra, offset, CHANNEL_TILE);
            }
            if (atom < atoms && lane == 0) {
                if (params.da && a != 0) atomicAdd(params.da + atom * NUM_ELEMENTS + e, a);
                if constexpr (DERIVATIVE_ORDER == 3)
                    if (params.dra && ra != 0) atomicAdd(params.dra + atom * NUM_ELEMENTS + e, ra);
            }
        }
    }
}

__device__ __forceinline__ Jet global_raw(
    const Element* x, const Element* rx, const Element* bx, Index atom, int channel, int component
) {
    const auto c = INPUT[component];
    if (!c.contains(channel)) return Jet{};
    const Index i = c.index(atom, INPUT_SIZE, channel);
    return {x[i], rx ? rx[i] : Element(0), bx ? bx[i] : Element(0), 0};
}

$pair_kernels


template<int Warps, bool Raw>
__device__ __forceinline__ void cache_prefix_operands(
    const Element* x, const Element* rx, const Element* bx, const PackedJet* packed,
    Pair shape, PairOwner owner, int warp, PackedJet* cache
) {
    const int input_count = shape.left_size + (Raw && shape.left == shape.right ? 0 : shape.right_size);
    for (int c = warp; c < input_count; c += Warps) {
        if constexpr (!Raw) {
""" + LEFT_PREFIX_OPERAND + r"""$right_prefix_operand        }
        const int component = Raw && c < shape.left_size ? shape.left + c : shape.right + c - shape.left_size;
        const auto raw = global_raw(x, rx, bx, owner.atom, owner.channel, component);
        cache[c * 32] = pack_jet(raw.value, raw.r, raw.b, raw.rb);
    }
}

template<int CompactChannels>
__device__ __forceinline__ PairOwner prefix_owner(int lane, int channel_tiles) {
    const Index dense = Index(blockIdx.x) * 32 + lane;
    constexpr int channels = CompactChannels > 0 ? CompactChannels : CHANNELS;
    constexpr bool tiled = CompactChannels == 0 && PREFIX_TILE_SUPPORT;
    const Index atom = tiled ? blockIdx.x / channel_tiles : dense / channels;
    const int channel = tiled ? (blockIdx.x % channel_tiles) * 32 + lane : dense % channels;
    return {atom, channel, atom * CHANNELS + channel};
}

template<bool Raw, int CompactChannels = 0>
__global__ __launch_bounds__(32 * PACK_WARPS) void pack_prefix_warps(
    const Element* x, const Element* rx, const Element* bx, PackedJet* packed, Index atoms, int first_group, int channel_tiles
) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const PairOwner owner = prefix_owner<CompactChannels>(lane, channel_tiles);
    const Index atom = owner.atom;
    const int channel = owner.channel;
    const auto group = CG_PAIR_GROUPS[first_group + blockIdx.y];
$prefix_padding_setup    const auto shape = CG_PAIRS[CG_PAIR_MEMBERS[group.begin]];
    const int right_offset = Raw && shape.left == shape.right ? 0 : shape.left_size;
    PackedJet* cache = reinterpret_cast<PackedJet*>(storage) + lane;
    const bool valid = pair_owner_live(owner, atoms);
    if (valid && channel < group.limit)
        cache_prefix_operands<PACK_WARPS, Raw>(x, rx, bx, packed, shape, owner, warp, cache);
    __syncthreads();

    if (valid) {
        for (int member = group.begin; member < group.end; ++member) {
            const int index = CG_PAIR_MEMBERS[member];
            const auto pair = CG_PAIRS[index];
            const int required = PREFIX_PACK_PADDING ? CG_PAIR_VALUE_SUPPORT[index] : pair.limit;
            if (PREFIX_COMPACT_PACK ? channel >= required : !value_column_live(channel, pair.offset)) continue;
            auto* output = packed + pair_address(owner, pair.offset, PAIR_COMPONENTS);
            for (int c = warp; c < pair.size; c += PACK_WARPS) {
                Jet result{};
                if (channel < pair.limit) {
                    const int row = pair.rows + c;
                    for (int e = CG_PAIR_ROWS[row]; e < CG_PAIR_ROWS[row + 1]; ++e) {
                        const auto edge = CG_PAIR_EDGES[e];
                        const auto a = cache[edge.left * 32];
                        const auto b = cache[(right_offset + edge.right) * 32];
                        const auto product_value = product(unpack_jet(a), unpack_jet(b));
                        result = result + scale(product_value, edge.coefficient);
                    }
                }
                output[c * 32] = pack_jet(result.value, result.r, result.b, result.rb);
$prefix_padding_store            }
        }
    }
}

template<bool Raw, int CompactChannels>
__global__ __launch_bounds__(32 * PREFIX_WARPS) void transpose_prefix_warps(
    const Element* x, const Element* rx, const Element* bx, const PackedJet* packed,
    PackedJet* partial, Element* dx, Element* drx, Index atoms, int first_group, int channel_tiles
) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const PairOwner owner = prefix_owner<CompactChannels>(lane, channel_tiles);
    const Index atom = owner.atom;
    const int channel = owner.channel;
    const auto group_id = first_group + blockIdx.y;
    const auto group = CG_PAIR_GROUPS[group_id];
    const bool valid = pair_owner_live(owner, atoms) && channel < group.limit;
    const auto shape = CG_PAIRS[CG_PAIR_MEMBERS[group.begin]];
    const bool repeated = Raw && shape.left == shape.right;
    const int input_count = shape.left_size + (repeated ? 0 : shape.right_size);
    PackedJet* cache = reinterpret_cast<PackedJet*>(storage) + lane;
    PackedJet* output_seeds = cache + 32 * input_count;
    constexpr int slots = (MAX_PAIR_INPUT + PREFIX_WARPS - 1) / PREFIX_WARPS;
    Jet grad[slots]{};

    if (valid)
        cache_prefix_operands<PREFIX_WARPS, Raw>(x, rx, bx, packed, shape, owner, warp, cache);
    __syncthreads();

    for (int member = group.begin; member < group.end; ++member) {
        const auto pair = CG_PAIRS[CG_PAIR_MEMBERS[member]];
        const bool enabled = valid && channel < pair.limit;
        if (enabled) {
            // Reuse each user lookup for two rows within the seed budget.
            constexpr bool interleave_seeds = sizeof(PackedJet) <= (PREFIX_FULL_SUPPORT ? 16 : 8);
            int c = warp;
            if constexpr (interleave_seeds) {
                for (; c + PREFIX_WARPS < pair.size; c += 2 * PREFIX_WARPS) {
                    Jet seeds[2];
                    pair_seeds<2, PREFIX_FULL_SUPPORT, PREFIX_WARPS>(
                        pair.user_begin, pair.user_end, channel, c, owner, partial, seeds);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const Jet seed = seeds[i];
                        output_seeds[(c + i * PREFIX_WARPS) * 32] = pack_jet(seed.value, seed.r, seed.b, seed.rb);
                    }
                }
            }
            for (; c < pair.size; c += PREFIX_WARPS) {
                Jet seed{};
                pair_seeds<1, PREFIX_FULL_SUPPORT>(pair.user_begin, pair.user_end, channel, c, owner, partial, &seed);
                output_seeds[c * 32] = pack_jet(seed.value, seed.r, seed.b, seed.rb);
                if constexpr (interleave_seeds) break;
            }
        }
        __syncthreads();
        if (enabled) {
            #pragma unroll
            for (int i = 0; i < slots; ++i) {
                const int c = warp + i * PREFIX_WARPS;
                if (c >= input_count) break;
                const int other = !repeated && c < shape.left_size ? shape.left_size : 0;
                const int row = pair.gradient_rows + c;
                Jet total = grad[i];
                for (int e = CG_PAIR_GRAD_ROWS[row]; e < CG_PAIR_GRAD_ROWS[row + 1]; ++e) {
                    const auto entry = CG_PAIR_GRAD_EDGES[e];
                    const auto seed = output_seeds[entry.left * 32];
                    const auto value = cache[(other + entry.right) * 32];
                    const Jet v = adjoint_product(unpack_jet(seed),
                                                  unpack_jet(value));
                    total = total + scale(v, entry.coefficient);
                }
                grad[i] = total;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const auto parent = CG_PREFIX_ADJOINTS[group_id];
        #pragma unroll
        for (int i = 0; i < slots; ++i) {
            const int c = warp + i * PREFIX_WARPS;
            if (c >= input_count) break;
            const Jet value = grad[i];
            if constexpr (!Raw) {
""" + LEFT_PREFIX_ADJOINT + r"""$right_prefix_adjoint            }
            const int component = Raw && c < shape.left_size
                ? shape.left + c : shape.right + c - shape.left_size;
            const auto address = INPUT[component];
            if (channel < address.channels) {
                const Index index = atom * INPUT_SIZE + address.offset + Index(channel) * address.stride;
                if (dx && value.value != 0) atomicAdd(dx + index, value.value);
                if (drx && value.r != 0) atomicAdd(drx + index, value.r);
            }
        }
    }
}

__global__ __launch_bounds__(PAIR_THREADS, 512 / PAIR_THREADS) void pack_right_pairs(
    const Element* x, const Element* rx, const Element* bx, PackedJet* packed, Index atoms, int first_group
) {
${linear_pair_owner}    dispatch_pair_pack(group, x, rx, bx, packed, atom, channel, owner);
}

__global__ __launch_bounds__(PAIR_THREADS, $raw_transpose_residency / PAIR_THREADS) void differentiate_right_pairs(
    const Element* x, const Element* rx, const Element* bx, const PackedJet* packed, PackedJet* partial,
    Element* dx, Element* drx, Index atoms, int first_group
) {
${linear_pair_owner}    dispatch_pair_transpose(group, x, rx, bx, packed, partial, dx, drx, atom, channel, owner);
}

$reduce_replicas${clear_gradients}int resident_ctas$cohort_resident_shape = {};$ordinary_resident_decl

std::array<at::Tensor, 7> run_staged(
    at::Tensor x, at::Tensor w, at::Tensor a, at::Tensor g,
    c10::optional<at::Tensor> rx, c10::optional<at::Tensor> rw, c10::optional<at::Tensor> ra,
    c10::optional<at::Tensor> bx, c10::optional<at::Tensor> bw, c10::optional<at::Tensor> ba,
    c10::optional<at::Tensor> bg, bool need_x, bool need_w, bool need_a, bool need_g, bool need_rx,
    bool need_rw, bool need_ra
) {
    TORCH_CHECK(x.dim() == 2, "x must have shape [atoms, packed input components]");
    const Index n = x.size(0);
    const auto check = [&](const at::Tensor& t, Index rows, Index columns, const char* name) {
        TORCH_CHECK(t.dim() == 2 && t.size(0) == rows && t.size(1) == columns,
                    name, " must have shape [", rows, ", ", columns, "]");
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == x.scalar_type() && t.is_contiguous(),
                    name, " must be contiguous and match the device and dtype of x");
    };
    const auto check_optional = [&](const c10::optional<at::Tensor>& t,
                                    Index rows, Index columns, const char* name) {
        if (t) check(*t, rows, columns, name);
    };
    check(x, n, INPUT_SIZE, "x");
    check(w, NUM_ELEMENTS, ORIGINAL_WEIGHT_SIZE, "weights");
    check(a, n, NUM_ELEMENTS, "attrs");
    if constexpr (REVERSE) check(g, n, OUTPUT_SIZE, "grad_output");
    if constexpr (DERIVATIVE_ORDER >= 2) {
        check_optional(rx, n, INPUT_SIZE, "rx");
        check_optional(rw, NUM_ELEMENTS, ORIGINAL_WEIGHT_SIZE, "rw");
        check_optional(ra, n, NUM_ELEMENTS, "ra");
    }
    if constexpr (DERIVATIVE_ORDER == 3) {
        check_optional(bx, n, INPUT_SIZE, "bx");
        check_optional(bw, NUM_ELEMENTS, ORIGINAL_WEIGHT_SIZE, "bw");
        check_optional(ba, n, NUM_ELEMENTS, "ba");
        check_optional(bg, n, OUTPUT_SIZE, "bg");
    }
    c10::cuda::CUDAGuard guard(x.device());
    const auto gradient = [](bool selected, const at::Tensor& data, bool overwrite = false) {
        if (!selected) return at::Tensor();
        return $allocate_gradient;
    };
    const bool joint_weights = need_w && need_rw;
$split_register_setup    auto dx = gradient(need_x, x, $complete_input), dw = gradient(need_w, w, joint_weights);
    auto da = gradient(need_a, a);
    auto drx = gradient(need_rx, x, COMPLETE_INPUT), drw = gradient(need_rw, w, joint_weights), dra = gradient(need_ra, a);
$joint_zero
    const auto data = [](const c10::optional<at::Tensor>& v) { return v ? v->data_ptr<Element>() : nullptr; };
    const auto out = [](at::Tensor& v) { return v.defined() ? v.data_ptr<Element>() : nullptr; };
    at::Tensor dg;
    if constexpr (REVERSE) dg = gradient(need_g, g, COMPLETE_OUTPUT);
    else if constexpr (COMPLETE_OUTPUT) dg = at::empty({n, OUTPUT_SIZE}, x.options());
    else dg = at::zeros({n, OUTPUT_SIZE}, x.options());
$allocate_replicas$clear_outputs    if (n && COHORT_COUNT && (need_x || need_w || need_a || need_g || need_rx || need_rw || need_ra)) {
        auto stream = at::cuda::getCurrentCUDAStream();
        const bool compute_pair_grad = need_x || need_rx;
        Index batch = n;
        if constexpr (NARROW_BATCH)
            batch = std::min<Index>(batch, BATCH_LIMIT);
        at::Tensor packed, partial;
        PackedJet* pair_values = nullptr;
        PackedJet* pair_partial = nullptr;
$batch_workspaces        if constexpr (PAIR_COUNT > 0) {
            constexpr Index owner_unit = VALUE_TILE_ROWS || PARTIAL_TILE_ROWS ? CHANNELS : 32;
            constexpr Index value_unit = VALUE_TILE_ROWS ? Index(VALUE_TILE_ROWS) * 32 : PAIR_COMPONENTS * owner_unit;
            constexpr Index partial_unit = PARTIAL_TILE_ROWS ? Index(PARTIAL_TILE_ROWS) * 32 : PAIR_PARTIALS * owner_unit;
            const Index unit_cells = value_unit + (compute_pair_grad ? partial_unit : 0);
            const auto padded_owners = [](Index count) { return (count * CHANNELS + 31) / 32 * 32; };
            const auto allocate = [&](Index count, at::Tensor& values, at::Tensor& gradients) {
                const Index owners = padded_owners(count);
                const Index units = owners / owner_unit;
                auto value_rows = at::empty({value_unit, units, JET_STORAGE_FIELDS}, x.options());
                auto gradient_rows = compute_pair_grad
                    ? at::empty({partial_unit, units, JET_STORAGE_FIELDS}, x.options()) : at::Tensor{};
                values = std::move(value_rows);
                gradients = std::move(gradient_rows);
            };
$pair_allocation            pair_values = reinterpret_cast<PackedJet*>(packed.data_ptr<Element>());
            if (compute_pair_grad)
                pair_partial = reinterpret_cast<PackedJet*>(partial.data_ptr<Element>());
        }
        at::Tensor projected, projected_dw, projected_drw;
        const Element* used_w = w.data_ptr<Element>();
        const Element* used_rw = data(rw);
        const Element* used_bw = data(bw);
        Element* used_dw = out($parameter_gradient);
        Element* used_drw = out(drw);
        if constexpr (HAS_PROJECTION) {
            projected = at::empty({3 * BASIS_WEIGHT_SIZE}, x.options());
            if (need_w) projected_dw = at::empty({BASIS_WEIGHT_SIZE}, x.options());
            if (need_rw) projected_drw = at::empty({BASIS_WEIGHT_SIZE}, x.options());
            used_dw = out(projected_dw);
            used_drw = out(projected_drw);
            auto buffer = projected.data_ptr<Element>();
            project_weights<<<std::min<Index>(1024, (BASIS_WEIGHT_SIZE + 255) / 256), 256, 0, stream>>>(
                used_w, used_rw, used_bw, buffer, used_dw, used_drw, 1);
            used_w = buffer;
            if (used_rw) used_rw = buffer + BASIS_WEIGHT_SIZE;
            if (used_bw) used_bw = buffer + 2 * BASIS_WEIGHT_SIZE;
        }
${workspace_batch_limit}        const auto offset = [](auto ptr, Index start) { return ptr ? ptr + start : ptr; };
$batch_setup        for (Index first = 0; first < n; first += batch) {
$batch_select            const Index count = std::min(batch, n - first);
            const Index raw_inputs = first * INPUT_SIZE, raw_outputs = first * OUTPUT_SIZE;
            const Index raw_attrs = first * NUM_ELEMENTS;
            const auto xp = x.data_ptr<Element>() + raw_inputs;
            const auto r_x = offset(data(rx), raw_inputs), b_x = offset(data(bx), raw_inputs);
            auto dxp = offset(out(dx), raw_inputs), drxp = offset(out(drx), raw_inputs);
            const Parameters params{
                used_w, a.data_ptr<Element>() + raw_attrs, used_rw, offset(data(ra), raw_attrs),
                used_bw, offset(data(ba), raw_attrs), used_dw, used_drw, offset(out(da), raw_attrs),
                offset(out(dra), raw_attrs)$replica_params
            };
            const auto pair_blocks = (count * CHANNELS + PAIR_THREADS - 1) / PAIR_THREADS;
            constexpr int prefix_threads = 32;
            const auto prefix_blocks = (count * CHANNELS + prefix_threads - 1) / prefix_threads;
            if constexpr (PAIR_COUNT > 0) {
                if constexpr (STATIC_PAIR_GROUPS > 0)
                    pack_right_pairs<<<dim3(pair_blocks, STATIC_PAIR_GROUPS), PAIR_THREADS, 0, $batch_stream>>>(xp, r_x, b_x, $batch_values, count, 0);
$raw_pack_launch
$prefix_pack_launch
            }
            const Index tiles = (count + THREADS / CHANNEL_TILE - 1) / (THREADS / CHANNEL_TILE);
            std::array<CohortLaunch, COHORT_COUNT> launches{};
            int launch_count = 0;
            for (int i = 0; i < COHORT_COUNT; ++i) {
                const auto cohort = COHORTS[i];
                const Index jobs = tiles * cohort.channel_tiles;
                $cohort_resident_read
${select_cuts}                int group = launch_count;
                {
                    for (int k = 0; k < launch_count; ++k) {
                        const auto& current = launches[k];
                        if (current.resident == resident && current.channel_tiles == cohort.channel_tiles
                            && current.count < MAX_COHORT_BATCH && current.slices < 14 && slices <= 6) {
                            group = k;
                            break;
                        }
                    }
                }
                if (group == launch_count) ++launch_count;
                auto& batch = launches[group];
                const int position = batch.count++;
                batch.slices += slices;
                batch.input_begins[position] = cohort.input_begin;
                batch.input_sizes[position] = cohort.input_count;
                batch.ends[position] = batch.slices;
${cohort_cuts}                batch.shared = std::max(batch.shared, $cohort_workspace);
                batch.resident = position ? std::min(batch.resident, resident) : resident;
            }
$cohort_fork            for (int i = 0; i < launch_count; ++i) {
                const auto launch = launches[i];
$choose_cohort_stream${workspace_allocation}                contract<<<dim3(tiles, launch.channel_tiles, launch.slices), THREADS, $launch_smem, $cohort_stream>>>(
                    xp, r_x, b_x, offset(out(g), raw_outputs), offset(data(bg), raw_outputs),
                    dxp, drxp, offset(out(dg), raw_outputs), params, count, launch, $batch_values, $batch_partial$workspace_argument);
            }
$cohort_join            if constexpr (PAIR_COUNT > 0)
                if (compute_pair_grad) {
$prefix_grad_launch
                    if constexpr (STATIC_PAIR_GROUPS > 0)
                        differentiate_right_pairs<<<dim3(pair_blocks, STATIC_PAIR_GROUPS), PAIR_THREADS, 0, $batch_stream>>>(
                            xp, r_x, b_x, $batch_values, $batch_partial, dxp, drxp, count, 0);
$raw_grad_launch
                }
        }
$batch_join$finalize_replicas        if constexpr (HAS_PROJECTION)
            if (need_w || need_rw)
                unproject_gradients<<<std::min<Index>(1024, (ORIGINAL_GRID_SIZE + 255) / 256), 256, 0, stream>>>(
                    used_dw, used_drw, out(dw), out(drw), 1);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx, dw, da, dg, drx, drw, dra};
}

pybind11::object result(const at::Tensor& v) {
    return v.defined() ? pybind11::cast(v) : pybind11::none();
}

${staged_entry}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace symmetric_cg_third;
    C10_CUDA_CHECK(cudaFuncSetAttribute(contract, cudaFuncAttributeMaxDynamicSharedMemorySize, $max_smem));
    if constexpr (PAIR_GROUP_COUNT > BASE_PAIR_GROUPS) {
        constexpr int shared = MAX_PREFIX_INPUT * 32 * sizeof(PackedJet);
$prefix_pack_attributes    }

    if constexpr (STATIC_PAIR_GROUPS < BASE_PAIR_GROUPS) {
        constexpr int shared = MAX_PREFIX_INPUT * 32 * sizeof(PackedJet);
$raw_pack_attributes    }

$transpose_attributes
    C10_CUDA_CHECK(cudaFuncSetAttribute(contract, cudaFuncAttributePreferredSharedMemoryCarveout, $contract_carveout));
""" + cuda_sm_query("sm", "ctas") + r"""
    for (int i = 0; i < COHORT_COUNT; ++i) {
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, contract, THREADS, $cohort_smem));
        $cohort_resident_store
    }
    m.def("run", &run);
}
""")


def staged_entry(order):
    inputs = ("x", "w", "a", "g")[:4 if order else 3]
    directions = ("rx", "rw", "ra", "bx", "bw", "ba", "bg")[:(0, 0, 3, 7)[order]]
    gradients = ("x", "w", "a", "g", "rx", "rw", "ra")[:(0, 3, 4, 7)[order]]
    args = ",\n    ".join(", ".join(part) for part in (
        [f"at::Tensor {name}" for name in inputs],
        [f"c10::optional<at::Tensor> {name}" for name in directions[:3]],
        [f"c10::optional<at::Tensor> {name}" for name in directions[3:]],
        [f"bool need_{name}" for name in gradients],
    ) if part)
    values = ["x", "w", "a", "g" if order else "{}", *directions]
    values.extend(["{}"] * (7 - len(directions)))
    needs = ([f"need_{name}" for name in gradients] + ["false"] * (7 - len(gradients))
             if order else ["false", "false", "false", "true", "false", "false", "false"])
    call = f"run_staged({', '.join(values)},\n                                 {', '.join(needs)})"
    if not order:
        return f"at::Tensor run({args}) {{\n    return {call}[3];\n}}\n"
    outputs = ", ".join(f"result(grads[{i}])" for i in range(len(gradients)))
    return f"""pybind11::tuple run(
    {args}
) {{
    const auto grads = {call};
    return pybind11::make_tuple({outputs});
}}
"""


@dataclass
class _WalkFrame:
    position: int
    stack: int
    coupling: int
    first_step: int
    fused: bool
    cost: int
    limit: int = 0


def depth_first_plan(meta, limits, graph, root_factors, projection, parent_budget, *, reverse=True):
    """Keep a CG jet alive through its descendants and then reuse its slot."""
    dag = graph
    nodes = dag["nodes"]
    blocks = dag["local_cg"]
    roots_by_node = defaultdict(list)
    reachable = reachable_cg_spines(nodes, dag["roots"])
    for root in dag["roots"]:
        roots_by_node[root["node_id"]].append((root["selected_basis_id"], root["output_component_offset"]))
    children = defaultdict(list)
    parents = []
    for index in sorted(reachable):
        node = nodes[index]
        if node["kind"] == "input":
            parents.append(index)
        else:
            if nodes[node["right_id"]]["kind"] != "input":
                return None
            children[node["left_id"]].append(index)

    rows, edges, metadata_rows = [], [], {}
    groups, steps, couplings, paths = [], [], [], []
    scalar_factors = []

    def root_record(position, basis, output, width):
        factors, scale = root_factors[basis]
        start = len(scalar_factors)
        scalar_factors.extend(factors)
        offset = basis * meta["channels"] if projection is not None else meta["path_offsets"][basis]
        return (position, offset, limits[basis], output, width, start, len(scalar_factors),
                f"Element({scale:.17g})")

    costs, group_limits = [], []
    maximum_live = 0

    def order_siblings(index):
        leaves, branches = defaultdict(list), []
        for child in children[index]:
            leaf = roots_by_node[child]
            if not children[child] and len(leaf) == 1:
                basis, output = leaf[0]
                cg_id = nodes[child]["cg_id"]
                leaves[cg_id, output, limits[basis]].append(child)
            else:
                branches.append(child)
        return [*branches, *(child for family in leaves.values() for child in family)]

    def visit(index, parent, stack):
        nonlocal maximum_live
        live = []
        events = depth_first_lifetimes((index,), order_siblings, roots_by_node.get)
        for phase, node_id, node_roots in events:
            node = nodes[node_id]
            width = node["irrep_dim"]
            if phase == ENTER:
                raw = node["kind"] == "input"
                position = ~node["input_start"] if raw else stack
                frame = _WalkFrame(position, stack, -1, len(steps), False, 0)
                if not raw:
                    block = blocks[node["cg_id"]]
                    row = cg_block_rows(node["cg_id"], block, metadata_rows, rows, edges)
                    left = live[-1].position if live else parent
                    frame.coupling = len(couplings)
                    couplings.append((position, left, nodes[node["right_id"]]["input_start"], width, row))
                    frame.cost = len(block["coefficients"])
                    leaf_roots = roots_by_node[node_id]
                    frame.fused = not children[node_id] and len(leaf_roots) == 1
                    if frame.fused:
                        basis, _ = leaf_roots[0]
                        steps.append((3, frame.coupling, limits[basis], frame.first_step + 1, len(paths)))
                    else:
                        steps.append(None)
                        stack += width
                        maximum_live = max(stack, maximum_live)
                live.append(frame)
            elif phase == ROOT:
                frame = live[-1]
                for basis, output in node_roots:
                    if not frame.fused:
                        steps.append((1, len(paths), 0, 0, 0))
                    paths.append(root_record(frame.position, basis, output, width))
                    frame.cost += width
                    frame.limit = max(frame.limit, limits[basis])
            else:
                frame = live.pop()
                if frame.coupling >= 0 and not frame.fused:
                    if reverse:
                        steps.append((2, frame.coupling, 0, 0, 0))
                    steps[frame.first_step] = (0, frame.coupling, frame.limit, len(steps), 0)
                stack = frame.stack
                if live:
                    live[-1].cost += frame.cost
                    live[-1].limit = max(live[-1].limit, frame.limit)
        return frame.cost, frame.limit

    def split_parent(begin, end, cost, limit):
        # A packed parent is an input. Complete child walks can take
        # independent adjoints of that input and reduce them later.
        budget = parent_budget
        if cost <= budget:
            groups.append((begin, end))
            costs.append(cost)
            group_limits.append(limit)
            return

        def leaf_key(step):
            _, node, channels, _, root = step
            return couplings[node][4], paths[root][3], channels

        def fragment_cost(first, stop):
            amount, active = 0, 0
            for operation, item, channels, _, _ in steps[first:stop]:
                if operation == 1:
                    amount += paths[item][4]
                    active = max(active, paths[item][2])
                elif operation == 0 or operation == 3:
                    _, _, _, width, row = couplings[item]
                    amount += rows[row + width] - rows[row]
                    if operation == 3:
                        amount += width
                    active = max(active, channels)
            return amount, active

        first = begin
        current, active = 0, 0
        i = begin
        while i < end:
            step = steps[i]
            operation = step[0]
            j = step[3] if operation == 0 else i + 1
            if operation == 3:
                key = leaf_key(step)
                while j < end and steps[j][0] == 3 and leaf_key(steps[j]) == key:
                    j += 1
            amount, channels = fragment_cost(i, j)
            if i > first and current + amount > budget:
                groups.append((first, i))
                costs.append(current)
                group_limits.append(active)
                first, current, active = i, 0, 0
            current += amount
            active = max(active, channels)
            i = j
        groups.append((first, end))
        costs.append(current)
        group_limits.append(active)

    for index in parents:
        node = nodes[index]
        if node["input_start"] >= meta["input_dim"]:
            first = len(steps)
            cost, limit = visit(index, ~node["input_start"], 0)
            split_parent(first, len(steps), cost, limit)
            continue
        # Give each first coupling an independent ancestry so that large trees can split across CTAs.
        if roots_by_node[index]:
            first = len(steps)
            limit = 0
            for basis, output in roots_by_node[index]:
                steps.append((1, len(paths), 0, 0, 0))
                paths.append(root_record(~node["input_start"], basis, output, node["irrep_dim"]))
                limit = max(limit, limits[basis])
            groups.append((first, len(steps)))
            costs.append(len(steps) - first)
            group_limits.append(limit)
        for child in children[index]:
            first = len(steps)
            cost, limit = visit(child, ~node["input_start"], 0)
            groups.append((first, len(steps)))
            costs.append(cost)
            group_limits.append(limit)
    tables = [("Group", "CG_GROUPS", groups), ("Step", "CG_STEPS", steps),
              ("Coupling", "CG_NODES", couplings), ("Root", "CG_ROOTS", paths),
              ("int", "CG_ROWS", rows), ("Edge", "CG_EDGES", edges),
              ("int", "CG_SCALAR_FACTORS", scalar_factors or [0])]
    return costs, group_limits, maximum_live, tables


DYNAMIC_COUPLINGS = r'''
template<bool Constant>
__device__ __forceinline__ Edge load_edge(int i) {
    if constexpr (Constant) return CG_HOT_EDGES[i];
    else return CG_EDGES[i];
}

template<bool Adjoint, bool Raw, bool Constant, bool Cached>
__device__ __forceinline__ void visit_edge(
    Workspace ws, Coupling cg, int left_offset, int index, Jet& value
) {
    const auto edge = load_edge<Constant>(index);
    const int lhs = left_offset + edge.left;
    const auto left = Raw ? ws.input(lhs) : ws.value.read(lhs);
    const auto right = ws.right<Cached>(cg.right, edge.right);
    if constexpr (Adjoint) {
        const auto seed = scale(value, edge.coefficient);
        const auto left_gradient = adjoint_product(seed, right);
        if constexpr (Raw) ws.add_input(lhs, left_gradient);
        else ws.adjoint.add(lhs, left_gradient);
        ws.add_right<Cached>(cg.right, edge.right, adjoint_product(seed, left));
    } else {
        value = value + scale(product(left, right), edge.coefficient);
    }
}

template<bool Adjoint, bool Raw, bool Constant, bool Cached>
__device__ __forceinline__ void finish_row(
    Workspace ws, Coupling cg, int left, int out, int begin, int end, Jet prefix
) {
    if constexpr (Adjoint) {
        for (int edge = begin; edge < end; ++edge)
            visit_edge<true, Raw, Constant, Cached>(ws, cg, left, edge, prefix);
    } else {
        Jet suffix{};
        for (int edge = begin; edge < end; ++edge)
            visit_edge<false, Raw, Constant, Cached>(ws, cg, left, edge, suffix);
        ws.value.write(out, prefix + suffix);
        if constexpr (REVERSE) ws.adjoint.write(out, Jet{});
    }
}

template<bool Adjoint, bool Raw, bool Constant, bool Cached>
__device__ __forceinline__ void visit_rows(Coupling cg, PackedJet* jets, int input_count) {
    const Workspace ws(jets, input_count);
    const int left = Raw ? ~cg.left : cg.left;
    const int rows = Constant ? cg.rows : ~cg.rows;
    int row = 0;
    for (; row + 1 < cg.size; row += 2) {
        const int out = cg.value + row;
        int first = CG_ROWS[rows + row], second = CG_ROWS[rows + row + 1];
        const int end_first = second, end_second = CG_ROWS[rows + row + 2];
        Jet a = Adjoint ? ws.adjoint.read(out) : Jet{};
        Jet b = Adjoint ? ws.adjoint.read(out + 1) : Jet{};
        for (; first < end_first && second < end_second; ++first, ++second) {
            visit_edge<Adjoint, Raw, Constant, Cached>(ws, cg, left, first, a);
            visit_edge<Adjoint, Raw, Constant, Cached>(ws, cg, left, second, b);
        }
        finish_row<Adjoint, Raw, Constant, Cached>(ws, cg, left, out, first, end_first, a);
        finish_row<Adjoint, Raw, Constant, Cached>(ws, cg, left, out + 1, second, end_second, b);
    }
    if (row < cg.size) {
        const int out = cg.value + row;
        const int begin = CG_ROWS[rows + row], end = CG_ROWS[rows + row + 1];
        Jet value = Adjoint ? ws.adjoint.read(out) : Jet{};
        for (int edge = begin; edge < end; ++edge)
            visit_edge<Adjoint, Raw, Constant, Cached>(ws, cg, left, edge, value);
        if constexpr (!Adjoint) {
            ws.value.write(out, value);
            if constexpr (REVERSE) ws.adjoint.write(out, Jet{});
        }
    }
}

template<bool Raw, bool Constant, bool Cached>
__device__ __forceinline__ void calculate_rows(Coupling cg, PackedJet* jets, int input_count) {
    visit_rows<false, Raw, Constant, Cached>(cg, jets, input_count);
}

template<bool Raw, bool Constant, bool Cached>
__device__ __forceinline__ void propagate_rows(Coupling cg, PackedJet* jets, int input_count) {
    visit_rows<true, Raw, Constant, Cached>(cg, jets, input_count);
}

''' + "\n\n".join(COUPLING_DISPATCH.substitute(
    qualifier="__noinline__", function=f"{operation}_coupling", operation=f"{operation}_rows",
    parameters="Coupling cg, PackedJet* jets, int input_count", arguments="cg, jets, input_count",
) for operation in ("calculate", "propagate")) + "\n"


def pack_edge_tables(tables, pair_indices_fit=True, element_size=4):
    data = {name: values for _, name, values in tables}
    rows, edges = data["CG_ROWS"], data["CG_EDGES"]
    nodes, steps = data["CG_NODES"], data["CG_STEPS"]
    widths = {start: width for _, _, _, width, start in nodes}
    use_count = defaultdict(int)
    for operation, node, limit, *_ in steps:
        if operation in (0, 3):
            use_count[nodes[node][-1]] += limit
    compact = pair_indices_fit and all(max(l, r) < 65536 for l, r, _ in edges)
    capacity = (64 * 1024) // (2 * element_size) if compact else 0
    hot = set()
    for start in sorted(use_count, key=lambda start: (-use_count[start], start)):
        count = rows[start + widths[start]] - rows[start]
        if count <= capacity:
            hot.add(start)
            capacity -= count
    offsets = [0] * len(rows)
    hot_edges, cold_edges = [], []
    for start, width in sorted(widths.items()):
        target = hot_edges if start in hot else cold_edges
        base = rows[start]
        for i in range(start, start + width + 1):
            offsets[i] = len(target) + rows[i] - base
        target.extend(edges[base:rows[start + width]])
    nodes = [(*node[:-1], node[-1] if node[-1] in hot else ~node[-1]) for node in nodes]
    tables = [(kind, name, values) for kind, name, values in tables
              if name not in ("CG_NODES", "CG_ROWS", "CG_EDGES")]
    pad = [(0, 0, "Element(0)")]
    tables.extend([("Coupling", "CG_NODES", nodes), ("int", "CG_ROWS", offsets),
                   ("Edge", "CG_HOT_EDGES", hot_edges or pad), ("Edge", "CG_EDGES", cold_edges or pad)])
    return tables, compact, bool(hot_edges), bool(cold_edges)


def right_leaf_families(tables, left_sources):
    data = {name: values for _, name, values in tables}
    steps, nodes, roots, rows = (data[name] for name in ("CG_STEPS", "CG_NODES", "CG_ROOTS", "CG_ROWS"))

    def leaf_key(i):
        operation, node, limit, _, root = steps[i]
        if operation != 3:
            return None
        _, left, _, size, row = nodes[node]
        return left_sources[node], left, size, row, limit, roots[root][3]

    for begin, end, *_ in data["CG_GROUPS"]:
        for key, family in groupby(range(begin, end), key=leaf_key):
            if key is None:
                continue
            leaves = list(family)
            if len(leaves) < 2:
                continue
            _, _, size, row, _, _ = key
            edge_table = data.get("CG_HOT_EDGES", data["CG_EDGES"]) if row >= 0 else data["CG_EDGES"]
            row = row if row >= 0 else ~row
            edges = edge_table[rows[row]:rows[row + size]]
            if not edges:
                continue
            width = max(right for _, right, _ in edges) + 1
            if (len(leaves) - 1) * len(edges) <= len(leaves) * width:
                continue
            yield leaves, width


def merge_right_leaf_families(tables, start_slot, left_sources, *, families=None):
    steps = next(values for _, name, values in tables if name == "CG_STEPS")
    if families is None:
        families = right_leaf_families(tables, left_sources)
    members = []
    peak = 0
    for leaves, width in families:
        peak = max(peak, width)
        for i in leaves:
            _, node, limit, advance, root = steps[i]
            flags = int(i == leaves[0]) | (int(i == leaves[-1]) << 1)
            steps[i] = (4, len(members), limit, advance, root)
            members.append((node, start_slot, width, flags))
    return members, peak


@dataclass(frozen=True)
class _PairUse:
    step: int
    pair: int
    node: int
    side: int
    lanes: int
    terminal: bool
    complete: bool


def pair_use_schedule(tables, families, pair_by_input, widths):
    """Record reachable pair operands before assigning local slots."""
    data = {name: values for _, name, values in tables}
    steps, nodes, roots, rows, edges = (data[n] for n in ("CG_STEPS", "CG_NODES", "CG_ROOTS", "CG_ROWS", "CG_EDGES"))
    family_frames = {i: i in (family[0], family[-1]) for family, _ in families for i in family}
    coupling_support = {node: limit for op, node, limit, _, _ in steps if op == 0}
    references = [[] for _ in steps]
    for i, (op, node, limit, _, _) in enumerate(steps):
        uses = references[i]
        if op == 1:
            source, _, limit, *_ = roots[node]
            pair = pair_by_input.get(~source) if source < 0 else None
            if pair is not None:
                uses.append(_PairUse(i, pair, node, -1, limit, False, False))
            continue
        if op == 2:
            limit = coupling_support[node]
        _, left, right, size, row = nodes[node]
        pair_left = pair_by_input.get(~left) if left < 0 else None
        pair_right = pair_by_input.get(right)
        for side, pair in enumerate((pair_left, pair_right)):
            if pair is None or (side == 0 and not family_frames.get(i, True)):
                continue
            complete = False
            if op == 3:
                if i in family_frames:
                    complete = side == 1
                else:
                    complete = sorted(edge[side] for edge in edges[rows[row]:rows[row + size]]) == list(range(widths[pair]))
            uses.append(_PairUse(i, pair, node, side, limit, op == 3, complete))
    return references


def place_pair_lifetimes(uses, widths):
    intervals = ((refs[0].step, pair, refs[-1].step + 1, widths[pair]) for pair, refs in uses.items())
    active = []
    for start, pair, stop, width in sorted(intervals):
        active = [(finish, offset, size) for finish, offset, size in active if finish > start]
        slot = 0
        for _, offset, size in sorted(active, key=lambda entry: entry[1]):
            if slot + width <= offset:
                break
            slot = offset + size
        active.append((stop, slot, width))
        yield pair, start, stop, width, slot


def packed_pair_mode(refs, support, max_uses):
    if len(refs) > max_uses or any(not ref.terminal for ref in refs):
        return 0
    return 2 if len(refs) == 1 and refs[0].complete and refs[0].lanes == support else 1


def leaf_transpose_tables(tables, members, tile_size):
    data = {name: values for _, name, values in tables}
    rows, nodes = data["CG_ROWS"], data["CG_NODES"]
    seed_offsets, seed_edges = [], []
    close_tiles, close_left, close_offsets, close_edges = [], [], [], []
    seed_starts, close_starts, lowered = {}, {}, []
    for coupling, slot, width, flags in members:
        _, _, _, count, encoded = nodes[coupling]
        key = encoded, count
        seed_key = encoded, count, width
        seed_start, close_start = 0, -1
        if flags:
            edges = data["CG_HOT_EDGES" if encoded >= 0 else "CG_EDGES"]
            first = encoded if encoded >= 0 else ~encoded
            output_rows = cg_rows(rows, edges, first, count)
        if flags & 1:
            if seed_key not in seed_starts:
                seed_starts[seed_key] = len(seed_offsets)
                right_rows = [[] for _ in range(width)]
                for output, row in enumerate(output_rows):
                    for l, r, coefficient in row:
                        right_rows[r].append((l, output, coefficient))
                for row in right_rows:
                    seed_offsets.append(len(seed_edges))
                    seed_edges.extend(row)
                seed_offsets.append(len(seed_edges))
            seed_start = seed_starts[seed_key]
        if flags & 2:
            if key not in close_starts:
                close_starts[key] = len(close_tiles)
                for begin in range(0, count, tile_size):
                    first_row = len(close_left)
                    grouped = defaultdict(lambda: [[] for _ in range(tile_size)])
                    for c, row in enumerate(output_rows[begin:begin + tile_size]):
                        for l, r, coefficient in row:
                            grouped[l][c].append((r, coefficient))
                    for l, columns in sorted(grouped.items()):
                        close_left.append((l, len(close_offsets)))
                        for column in columns:
                            close_offsets.append(len(close_edges))
                            close_edges.extend(column)
                        close_offsets.append(len(close_edges))
                    close_tiles.append((first_row, len(close_left)))
            close_start = close_starts[key]
        lowered.append((coupling, slot, width, flags, seed_start, close_start))
    return lowered, seed_offsets, seed_edges, close_tiles, close_left, close_offsets, close_edges


def symmetric_pair_edges(block):
    offsets = block["output_offsets"]
    zeros = [0]
    lhs, rhs, coefficients = [], [], []
    for begin, end in zip(offsets[:-1], offsets[1:], strict=True):
        unique = defaultdict(float)
        edges = zip(block["left_components"][begin:end], block["right_components"][begin:end],
                    block["coefficients"][begin:end], strict=True)
        for left, right, value in edges:
            index = min(left, right), max(left, right)
            unique[index] += value
        for (a, b), value in sorted(unique.items()):
            if value:
                lhs.append(a)
                rhs.append(b)
                coefficients.append(value)
        zeros.append(len(lhs))
    return dict(block, output_offsets=zeros, left_components=lhs, right_components=rhs, coefficients=coefficients)




def emit_raw_pair_products(lines, members, pairs, rows, edges, raw_size, rhs):
    """Keep a bounded set of output rows live while sharing their input products."""
    supports = defaultdict(list)
    for member in members:
        offset, _, _, size, start, limit, *_ = pairs[member]
        supports[limit].extend(enumerate(cg_rows(rows, edges, start, size), offset))
    tile_width = min(8, max(2, (96 - 3 * raw_size) // 4))
    for limit, output_rows in supports.items():
        lines.append(f"    if (ch < {limit}) {{")
        products = [{(a, b) for a, b, _ in terms} for _, terms in output_rows]
        pending = set(range(len(output_rows)))
        while pending:
            first = max(pending, key=lambda i: (len(products[i]), -i))
            pending.remove(first)
            tile = [first]
            used = set(products[first])
            while pending and len(tile) < tile_width:
                next_row = max(pending, key=lambda i: (len(used & products[i]), len(products[i]), -i))
                if not used & products[next_row]:
                    break
                pending.remove(next_row)
                tile.append(next_row)
                used.update(products[next_row])
            lines.append("        {")
            tile_rows = [output_rows[index] for index in tile]
            for offset, _ in tile_rows:
                lines.append(f"            Jet v{offset}{{}};")
            for (a, b), terms in product_seeds(tile_rows).items():
                lines.append(f"            {{ const auto product_value = product(u{a}, u{rhs+b});")
                for offset, coefficient in terms:
                    lines.append(f"              v{offset} = v{offset} + scale(product_value, {coefficient});")
                lines.append("            }")
            for offset, _ in tile_rows:
                lines.append(f"            packed[pair_address(owner, {offset}, PAIR_COMPONENTS)] = "
                             f"pack_jet(v{offset}.value, v{offset}.r, v{offset}.b, v{offset}.rb);")
            lines.append("        }")
        lines.append("    } else {")
        for offset, _ in output_rows:
            lines.append(f"        packed[pair_address(owner, {offset}, PAIR_COMPONENTS)] = pack_jet(0, 0, 0, 0);")
        lines.append("    }")


def emit_pair_kernels(pairs, groups, pair_rows, pair_edges, grad_rows, grad_edges, input_channels, users,
                      parent_partials, tile_products, packed_load, value_limits):
    def zero_rows(member):
        offset, _, _, size, *_ = pairs[member]
        guard = f"if (ch < {value_limits[member]}) " if value_limits else ""
        return (f"        {guard}packed[pair_address(owner, {offset+c}, PAIR_COMPONENTS)] = pack_jet(0, 0, 0, 0);"
                for c in range(size))

    functions = [
        """template<int Width, bool FullSupport, int ComponentStride = 1>
__device__ __forceinline__ void pair_seeds(
    int begin, int end, int channel, int component, PairOwner owner, const PackedJet* partial, Jet* output
) {
    Jet seeds[Width]{};
    const auto* lane = partial + pair_address<true>(owner, component, PAIR_PARTIALS);
    if constexpr (FullSupport) {
        if (begin == end) {
            #pragma unroll
            for (int c = 0; c < Width; ++c) output[c] = Jet{};
            return;
        }
        const auto* first = lane + CG_PAIR_USERS[begin++].partial * Index(32);
        #pragma unroll
        for (int c = 0; c < Width; ++c) {
            const auto v = PACKED_LOAD(first + c * ComponentStride * 32);
            seeds[c] = unpack_jet(v);
        }
        constexpr int prefetch = ComponentStride == 1 || Width * sizeof(PackedJet) <= 16 ? 4 : 2;
        for (; begin + prefetch <= end; begin += prefetch) {
            PackedJet values[prefetch][Width];
            #pragma unroll
            for (int item = 0; item < prefetch; ++item) {
                const auto* ptr = lane + CG_PAIR_USERS[begin + item].partial * Index(32);
                #pragma unroll
                for (int c = 0; c < Width; ++c) values[item][c] = PACKED_LOAD(ptr + c * ComponentStride * 32);
            }
            #pragma unroll
            for (int item = 0; item < prefetch; ++item) {
                #pragma unroll
                for (int c = 0; c < Width; ++c) seeds[c] = seeds[c] + unpack_jet(values[item][c]);
            }
        }
    }
    #pragma unroll 1
    for (int i = begin; i < end; ++i) {
        const auto source = CG_PAIR_USERS[i];
        if (FullSupport || channel < source.limit) {
            const auto* first = lane + source.partial * Index(32);
            #pragma unroll
            for (int c = 0; c < Width; ++c) {
                const auto v = PACKED_LOAD(first + c * ComponentStride * 32);
                seeds[c] = seeds[c] + unpack_jet(v);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < Width; ++c) output[c] = seeds[c];
}""".replace("PACKED_LOAD", packed_load)
    ]
    signatures = {
        "transpose": "const Element* x, const Element* rx, const Element* bx, const PackedJet* packed, PackedJet* partial, Element* dx, Element* drx",
        "pack": "const Element* x, const Element* rx, const Element* bx, PackedJet* packed",
    }
    args = "Index atom, int ch, PairOwner owner"
    for mode in ('transpose', 'pack'):
        call_args = "x, rx, bx, packed, partial, dx, drx" if mode == "transpose" else "x, rx, bx, packed"
        cases = []
        for index, members in enumerate(groups):
            _, left, right, _, _, _, left_size, right_size, _, _, _ = pairs[members[0]]
            repeat = left == right
            raw = [*range(left, left + left_size), *range(right, right + (0 if repeat else right_size))]
            rhs = 0 if repeat else left_size
            full_limit = max(pairs[i][5] for i in members)
            if (left, right) in parent_partials:
                continue
            lines = [f"__device__ __noinline__ void pair_{mode}_{index}({signatures[mode]}, {args}) {{"]
            written = full_limit
            if mode == "pack":
                reader_limits = (limit for member in members for _, limit in users[pairs[member][9]:pairs[member][10]])
                written = max(written, max(reader_limits, default=full_limit))
            lines.append(f"    if (ch >= {written}) return;")
            if written > full_limit:
                lines.append(f"    if (ch >= {full_limit}) {{")
                for member in members:
                    lines.extend(zero_rows(member))
                lines.extend(("        return;", "    }"))
            for c, raw_id in enumerate(raw):
                lines.append(f"    const Jet u{c} = global_raw(x, rx, bx, atom, ch, {raw_id});")
                if mode == "transpose":
                    lines.append(f"    Element g{c} = 0, r{c} = 0;")
            if mode == "pack" and tile_products:
                emit_raw_pair_products(lines, members, pairs, pair_rows, pair_edges, len(raw), rhs)
            else:
                for i, member in enumerate(members):
                    offset, _, _, size, rows, limit, _, _, grows, user_begin, user_end = pairs[member]
                    lines.append(f"    if (ch < {limit}) {{")
                    if mode == "transpose":
                        lines.append(f"        Jet seeds[{size}];")
                        full = str(all(channel_limit >= limit for _, channel_limit in users[user_begin:user_end])).lower()
                        for first in range(0, size, 4):
                            n = min(4, size - first)
                            lines.append(f"        pair_seeds<{n}, {full}>({user_begin}, {user_end}, ch, {first}, owner, partial, seeds + {first});")
                        for c in range(len(raw)):
                            other = rhs if c < left_size else 0
                            for component, raw_id, coeff in grad_edges[grad_rows[grows+c]:grad_rows[grows+c+1]]:
                                lines.append(f"        {{ const Jet v = adjoint_product(seeds[{component}], u{other+raw_id});")
                                lines.append(f"          g{c} = fma({coeff}, v.value, g{c}); r{c} = fma({coeff}, v.r, r{c}); }}")
                    else:
                        for c in range(size):
                            lines.append("        { Jet v{};")
                            for a, b, coeff in pair_edges[pair_rows[rows+c]:pair_rows[rows+c+1]]:
                                lines.append(f"          v = v + scale(product(u{a}, u{rhs+b}), {coeff});")
                            lines.append(f"          packed[pair_address(owner, {offset+c}, PAIR_COMPONENTS)] = pack_jet(v.value, v.r, v.b, v.rb); }}")
                    lines.append("    }")
                    if mode == "pack":
                        lines.append("    else {")
                        lines.extend(zero_rows(member))
                        lines.append("    }")
            if mode == "transpose":
                for c, raw_id in enumerate(raw):
                    lines.extend((
                        f"    if (ch < {input_channels[raw_id]}) {{",
                        f"        const Component component = INPUT[{raw_id}];",
                        "        const Index j = atom * INPUT_SIZE + component.offset + Index(ch) * component.stride;",
                        f"        if (dx && g{c} != 0) atomicAdd(dx + j, g{c});",
                        f"        if (drx && r{c} != 0) atomicAdd(drx + j, r{c});",
                        "    }",
                    ))
            lines.append("}")
            functions.append("\n".join(lines))
            cases.append(f"        case {index}: pair_{mode}_{index}({call_args}, atom, ch, owner); break;")
        functions.append("\n".join((
            f"__device__ __forceinline__ void dispatch_pair_{mode}(int group, {signatures[mode]}, {args}) {{",
            "    switch (group) {",
            *cases,
            "    }",
            "}",
        )))
    return "\n\n".join(functions)



def pack_reusable_prefixes(graph, pairs, limits, input_channels, input_components):
    """Materialize repeatedly used prefixes of a packed left input and a raw right input."""
    nodes = list(graph["nodes"])
    blocks = graph["local_cg"]
    pairs = list(pairs)
    packed = {input_components + pair.offset: pair for pair in pairs}
    levels = dict.fromkeys(packed, 0)
    use = {}
    uses = Counter()
    ancestors = set()
    for root in graph["roots"]:
        i = root["node_id"]
        width = limits[root["selected_basis_id"]]
        while True:
            use[i] = max(use.get(i, 0), width)
            uses[i] += 1
            node = nodes[i]
            if node["kind"] == "input":
                break
            i = node["left_id"]
            ancestors.add(i)
    def packed_operands(index):
        node = nodes[index]
        if node["kind"] != "coupling":
            return None
        left, right = (nodes[node[name]] for name in ("left_id", "right_id"))
        if left["kind"] == right["kind"] == "input":
            a, b = left["input_start"], right["input_start"]
            if a in packed and a != b and (b < input_components or b in packed):
                return a, b
        return None

    def small_recompute_cost(index):
        block = blocks[nodes[index]["cg_id"]]
        _, left, right = block["shape"]
        repeated = max(1, uses[index] - 1)
        return repeated * len(block["coefficients"]) <= left + right

    ancestors = sorted(ancestors)
    initial = [(i, operands) for i in ancestors if (operands := packed_operands(i)) is not None]
    # Compare extra CG edge visits with one pass over the packed operands.
    if all(small_recompute_cost(i) for i, _ in initial):
        return dict(graph, nodes=nodes), pairs
    paired_prefix = any(b in packed for _, (_, b) in initial)
    offset = max((p.offset + p.block["shape"][0] for p in pairs), default=0)
    for i in ancestors:
        operands = packed_operands(i)
        if operands is None:
            continue
        a, b = operands
        pair = packed[a]
        node = nodes[i]
        block = blocks[node["cg_id"]]
        width = node["irrep_dim"]
        level = max(levels[a], levels.get(b, -1))
        if level and (not paired_prefix or len(block["coefficients"]) < (2 if uses[i] >= 2 else 4) * width):
            continue
        right = packed.get(b)
        limit = min(use[i], pair.limit, right.limit if right is not None else input_channels[b])
        item = pair._replace(offset=offset, left=a, right=b, block=block, limit=limit)
        packed_input = input_components + offset
        pairs.append(item)
        packed[packed_input] = item
        levels[packed_input] = level + 1
        nodes[i] = dict(kind="input", input_start=packed_input, irrep_dim=width)
        offset += width
    return dict(graph, nodes=nodes), pairs



REGISTER_SQUARE = """template<bool Raw>
__device__ __forceinline__ Jet accumulate_square(Jet sum, Jet x, Element coefficient) {
    const Element value = fma(coefficient * x.value, x.value, sum.value);
    if constexpr (DERIVATIVE_ORDER <= 1) return {value, 0, 0, 0};
    const Element twice = Element(2) * coefficient;
    const Element r = fma(twice * x.value, x.r, sum.r);
    if constexpr (DERIVATIVE_ORDER == 2) return {value, r, 0, 0};
    const Element b = fma(twice * x.value, x.b, sum.b);
    Element rb = fma(twice * x.r, x.b, sum.rb);
    if constexpr (!Raw) rb = fma(twice * x.value, x.rb, rb);
    return {value, r, b, rb};
}
"""


def emit_register_walk(tables, pair_events, group_pairs, pairs, limits, leaf_members, direct_modes, *,
                       small_walk, input_layout, element_size, register_input_adjoint=False, channel_windows=False,
                       inline_projection=None, reverse_projection=False, mixed_prefix=False,
                       work_budget=REGISTER_GROUP_WORK, load_weights_on_use=False, prune_prefix=False,
                       split_step=0, all_register_groups=False, private_input_adjoint=False, early_store_budget=None,
                       forward_weight_cache=False, input_supports=None, group_weight_mix=False, fold_parameter_guard=False,
                       fuse_accumulation=False, mark_input_phases=False, shared_group_adjoints=(),
                       optimize_raw_rows=False, gather_raw_transpose=False):
    data = {name: values for _, name, values in tables}
    groups, steps, nodes, roots = (data[name] for name in ("CG_GROUPS", "CG_STEPS", "CG_NODES", "CG_ROOTS"))
    rows = data["CG_ROWS"]

    raw_walk = small_walk or private_input_adjoint

    def coefficients(index):
        _, left, right, size, row = nodes[index]
        edges = data["CG_HOT_EDGES" if row >= 0 else "CG_EDGES"]
        start = row if row >= 0 else ~row
        result = cg_rows(rows, edges, start, size)
        if channel_windows and left < 0 and ~left == right:
            result = [list(symmetric_edges(terms)) for terms in result]
        if private_input_adjoint and element_size == 4:
            from ctypes import c_float
            result = [[(a, b, f"Element({c_float(float(c[8:-1])).value:.9g})") for a, b, c in row]
                      for row in result]
        return result

    def group_cost(group):
        begin, end, _, _ = groups[group]
        value_edges = adjoint_edges = 0
        for marker, index, _, _ in steps[begin:end]:
            operation = marker & 7
            if operation == 4:
                node, _, width, flags = leaf_members[index]
                value_edges += width + flags.bit_count() * sum(map(len, coefficients(node)))
            elif operation in (0, 3):
                value_edges += sum(map(len, coefficients(index)))
            elif operation == 2:
                adjoint_edges += sum(map(len, coefficients(index)))
        return value_edges + adjoint_edges, value_edges

    signature = ("Parameters params, Index atom, int channel, bool valid, PackedJet* jets, "
                 "int input_count, const PackedJet* packed, PackedJet* partial")
    workspace = "Workspace ws(jets, input_count)"
    short_arg = ""
    attributes = "<UnitAttribute>" if small_walk or channel_windows else ""
    if small_walk:
        signature += ", Element* local, RawFeatures raw"
        workspace = "Workspace ws(jets, input_count, local)"
        short_arg = ", local, raw"
    if private_input_adjoint:
        signature += ", Element* input_adjoint = nullptr, Element* output_seeds = nullptr"
        workspace = "Workspace ws(jets, input_count, nullptr, input_adjoint, output_seeds)"
        short_arg = ", input_adjoint, output_seeds"
    functions, cases = [], []
    terminal_inputs = ()
    remaining = max(18 * work_budget if all_register_groups else 2600, work_budget)
    slot_limit = 64 if work_budget > REGISTER_GROUP_WORK else 42
    uses_square = False
    uniform_support = () if channel_windows or mixed_prefix else ((0,) if small_walk else (0, 3, 4))
    costs = [group_cost(i) for i in range(len(groups))]
    for index in sorted(range(len(groups)), key=lambda i: (-costs[i][0], i)):
        begin, end, event_begin, event_end = groups[index]
        amount, value_work = costs[index]
        # A register window budgets each coupling once. The emitted adjoints
        # still count toward the total instruction budget for the kernel.
        window_work = value_work if private_input_adjoint else amount
        if amount > remaining or window_work > work_budget or (
                amount < 32 and not (small_walk or register_input_adjoint or channel_windows or all_register_groups)):
            continue
        if any((marker & 7) in uniform_support and (marker >> 3) != limits[index]
               for marker, *_ in steps[begin:end]):
            continue
        slots = set()
        direct_values, direct_adjoint = {}, {}
        code = []
        raw_updates, final_updates, raw_registers = set(), {}, set()
        raw_reads = set()

        def finish_step():
            for component in raw_updates:
                final_updates[component] = len(code)
            raw_updates.clear()

        def jet(prefix, slot):
            slots.add(slot)
            return f"{prefix}{slot}"

        def value(slot):
            if slot in direct_values:
                return f"read_packed_jet(packed, owner, {direct_values[slot]})"
            if slot < 0:
                raw_reads.add(~slot)
                return f"ws.input({~slot})"
            return jet("v", slot)

        def raw_register(component):
            raw_registers.add(component)
            return f"raw_adj_{component}"

        def accumulate(slot, expression, indent="        "):
            if slot < 0:
                raw_updates.add(~slot)
                if register_input_adjoint or ~slot in shared_group_adjoints:
                    target = raw_register(~slot)
                    code.append(f"{indent}{{ const Jet update = {expression}; {target}.x += update.value; "
                                f"{target}.y += update.r; }}")
                else:
                    code.append(f"{indent}ws.add_input({~slot}, {expression});")
            elif slot in direct_adjoint:
                offset = direct_adjoint[slot]
                code.append(f"{indent}if (partial) write_partial(partial + pair_address<true>(owner, {offset}, PAIR_PARTIALS), 0, {expression});")
            else:
                name = jet("a", slot)
                code.append(f"{indent}{name} = {name} + {expression};")

        def process_events(first, last):
            for _, entry, start in pair_events[first:last]:
                pair, slot, partial, _ = group_pairs[entry]
                position, _, _, size, *_ = pairs[pair]
                mode = direct_modes[entry]
                if start:
                    for c in range(size):
                        component = slot + c
                        if mode:
                            direct_values[component] = position + c
                        else:
                            code.append(f"    {jet('v', component)} = read_packed_jet(packed, owner, {position+c});")
                        if mode == 2:
                            direct_adjoint[component] = partial + c
                        else:
                            code.append(f"    {jet('a', component)} = Jet{{}};")
                else:
                    for c in range(size):
                        component = slot + c
                        if mode:
                            del direct_values[component]
                        if mode == 2:
                            del direct_adjoint[component]
                            continue
                        seed = jet("a", component)
                        code.append(f"    if (partial) partial[pair_address<true>(owner, {partial+c}, PAIR_PARTIALS)] = "
                                    f"pack_jet({seed}.value, {seed}.r, {seed}.b, {seed}.rb);")

        def left_slot(encoded, i):
            return encoded + i if encoded >= 0 else encoded - i

        def right_slot(encoded, i):
            return ~encoded + i if encoded < 0 else ~(encoded + i)

        def square(sum_, slot, coefficient):
            nonlocal uses_square
            uses_square = True
            raw = "true" if slot < 0 else "false"
            return f"accumulate_square<{raw}>({sum_}, {value(slot)}, {coefficient})"

        def row_value(left, right, edges):
            terms, total = [], "Jet{}"
            for a, b, coefficient in edges:
                lhs, rhs = left_slot(left, a), right_slot(right, b)
                raw_pair = raw_walk and max(lhs, rhs) < 0
                if raw_walk and lhs == rhs:
                    term = square(total, lhs, coefficient)
                elif fuse_accumulation:
                    add = "add_raw_product" if raw_pair else "add_product"
                    term = f"{add}({total}, {value(lhs)}, scale({value(rhs)}, {coefficient}))"
                else:
                    mul = "add_raw_product(Jet{}, " if raw_pair else "product("
                    term = f"scale({mul}{value(lhs)}, {value(rhs)}), {coefficient})"
                if fuse_accumulation:
                    total = term
                else:
                    terms.append(term)
            return total if fuse_accumulation else (" + ".join(terms) or total)

        def factored_row(left, right, edges):
            groups, flipped = factor_common_operand(edges)
            by_scale = coefficients_by_magnitude(edges)
            factor_scale = len(by_scale) < len(groups)
            if factor_scale and optimize_raw_rows and left < 0 <= right:
                # Raw products use seven FMAs. Their input and output scales
                # span three and four live fields, respectively.
                operand_work = 7 * len(groups) + 3 * len(edges)
                scale_work = 7 * len(edges) + 4 * len(by_scale)
                factor_scale = scale_work < operand_work
            if factor_scale:
                groups = by_scale
            if len(groups) == len(edges):
                return row_value(left, right, edges)

            lhs = lambda a: value(left_slot(left, a))
            rhs = lambda b: value(right_slot(right, b))
            total = "Jet{}"
            for key, members in groups.items():
                if factor_scale:
                    partial = "Jet{}"
                    for a, b, negative in members:
                        first, second = left_slot(left, a), right_slot(right, b)
                        if raw_walk and first == second:
                            partial = square(partial, first, "Element(-1)" if negative else "Element(1)")
                        else:
                            other = f"scale({rhs(b)}, Element(-1))" if negative else rhs(b)
                            add = "add_raw_product" if raw_walk and max(first, second) < 0 else "add_product"
                            partial = f"{add}({partial}, {lhs(a)}, {other})"
                    total = f"({total} + scale({partial}, Element({key})))"
                else:
                    operand, other = (rhs, lhs) if flipped else (lhs, rhs)
                    partial = " + ".join(f"scale({other(c)}, {coefficient})" for c, coefficient in members)
                    add = "add_raw_product" if raw_walk and left < 0 <= right else "add_product"
                    total = f"{add}({total}, {operand(key)}, {partial})"
            return total

        def row_reverse(left, right, edges, seed, indent="        "):
            for a,b,c in edges:
                lhs, rhs = left_slot(left, a), right_slot(right, b)
                scale = f"scale({seed}, {c})"
                transpose_edge(lhs, rhs, scale, value(lhs), value(rhs), indent)

        def transpose_edge(lhs, rhs, seed, left, right, indent):
            def add(slot, grad, operand, operand_slot):
                if slot < 0 and (register_input_adjoint or ~slot in shared_group_adjoints):
                    target = raw_register(~slot)
                    staged = ~slot in shared_group_adjoints
                    if staged:
                        raw_updates.add(~slot)
                    raw = "true" if staged and operand_slot < 0 else "false"
                    code.append(f"{indent}{target} = add_raw_adjoint<{raw}>({target}, {grad}, {operand});")
                elif raw_walk and slot < 0:
                    raw_updates.add(~slot)
                    raw = "<true>" if operand_slot < 0 else ""
                    code.append(f"{indent}ws.add_input_product{raw}({~slot}, {grad}, {operand});")
                else:
                    accumulate(slot, f"adjoint_product({grad}, {operand})", indent)

            for target, source, scale in product_adjoint(lhs, rhs):
                gradient = f"scale({seed}, Element({scale}))" if scale != 1 else seed
                add(target, gradient, right if source == rhs else left, source)

        def combine_seeded_row(left, right, edges, seed="seed", emit_value=True, indent="                "):
            if not (private_input_adjoint or fuse_accumulation):
                return False
            groups, _ = factor_common_operand(
                (left_slot(left, a), right_slot(right, b), coefficient) for a, b, coefficient in edges
            )
            if len(groups) == len(edges):
                return False
            if emit_value:
                code.append(f"{indent}Jet sum{{}};")
            inner = indent + "    "
            for common, terms in groups.items():
                common_value = value(common)
                code.append(indent + "{")
                if len(terms) == 1:
                    other, coefficient = terms[0]
                    operand = value(other)
                    if emit_value:
                        if fuse_accumulation:
                            add = "add_raw_product" if max(common, other) < 0 else "add_product"
                            term = f"{add}(sum, {common_value}, scale({operand}, {coefficient}))"
                        else:
                            term = f"sum + scale(product({common_value}, {operand}), {coefficient})"
                        code.append(f"{inner}sum = {term};")
                    transpose_edge(common, other, f"scale({seed}, {coefficient})", common_value, operand, inner)
                else:
                    mixed = " + ".join(f"scale({value(other)}, {coeff})" for other, coeff in terms)
                    code.append(f"{inner}const Jet mixed_row = {mixed};")
                    if emit_value:
                        op = "add_raw_product" if common < 0 and all(other < 0 for other, _ in terms) else "add_product"
                        code.append(f"{inner}sum = {op}(sum, {common_value}, mixed_row);")
                    accumulate(common, f"adjoint_product({seed}, mixed_row)", inner)
                    code.append(f"{inner}const Jet shared_seed = adjoint_product({seed}, {common_value});")
                    for other, coefficient in terms:
                        accumulate(other, f"scale(shared_seed, {coefficient})", inner)
                code.append(indent + "}")
            return True

        def transpose_raw_destinations(left, right, slot, rows):
            by_destination = defaultdict(list)
            for c, edges in enumerate(rows):
                for a, b, coefficient in edges:
                    lhs, rhs = left_slot(left, a), right_slot(right, b)
                    for target, operand, scale in product_adjoint(lhs, rhs):
                        weight = f"(Element({scale}) * {coefficient})" if scale != 1 else coefficient
                        by_destination[~target].append((c, operand, weight))
            if 2 * sum(map(len, rows)) < 3 * (4 * len(rows) + 2 * len(by_destination)):
                return False
            ordered = sorted(by_destination, key=lambda i: (max(c for c, _, _ in by_destination[i]), i))
            for component in ordered:
                raw_updates.add(component)
                staged = component in shared_group_adjoints
                destination = raw_register(component) if staged else "adjoint"
                code.append("        {")
                if not staged:
                    code.append(f"            TwoFields adjoint = ws.dx.read({component});")
                groups, by_raw = factor_common_operand(by_destination[component])
                for common, terms in groups.items():
                    if by_raw:
                        seed = " + ".join(f"scale({jet('a', slot+c)}, {weight})" for c, weight in terms)
                        raw = value(common)
                    else:
                        seed = jet("a", slot+common)
                        raw = " + ".join(f"scale({value(operand)}, {weight})" for operand, weight in terms)
                    code.append(f"            {destination} = add_raw_adjoint<true>({destination}, {seed}, {raw});")
                if not staged:
                    code.append(f"            ws.dx.write({component}, adjoint.x, adjoint.y);")
                code.append("        }")
            return True

        def transpose_rows(left, right, slot, rows):
            if gather_raw_transpose and left < 0 <= right and transpose_raw_destinations(left, right, slot, rows):
                return
            pending = defaultdict(list)
            if optimize_raw_rows and left < 0 <= right:
                products = product_seeds(enumerate(rows))
                repeated = {pair: seeds for pair, seeds in products.items() if len(seeds) > 1}
                saved = sum(len(seeds) - 1 for seeds in repeated.values())
                if 8 * saved >= sum(map(len, rows)):
                    # Finish a shared product at its last output row.
                    for pair, seeds in repeated.items():
                        pending[seeds[-1][0]].append((pair, seeds))
                    rows = [[edge for edge in edges if edge[:2] not in repeated] for edges in rows]
            for c, edges in enumerate(rows):
                seed = jet("a", slot+c)
                if not combine_seeded_row(left, right, edges, seed, emit_value=False, indent="        "):
                    row_reverse(left, right, edges, seed)
                for (a, b), seeds in pending[c]:
                    combined = " + ".join(f"scale({jet('a', slot + q)}, {coeff})" for q, coeff in seeds)
                    lhs, rhs = left_slot(left, a), right_slot(right, b)
                    code.append(f"        {{ const Jet edge_seed = {combined};")
                    transpose_edge(lhs, rhs, "edge_seed", value(lhs), value(rhs), "            ")
                    code.append("        }")

        widths, seen = {}, Counter()
        statements = []
        group_weights = []
        projected = {}
        projected_members = {}
        physical_widths = {}
        remaining_uses = Counter()
        pending_weights = set()

        def weight_declaration(physical):
            width = physical_widths[physical]
            mix = (f"mix_forward_weights<UnitAttribute>(params, {physical} + channel)"
                   if forward_weight_cache else f"mix_weights{attributes}(params, atom, {physical} + channel)")
            return f"    const Jet weight{physical} = channel < {width} ? {mix} : Jet{{}};"

        if inline_projection:
            for marker, item, target, _ in steps[begin:end]:
                operation = marker & 7
                if operation in (1, 3, 4):
                    _, offset, width, *_ = roots[item if operation == 1 else target]
                    widths[offset] = max(widths.get(offset, 0), width)
                    seen[offset] += 1
            projection_rows, meta = inline_projection
            for offset, width in widths.items():
                terms = projection_rows[offset // meta["channels"]]
                members = tuple((meta["path_offsets"][path], coefficient) for path, coefficient in terms)
                projected_members[offset] = members
                projected[offset] = " + ".join(f"scale(weight{physical}, Element({coefficient:.17g}))"
                                               for physical, coefficient in members) or "Jet{}"
                for path, _ in terms:
                    physical = meta["path_offsets"][path]
                    count = min(meta["path_channels"][path], width)
                    physical_widths[physical] = max(physical_widths.get(physical, 0), count)
                    remaining_uses[physical] += seen[offset]
            if load_weights_on_use:
                pending_weights.update(physical_widths)
            else:
                statements = [weight_declaration(physical) for physical in physical_widths]
                if reverse_projection:
                    statements.extend(f"    Jet weight_grad{physical}{{}};" for physical in physical_widths)
        event = event_begin
        prefix_limits = {}
        if split_step:
            code.append("    if (gridDim.z == 1 || blockIdx.z == 0) {")
        for step, (marker, item, target, last) in enumerate(steps[begin:end], start=begin):
            if mark_input_phases:
                code.append(cg_emit.SHARED_INPUT_PHASE)
            if split_step and step == split_step:
                code.extend(("    }", "    if (gridDim.z == 1 || blockIdx.z == 1) {"))
            process_events(event, last)
            event = last
            operation = marker & 7
            if operation in (0, 2, 3):
                slot, left, right, size, _ = nodes[item]
                coupling_rows = coefficients(item)
            if operation in (0, 2):
                if channel_windows or prune_prefix:
                    if operation == 0:
                        prefix_limits[item] = marker >> 3
                    limit = prefix_limits[item]
                    condition = f"valid && channel < {limit}" if limit < limits[index] else "valid"
                else:
                    condition = "valid"
                code.append(f"    if ({condition}) {{")
                if operation == 0:
                    row = factored_row if small_walk or channel_windows else row_value
                    for c, edges in enumerate(coupling_rows):
                        code.append(f"        {jet('v', slot+c)} = {row(left, right, edges)};")
                        code.append(f"        {jet('a', slot+c)} = Jet{{}};")
                else:
                    transpose_rows(left, right, slot, coupling_rows)
                code.append("    }")
                finish_step()
                continue
            root = roots[item if operation == 1 else target]
            position, weight, limit, output, size, *_ = root
            mix = f"root_mix{attributes}(ws, params, root, atom, channel)"
            if group_weight_mix:
                mixed_weight = f"root_weights.values[{len(group_weights)}]"
                group_weights.append((weight, limit))
                mix = (f"root_mix_from_base(ws, root, dense ? {mixed_weight} : "
                       f"mix_active_weight{attributes}(params, root.weight + channel))")
            if inline_projection:
                for physical, _ in projected_members[weight]:
                    if physical in pending_weights:
                        pending_weights.remove(physical)
                        code.append(weight_declaration(physical))
                        if reverse_projection:
                            code.append(f"    Jet weight_grad{physical}{{}};")
                mix = f"root_mix_from_base(ws, root, {projected[weight]})"
            enabled = f"valid && channel < {limit}"
            if small_walk:
                enabled = "true" if limit == limits[index] else f"channel < {limit}"
            code.extend((
                "    {",
                f"        constexpr Root root{{{', '.join(map(str, root))}}};",
                f"        const bool enabled = {enabled};",
                "        Jet weight_adjoint{};",
                "        if (enabled) {",
                f"            const auto mix = {mix};",
            ))
            if operation == 4:
                coupling, base, width, flags = leaf_members[item]
                _, left, right, _, _ = nodes[coupling]
                coupling_rows = coefficients(coupling)
                if flags & 1:
                    for c in range(width):
                        code.append(f"            {jet('v', base+c)} = Jet{{}};")
                        code.append(f"            {jet('a', base+c)} = Jet{{}};")
                    for c, edges in enumerate(coupling_rows):
                        q = output + c
                        code.append(f"            {{ const Jet seed = ws.output_seed({q});")
                        for a, b, coefficient in edges:
                            accumulate(base + b, f"adjoint_product(scale(seed, {coefficient}), {value(left_slot(left, a))})", "                ")
                        code.append("            }")
                for c in range(width):
                    rhs = right_slot(right, c)
                    seed = jet("a", base + c)
                    mixed = jet("v", base + c)
                    code.append(f"            {{ const Jet v = {value(rhs)};")
                    code.append(f"                weight_adjoint = weight_adjoint + adjoint_product({seed}, v);")
                    accumulate(rhs, f"adjoint_product({seed}, mix.mixed)", "                ")
                    code.append(f"                {mixed} = {mixed} + product(v, mix.mixed);")
                    code.append("            }")
                if flags & 2:
                    for c, edges in enumerate(coupling_rows):
                        q = output + c
                        code.append(f"            {{ const Jet seed = ws.output_seed({q}); Element dg = 0;")
                        for a, b, coefficient in edges:
                            lhs = left_slot(left, a)
                            mixed = jet("v", base + b)
                            code.append(f"                dg = fma({coefficient}, product({value(lhs)}, {mixed}).output_direction(), dg);")
                            accumulate(lhs, f"adjoint_product(scale(seed, {coefficient}), {mixed})", "                ")
                        code.append(f"                ws.add_output({q}, dg);")
                        code.append("            }")
            else:
                for c in range(size):
                    code.append("            {")
                    if operation == 1:
                        slot = left_slot(position, c)
                        code.append(f"                const Jet seed = seed_component(ws, {output+c}, {value(slot)}, mix.mixed, weight_adjoint);")
                        accumulate(slot, "seed", "                ")
                    else:
                        q = output + c
                        terms = coupling_rows[c]
                        code.extend((
                            f"                const Jet output_seed = ws.output_seed({q});",
                            "                const Jet seed = adjoint_product(output_seed, mix.mixed);",
                        ))
                        if not combine_seeded_row(left, right, terms):
                            code.append(f"                const Jet sum = {factored_row(left, right, terms)};"
                                        if small_walk or channel_windows else "                Jet sum{};")
                            for a, b, coefficient in terms:
                                lhs, rhs = left_slot(left, a), right_slot(right, b)
                                code.append(f"                {{ const Jet a = {value(lhs)}, b = {value(rhs)};")
                                if not (small_walk or channel_windows):
                                    code.append(f"                   sum = sum + scale(product(a, b), {coefficient});")
                                code.append(f"                   const Jet edge_seed = scale(seed, {coefficient});")
                                transpose_edge(lhs, rhs, "edge_seed", "a", "b", "                   ")
                                code.append("                }")
                        code.append(f"                ws.add_output({q}, product(mix.mixed, sum).output_direction());")
                        code.append("                weight_adjoint = weight_adjoint + adjoint_product(output_seed, sum);")
                    code.append("            }")
            code.append("            weight_adjoint = root_parameter_adjoint(ws, root, mix, weight_adjoint);")
            if fold_parameter_guard and not reverse_projection:
                code.append(f"            parameter_gradients{attributes}(ws, params, atom, {weight} + channel, "
                            "weight_adjoint, true);")
            code.append("        }")
            if reverse_projection:
                for physical, coefficient in projected_members[weight]:
                    code.append(f"        weight_grad{physical} = weight_grad{physical} + "
                                f"scale(weight_adjoint, Element({coefficient:.17g}));")
                    remaining_uses[physical] -= 1
                    if remaining_uses[physical] == 0:
                        code.append(f"        parameter_gradients{attributes}(ws, params, atom, {physical} + channel, "
                                    f"weight_grad{physical}, channel < {physical_widths[physical]});")
            elif not fold_parameter_guard:
                code.append(f"        parameter_gradients{attributes}(ws, params, atom, {weight} + channel, "
                            "weight_adjoint, enabled);")
            code.append("    }")
            start, end_factors = root[5:7]
            raw_updates.update(data["CG_SCALAR_FACTORS"][start:end_factors] if start >= 0 else (~start,))
            finish_step()
        if split_step:
            code.append("    }")
        process_events(event, event_end)
        if len(slots) > slot_limit:
            continue
        remaining -= amount
        fields = [f"    Jet v{slot}{{}}, a{slot}{{}};" for slot in sorted(slots)]
        group_stores = defaultdict(list)
        for raw in sorted(raw_registers):
            fields.append(f"    TwoFields raw_adj_{raw}{{}};")
            store = f"    ws.add_input({raw}, Jet{{raw_adj_{raw}.x, raw_adj_{raw}.y, 0, 0}});"
            if raw in shared_group_adjoints:
                group_stores[final_updates.get(raw, len(code))].append(store)
            else:
                code.append(store)
                final_updates[raw] = len(code)
        for position, stores in sorted(group_stores.items(), reverse=True):
            code[position:position] = stores
        function_qualifier = "__forceinline__" if small_walk or private_input_adjoint else "__noinline__"
        function_template = "template<bool UnitAttribute = false>\n" if small_walk or channel_windows else ""
        if small_walk:
            stores = defaultdict(list)
            for component in range(len(input_layout)):
                store = stores[final_updates.get(component, len(code))]
                store.append(component)
            if early_store_budget is not None:
                # Bound early writeback by the excess private planes.
                remaining_stores = early_store_budget
                terminal = []
                for offset, components in sorted(stores.items()):
                    if offset == len(code) or len(components) > remaining_stores:
                        remaining_stores = 0
                        terminal.extend(stores.pop(offset))
                    else:
                        remaining_stores -= len(components)
                terminal_inputs = tuple(sorted(terminal))
            for offset in sorted(stores, reverse=True):
                writes = [
                    f"        ws.finish_input({i}, Component{{{', '.join(map(str, input_layout[i]))}}}, raw);"
                    for i in stores[offset]
                ]
                code[offset:offset] = ["    if constexpr (STREAM_GRADIENTS) {", *writes, "    }"]
        weight_setup = ()
        if group_weights:
            count = len(group_weights)
            entries = ", ".join(f"{{{weight}, {limit}}}" for weight, limit in group_weights)
            weight_setup = (
                "    const bool dense = !UnitAttribute && params.active_element < 0;",
                f"    const RootWeightGroup<{count}> root_weights = dense ? "
                f"mix_dense_group(params, atom, channel, RootWeights<{count}>{{{{{entries}}}}})"
                f" : RootWeightGroup<{count}>{{}};",
            )
        functions.append("\n".join((
            f"{function_template}__device__ {function_qualifier} void register_group_{index}({signature}) {{",
            "    if (!valid) return;",
            *weight_setup,
            f"    const {workspace};",
            "    const PairOwner owner{atom, channel, atom * CHANNELS + channel};",
            *fields, *statements, *code, "}",
        )))
        if input_supports is not None:
            input_supports[index] = raw_reads | final_updates.keys()
        mode = "<UnitAttribute>" if channel_windows else ""
        cases.append(f"        case {index}: register_group_{index}{mode}(params, atom, channel, valid, jets, input_count, packed, partial{short_arg}); return true;")
    functions.append("\n".join((
        ("template<bool UnitAttribute = false>\n" if channel_windows else "")
        + f"__device__ __forceinline__ bool run_register_group(int index, {signature}) {{",
        "    switch (index) {", *cases, "    }", "    return false;", "}",
    )))
    if uses_square:
        functions.insert(0, REGISTER_SQUARE)
    return "\n\n".join(functions), len(cases), terminal_inputs


def planned_group_work(groups, support, steps, nodes, roots, rows, leaf_members):
    """Count the issued CG rows and their active lanes after leaf fusion."""
    for (first, stop, *_), channels in zip(groups, support, strict=True):
        issued = active = 0
        node_limits = {}
        for operation, item, limit, _, _ in steps[first:stop]:
            if operation == 1:
                count = roots[item][4]
                limit = roots[item][2]
            else:
                count, repeats = 0, 1
                if operation == 4:
                    item, _, count, flags = leaf_members[item]
                    repeats = flags.bit_count()
                if operation == 0:
                    node_limits[item] = limit
                elif operation == 2:
                    limit = node_limits.get(item, channels)
                _, _, _, width, row = nodes[item]
                row = row if row >= 0 else ~row
                count += repeats * (rows[row + width] - rows[row])
            issued += count
            active += count * limit
        yield issued, active


def rebalance_issued_work(cuts, cohorts, work):
    for offset, max_slices, expected, *_ in cohorts:
        slices = min(expected, max_slices)
        if slices < 2:
            continue
        first, last = cuts[offset:offset + 2]
        costs = work[first:last]
        balance = balanced_cuts(costs, max_slices, refine=True)
        row = (slices - 1) * (max_slices + 1)
        current = [cut - first for cut in cuts[offset + row:offset + row + slices + 1]]
        proposed = balance[row:row + slices + 1]

        def peak(bounds):
            return max(sum(costs[a:b]) for a, b in zip(bounds, bounds[1:]))

        if 4 * peak(proposed) <= 3 * peak(current):
            cuts[offset:offset + len(balance)] = [first + cut for cut in balance]


def plan_slice_owners(cuts, cohorts, work, limits, tile, cache_bytes):
    """Use the existing slice budget where the channel tiles have CG work."""
    from .backward import channel_slice_counts, ordered_slices

    plans = []
    estimated_table = 0
    for offset, cap, _, tiles, *_ in cohorts:
        first, end = cuts[offset:offset + 2]
        live = [[group for group in range(first, end) if ch * tile < limits[group]] for ch in range(tiles)]
        references = sum(map(len, live))
        if min(tiles * cap, references) > 65535:
            return None
        cost = [sum(work[group] for group in row) for row in live]
        skewed = cap > 1 and 2 * tiles * max(cost) > 3 * sum(cost)
        plans.append((skewed, live, cost))
        estimated_table += 12 * tiles * cap * (cap + 1) // 2 + 4 * cap * references
    if not any(skewed for skewed, _, _ in plans) or (cache_bytes and 4 * estimated_table > cache_bytes):
        return None

    offsets, tasks, groups, bases = [0], [], [], []
    for cohort, (skewed, live, cost) in zip(cohorts, plans, strict=True):
        offset, cap, _, tiles, *_ = cohort
        bases.append(len(offsets) - 1)
        allocation = channel_slice_counts(live, cost, cap) if skewed else [()] * cap
        for level, parts in enumerate(allocation, 1):
            if skewed:
                windows = ((ch, window) for ch, row in enumerate(live)
                           for window in ordered_slices(row, work, parts[ch]))
            else:
                start = offset + (level - 1) * (cap + 1)
                bounds = cuts[start:start + level + 1]
                windows = ((ch, (g for g in range(first, last) if ch * tile < limits[g]))
                           for first, last in zip(bounds, bounds[1:]) for ch in range(tiles))
            for channel, window in windows:
                begin = len(groups)
                groups.extend(window)
                if begin < len(groups):
                    tasks.append((channel, begin, len(groups)))
            offsets.append(len(tasks))
    return bases, offsets, tasks, groups


def contraction_work(meta, plan):
    graph, factors, limits, projection, pairs = plan
    shared_prefixes = any(pair.left >= meta["input_dim"] for pair in pairs)
    schedule = depth_first_plan(meta, limits, graph, factors, projection, 1024 if shared_prefixes else 384)
    if schedule is None:
        return float("inf"), float("inf"), float("inf")
    _, support, live, tables = schedule
    tables, *_ = pack_edge_tables(tables)
    arrays = {name: values for _, name, values in tables}
    steps, nodes, roots, groups = (arrays[name] for name in ("CG_STEPS", "CG_NODES", "CG_ROOTS", "CG_GROUPS"))
    leaf_members, _ = merge_right_leaf_families(tables, live, [node[1] for node in nodes])
    rows = arrays["CG_ROWS"]

    work = sum(active for _, active in planned_group_work(
        groups, support, steps, nodes, roots, rows, leaf_members,
    ))

    staged = sum(len(pair.block["coefficients"]) * pair.limit for pair in pairs)
    values = sum(pair.block["shape"][0] * pair.limit for pair in pairs)
    return work, staged, values


def retain_reassociated_pairs(meta, preparation, limits):
    recoupled = preparation.recouple(limits, minimum_degree=3, work_budget=100)
    if recoupled is None:
        return None
    graph, factors = preparation.factored
    width = meta["input_dim"]
    selected = select_reassociated_pair_basis(recoupled, graph, factors, limits, width)
    tree = retain_pair_couplings(selected.graph, selected.pairs, width)
    if tree is None:
        return None
    baseline = graph, factors, limits, None, ()
    candidate = tree, selected.factors, selected.limits, selected.weights, ()
    original_work = contraction_work(meta, baseline)[0]
    local_work = contraction_work(meta, candidate)[0]
    if local_work <= original_work:
        return candidate
    return None


def pack_owner_columns(spans, tiles, *, reserved=0):
    aligned = [(offset, size, (support + 31) // 32) for offset, size, support in spans]
    if sum(size * live for _, size, live in aligned) + reserved * tiles >= sum(
            size for _, size, _ in aligned) * tiles:
        return {}, ()
    offsets, ends = {}, [reserved] * tiles
    column = reserved
    for offset, size, live in sorted(aligned, key=lambda span: (-span[2], span[0])):
        offsets[offset] = column
        column += size
        ends[:live] = [column] * live
    return offsets, tuple(accumulate(ends, initial=0))


def cohort_residency_source(order, attribute_bytes, *, trim_attributes, shared_private_attrs,
                             narrow_bands, window_residency):
    """Render the host occupancy queries and the corresponding launch workspace."""
    resident_shape = "[COHORT_COUNT ? COHORT_COUNT : 1]"
    resident_read = "const int resident = resident_ctas[i];"
    resident_store = "resident_ctas[i] = std::max(1, ctas) * sm;"
    ordinary_resident_decl = ""
    workspace = "cohort.shared"
    if trim_attributes:
        resident_shape = "[2]" + resident_shape
        attribute_gradients = "need_a || need_ra" if order == 3 else "need_a"
        full_workspace = (attribute_gradients if shared_private_attrs else
                          "need_a || need_ra || resident_ctas[0][i] <= resident_ctas[1][i]")
        resident_read = (f"const bool full_workspace = {full_workspace};\n"
                         "                const int resident = resident_ctas[full_workspace][i];")
        resident_store = (
            "resident_ctas[1][i] = std::max(1, ctas) * sm;\n"
            "        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor("
            f"&ctas, contract, THREADS, COHORTS[i].shared - {attribute_bytes}));\n"
            "        resident_ctas[0][i] = std::max(1, ctas) * sm;"
        )
        workspace += f" - (full_workspace ? 0 : {attribute_bytes})"
    elif narrow_bands or window_residency:
        shape, initial, index = (resident_shape, "{}", "[i]") if narrow_bands else ("", "0", "")
        ordinary_resident_decl = f"\nint ordinary_resident_ctas{shape} = {initial};"
        resident_store += f"""
        constexpr int attrs = 2 * NUM_ELEMENTS * THREADS * sizeof(Element);
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &ctas, contract, THREADS, COHORTS[i].shared - attrs));
        ordinary_resident_ctas{index} = std::max(1, ctas) * sm;"""
    return dict(
        cohort_resident_shape=resident_shape,
        cohort_resident_read=resident_read,
        cohort_resident_store=resident_store,
        cohort_workspace=workspace,
        ordinary_resident_decl=ordinary_resident_decl,
    )


def pair_launch_ranges(groups, layout, *, transpose=False):
    raw, prefixes = [], []
    first = static_groups = 0
    for (stage, *geometry), members in groupby(groups, key=layout):
        size = sum(1 for _ in members)
        launch = (first, size, *geometry)
        if stage > 1:
            prefixes.append((stage, launch))
        elif stage == 1:
            raw.append(launch)
        else:
            static_groups += size
        first += size
    if transpose:
        # Accumulate prefix adjoints in reverse dependency order.
        prefixes.sort(key=lambda item: -item[0])
    return static_groups, raw, [launch for _, launch in prefixes]


@dataclass(frozen=True)
class PairTileGeometry:
    order: int
    channel_tile: int
    contract_tile: int
    threads: int
    owner_channels: int
    tiles: int


@dataclass(frozen=True)
class PairWorkspace:
    users: dict
    by_operands: dict
    stored_channels: list
    group_pairs: list
    direct_coupling: tuple | list
    base_group_count: int
    bounded_pair_scope: bool
    prefix_tile_support: bool
    prefix_warps: int
    value_offsets: dict
    operand_offsets: dict
    value_bands: tuple
    partial_bands: tuple
    compact_pack: bool
    pack_padding: bool
    padding_ends: list
    static_groups: int
    raw_buckets: list
    prefix_buckets: list
    raw_transpose: list
    prefix_transpose: list
    packed_parent_partials: dict
    packed_right_partials: dict
    pair_components: int
    partial_count: int
    cache_bytes: int
    static_work_budget: int


def plan_pair_workspace(
    meta, right_pairs, geometry, steps, roots, leaf_members, group_pairs, direct_group_pair, direct_coupling,
    *, partial_count, shared_prefixes, full_channel_tiles, bounded_contract, large_workload, limit_pair_emission,
    static_group_limit, static_work_budget,
):
    """Lay out staged pair values, their adjoints, and their launch ranges."""
    order, channel_tile, contract_tile = geometry.order, geometry.channel_tile, geometry.contract_tile
    threads, owner_channels, tiles = geometry.threads, geometry.owner_channels, geometry.tiles
    element_size = meta.get("element_size", 4)
    jet_bytes = element_size << max(0, order - 1)
    adjoint_fields = (1 + (order == 3)) if order else 0
    smem_per_sm = meta.get("shared_memory_per_multiprocessor", 98304)

    def shared_residency(workspace_bytes):
        return smem_per_sm // (workspace_bytes + SHARED_RESERVE)

    users = defaultdict(list)
    for index, _, offset, limit in group_pairs:
        users[index].append((offset, limit))

    by_operands = defaultdict(list)
    for i, pair in enumerate(right_pairs):
        by_operands[pair.left, pair.right].append(i)
    logical_channels = {key: max(right_pairs[i].limit for i in members)
                        for key, members in by_operands.items()}
    source_pairs = {meta["input_dim"] + pair.offset: i for i, pair in enumerate(right_pairs)}
    stored_channels = [pair.limit for pair in right_pairs]
    # A packed value needs zero-filled lanes if a consumer can read past its support.
    for event, (index, _, _, limit) in enumerate(group_pairs):
        if not direct_group_pair or direct_group_pair[event] == 0:
            stored_channels[index] = max(stored_channels[index], limit)
    if direct_coupling:
        for operation, index, _, _, root in steps:
            if operation not in (3, 4):
                continue
            coupling = index if operation == 3 else leaf_members[index][0]
            for offset in direct_coupling[coupling][:2]:
                if offset >= 0:
                    pair_index = source_pairs[meta["input_dim"] + offset]
                    stored_channels[pair_index] = max(stored_channels[pair_index], roots[root][2])
    for operands, limit in logical_channels.items():
        for operand in operands:
            if operand in source_pairs:
                index = source_pairs[operand]
                stored_channels[index] = max(stored_channels[index], limit)
    levels = {}
    for pair in right_pairs:
        levels[meta["input_dim"] + pair.offset] = max(levels.get(pair.left, -1), levels.get(pair.right, -1)) + 1
    packed_parent_partials, packed_right_partials = {}, {}
    base_group_count = sum(a < meta["input_dim"] for a, _ in by_operands)
    def prefix_width(item):
        key, members = item
        if key[0] < meta["input_dim"]:
            return 0
        _, a, b = right_pairs[members[0]].block["shape"]
        grain = 6
        return (a + b + grain - 1) // grain * grain

    pack_widths = {key: max(stored_channels[i] for i in members) for key, members in by_operands.items()}
    logical_tiles = {key: (width + 31) // 32 for key, width in logical_channels.items()}
    prefix_tile_support = owner_channels % 32 == 0 and any(
        prefix_width(item) and logical_tiles[item[0]] < tiles for item in by_operands.items()
    )

    bounded_pair_scope = (meta.get("compact_terminal_pairs", False) and right_pairs
                          and not shared_prefixes and full_channel_tiles)
    static_raw_keys = None
    if large_workload:
        raw_work = sorted(
            (sum(len(right_pairs[i].block["coefficients"]) for i in members), key)
            for key, members in by_operands.items() if key[0] < meta["input_dim"]
        )
        # Bound the total number of directly emitted raw coupling terms.
        static_raw_keys = set()
        for terms, key in raw_work:
            if terms > min(static_group_limit, static_work_budget):
                break
            static_raw_keys.add(key)
            static_work_budget -= terms

    def pair_layout(item):
        (left, right), members = item
        width = prefix_width(item)
        support = logical_tiles[left, right] if width and prefix_tile_support else tiles
        if width:
            return 2 + max(levels[left], levels.get(right, -1)), width, support
        _, a, b = right_pairs[members[0]].block["shape"]
        angular = a + (b if left != right else 0)
        edge_count = sum(len(right_pairs[i].block["coefficients"]) for i in members)
        eligible = edge_count <= static_group_limit if static_raw_keys is None else (left, right) in static_raw_keys
        if limit_pair_emission and eligible:
            output = max(right_pairs[i].block["shape"][0] for i in members)
            jet_words = jet_bytes // 4
            register_words = min(255, meta.get("regs_per_multiprocessor", 65536) // 512)
            live_words = jet_words * (angular + output) + adjoint_fields * angular
            # A fully expanded transpose keeps both operands and the output seeds live.
            # Keep the wide families in the cooperative shared-memory transpose.
            eligible = live_words + 16 <= register_words
        if eligible:
            return 0, 0, support
        return 1, (angular + 5) // 6 * 6, support

    layouts = {key: pair_layout((key, members)) for key, members in by_operands.items()}
    prefix_warps = 8
    if shared_prefixes and order == 3 and element_size == 4 and meta["use_reduced_cg"] and not bounded_contract:
        warp = 32
        registers = meta.get("regs_per_multiprocessor", 65536)
        max_threads = meta.get("max_threads_per_multiprocessor", 2048)
        max_input = max((p.block["shape"][1] + (p.block["shape"][2] if p.left != p.right else 0)
                         for p in right_pairs), default=1)
        max_output = max((p.block["shape"][0] for p in right_pairs), default=1)

        def transpose_cost(warps):
            words = 32 + (jet_bytes // 4) * ((max_input + warps - 1) // warps)
            words = (words + 7) // 8 * 8
            total = 0.
            for key, (stage, width, tiles) in layouts.items():
                if not stage:
                    continue
                thread_count = warps * warp
                shared = (width + max_output) * warp * jet_bytes
                resident = max(1, min(shared_residency(shared), registers // (words * thread_count),
                                      max_threads // thread_count))
                for index in by_operands[key]:
                    pair = right_pairs[index]
                    outputs, left, right = pair.block["shape"]
                    angular = left + (right if pair.left != pair.right else 0)
                    edges_per_row = len(pair.block["coefficients"]) / angular
                    output_steps = (outputs + warps - 1) // warps
                    adjoint_steps = (angular + warps - 1) // warps
                    total += tiles * (2 + output_steps * (1 + len(users[index]))
                                     + adjoint_steps * (1 + edges_per_row)) / resident
            return total

        prefix_warps = min((8, 4, 2), key=transpose_cost)
    value_offsets, value_bands = {}, ()
    if order >= 2 and prefix_tile_support:
        value_offsets, value_bands = pack_owner_columns(
            ((pair.offset, pair.block["shape"][0], width)
             for pair, width in zip(right_pairs, stored_channels, strict=True)), tiles,
        )
    compact_pack = bool(value_bands) and sum(
        pack_widths[key] - support * 32
        for key, (stage, _, support) in layouts.items() if stage
    ) < 0
    pack_padding = compact_pack and any(
        need > pair.limit for need, pair in zip(stored_channels, right_pairs, strict=True)
    )

    def transpose_layout(item):
        stage, width, tiles = layouts[item[0]]
        channels = logical_channels[item[0]]
        compact = 0
        if stage and ((owner_channels % 32 and channels < owner_channels)
                      or (contract_tile < channel_tile and channels < tiles * 32)):
            compact = channels
        return stage, width, tiles, compact

    by_operands = dict(sorted(by_operands.items(), key=lambda item: (
        *transpose_layout(item), pack_widths[item[0]] if pack_padding else 0,
    )))
    padding_ends = []
    for key in by_operands:
        storage_tiles = (pack_widths[key] + 31) // 32
        padding_ends.append(min(tiles, storage_tiles) if prefix_tile_support and layouts[key][0] > 1
                            and storage_tiles > logical_tiles[key] else 0)

    def pack_layout(item):
        stage, width, support = layouts[item[0]]
        compact = pack_widths[item[0]] if compact_pack else 0
        return stage, width, support, 0 if compact == support * 32 else compact

    static_groups, raw_buckets, prefix_buckets = pair_launch_ranges(by_operands.items(), pack_layout)
    _, raw_transpose, prefix_transpose = pair_launch_ranges(by_operands.items(), transpose_layout, transpose=True)
    for operands in by_operands:
        if operands[0] not in source_pairs:
            continue
        limit = logical_channels[operands]
        for operand, offsets in zip(operands, (packed_parent_partials, packed_right_partials), strict=True):
            if operand not in source_pairs:
                continue
            parent = source_pairs[operand]
            offsets[operands] = partial_count
            users[parent].append((partial_count, limit))
            partial_count += right_pairs[parent].block["shape"][0]
    pair_components = max((pair.offset + pair.block["shape"][0] for pair in right_pairs), default=0)
    partial_offsets, partial_bands = {}, ()
    # Estimate one live atom tile from each overlapping pair workspace.
    cache_bytes = meta.get("l2_cache_bytes", 0)
    live_rows = PAIR_WORKSPACE_COUNT * (threads // contract_tile)
    logical_bytes = live_rows * owner_channels * (pair_components + partial_count) * jet_bytes
    exceeds_cache = 0 < cache_bytes < logical_bytes
    if order >= 2 and (prefix_tile_support or owner_channels % 32 == 0 and exceeds_cache):
        partial_offsets, partial_bands = pack_owner_columns(
            ((offset, right_pairs[index].block["shape"][0], width)
             for index, entries in users.items() for offset, width in entries), tiles, reserved=1,
        )
        if partial_bands and not prefix_tile_support:
            packed_bytes = live_rows * (owner_channels * pair_components + 32 * partial_bands[-1]) * jet_bytes
            if packed_bytes > cache_bytes:
                partial_offsets, partial_bands = {}, ()
    if partial_offsets:
        group_pairs = [(index, slot, partial_offsets[offset], support) for index, slot, offset, support in group_pairs]
        for entries in users.values():
            entries[:] = [(partial_offsets[offset], support) for offset, support in entries]
        for parents in (packed_parent_partials, packed_right_partials):
            for key, offset in parents.items():
                parents[key] = partial_offsets[offset]
    if value_offsets or partial_offsets:
        direct_coupling = [(value_offsets.get(l, l), value_offsets.get(r, r),
                            partial_offsets.get(dl, dl), partial_offsets.get(dr, dr))
                           for l, r, dl, dr in direct_coupling]
    operand_offsets = {meta["input_dim"] + offset: meta["input_dim"] + new
                       for offset, new in value_offsets.items()}

    return PairWorkspace(
        users=users, by_operands=by_operands, stored_channels=stored_channels, group_pairs=group_pairs,
        direct_coupling=direct_coupling, base_group_count=base_group_count, bounded_pair_scope=bounded_pair_scope,
        prefix_tile_support=prefix_tile_support, prefix_warps=prefix_warps, value_offsets=value_offsets,
        operand_offsets=operand_offsets, value_bands=value_bands, partial_bands=partial_bands,
        compact_pack=compact_pack, pack_padding=pack_padding, padding_ends=padding_ends, static_groups=static_groups,
        raw_buckets=raw_buckets, prefix_buckets=prefix_buckets, raw_transpose=raw_transpose,
        prefix_transpose=prefix_transpose, packed_parent_partials=packed_parent_partials,
        packed_right_partials=packed_right_partials, pair_components=pair_components,
        partial_count=partial_count, cache_bytes=cache_bytes, static_work_budget=static_work_budget,
    )


def build_pair_tables(right_pairs, workspace, *, compact_coefficients):
    """Build sparse coupling tables from the selected pair workspace."""
    users, by_operands = workspace.users, workspace.by_operands
    value_offsets, operand_offsets = workspace.value_offsets, workspace.operand_offsets
    static_groups = workspace.static_groups
    pairs, pair_rows, pair_edges = [], [], []
    pair_grad_rows, pair_grad_edges, pair_users = [], [], []
    coefficient_blocks = {}
    for index, pair in enumerate(right_pairs):
        repeated = pair.left == pair.right
        block = symmetric_pair_edges(pair.block) if repeated else pair.block
        size, left_size, right_size = block["shape"]
        user_begin = len(pair_users)
        pair_users.extend(users[index])
        edges = tuple(
            (a, b, f"Element({c:.17g})")
            for a, b, c in zip(block["left_components"], block["right_components"], block["coefficients"], strict=True)
        )
        starts = tuple(block["output_offsets"])
        key = left_size, right_size, repeated, starts, edges
        offsets = coefficient_blocks.get(key) if compact_coefficients else None
        if offsets is None:
            offsets = len(pair_rows), len(pair_grad_rows)
            if compact_coefficients:
                coefficient_blocks[key] = offsets
            pair_rows.extend(len(pair_edges) + n for n in starts)
            pair_edges.extend(edges)

            columns = [[] for _ in range(left_size + (0 if repeated else right_size))]
            for c, (begin, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
                for a, b, coeff in edges[begin:end]:
                    columns[a].append((c, b, coeff))
                    columns[b if repeated else left_size + b].append((c, a, coeff))
            for column in columns:
                pair_grad_rows.append(len(pair_grad_edges))
                pair_grad_edges.extend(column)
            pair_grad_rows.append(len(pair_grad_edges))
        rows, grad_rows = offsets
        pairs.append((value_offsets.get(pair.offset, pair.offset), operand_offsets.get(pair.left, pair.left),
                      operand_offsets.get(pair.right, pair.right), size, rows, pair.limit,
                      left_size, right_size, grad_rows, user_begin, len(pair_users)))
    pair_members, pair_groups = [], []
    for members in by_operands.values():
        begin = len(pair_members)
        pair_members.extend(members)
        pair_groups.append((begin, len(pair_members), max(pairs[i][5] for i in members)))
    static_raw_groups = list(by_operands.values())[:static_groups]
    raw_group_work = max(
        (sum(len(right_pairs[i].block["coefficients"]) for i in group) for group in static_raw_groups),
        default=0,
    )
    return (pairs, pair_rows, pair_edges, pair_grad_rows, pair_grad_edges,
            pair_users, pair_members, pair_groups, static_raw_groups, raw_group_work)


def group_cohort_inputs(
    group_inputs, full_inputs, work, ctas, *, full_ctas, target_ctas, full_scope_fits, compact_scope, prefer_small_scope,
):
    """Coalesce input scopes while preserving every contraction group."""
    buckets = defaultdict(list)
    for index, bases in enumerate(group_inputs):
        smaller_scope = (prefer_small_scope and ctas(bases) > full_ctas and full_ctas < target_ctas)
        key = bases if compact_scope or smaller_scope or not full_scope_fits else full_inputs
        buckets[key].append(index)

    merged = {}
    for raw, entries in sorted(buckets.items(), key=lambda entry: (-sum(work[i] for i in entry[1]), entry[0])):
        best = None
        for other, existing in merged.items():
            union = tuple(sorted(set(other) | set(raw)))
            resident = ctas(union)
            left, right = ctas(raw), ctas(other)
            if resident < min(left, right) or resident * 4 < max(left, right) * 3:
                continue
            score = (resident, -len(union), sum(work[i] for i in existing))
            if best is None or score > best[0]:
                best = score, other, union
        if best is None:
            merged.setdefault(raw, []).extend(entries)
        else:
            _, other, union = best
            previous = merged.pop(other)
            merged.setdefault(union, []).extend(previous + entries)
    if sorted(index for records in merged.values() for index in records) != list(range(len(group_inputs))):
        raise RuntimeError("CG cohort partition must retain every complete walk")
    return merged


class GroupedCGWalk(NamedTuple):
    steps: list
    groups: list
    work: list
    limits: list
    buckets: dict


def merge_pair_scopes(
    steps, groups, group_limits, work, buckets, group_packed_inputs, raw_widths, pair_widths, *,
    shared_prefixes, output_dim,
):
    """Merge scope walks that reuse the same packed input directions."""
    new_steps, new_groups, new_work, new_limits, merged_buckets = [], [], [], [], {}
    for bases, records in buckets.items():
        width = sum(raw_widths[base] for base in bases)
        merge_budget = 256 if not shared_prefixes and width <= output_dim else 512
        remaining = {group: group_packed_inputs[group] for group in records}
        record_order = sorted(records, key=lambda i: (-work[i], i))
        merged_buckets[bases] = entries = []
        for first in record_order:
            if first not in remaining:
                continue
            family, pair_support, total = [first], remaining.pop(first), work[first]
            while pair_support and remaining and len(family) < 8:
                options = []
                for next_id, next_pairs in remaining.items():
                    common = sum(pair_widths[q] for q in pair_support & next_pairs)
                    extra = sum(pair_widths[q] for q in next_pairs - pair_support)
                    if common and total + work[next_id] <= merge_budget and extra <= max(4, common):
                        options.append((common, -extra, -work[next_id], -next_id))
                if not options:
                    break
                member = -max(options)[-1]
                family.append(member)
                pair_support.update(remaining.pop(member))
                total += work[member]
            begin = len(new_steps)
            for member in family:
                a, b = groups[member]
                delta = len(new_steps) - a
                new_steps.extend((op, item, limit, advance + (delta if op == 0 else 0), root)
                                 for op, item, limit, advance, root in steps[a:b])
            entries.append(len(new_groups))
            new_groups.append((begin, len(new_steps)))
            new_work.append(total)
            new_limits.append(max(group_limits[member] for member in family))
    return GroupedCGWalk(new_steps, new_groups, new_work, new_limits, merged_buckets)


@dataclass(frozen=True)
class CGCohortPlan:
    tables: list
    nodes: list
    cohorts: list
    cuts: list
    ordered_groups: list
    ordered_limits: list
    input_map: list
    group_pairs: list
    pair_events: list
    peak_pair_slots: int
    partial_count: int
    direct_coupling: list
    direct_group_pair: list
    register_direct: list
    dominant_work: int
    dominant_partitions: int
    dominant_cohort: int
    exact_pair_support: bool
    large_workload: bool
    compact_edges: bool
    has_hot: bool
    has_cold: bool
    bounded_contract: bool
    compact_coefficients: bool
    leaf_members: list
    leaf_slots: int
    choose_owners: bool
    issued: tuple | list


def schedule_cg_cohorts(
    walk, tables, arrays, right_pairs, pair_by_input, left_sources, raw_widths, ctas, scope_bytes, *,
    count, order, contract_tile, target_ctas, element_size, shared_prefixes, limit_pair_emission, full_channel_tiles,
    first_owner, fill_staged_grid, global_workspace, sm_count,
):
    """Assign input residency, pair lifetimes, and launch cuts to the CG cohorts."""
    steps, groups, work, group_limits, buckets = walk
    schedule_tables = {"CG_STEPS": steps, "CG_GROUPS": groups}
    tables = [(kind, name, schedule_tables.get(name, values)) for kind, name, values in tables]
    nodes, roots, scalar_factors = arrays["CG_NODES"], arrays["CG_ROOTS"], arrays["CG_SCALAR_FACTORS"]
    families = tuple(right_leaf_families(tables, left_sources))
    pair_widths = [pair.block["shape"][0] for pair in right_pairs]
    references = pair_use_schedule(tables, families, pair_by_input, pair_widths) if right_pairs else [()] * len(steps)
    cohorts, cuts, ordered_groups, ordered_limits, input_map = [], [], [], [], []
    group_pairs, pair_events, peak_pair_slots, partial_count = [], [], 0, 0
    complete_leaves = order == 3 and limit_pair_emission
    direct_coupling = [[-1, -1, -1, -1] for _ in nodes] if shared_prefixes or complete_leaves else []
    register_direct = []
    dominant_work = dominant_partitions = dominant_slices = dominant_ctas = 0
    dominant_cohort = 0
    exact_pair_support = not full_channel_tiles and (
        (order == 3 and limit_pair_emission) or (order == 2 and shared_prefixes)
    )
    # Dynamic prefixes skip an inactive work item at tile granularity.
    # Trim pair staging only where a consumer cannot cross that boundary.
    staged_pair_support = (order == 3 and shared_prefixes and not full_channel_tiles
                           and all(step[2] % contract_tile == 0 for step in steps)
                           and all(root[2] % contract_tile == 0 for root in roots))
    track_pair_support = exact_pair_support or staged_pair_support
    narrower_pair_support = False
    for bases, records in buckets.items():
        input_begin = len(input_map)
        mapping = {}
        for base in bases:
            mapping[base] = len(input_map) - input_begin
            input_map.extend(range(base, base + raw_widths[base]))
        input_count = len(input_map) - input_begin
        first_group = len(ordered_groups)
        for index in records:
            begin, end = groups[index]
            pair_begin = len(pair_events)
            uses = defaultdict(list)
            for accesses in references[begin:end]:
                for ref in accesses:
                    uses[ref.pair].append(ref)
            events, local_pairs = [], {}
            pair_slots = 0
            for pair_id, start, stop, width, slot in place_pair_lifetimes(uses, pair_widths):
                local_pairs[pair_id] = slot
                pair_slots = max(pair_slots, slot + width)
                entry = len(group_pairs)
                refs = uses[pair_id]
                support = max(ref.lanes for ref in refs) if track_pair_support else group_limits[index]
                narrower_pair_support |= support < group_limits[index]
                group_pairs.append((pair_id, count + slot, partial_count, support))
                mode = packed_pair_mode(refs, support, 4 if shared_prefixes else 2)
                register_direct.append(mode)
                if direct_coupling and (mode == 2 or (mode == 1 and shared_prefixes)):
                    for ref in refs:
                        addresses = direct_coupling[ref.node]
                        addresses[ref.side] = right_pairs[pair_id].offset
                        if mode == 2:
                            addresses[2 + ref.side] = partial_count
                partial_count += width
                events.extend(((start, entry, 1), (stop, entry, 0)))
            pair_events.extend(sorted(events, key=lambda e: (e[0], e[2])))
            for operation, item, _, _, fused_root in steps[begin:end]:
                if operation in (0, 3):
                    value, left, right, width, rows = nodes[item]
                    if left < 0:
                        left_base = ~left
                        if left_base in pair_by_input:
                            left = count + local_pairs[pair_by_input[left_base]]
                        else:
                            left = ~mapping[left_base]
                    if right in pair_by_input:
                        pair_index = pair_by_input[right]
                        right = ~(count + local_pairs[pair_index])
                    else:
                        right = mapping[right]
                    nodes[item] = value, left, right, width, rows
                if operation == 1 or operation == 3:
                    root_id = item if operation == 1 else fused_root
                    value, *info = roots[root_id]
                    factor_first, factor_end = roots[root_id][5:7]
                    scalar_factors[factor_first:factor_end] = [
                        mapping[component] for component in scalar_factors[factor_first:factor_end]
                    ]
                    if value < 0:
                        value_base = ~value
                        if value_base in pair_by_input:
                            value = count + local_pairs[pair_by_input[value_base]]
                        else:
                            value = ~mapping[value_base]
                        roots[root_id] = (value, *info)
            ordered_groups.append((*groups[index], pair_begin, len(pair_events)))
            peak_pair_slots = max(peak_pair_slots, pair_slots)
        first = first_group
        local_work = [work[index] for index in records]
        local_limits = [group_limits[index] for index in records]
        slices_needed = 1 if first_owner else max(1, (sum(local_work) + 3071) // 3072)
        max_slices = 64 if shared_prefixes else 36
        if shared_prefixes and sm_count and slices_needed > sm_count:
            max_slices = max(max_slices, min(slices_needed, 2 * sm_count))
        max_slices = min(max_slices, len(records))
        channel_tiles = (max(local_limits) + contract_tile - 1) // contract_tile
        cohort_work = sum(w * limit for w, limit in zip(local_work, local_limits, strict=True))
        if cohort_work > dominant_work:
            dominant_work = cohort_work
            dominant_cohort = len(cohorts)
            dominant_partitions = channel_tiles * max_slices
            dominant_slices = slices_needed
            dominant_ctas = ctas(bases)
        if fill_staged_grid:
            max_slices = min(len(records), max(max_slices, 2 * sm_count))
        shared = scope_bytes(bases)
        cohorts.append((len(cuts), max_slices, slices_needed,
                        channel_tiles, shared, input_begin, input_count))
        cuts.extend(first + cut for cut in balanced_cuts(local_work, max_slices))
        ordered_limits.extend(local_limits)
    large_workload = shared_prefixes and 0 < sm_count < dominant_slices
    tables = [(kind, name, ordered_groups if name == "CG_GROUPS" else values)
              for kind, name, values in tables]
    pair_indices_fit = all(max(pair.block["shape"]) <= 65536 for pair in right_pairs)
    tables, compact_edges, has_hot, has_cold = pack_edge_tables(tables, pair_indices_fit, element_size)
    bounded_contract = (shared_prefixes and dominant_slices > 64 and dominant_ctas >= target_ctas
                        and (full_channel_tiles or order == 3)
                        and (not has_cold or (order == 3 and large_workload)))
    compact_coefficients = bounded_contract or large_workload
    nodes = next(values for _, name, values in tables if name == "CG_NODES")
    leaf_members, leaf_slots = merge_right_leaf_families(tables, count + peak_pair_slots, left_sources, families=families)
    rebalance_pairs = order == 3 and exact_pair_support
    exact_pair_support |= staged_pair_support and narrower_pair_support
    choose_owners = (order == 3 and not global_workspace
                     and (shared_prefixes and exact_pair_support
                          or right_pairs and not full_channel_tiles and len(cohorts) > 1))
    issued = ()
    if rebalance_pairs or choose_owners:
        row_offsets = next(values for _, name, values in tables if name == "CG_ROWS")
        issued = [amount for amount, _ in planned_group_work(
            ordered_groups, ordered_limits, steps, nodes, roots, row_offsets, leaf_members,
        )]
    if rebalance_pairs:
        rebalance_issued_work(cuts, cohorts, issued)
    direct_coupling = [tuple(offsets) for offsets in direct_coupling]
    if shared_prefixes:
        direct_group_pair = register_direct
    elif complete_leaves:
        direct_group_pair = [mode if mode == 2 else 0 for mode in register_direct]
    else:
        direct_group_pair = []

    return CGCohortPlan(
        tables=tables, nodes=nodes, cohorts=cohorts, cuts=cuts, ordered_groups=ordered_groups,
        ordered_limits=ordered_limits, input_map=input_map, group_pairs=group_pairs, pair_events=pair_events,
        peak_pair_slots=peak_pair_slots, partial_count=partial_count, direct_coupling=direct_coupling,
        direct_group_pair=direct_group_pair, register_direct=register_direct, dominant_work=dominant_work,
        dominant_partitions=dominant_partitions, dominant_cohort=dominant_cohort,
        exact_pair_support=exact_pair_support, large_workload=large_workload, compact_edges=compact_edges,
        has_hot=has_hot, has_cold=has_cold, bounded_contract=bounded_contract,
        compact_coefficients=compact_coefficients, leaf_members=leaf_members, leaf_slots=leaf_slots,
        choose_owners=choose_owners, issued=issued,
    )


@dataclass(frozen=True)
class CGChannelWindows:
    tile: int
    tiles: int
    shared_limit: int
    budget: int
    work: int
    channel_windows: bool
    private_input_adjoint: bool
    projected_windows: bool
    retained_projection: bool
    expanded_windows: bool
    wide_masks: bool
    cooperate_bands: bool


def plan_channel_windows(
    meta, work, group_limits, owner_channels, *, order, planes, output_dim, shared_limit, projection,
    right_pairs, sparse_channels, uniform_inputs, allow_channel_windows, global_workspace,
):
    """Fit the contraction's active channel windows to the block memory budget."""
    element_size = meta.get("element_size", 4)
    adjoint_fields = (1 + (order == 3)) if order else 0
    raw_weights = meta.get("raw_register_weights", False)
    channel_tile = 32
    tiles = (owner_channels + channel_tile - 1) // channel_tile
    retained_projection = order == 3 and meta["use_reduced_cg"] and projection is not None and not right_pairs
    window_work, peak_work = sum(work), max(work, default=0)
    can_share_work = window_work > 2 * REGISTER_GROUP_WORK
    plane_bytes = channel_tile * element_size
    needs_expansion = (window_work > 18 * REGISTER_GROUP_WORK or peak_work > REGISTER_GROUP_WORK
                       or 2 * plane_bytes * planes > shared_limit)
    register_window_planes = planes - adjoint_fields * meta["input_dim"] - 2 * output_dim
    attribute_planes = adjoint_fields * meta["num_elements"]
    two_row_bytes = 2 * plane_bytes * register_window_planes
    trim_attribute_tail = two_row_bytes - 2 * plane_bytes * attribute_planes <= shared_limit < two_row_bytes
    # The packed layout admits more resident work when the optional attribute
    # tail alone would prevent ordinary two-row launches.
    projected_windows = uniform_inputs and (
        meta.get("projected_weight_windows", False)
        or (retained_projection and (2 * window_work > TERMS_PER_SLICE
                                     or (can_share_work and trim_attribute_tail)))
    )
    mask_words = (max(meta["input_dim"], len(work)) + 63) // 64
    wider_windows = projected_windows or (retained_projection and (mask_words > 1 or needs_expansion))
    mask_limit = 128 if wider_windows else 64
    direct_windows = (meta["use_reduced_cg"] or projected_windows) and len(work) <= mask_limit
    wide_masks = wider_windows and direct_windows and mask_words > 1
    window_planes = planes
    window_budget = REGISTER_GROUP_WORK
    if wider_windows and direct_windows:
        window_planes = register_window_planes
        window_budget = PROJECTED_VALUE_GROUP_WORK * mask_words
    window_bytes = 2 * plane_bytes * window_planes
    minimum_window_bytes = window_bytes // 2 if retained_projection else window_bytes
    optional_window_bytes = 0
    if projected_windows:
        # Attribute gradients extend the tile only on the launches that request them.
        block_limit = shared_memory_budget(meta)
        for tile_rows in (2, 1) if retained_projection else (2,):
            full_bytes = tile_rows * plane_bytes * window_planes
            active_bytes = tile_rows * plane_bytes * (window_planes - attribute_planes)
            if active_bytes <= shared_limit and full_bytes <= block_limit:
                optional_window_bytes = full_bytes
                break
    channel_windows = (
        allow_channel_windows and not (raw_weights or global_workspace) and order == 3
        and (direct_windows or sparse_channels)
        and 0 < meta["input_dim"] <= (mask_limit if direct_windows else 32) and tiles > 1 and not right_pairs
        and REGISTER_GROUP_WORK < window_work <= (18 if direct_windows else 6) * window_budget
        and peak_work <= window_budget and (minimum_window_bytes <= shared_limit or optional_window_bytes > 0)
    )
    private_input_adjoint = channel_windows and direct_windows
    if private_input_adjoint:
        shared_limit = max(shared_limit, optional_window_bytes)
    def issued_lanes(tile):
        return tile * channel_tile_work(work, group_limits, tile)

    cooperate_bands = False
    if private_input_adjoint and sparse_channels:
        half_tile = channel_tile // 2
        if 8 * issued_lanes(half_tile) <= 7 * issued_lanes(channel_tile):
            channel_tile = half_tile
            # Pair warps only when the channel groups fill their logical lanes.
            cooperate_bands = 16 * issued_lanes(half_tile // 2) > 15 * issued_lanes(half_tile)
            tiles = (owner_channels + channel_tile - 1) // channel_tile
            plane_bytes = channel_tile * element_size
    expanded_windows = private_input_adjoint and wider_windows and needs_expansion

    return CGChannelWindows(
        channel_tile, tiles, shared_limit, window_budget, window_work, channel_windows, private_input_adjoint,
        projected_windows, retained_projection, expanded_windows, wide_masks, cooperate_bands,
    )


class CGAtomTile(NamedTuple):
    block_rows: tuple
    shared_limit: int
    paired_geometry: bool
    single_warp_residency: int
    warp_owners: int
    attribute_owners: int


def plan_atom_tile(
    meta, windows, owner_channels, work, group_limits, roots, raw_widths, group_inputs, full_inputs, *,
    projection, inline_projection, uniform_inputs, planes, input_fields, output_attr_fields, adjoint_fields,
    scope_cap, band_budget, shared_per_sm,
):
    """Choose independent rows or shared warp owners within the available workspace."""
    channel_tile, tiles, shared_limit = windows.tile, windows.tiles, windows.shared_limit
    element_size = meta.get("element_size", 4)
    words_per_element = element_size // 4
    plane_bytes = channel_tile * element_size
    attribute_planes = adjoint_fields * meta["num_elements"]
    can_share_work = windows.work > 2 * REGISTER_GROUP_WORK
    expanded_windows, projected_windows, wide_masks = windows.expanded_windows, windows.projected_windows, windows.wide_masks
    retained_projection = windows.retained_projection
    cooperate_bands = windows.cooperate_bands
    single_warp_residency = 0
    paired_geometry = False
    warp_owners = 2
    attribute_owners = 2

    if windows.private_input_adjoint:
        block_rows = (2, 1) if projection is not None or uniform_inputs else (4, 2, 1)
        if expanded_windows or (retained_projection and projected_windows):
            row_bytes = planes * plane_bytes
            if not uniform_inputs and row_bytes <= band_budget < 2 * row_bytes:
                block_rows = (1, 2)
            if uniform_inputs and channel_tile == 32:
                can_share_inputs = (expanded_windows and projected_windows and not inline_projection
                                    and owner_channels % channel_tile == 0
                                    and all(width == owner_channels for width in group_limits))
                paired_bytes = ((input_fields * meta["input_dim"] + 2 * output_attr_fields) * plane_bytes
                                if can_share_inputs else 0)
                raw_words = adjoint_fields * words_per_element * meta["input_dim"]
                block_limit = shared_memory_budget(meta)
                minimum_pair_bytes = (paired_bytes - 2 * (channel_tile - 1) * attribute_planes * element_size
                                      if raw_words >= 256 else paired_bytes)
                can_partition = (paired_bytes > 0 and minimum_pair_bytes <= block_limit
                                 and can_share_work
                                 and all(root[2] == owner_channels for root in roots)
                                 and sum(raw_widths.values()) == meta["input_dim"]
                                 and set().union(*group_inputs) == set(full_inputs))
                # Warp owners use the same input rows even when two independent
                # rows would exceed the CTA limit.
                rows, single_warp_residency, paired_geometry = cg_emit.projected_atom_rows(
                    row_bytes, 2 * meta["num_elements"] * plane_bytes, shared_limit, shared_per_sm,
                    meta.get("regs_per_multiprocessor", 64 * 1024), paired_bytes if can_partition else 0,
                )
                if paired_geometry:
                    if raw_words >= 256:
                        raw_bytes = input_fields * meta["input_dim"] * plane_bytes
                        output_bytes = (output_attr_fields - attribute_planes) * plane_bytes
                        warp_owners, paired_bytes, attribute_owners = cg_emit.shared_tile_owners(
                            raw_bytes, output_bytes, attribute_planes * element_size, channel_tile,
                            block_limit, shared_per_sm,
                            meta.get("regs_per_multiprocessor", 64 * 1024),
                            meta.get("max_threads_per_multiprocessor", 2048), len(work),
                        )
                        rows = warp_owners
                    shared_limit = max(shared_limit, paired_bytes)
                if rows == 1 and expanded_windows and wide_masks and not inline_projection:
                    rows = 2
                    single_warp_residency = 0
                if rows != 2:
                    block_rows = rows, *block_rows
    else:
        block_rows = min(scope_cap, tiles), 1
    if cooperate_bands:
        block_rows = (64 // channel_tile, *block_rows)


    return CGAtomTile(block_rows, shared_limit, paired_geometry, single_warp_residency, warp_owners, attribute_owners)


@dataclass(frozen=True)
class StaticCGWalk:
    groups: list
    work: list
    limits: list
    inputs: list
    threads: int
    planes: int
    full_scope_fits: bool
    scope_work: int
    work_budget: int
    walk_work: int
    gradient_bytes: int
    mixed_prefix: bool
    prune_prefix: bool
    load_weights_on_use: bool
    small_walk: bool
    compact_scope: bool
    short_reverse: bool
    use_spine_budget: bool
    split_step: int


def plan_static_cg_walk(
    meta, windows, projection, right_pairs, work, group_limits, arrays, group_inputs, compact_inputs, full_inputs,
    scope_planes, scope_bytes, shared_residency, *, order, inline_projection, regular_first, sparse_channels, full_input_support,
    count, planes, threads, shared_limit,
):
    """Select a short register walk and its resource limits before emitting it."""
    element_size = meta.get("element_size", 4)
    words_per_element = element_size // 4
    raw_weights = meta.get("raw_register_weights", False)
    mixed_prefix = (raw_weights and projection is not None) or element_size == 8
    warp_projection = order == 0 and inline_projection
    adjoint_fields = (1 + (order == 3)) if order else 0
    primal_fields = 1 + (order >= 2)
    attribute_planes = adjoint_fields * meta["num_elements"]
    channel_tile, channel_windows = windows.tile, windows.channel_windows
    groups, steps, roots = (arrays[name] for name in ("CG_GROUPS", "CG_STEPS", "CG_ROOTS"))

    full_scope_fits = scope_bytes(planes, threads) <= shared_limit
    compact_scope_fits = scope_planes(compact_inputs) * threads * element_size <= shared_limit
    # A short walk can reuse one input load and one output store across all roots.
    # Keep the same instruction budget as an inlined register group.
    walk_work = sum(work)
    linear_work = sum(roots[item][4] for operation, item, *_ in steps if operation == 1)
    scope_work = walk_work + linear_work
    projection_work = sum(map(len, projection)) if warp_projection else 0
    walk_limit = max(group_limits, default=0)
    uniform_prefix = all(op != 0 or limit == walk_limit for op, _, limit, *_ in steps)
    static_work_limit = 2 * TERMS_PER_SLICE
    ragged_register_scope = (element_size == 4 and meta["use_reduced_cg"] and sparse_channels
                             and not (raw_weights or right_pairs) and projection is None)
    short_ragged_walk = ragged_register_scope and not uniform_prefix and scope_work <= REGISTER_GROUP_WORK
    ragged_register_walk = (order == 1 and ragged_register_scope
                            and (short_ragged_walk or REGISTER_GROUP_WORK < scope_work <= static_work_limit))
    mixed_prefix |= ragged_register_walk or (order == 3 and short_ragged_walk)
    # Keep the short angular prefix bounded when the weight projection raises the work.
    prune_prefix = ragged_register_walk or (warp_projection and
                                            scope_work <= REGISTER_GROUP_WORK < scope_work + projection_work)
    long_weight_scope = raw_weights and (scope_work > REGISTER_GROUP_WORK or prune_prefix)
    load_weights_on_use = inline_projection and long_weight_scope
    work_budget = REGISTER_GROUP_WORK
    use_spine_budget = False
    if long_weight_scope or regular_first:
        # Budget the complete window, including the emitted adjoint couplings.
        work_budget = PROJECTED_REVERSE_GROUP_WORK if order else PROJECTED_VALUE_GROUP_WORK
    elif (order in (1, 2) and not right_pairs and projection is None
          and REGISTER_GROUP_WORK < scope_work <= static_work_limit
          and (ragged_register_walk or all(width == meta["channels"] for width in
                                            (*meta["input_channels"], *meta["output_channels"])))):
        # A single warp-sized channel tile keeps both value and adjoint on the live CG spine.
        spine_planes = planes - attribute_planes
        use_spine_budget = (attribute_planes > spine_planes
                            and scope_work <= PROJECTED_REVERSE_GROUP_WORK)
        scalar_fields = (spine_planes if use_spine_budget else planes) + 2 * primal_fields * count
        register_words = words_per_element * scalar_fields + 32
        register_file = meta.get("regs_per_multiprocessor", 64 * 1024)
        # Leave headroom for spill-sensitive private second-reverse directions.
        target_warps = 16 if order == 2 and not use_spine_budget else TARGET_WARPS
        minimum_warps = target_warps // words_per_element
        if register_words <= 255 and register_words * minimum_warps * 32 <= register_file:
            work_budget = static_work_limit
    if (order == 3 and element_size == 4 and not meta["use_reduced_cg"]
            and projection is not None and not (raw_weights or right_pairs)):
        registers = meta.get("regs_per_multiprocessor", 64 * 1024)
        if (planes + 2 * count) * (16 * 32) <= registers:
            work_budget = max(work_budget, 2 * REGISTER_GROUP_WORK)
    small_walk = (bool(groups) and (full_scope_fits or compact_scope_fits) and not (right_pairs or channel_windows)
                  and (uniform_prefix or mixed_prefix)
                  and scope_work <= work_budget)
    compact_scope = small_walk and compact_inputs != full_inputs
    split_step = 0
    # A split can retire more jets when they dominate the resident register budget.
    long_adjoint_window = regular_first and not inline_projection and 2 * count > planes
    if small_walk and (ragged_register_walk or long_adjoint_window) and not compact_scope and len(groups) > 1:
        prefix_work = list(accumulate(work))[:-1]
        selected = min(range(len(prefix_work)), key=lambda i: abs(2 * prefix_work[i] - walk_work))
        split_step = groups[selected][1] - groups[0][0]
    gradient_bytes = meta["num_elements"] * meta["weight_numel"] * element_size
    # Preserve half the registers for the live contraction when the row is already complete.
    register_words = meta.get("regs_per_multiprocessor", 64 * 1024) // (2 * max(16, TARGET_WARPS) * 32)
    uniform_input = full_input_support
    complete_short_row = (small_walk and not raw_weights and scope_work <= REGISTER_GROUP_WORK
                          and (uniform_input or short_ragged_walk)
                          and scope_planes(compact_inputs) <= register_words)
    short_reverse = ((compact_scope or complete_short_row) and order == 1 and projection is None
                     and gradient_bytes <= 32 * 1024)
    if short_reverse and scope_planes(compact_inputs) * (2 * channel_tile) * element_size <= shared_limit:
        threads = 2 * channel_tile
    if raw_weights and not small_walk:
        return None
    if small_walk:
        groups = [(groups[0][0], groups[-1][1])]
        group_inputs = [compact_inputs]
        group_limits = [walk_limit]
        work = [walk_work]
        if compact_scope:
            planes = scope_planes(compact_inputs)
        if use_spine_budget and order == 2 and not compact_scope:
            wider = 2 * threads
            attribute_bytes = attribute_planes * wider * element_size
            blocks = TARGET_WARPS * 32 // wider
            if 2 <= blocks <= shared_residency(attribute_bytes) and attribute_bytes <= shared_limit:
                threads = wider

    return StaticCGWalk(
        groups, work, group_limits, group_inputs, threads, planes, full_scope_fits, scope_work, work_budget,
        walk_work, gradient_bytes, mixed_prefix, prune_prefix, load_weights_on_use, small_walk, compact_scope,
        short_reverse, use_spine_budget, split_step,
    )


class RegisterWindowPlacement(NamedTuple):
    source: str
    register_groups: int
    terminal_inputs: tuple
    cohorts: list
    whole_bands: bool
    shared_inputs: int
    input_group_order: tuple
    window_adjoints: tuple
    partition: tuple | None
    paired_windows: bool
    single_warp_residency: int
    retire_input: bool


def place_register_windows(
    meta, register_walk, register_groups, terminal_inputs, register_args, register_options,
    windows, atom_tile, cohorts, input_layout, raw_widths, scalar_factors, roots, *,
    threads, order, whole_bands, input_window_capacity, input_window_limit, ordinary_bytes, split_window_work,
    retire_input, input_fields, output_attr_fields, window_registers, window_register_budget,
    dense_attribute_bytes, shared_residency,
):
    """Assign the shared input rows and the live input adjoints used by the windows."""
    element_size = meta.get("element_size", 4)
    adjoint_fields = (1 + (order == 3)) if order else 0
    adjoint_words = adjoint_fields * (element_size // 4)
    attribute_planes = adjoint_fields * meta["num_elements"]
    registers_per_sm = meta.get("regs_per_multiprocessor", 64 * 1024)
    smem_per_sm = meta.get("shared_memory_per_multiprocessor", 98304)
    channel_tile, private_input_adjoint, wide_masks = windows.tile, windows.private_input_adjoint, windows.wide_masks
    shared_limit, paired_geometry = atom_tile.shared_limit, atom_tile.paired_geometry
    single_warp_residency = atom_tile.single_warp_residency
    shared_inputs, input_group_order, window_adjoints = 0, (), ()
    unplaced_register_walk = register_walk
    paired_windows = False
    window_partition = None
    if whole_bands and input_window_limit:
        scalar_inputs = set(scalar_factors) | {~root[5] for root in roots if root[5] < 0}
        def place_inputs(walk):
            return cg_emit.place_shared_inputs(
                walk, input_layout, raw_widths, scalar_inputs, input_window_capacity, input_window_limit,
                split_work=split_window_work,
            )

        placed_walk, shared_inputs, input_group_order, window_partition = place_inputs(register_walk)
        if shared_inputs and not paired_geometry:
            plane_bytes = threads * element_size
            saved = 3 * (meta["input_dim"] - shared_inputs) * plane_bytes
            shared_bytes = cohorts[0][4] - saved
            resident = min(shared_residency(ordinary_bytes - saved), registers_per_sm // (256 * threads))
            available = min(shared_limit - shared_bytes,
                            smem_per_sm // resident - ordinary_bytes + saved - SHARED_RESERVE)
            if available >= 2 * plane_bytes:
                window_adjoints = cg_emit.shared_group_adjoints(register_walk, available // (2 * plane_bytes))
            if window_adjoints:
                single_warp_residency = resident
            cohorts = [(*cohorts[0][:4], shared_bytes, *cohorts[0][5:])]
        register_walk = placed_walk
        if shared_inputs:
            retire_input = False
        elif not (wide_masks or paired_geometry):
            whole_bands = False
    elif input_window_limit:
        register_walk = register_walk.replace(cg_emit.SHARED_INPUT_PHASE + "\n", "")
    elif private_input_adjoint and len(cohorts) == 1 and not retire_input:
        shared_bytes = cohorts[0][4]
        resident = max(1, min(384 // threads, shared_residency(shared_bytes)))
        target = max(1, min(resident, registers_per_sm // (window_register_budget * threads)))
        excess = window_registers - registers_per_sm // (threads * target)
        if excess > 0:
            available = min(shared_limit, smem_per_sm // resident - SHARED_RESERVE) - shared_bytes
            # Keep at least half of the adjoints lane-local and cover the register deficit.
            pair_bytes = adjoint_fields * threads * element_size
            capacity = max(0, min(meta["input_dim"] // 2, available // pair_bytes))
            slots = cg_emit.shared_group_adjoints(register_walk, capacity)
            if excess <= adjoint_words * len(slots):
                window_adjoints = slots
    if paired_geometry or (whole_bands and window_partition and threads == 2 * channel_tile):
        paired_windows = True
        retire_input = False
        register_walk = unplaced_register_walk.replace(cg_emit.SHARED_INPUT_PHASE + "\n", "")
        single_warp_residency = 0
        shared_inputs = meta["input_dim"]
        ordinary_bytes = (input_fields * shared_inputs * channel_tile
                          + (output_attr_fields - attribute_planes) * threads) * element_size
        shared_bytes = ordinary_bytes + dense_attribute_bytes(threads)
        cohorts = [(*cohorts[0][:4], shared_bytes, *cohorts[0][5:])]
        register_resident = registers_per_sm // (256 * threads)
        ordinary_resident = max(1, shared_residency(ordinary_bytes))
        # A partial offload can help when registers cannot increase CTA residency.
        shared_limited = ordinary_resident < register_resident
        if shared_limited:
            available = min(shared_memory_budget(meta) - shared_bytes,
                            smem_per_sm // ordinary_resident - ordinary_bytes - SHARED_RESERVE)
        else:
            resident = min(register_resident, shared_residency(shared_bytes))
            available = min(shared_limit, smem_per_sm // max(1, resident) - SHARED_RESERVE) - shared_bytes
        pair_bytes = adjoint_fields * threads * element_size
        excess = max(0, window_registers - 256)
        capacity = min(available // pair_bytes, (excess + adjoint_words - 1) // adjoint_words)
        slots = cg_emit.shared_group_adjoints(register_walk, max(0, capacity))
        window_adjoints = slots if shared_limited or excess <= adjoint_words * len(slots) else ()

    gather_raw_transpose = paired_windows and window_registers > 256
    if window_adjoints or gather_raw_transpose:
        register_walk, register_groups, terminal_inputs = emit_register_walk(
            *register_args, **register_options, shared_group_adjoints=frozenset(window_adjoints),
            gather_raw_transpose=gather_raw_transpose,
        )
        if paired_windows:
            register_walk = register_walk.replace(cg_emit.SHARED_INPUT_PHASE + "\n", "")
        elif shared_inputs:
            register_walk, _, _, window_partition = place_inputs(register_walk)

    return RegisterWindowPlacement(
        register_walk, register_groups, terminal_inputs, cohorts, whole_bands, shared_inputs, input_group_order,
        window_adjoints, window_partition, paired_windows, single_warp_residency, retire_input,
    )


def emit_cg_layout(meta, graph, factors, limits, projection, right_pairs, *, order=3, allow_channel_windows=True,
                   shared_memory_limit=None, global_workspace=False, require_register_windows=False):
    original_projection = projection
    original = meta["cg_dag"]["weight_members"]
    if any(members != ((basis, 1.),) for basis, members in enumerate(original)):
        if projection is None:
            projection = original
        else:
            merged = []
            for row in projection:
                weights = defaultdict(float)
                for basis, scale in row:
                    for path, coefficient in original[basis]:
                        weights[path] += scale * coefficient
                merged.append(tuple((path, value) for path, value in weights.items() if value))
            projection = merged
    element_size = meta.get("element_size", 4)
    words_per_element = element_size // 4
    raw_weights = meta.get("raw_register_weights", False)
    regular_first = (raw_weights and order == 1 and element_size > 4
                     and all(width == meta["channels"] for width in (*meta["input_channels"], *meta["output_channels"])))
    inline_projection = raw_weights and not right_pairs and projection is not None
    if inline_projection and order and materialize_original_weights(meta, projection, order):
        inline_projection = False
    output_dim = len(meta["output_offsets"])
    primal_fields = 1 + (order >= 2)
    adjoint_fields = (1 + (order == 3)) if order else 0
    input_fields = primal_fields + adjoint_fields + (order == 3)
    output_attr_fields = max(1, order) * output_dim + adjoint_fields * meta["num_elements"]
    jet_bytes = element_size << max(0, order - 1)
    planes = input_fields * meta["input_dim"] + output_attr_fields
    shared_limit = (shared_memory_budget(meta, 2) if shared_memory_limit is None
                    else min(shared_memory_limit, shared_memory_budget(meta)))
    band_budget = shared_memory_budget(meta, 3)
    if global_workspace:
        shared_limit = (1 << 31) - 1
    shared_prefixes = any(p.left >= meta["input_dim"] for p in right_pairs)
    fill_staged_grid = shared_prefixes and meta.get("fill_staged_grid", False)
    plan = depth_first_plan(meta, limits, graph, factors, projection, 1024 if shared_prefixes else 384,
                            reverse=bool(order))
    if plan is None:
        return None
    work, group_limits, count, tables = plan
    weight_channels = meta["channels"]
    owner_channels = weight_channels
    if shared_prefixes or (order == 3 and right_pairs):
        # Packed Jets only cover channels reached by a contraction or a cached coupling.
        root_channels = max(group_limits, default=0)
        pair_channels = max((pair.limit for pair in right_pairs), default=0)
        owner_channels = max(root_channels, pair_channels) or weight_channels
    projection_stride = "CHANNELS" if owner_channels == weight_channels else "WEIGHT_CHANNELS"
    channel_tile = 32
    tiles = (owner_channels + channel_tile - 1) // channel_tile
    active_inputs = sum(meta["input_channels"])
    input_capacity = meta["input_dim"] * meta["channels"]
    sparse_channels = not shared_prefixes and 4 * active_inputs <= 3 * input_capacity
    # Short mixed-width walks can accumulate each raw adjoint in registers and
    # write it once per group, while keeping one common scope for both atom rows.
    register_input_adjoint = (
        order == 2 and sparse_channels and not right_pairs
        and REGISTER_GROUP_WORK < sum(work) <= 6 * REGISTER_GROUP_WORK
        and max(work) <= REGISTER_GROUP_WORK
        and 2 * channel_tile * planes * element_size <= shared_limit
    )
    windows = plan_channel_windows(
        meta, work, group_limits, owner_channels, order=order, planes=planes, output_dim=output_dim,
        shared_limit=shared_limit, projection=projection, right_pairs=right_pairs, sparse_channels=sparse_channels,
        uniform_inputs=active_inputs == input_capacity, allow_channel_windows=allow_channel_windows,
        global_workspace=global_workspace,
    )
    channel_tile, tiles, shared_limit = windows.tile, windows.tiles, windows.shared_limit
    channel_windows, private_input_adjoint = windows.channel_windows, windows.private_input_adjoint
    if require_register_windows and not private_input_adjoint:
        return None
    expanded_windows, projected_windows, wide_masks = windows.expanded_windows, windows.projected_windows, windows.wide_masks
    cooperate_bands, window_budget, window_work = windows.cooperate_bands, windows.budget, windows.work
    attribute_planes = adjoint_fields * meta["num_elements"]

    def issued_lanes(tile):
        return tile * channel_tile_work(work, group_limits, tile)

    if private_input_adjoint:
        input_fields -= adjoint_fields
        output_attr_fields -= 2 * output_dim
        planes -= adjoint_fields * meta["input_dim"] + 2 * output_dim
    warp_projection = order == 0 and inline_projection
    wider_value_tile = order == 0 and (inline_projection or element_size == 8)
    scope_cap = 1 if global_workspace or (
        sparse_channels and not (register_input_adjoint or channel_windows or wider_value_tile)) else 2
    arrays = {name: items for _, name, items in tables}
    groups = arrays["CG_GROUPS"]
    steps = arrays["CG_STEPS"]
    nodes = arrays["CG_NODES"]
    # Different mathematical operands can reuse a slot at disjoint times.
    left_sources = [node[1] for node in nodes]
    roots = arrays["CG_ROOTS"]
    scalar_factors = arrays["CG_SCALAR_FACTORS"]
    raw_widths = {
        node["input_start"]: node["irrep_dim"]
        for node in graph["nodes"] if node["kind"] == "input" and node["input_start"] < meta["input_dim"]
    }
    smem_per_sm = meta.get("shared_memory_per_multiprocessor", 98304)

    def shared_residency(workspace_bytes):
        return smem_per_sm // (workspace_bytes + SHARED_RESERVE)

    full_inputs = tuple(sorted(raw_widths))
    pair_by_input = {meta["input_dim"] + pair.offset: index for index, pair in enumerate(right_pairs)}
    packed_inputs = set(pair_by_input)
    group_inputs, group_packed_inputs = [], []
    for first, end in groups:
        bases, scalars = set(), set()
        for operation, item, _, _, fused_root in steps[first:end]:
            if operation in (0, 3):
                _, left, right, _, _ = nodes[item]
                bases.add(right)
                if left < 0:
                    bases.add(~left)
            if operation in (1, 3):
                root = roots[item if operation == 1 else fused_root]
                if root[0] < 0:
                    bases.add(~root[0])
                scalars.update(scalar_factors[root[5]:root[6]])
        group_inputs.append(tuple(sorted((bases - packed_inputs) | scalars)))
        group_packed_inputs.append(bases & packed_inputs)

    def scope_planes(raw):
        dimensions = sum(raw_widths[base] for base in raw)
        return input_fields * dimensions + output_attr_fields

    compact_inputs = full_inputs
    if order and meta["use_reduced_cg"] and not right_pairs:
        reachable = tuple(sorted(set().union(*group_inputs)))
        dimensions = sum(raw_widths[base] for base in reachable)
        if 0 < 2 * dimensions <= meta["input_dim"]:
            compact_inputs = reachable
    # Channel-window masks address the original input components.
    workspace_planes = planes if channel_windows else max(map(scope_planes, group_inputs), default=planes)
    atom_tile = plan_atom_tile(
        meta, windows, owner_channels, work, group_limits, roots, raw_widths, group_inputs, full_inputs,
        projection=projection, inline_projection=inline_projection, uniform_inputs=active_inputs == input_capacity,
        planes=planes, input_fields=input_fields, output_attr_fields=output_attr_fields, adjoint_fields=adjoint_fields,
        scope_cap=scope_cap, band_budget=band_budget, shared_per_sm=smem_per_sm,
    )
    block_rows, shared_limit, paired_geometry, single_warp_residency, warp_owners, attribute_owners = atom_tile

    def dense_attribute_bytes(block_threads):
        lanes = block_threads if warp_owners == attribute_owners else (channel_tile - 1) * attribute_owners + warp_owners
        return attribute_planes * lanes * element_size

    def scope_bytes(count, block_threads):
        input_threads = channel_tile if paired_geometry else block_threads
        live = (count - output_attr_fields) * input_threads + (output_attr_fields - attribute_planes) * block_threads
        return live * element_size + dense_attribute_bytes(block_threads)

    for rows_per_block in block_rows:
        threads = channel_tile * rows_per_block
        if scope_bytes(workspace_planes, threads) <= shared_limit:
            break
    else:
        return None

    static_walk = plan_static_cg_walk(
        meta, windows, projection, right_pairs, work, group_limits, arrays, group_inputs, compact_inputs, full_inputs,
        scope_planes, scope_bytes, shared_residency, order=order, inline_projection=inline_projection, regular_first=regular_first,
        sparse_channels=sparse_channels, full_input_support=active_inputs == input_capacity,
        count=count, planes=planes, threads=threads, shared_limit=shared_limit,
    )
    if static_walk is None:
        return None
    groups, work, group_limits, group_inputs = static_walk.groups, static_walk.work, static_walk.limits, static_walk.inputs
    threads, planes, full_scope_fits = static_walk.threads, static_walk.planes, static_walk.full_scope_fits
    scope_work, work_budget, walk_work = static_walk.scope_work, static_walk.work_budget, static_walk.walk_work
    gradient_bytes, mixed_prefix, prune_prefix = static_walk.gradient_bytes, static_walk.mixed_prefix, static_walk.prune_prefix
    load_weights_on_use, small_walk, compact_scope = (
        static_walk.load_weights_on_use, static_walk.small_walk, static_walk.compact_scope,
    )
    short_reverse, use_spine_budget, split_step = static_walk.short_reverse, static_walk.use_spine_budget, static_walk.split_step
    full_ctas = shared_residency(scope_bytes(planes, threads))
    output_channels = meta["channels"]
    full_channel_tiles = (output_channels % channel_tile == 0
                          and all(width == output_channels for width in group_limits)
                          and all(pair.limit == output_channels for pair in right_pairs))
    static_group_limit = 1024
    static_work_budget = 4 * static_group_limit
    limit_pair_emission = (
        not shared_prefixes
        and sum(len(pair.block["coefficients"]) for pair in right_pairs) > static_work_budget
    )
    target_ctas = 12 if sparse_channels else 8
    if shared_prefixes and (full_channel_tiles or not order):
        registers_per_sm = meta.get("regs_per_multiprocessor", 64 * 1024)
        target_ctas = max(1, registers_per_sm // (128 * threads))
        # Look for more parallelism when the full primal tile already meets the
        # conservative register budget. Tiles that already require compact input keep that budget.
        if not order and full_ctas >= target_ctas:
            target_ctas = max(1, registers_per_sm // (64 * threads))

    def ctas(raw):
        used = scope_bytes(scope_planes(raw), threads)
        return shared_residency(used) if used <= shared_limit else 0

    buckets = group_cohort_inputs(
        group_inputs, full_inputs, work, ctas, full_ctas=full_ctas, target_ctas=target_ctas,
        full_scope_fits=full_scope_fits, compact_scope=compact_scope,
        prefer_small_scope=not (register_input_adjoint or channel_windows),
    )
    # Keep dx live across groups when their input scopes overlap and a complete
    # first-reverse tile fits. Small grids can still split the walks at launch.
    first_owner = (order == 1 and full_channel_tiles and full_scope_fits
                   and not (right_pairs or global_workspace)
                   and sum(raw_widths[base] for scope in buckets for base in scope) > meta["input_dim"])
    if first_owner:
        buckets = {full_inputs: list(range(len(groups)))}

    pair_widths = {base: right_pairs[index].block["shape"][0] for base, index in pair_by_input.items()}
    walk = merge_pair_scopes(
        steps, groups, group_limits, work, buckets, group_packed_inputs, raw_widths, pair_widths,
        shared_prefixes=shared_prefixes, output_dim=output_dim,
    )
    steps, groups, work, group_limits, buckets = walk

    contract_tile = channel_tile
    split_pair_tile = threads == 2 * channel_tile if shared_prefixes else order == 3 and bool(right_pairs)
    if (order >= 2 and split_pair_tile and len(set(group_limits)) > 1
            and 4 * issued_lanes(channel_tile // 2) <= 3 * issued_lanes(channel_tile)):
        contract_tile = channel_tile // 2
    sm_count = meta.get("multiprocessor_count", 0)
    schedule = schedule_cg_cohorts(
        walk, tables, arrays, right_pairs, pair_by_input, left_sources, raw_widths, ctas,
        lambda bases: scope_bytes(scope_planes(bases), threads),
        count=count, order=order, contract_tile=contract_tile, target_ctas=target_ctas, element_size=element_size,
        shared_prefixes=shared_prefixes, limit_pair_emission=limit_pair_emission, full_channel_tiles=full_channel_tiles,
        first_owner=first_owner, fill_staged_grid=fill_staged_grid, global_workspace=global_workspace, sm_count=sm_count,
    )
    tables, nodes = schedule.tables, schedule.nodes
    cohorts, cuts, ordered_groups, ordered_limits = schedule.cohorts, schedule.cuts, schedule.ordered_groups, schedule.ordered_limits
    direct_coupling, direct_group_pair = schedule.direct_coupling, schedule.direct_group_pair
    group_pairs, partial_count = schedule.group_pairs, schedule.partial_count
    leaf_members, leaf_slots = schedule.leaf_members, schedule.leaf_slots
    bounded_contract, large_workload = schedule.bounded_contract, schedule.large_workload
    compact_edges, exact_pair_support = schedule.compact_edges, schedule.exact_pair_support
    cached_scalar, max_repeats = -1, 0
    used_scalars = set(scalar_factors)
    if not right_pairs and len(cohorts) == 1 and len(used_scalars) == 1:
        cached_scalar = next(iter(used_scalars))
        max_repeats = max((root[6] - root[5] for root in roots), default=0)
        power_bytes = max_repeats * threads * jet_bytes
        if cohorts[0][4] + power_bytes > smem_per_sm // 10:
            max_repeats = 0
        if max_repeats > 1:
            row = cohorts[0]
            cohorts[0] = (*row[:4], row[4] + power_bytes, *row[5:])
            for i, root in enumerate(roots):
                repeat = root[6] - root[5]
                if repeat > 1:
                    roots[i] = (*root[:5], ~cached_scalar, repeat, root[7])
        else:
            max_repeats = 0
    packed_steps = [None] * len(steps)
    for first, end, event, event_end in ordered_groups:
        for i in range(first, end):
            while event < event_end and schedule.pair_events[event][0] <= i:
                event += 1
            operation, index, limit, advance, root = steps[i]
            target = advance if operation == 0 else root
            packed_steps[i] = ((limit << 3) | operation, index, target, event)
    tables = [(kind, name, packed_steps if name == "CG_STEPS" else values) for kind, name, values in tables]
    compact_couplings = all(-32768 <= component < 32768 for node in nodes for component in node[:4])
    pair_workspace = plan_pair_workspace(
        meta, right_pairs, PairTileGeometry(order, channel_tile, contract_tile, threads, owner_channels, tiles),
        steps, roots, leaf_members, group_pairs, direct_group_pair, direct_coupling, partial_count=partial_count,
        shared_prefixes=shared_prefixes, full_channel_tiles=full_channel_tiles, bounded_contract=bounded_contract,
        large_workload=large_workload, limit_pair_emission=limit_pair_emission, static_group_limit=static_group_limit,
        static_work_budget=static_work_budget,
    )
    (pairs, pair_rows, pair_edges, pair_grad_rows, pair_grad_edges,
     pair_users, pair_members, pair_groups, static_raw_groups, raw_group_work) = build_pair_tables(
        right_pairs, pair_workspace, compact_coefficients=schedule.compact_coefficients,
    )
    group_pairs, direct_coupling = pair_workspace.group_pairs, pair_workspace.direct_coupling
    pair_components, partial_count = pair_workspace.pair_components, pair_workspace.partial_count
    raw_buckets, prefix_buckets = pair_workspace.raw_buckets, pair_workspace.prefix_buckets
    value_bands, partial_bands = pair_workspace.value_bands, pair_workspace.partial_bands
    compact_pack, pack_padding = pair_workspace.compact_pack, pair_workspace.pack_padding
    cache_bytes = pair_workspace.cache_bytes
    full_pack_support = (all(p[5] == meta["channels"] for p in pairs)
                         and all(width == meta["channels"] for _, width in pair_users))
    # The streaming loads cover full physical owner tiles.
    stream_packed = element_size == 4 and full_pack_support and meta["channels"] % channel_tile == 0
    packed_load = ("__ldcs" if stream_packed else "__ldg") if element_size == 4 else "load_packed"
    covered = 0
    if len(cohorts) == 1 and cohorts[0][1] == 1:
        covered = min(owner_channels, cohorts[0][3] * contract_tile)
    compact_input = any(c[-1] != meta["input_dim"] for c in cohorts)
    cohort_threshold = 4 if full_pack_support else 3
    parallel_cohorts = not global_workspace and (not shared_prefixes or len(cohorts) >= cohort_threshold)
    constants = dict(
        **({"PARALLEL_CONTRACT": 1} if parallel_cohorts else {}),
        HAS_DIRECT_INPUT=int(any(direct_group_pair)),
        **({"SCALAR_REPEATS": max_repeats, "CACHED_SCALAR_INPUT": cached_scalar} if max_repeats else {}),
        DERIVATIVE_ORDER=order, RAW_INPUT_FIELDS=primal_fields, RAW_ADJOINT_FIELDS=adjoint_fields,
        THREADS=threads, CHANNEL_TILE=contract_tile, CHANNELS=owner_channels,
        **({"WEIGHT_CHANNELS": weight_channels} if owner_channels != weight_channels else {}),
        INPUT_COMPONENTS=meta["input_dim"], OUTPUT_COMPONENTS=output_dim, NUM_ELEMENTS=meta["num_elements"],
        INPUT_SIZE=meta["input_size"], OUTPUT_SIZE=meta["output_dim"],
        WEIGHT_SIZE=len(projection) * meta["channels"] if projection is not None and not inline_projection else meta["weight_numel"],
        SHARED_BYTES=0, COHORT_COUNT=len(cohorts),
        # Raw gradients are fully written only when no staged pair adds to them.
        COMPLETE_INPUT=int(covered > 0 and not compact_input and not pairs and covered >= max(meta["input_channels"], default=0)),
        COMPLETE_OUTPUT=int(covered > 0 and covered >= max(meta["output_channels"], default=0)),
        HAS_HOT_EDGES=int(schedule.has_hot), HAS_COLD_EDGES=int(schedule.has_cold),
        COMPACT_INPUT=int(compact_input),
        RAGGED=int(any(x < meta["channels"] for x in (limits.values() if isinstance(limits, dict) else limits))), LIVE_COMPONENTS=max(1, count + schedule.peak_pair_slots + leaf_slots),
        HAS_LEAF_FAMILIES=int(bool(leaf_members)),
        PAIR_COUNT=len(pairs), PAIR_GROUP_COUNT=len(pair_groups), BASE_PAIR_GROUPS=pair_workspace.base_group_count,
        PAIR_COMPONENTS=pair_components, PAIR_PARTIALS=partial_count,
        VALUE_TILE_ROWS=value_bands[-1] if value_bands else 0,
        PARTIAL_TILE_ROWS=partial_bands[-1] if partial_bands else 0,
        STATIC_PAIR_GROUPS=pair_workspace.static_groups,
        MAX_PREFIX_INPUT=max((item[2] for item in (*prefix_buckets, *raw_buckets)), default=1),
        PREFIX_TILE_SUPPORT=int(pair_workspace.prefix_tile_support),
        PREFIX_COMPACT_PACK=int(compact_pack),
        PREFIX_PACK_PADDING=int(pack_padding),
        PREFIX_WARPS=pair_workspace.prefix_warps,
        PACK_WARPS=4,
        PREFIX_FULL_SUPPORT=int(full_pack_support),
        PAIR_THREADS=32 if owner_channels <= channel_tile else 64,
        MAX_PAIR_INPUT=max((pair[6] + (pair[7] if pair[1] != pair[2] else 0) for pair in pairs), default=1),
        MAX_PAIR_SIZE=max((pair[3] for pair in pairs), default=1),
        HAS_PROJECTION=int(projection is not None and not inline_projection),
    )
    use_leaf_transpose = order > 0 and bool(leaf_members)
    leaf_data = []
    rendered_leaf_members = leaf_members or [(0, 0, 0, 0)]
    if use_leaf_transpose:
        constants["LEAF_CLOSE_TILE"] = 4
        (rendered_leaf_members, seed_rows, seed_edges, tiles, left_rows, offsets,
         close_edges) = leaf_transpose_tables(tables, leaf_members, constants["LEAF_CLOSE_TILE"])
        leaf_data = [
            ("LeafCloseTile", "CG_LEAF_CLOSE_TILES", tiles or [(0, 0)]),
            ("LeafCloseRow", "CG_LEAF_CLOSE_LEFT", left_rows or [(0, 0)]),
            ("int", "CG_LEAF_CLOSE_ROWS", offsets or [0]),
            ("LeafCloseEdge", "CG_LEAF_CLOSE_EDGES", close_edges or [(0, "Element(0)")]),
            ("int", "CG_LEAF_SEED_ROWS", seed_rows),
            ("LeafSeedEdge", "CG_LEAF_SEED_EDGES", seed_edges),
        ]
    data = [("Component", name.upper(), component_layout(meta, name)) for name in ("input", "output")]
    group_pair_fields = 4 if exact_pair_support else 3
    group_pair_data = [entry[:group_pair_fields] for entry in group_pairs] or [(0,) * group_pair_fields]
    owner_plan = None
    if schedule.choose_owners:
        owner_plan = plan_slice_owners(cuts, cohorts, [max(1, n) for n in schedule.issued], ordered_limits,
                                       contract_tile, cache_bytes)
    if owner_plan:
        _, owner_offsets, owners, owner_groups = owner_plan
        data.extend((("OwnerSlice", "CG_SLICE_OWNERS", owners), ("int", "CG_SLICE_GROUPS", owner_groups)))
    else:
        data.append(("int", "CUTS", cuts))
    data.extend([("int", "LIMITS", ordered_limits), ("int", "INPUT_MAP", schedule.input_map), ("Pair", "CG_PAIRS", pairs or [(0,)*11]),
                 ("PairUser", "CG_PAIR_USERS", pair_users or [(0,0)]),
                 ("int", "CG_PREFIX_ADJOINTS", [pair_workspace.packed_parent_partials.get(key, 0) for key in pair_workspace.by_operands] or [0]),
                 ("PairGroup", "CG_PAIR_GROUPS", pair_groups or [(0, 0, 0)]),
                 ("int", "CG_PAIR_MEMBERS", pair_members or [0]),
                 ("LeafMember", "CG_LEAF_MEMBERS", rendered_leaf_members), *leaf_data,
                 ("int", "CG_PAIR_GRAD_ROWS", pair_grad_rows or [0]),
                 ("Edge", "CG_PAIR_GRAD_EDGES", pair_grad_edges or [(0,0,"Element(0)")]),
                 ("int", "CG_PAIR_EVENTS", [(pair << 1) | start for _, pair, start in schedule.pair_events] or [0]),
                 ("DirectOffsets", "CG_DIRECT_COUPLING", direct_coupling or [(-1, -1, -1, -1)]),
                 ("int", "CG_DIRECT_GROUP_PAIR", direct_group_pair or [0]),
                 ("GroupPair", "CG_GROUP_PAIRS", group_pair_data),
                 ("int", "CG_PAIR_ROWS", pair_rows or [0]),
                 ("Edge", "CG_PAIR_EDGES", pair_edges or [(0,0,"Element(0)")]), *tables])
    if pair_workspace.packed_right_partials:
        data.append(("int", "CG_RIGHT_PREFIX_ADJOINTS", [pair_workspace.packed_right_partials.get(key, 0) for key in pair_workspace.by_operands]))
    data.append(("int", "CG_PAIR_VALUE_SUPPORT", pair_workspace.stored_channels if pack_padding else [0]))
    prefix_padding_setup = prefix_padding_store = ""
    if not compact_pack and any(pair_workspace.padding_ends):
        data.append(("int", "CG_PAIR_PADDING_ENDS", pair_workspace.padding_ends))
        prefix_padding_setup = """    const int padding_end = !Raw && PREFIX_TILE_SUPPORT && blockIdx.x % channel_tiles == 0
        ? CG_PAIR_PADDING_ENDS[first_group + blockIdx.y] : 0;
"""
        prefix_padding_store = """                // Tile zero owns the tail. All logical tiles stay disjoint.
                for (int tile = channel_tiles; tile < padding_end; ++tile) {
                    const PairOwner padding{atom, tile * 32 + lane, owner.linear + Index(tile) * 32};
                    if (value_column_live(padding.channel, pair.offset))
                        packed[pair_address(padding, pair.offset + c, PAIR_COMPONENTS)] = PackedJet{};
                }
"""
    metadata = (["struct OwnerSlice { int channel, begin, end; };",
                 "static constexpr int CG_OWNER_OFFSETS[] = {" + ", ".join(map(str, owner_offsets)) + "};"]
                if owner_plan else [])
    for kind, name, values in data:
        values = tuple(values)
        declaration = array(kind, name, values or ["{}"])
        if bounded_contract and not large_workload and name in {"CG_PAIR_ROWS", "CG_PAIR_GRAD_ROWS"}:
            declaration = f"__device__ const int {name}[] = {{{', '.join(map(str, values))}}};"
        if name == "CG_HOT_EDGES" and not (private_input_adjoint and wide_masks):
            declaration = declaration.replace("__device__ const Edge", "__constant__ Edge")
        if private_input_adjoint and name in ("INPUT", "OUTPUT", "INPUT_MAP") and len(values) <= 64:
            declaration = declaration.replace("__device__ const ", "__constant__ ", 1)
        metadata.append(declaration)
    weight_paths = projection if projection is not None else [((i, 1.),) for i in range(len(original))]
    projection_source = weight_projection_kernel(meta, weight_paths, limits, channel_stride=projection_stride)
    packed_register_walk = (order == 3 and meta["use_reduced_cg"] and right_pairs and not shared_prefixes
                            and sum(work) * element_size <= pair_workspace.static_work_budget * 4
                            and (full_channel_tiles or not limit_pair_emission))
    packed_step_limits = packed_register_walk and not full_channel_tiles
    overlap_packed = packed_register_walk and full_channel_tiles and not limit_pair_emission and cache_bytes and sm_count
    overlap_batches = shared_prefixes or exact_pair_support or overlap_packed
    batch_stream, batch_values, batch_partial = (
        ("batch_stream", "batch_values", "batch_partial") if overlap_batches else ("stream", "pair_values", "pair_partial")
    )
    contract_bounds = "" if shared_prefixes else "__launch_bounds__(THREADS, 384 / THREADS)"
    if bounded_contract or (order == 3 and limit_pair_emission):
        register_threads = meta.get("regs_per_multiprocessor", 64 * 1024) // 128
        contract_bounds = f"__launch_bounds__(THREADS, {register_threads} / THREADS)"
    elif large_workload and order == 1 and full_channel_tiles:
        contract_bounds = f"__launch_bounds__(THREADS, {2 * TARGET_WARPS} * 32 / THREADS)"
    known_storage_work = checked_lanes = 0
    if direct_coupling and leaf_members:
        row_offsets = next(values for _, name, values in tables if name == "CG_ROWS")
        for operation, member, limit, _, _ in steps:
            if operation != 4:
                continue
            checked_lanes += (limit + channel_tile - 1) // channel_tile * channel_tile
            coupling = leaf_members[member][0]
            _, left, right, width, row = nodes[coupling]
            left_offset, right_offset, _, right_adjoint = direct_coupling[coupling]
            if left >= 0 and right < 0 and left_offset < 0 and right_offset >= 0 and right_adjoint >= 0:
                row = row if row >= 0 else ~row
                known_storage_work += limit * (row_offsets[row + width] - row_offsets[row])
    fixed_storage = known_storage_work > 6 * checked_lanes
    fixed_template = "template<bool Constant, bool Cached>"
    left_value = "cg.left >= 0 ? left_input.read(e.left) : ws.input(~left)"
    right_value = "Cached ? right_input.read(c) : ws.input(cg.right + c)"
    write_right = "direct.write_right) write_partial(direct.right_adjoint, c, grad);"
    if fixed_storage:
        fixed_template = "template<bool Constant, bool Cached, bool FixedOperands = false>"
        left_value = f"FixedOperands ? ws.value.read(cg.left + e.left)\n                    : ({left_value})"
        right_value = f"FixedOperands ? OperandView{{direct.right, 32}}.read(c)\n                : ({right_value})"
        write_right = "FixedOperands || " + write_right
    input_layout = tuple(component_layout(meta, "input"))
    if compact_scope:
        input_layout = tuple(input_layout[i] for i in schedule.input_map)
    if packed_register_walk and not limit_pair_emission:
        work_budget = max(work_budget, PROJECTED_VALUE_GROUP_WORK * 4 // element_size)
    all_register_groups = (
        (private_input_adjoint or (pair_workspace.bounded_pair_scope or packed_register_walk) and not limit_pair_emission)
        and sum(work) <= 18 * window_budget
    )
    if expanded_windows:
        work_budget = max(work_budget, window_budget)
    registers_per_sm = meta.get("regs_per_multiprocessor", 64 * 1024)
    stream_budget = 512 // element_size
    private_reverse = order > 0 and element_size == 4 and not sparse_channels and projection is None
    reverse_register_budget = min(stream_budget, registers_per_sm // (20 * 32))
    stream_second = order == 2 and private_reverse
    if stream_second:
        stream_budget = reverse_register_budget
    private_budget = min(224, registers_per_sm // (2 * threads) - 32)
    staged_adjoint_bytes = 2 * meta["input_dim"] * threads * element_size
    staged_adjoints = (
        order == 3 and element_size == 4 and small_walk and not compact_scope
        and constants["COMPLETE_INPUT"] and len(ordered_groups) == 1 and len(cohorts) == 1
        and stream_budget < planes <= private_budget and channel_tile == 32
        and active_inputs == input_capacity and staged_adjoint_bytes <= shared_limit
        and cg_emit.coalesced_streaming_fits(input_layout, raw_widths)
    )
    load_weights_on_use |= inline_projection and staged_adjoints
    inline_register_budget = registers_per_sm // (16 * 32) - 32
    forward_weight_cache = (
        warp_projection and element_size == 4 and full_channel_tiles
        and 1 < meta["num_elements"] <= min(channel_tile, 16 // element_size)
        and planes + meta["num_paths"] > inline_register_budget
    )
    uniform_bands = private_input_adjoint and len(cohorts) == 1 and active_inputs == input_capacity
    window_register_budget = 192 if uniform_bands else 224
    # Persistent adjoints, live CG jets, and arithmetic temporaries.
    adjoint_words = adjoint_fields * words_per_element
    window_registers = (adjoint_words * meta["input_dim"] + 2 * output_dim * words_per_element
                        + 2 * (jet_bytes // 4) * constants["LIVE_COMPONENTS"] + 64)
    group_weight_mix = projected_windows and uniform_bands and not inline_projection
    direct_row_fusion = private_input_adjoint and projection is None and window_work > window_budget
    fuse_walk = (
        expanded_windows or direct_row_fusion or packed_step_limits
        or (group_weight_mix and window_work > TERMS_PER_SLICE)
        or (stream_second and small_walk and REGISTER_GROUP_WORK < scope_work <= PROJECTED_VALUE_GROUP_WORK)
    )
    input_supports = {}
    split_window_work = walk_work > 2 * window_budget
    retire_input = (expanded_windows and split_window_work and 32 % channel_tile == 0
                    and max(meta["input_dim"], len(ordered_groups)) <= 64)
    input_window_capacity = 0
    input_window_limit = ordinary_bytes = 0
    if (expanded_windows and uniform_bands and full_channel_tiles
            and group_weight_mix and channel_tile == 32 and (not paired_geometry or split_window_work)):
        # Keep the window's group order when its input rows are shared by two
        # owners. Size a virtual independent tile for the same staging plan.
        independent_bytes = planes * threads * element_size if paired_geometry else cohorts[0][4]
        ordinary_bytes = independent_bytes - attribute_planes * threads * element_size
        input_window_capacity, input_window_limit = cg_emit.shared_input_capacity(
            meta["input_dim"], ordinary_bytes, threads, element_size, smem_per_sm, registers_per_sm,
        )
    paired_bands = cooperate_bands and threads == 64 and len(cohorts) == 1
    if paired_bands:
        shared_bytes = (input_fields * meta["input_dim"] * 32 + output_attr_fields * threads) * element_size
        cohorts = [(*cohorts[0][:4], shared_bytes, *cohorts[0][5:])]
    register_walk, register_groups, terminal_inputs = "", 0, ()
    register_args, register_options = (), {}
    if not shared_prefixes:
        register_args = tables, schedule.pair_events, group_pairs, pairs, ordered_limits, leaf_members, schedule.register_direct
        register_options = dict(
            small_walk=small_walk, input_layout=input_layout, element_size=element_size,
            all_register_groups=all_register_groups,
            register_input_adjoint=register_input_adjoint or (channel_windows and not private_input_adjoint),
            channel_windows=channel_windows, private_input_adjoint=private_input_adjoint,
            inline_projection=(projection, meta) if inline_projection else None,
            reverse_projection=order > 0 and inline_projection,
            mixed_prefix=mixed_prefix or packed_step_limits, work_budget=work_budget, load_weights_on_use=load_weights_on_use,
            split_step=split_step, forward_weight_cache=forward_weight_cache,
            input_supports=input_supports if retire_input else None, group_weight_mix=group_weight_mix,
            prune_prefix=prune_prefix or packed_step_limits, fold_parameter_guard=order == 1,
            fuse_accumulation=fuse_walk, mark_input_phases=bool(input_window_limit),
            optimize_raw_rows=(fuse_walk and private_input_adjoint
                               and (threads == 32 or input_window_capacity or paired_bands or direct_row_fusion)),
            early_store_budget=planes - stream_budget if stream_second and planes > stream_budget else None,
        )
        register_walk, register_groups, terminal_inputs = emit_register_walk(
            *register_args, **register_options,
        )
    valid_windows = not (leaf_members or max_repeats or register_groups != len(ordered_groups))
    window_tables, shared_full_band = "", False
    if channel_windows and valid_windows:
        window_tables, shared_full_band = cg_emit.emit_channel_windows(
            tables, ordered_limits, owner_channels, channel_tile, meta["input_strides"],
            direct_groups=private_input_adjoint, input_channels=meta["input_channels"], paired=paired_bands,
        )
    whole_bands = (expanded_windows and (wide_masks or input_window_limit > 0 or paired_geometry)
                   and uniform_bands and full_channel_tiles and shared_full_band)
    if channel_windows and (not valid_windows or (paired_geometry and not whole_bands)):
        if require_register_windows:
            return None
        return emit_cg_layout(meta, graph, factors, limits, original_projection, right_pairs,
                              order=order, allow_channel_windows=False, shared_memory_limit=shared_memory_limit)
    placed = place_register_windows(
        meta, register_walk, register_groups, terminal_inputs, register_args, register_options,
        windows, atom_tile, cohorts, input_layout, raw_widths, scalar_factors, roots,
        threads=threads, order=order, whole_bands=whole_bands, input_window_capacity=input_window_capacity,
        input_window_limit=input_window_limit, ordinary_bytes=ordinary_bytes, split_window_work=split_window_work,
        retire_input=retire_input, input_fields=input_fields, output_attr_fields=output_attr_fields,
        window_registers=window_registers, window_register_budget=window_register_budget,
        dense_attribute_bytes=dense_attribute_bytes, shared_residency=shared_residency,
    )
    register_walk, register_groups, terminal_inputs = placed.source, placed.register_groups, placed.terminal_inputs
    cohorts, whole_bands, shared_inputs = placed.cohorts, placed.whole_bands, placed.shared_inputs
    input_group_order, window_adjoints, window_partition = placed.input_group_order, placed.window_adjoints, placed.partition
    paired_windows, single_warp_residency, retire_input = placed.paired_windows, placed.single_warp_residency, placed.retire_input
    if register_input_adjoint:
        constants["REGISTER_INPUT_WAVES"] = 3
    contract_walk = CONTRACT_WALK
    single_register_group = small_walk and len(ordered_groups) == register_groups == 1
    if raw_weights and not single_register_group:
        return None
    compact_scope = compact_scope and single_register_group
    short_reverse = short_reverse and single_register_group
    constants["STATIC_SCOPE"] = int(single_register_group and (compact_scope or not constants["COMPACT_INPUT"]))
    split_register_work = bool(split_step and single_register_group)
    if split_register_work and not regular_first:
        constants["SPLIT_REGISTER_WORK"] = 4 * sm_count
    private_planes = planes if single_register_group and planes * element_size // 4 <= private_budget else 0
    attributes = meta["num_elements"]
    attribute_planes = adjoint_fields * attributes
    hot_planes = planes - attribute_planes
    attribute_work = attributes * len(roots)
    wide_attribute_row = regular_first and attributes > 32
    # Short first-reverse attribute walks can scalarize their adjoints.
    private_first_attrs = order == 1 and private_planes and attribute_work <= PROJECTED_VALUE_GROUP_WORK
    # Runtime-indexed attribute adjoints need backing storage. Keep the
    # remaining private planes eligible for scalarization on the same walk.
    shared_private_attrs = (single_register_group and private_reverse and not (max_repeats or global_workspace)
                            and not private_first_attrs
                            and 0 < hot_planes <= min(reverse_register_budget, private_budget) < planes
                            and 2 * attribute_planes > planes
                            and all(c[4] == planes * threads * element_size for c in cohorts))
    if shared_private_attrs:
        private_planes = hot_planes
    cache_attributes = (
        order == 1 and single_register_group and scope_work > TERMS_PER_SLICE
        and (planes + 2 * count + 32 + attributes) * TARGET_WARPS * 32 <= registers_per_sm
    )
    constants["PRIVATE_PLANES"] = private_planes
    constants["PRIVATE_INPUT_ADJOINT"] = int(private_input_adjoint)
    constants["PRIVATE_OUTPUT_SEEDS"] = int(private_input_adjoint)
    constants["STREAM_GRADIENTS"] = int(private_planes > stream_budget and constants["COMPLETE_INPUT"])
    batch_width = max(meta["input_size"], meta["output_dim"], meta["num_elements"])
    rightmost_lane = ((owner_channels + channel_tile - 1) // channel_tile) * channel_tile - 1
    last_component = max(
        offset + rightmost_lane * stride
        for side in ("input", "output")
        for offset, stride in zip(meta[f"{side}_offsets"], meta[f"{side}_strides"], strict=True)
    )
    batch_limit = (2**31 - 1 - last_component) // batch_width - threads
    constants["NARROW_BATCH"] = int(bool(private_planes or channel_windows) and batch_limit > 0)
    constants["BATCH_LIMIT"] = max(1, batch_limit)
    local_layouts = ""
    store_input_condition = "!STREAM_GRADIENTS && "
    store_input_component = ("            if (!(slice.inputs & (1ull << i))) continue;\n"
                             if private_input_adjoint else
                             "            const int i = __ffs(inputs) - 1;\n" if channel_windows else "")
    if terminal_inputs and constants["STREAM_GRADIENTS"]:
        # Keep the remaining coalesced writes together in the epilogue.
        store_input_condition = ""
        if terminal_inputs == tuple(range(terminal_inputs[0], len(input_layout))):
            store_input_component += f"            if (i < {terminal_inputs[0]}) continue;\n"
        else:
            terminal = ", ".join("true" if i in terminal_inputs else "false" for i in range(len(input_layout)))
            local_layouts += f"    constexpr bool terminal_input[] = {{{terminal}}};\n"
            store_input_component += "            if (!terminal_input[i]) continue;\n"
    min_blocks = 0
    if private_planes:
        compact_reverse = use_spine_budget and scope_work <= PROJECTED_VALUE_GROUP_WORK
        private_attr_planes = 0 if shared_private_attrs else attributes
        words = (private_planes - private_attr_planes + 2 * primal_fields * count if compact_reverse
                 else private_planes * element_size // 4)
        max_blocks = (16 if compact_reverse else TARGET_WARPS) * 32 // threads
        if regular_first and split_register_work:
            # Both the CG values and their adjoints stay live within each window.
            words += 2 * (jet_bytes // 4) * constants["LIVE_COMPONENTS"]
        min_blocks = min(max_blocks, registers_per_sm // ((words + 32) * threads))
        if order == 2 and inline_projection and not load_weights_on_use:
            # Raw weight jets and their adjoints compete for the same registers.
            weight_count = len({path for row in projection for path, _ in row})
            live_words = words + 2 * weight_count * jet_bytes // 4
            weighted_blocks = registers_per_sm // ((live_words + 32) * threads)
            if max(1, weighted_blocks) + 2 <= min_blocks:
                min_blocks = weighted_blocks
        contract_bounds = f"__launch_bounds__(THREADS, {max(1, min_blocks)})"
        cohorts = [(*c[:4], c[4] - private_planes * threads * element_size, *c[5:]) for c in cohorts]
    if private_planes or compact_scope:
        local_layouts += local_components("input", input_layout) + "\n"
    if private_planes:
        local_layouts += local_components("output", component_layout(meta, "output")) + "\n"
    if single_register_group:
        arguments = (
            "(params, atom, channel, "
            f"valid && channel < {ordered_limits[0]}, jets, input_count, pair_values, pair_partial, "
            "PRIVATE_PLANES ? local_planes : nullptr, raw);\n"
        )
        mixed_call = f"        register_group_0{arguments}"
        if cache_attributes:
            mixed_call = """ {
        #pragma unroll
        for (int e = 0; e < NUM_ELEMENTS; ++e)
            params.cached_attrs[e] = atom < atoms ? __ldg(params.a + atom * NUM_ELEMENTS + e) : Element(0);
""" + mixed_call + "    }\n"
        else:
            mixed_call = "\n" + mixed_call
        contract_walk = ("    if (params.active_element >= 0 && params.active_value == Element(1))\n"
                         f"        register_group_0<true>{arguments}"
                         "    else" + mixed_call)
    # Paired warp owners join their adjoints at the partitioned band's writeback.
    partition_bands = (private_input_adjoint and not uniform_bands and len(cohorts) == 1
                       and (paired_bands or cohorts[0][4] <= band_budget))
    input_lifetimes = (cg_emit.input_adjoint_lifetimes(input_supports, input_layout, raw_widths)
                       if retire_input and uniform_bands else None)
    shared_adjoint_slots = window_adjoints
    if input_lifetimes and threads > 2 * channel_tile:
        shared_adjoint_slots = cg_emit.shared_adjoint_slots(
            input_supports, input_lifetimes, threads, element_size, cohorts[0][4], shared_limit,
            smem_per_sm, registers_per_sm,
        )
    if shared_adjoint_slots:
        adjoint_base = (cohorts[0][4] - dense_attribute_bytes(threads)) // element_size
        shared_bytes = cohorts[0][4] + 2 * len(shared_adjoint_slots) * threads * element_size
        cohorts = [(*cohorts[0][:4], shared_bytes, *cohorts[0][5:])]
    constants["SHARED_BYTES"] = max((cohort[4] for cohort in cohorts), default=0)
    attribute_bytes = dense_attribute_bytes(threads)
    if channel_windows:
        direct_groups = private_input_adjoint
        contract_walk = cg_emit.WALK
        if direct_groups:
            adjoint_arg = ", input_adjoint, output_seeds"
            if shared_inputs and not paired_windows:
                adjoint_arg += ", raw"
            calls = tuple(f"        if ((slice.groups & (1ull << {i})) && channel < {limit}) "
                     + f"register_group_{i}(params, atom, channel, true, jets, input_count, pair_values, pair_partial{adjoint_arg});"
                     for i, limit in enumerate(ordered_limits))
            if input_group_order:
                calls = tuple(calls[i] for i in input_group_order)
            if paired_windows:
                if warp_owners == 2 and window_partition:
                    cuts = (0, window_partition[0][1][1], len(calls))
                else:
                    costs = {int(m[2]): m[3].count("\n") for m in cg_emit.REGISTER_GROUP.finditer(register_walk)}
                    group_order = input_group_order if warp_owners > 2 and input_group_order else range(len(calls))
                    cuts = balanced_cuts([costs.get(i, 0) for i in group_order], warp_owners)[-warp_owners - 1:]
                contract_walk = cg_emit.paired_owner_walk(calls, cuts)
            else:
                alignment_work = ()
                if window_partition and threads > channel_tile:
                    costs = {int(m[2]): m[3].count("\n") for m in cg_emit.REGISTER_GROUP.finditer(register_walk)}
                    alignment_work = tuple(costs[group] for group in input_group_order)
                contract_walk = cg_emit.window_calls(
                    calls, input_lifetimes, window_partition, work=alignment_work,
                )
        band_shared_bytes = cohorts[0][4] - (attribute_bytes if uniform_bands or partition_bands else 0)
        resident_blocks = single_warp_residency or shared_residency(band_shared_bytes)
        if private_input_adjoint:
            if not shared_adjoint_slots and resident_blocks * threads < 384:
                # Shared memory already caps the resident warps.
                window_register_budget = 224
            resident_blocks = min(resident_blocks, registers_per_sm // (window_register_budget * threads))
        contract_bounds = f"__launch_bounds__(THREADS, {max(1, min(384 // threads, resident_blocks))})"

    input_loop = ("for (unsigned inputs = slice.inputs; inputs; inputs &= inputs - 1)" if channel_windows else
                  "for (int i = 0; i < (COMPACT_INPUT ? input_count : INPUT_COMPONENTS); ++i)")
    input_layout_name = "input_layout" if private_planes or compact_scope else "INPUT"
    input_index = "i" if compact_scope else "COMPACT_INPUT ? INPUT_MAP[input_begin + i] : i"
    load_inputs = cg_emit.LOAD_INPUTS if channel_windows else (
        f"    {input_loop}\n"
        f"        ws.load_input(i, {input_layout_name}[{input_index}], raw);"
    )
    if private_input_adjoint:
        input_loop = "#pragma unroll\n        for (int i = 0; i < INPUT_COMPONENTS; ++i)"
        load_inputs = ("    #pragma unroll\n"
                       "    for (int i = 0; i < INPUT_COMPONENTS; ++i)\n"
                       "        if (slice.inputs & (1ull << i)) ws.load_input(i, INPUT[i], raw);")
    if shared_inputs:
        load_inputs = ("    #pragma unroll\n"
                       "    for (int i = 0; i < INPUT_COMPONENTS; ++i) ws.dx.write(i, 0, 0);")
    select_cuts, cohort_cuts, minimum_ctas, minimum_slices, narrow_bands = cg_emit.cohort_launch_fragments(
        windows, register_input_adjoint=register_input_adjoint, shared_prefixes=shared_prefixes,
        fill_staged_grid=fill_staged_grid, sm_count=sm_count, resident_blocks=resident_blocks if channel_windows else 0,
        split_register_work=split_register_work, bounded_pair_scope=pair_workspace.bounded_pair_scope,
        partition_bands=partition_bands, paired_bands=paired_bands, whole_bands=whole_bands, uniform_bands=uniform_bands,
        direct_row_fusion=direct_row_fusion, walk_work=walk_work, shared_adjoint_slots=shared_adjoint_slots,
    )
    root_mix_signature = ROOT_MIX_HEADER + ROOT_MIX_BASE
    root_mix_suffix = ""
    if raw_weights or group_weight_mix:
        root_mix_signature = "__device__ __forceinline__ RootMix root_mix_from_base(Workspace ws, Root root, Jet base) {\n"
        root_mix_suffix = ("\n\n" + ROOT_MIX_HEADER + ROOT_MIX_BASE
                           + "    return root_mix_from_base(ws, root, base);\n}")
    clear_unreachable = ""
    if compact_scope and short_reverse and covered >= max(meta["input_channels"]) and meta["input_size"] % 4 == 0:
        omitted = []
        expected_inputs = sum(raw_widths.values())
        for base in sorted(set(full_inputs) - set(compact_inputs)):
            width = raw_widths[base]
            offset = meta["input_offsets"][base]
            channels = meta["input_channels"][base]
            if offset % 4 or channels % 4 or any(meta["input_offsets"][i] != offset + i - base
                   or meta["input_channels"][i] != channels or meta["input_strides"][i] != width
                   for i in range(base, base + width)):
                break
            omitted.append((offset, width, channels))
        else:
            if omitted and expected_inputs == meta["input_dim"]:
                components = ", ".join(f"{{{i}, {width}, {c}}}" for i, width, c in omitted)
                clear_unreachable = f"""    if (atom < atoms && dx) {{
        constexpr Component omitted_inputs[] = {{{components}}};
        #pragma unroll
        for (auto component : omitted_inputs) {{
            const int active_channels = min(CHANNEL_TILE, component.channels - channel_begin);
            const BatchIndex start = atom * INPUT_SIZE + component.offset + channel_begin * component.stride;
            for (int item = 4 * lane; item < active_channels * component.stride; item += 4 * CHANNEL_TILE) {{
                *reinterpret_cast<FourFields*>(dx + start + item) = FourFields{{}};
            }}
        }}
    }}
"""
                constants["COMPLETE_INPUT"] = 1
    if short_reverse:
        extra_work = 0 if compact_scope else gradient_bytes // 16
        constants["TILE_THRESHOLD"] = max(1, 4 * sm_count * threads // channel_tile + extra_work)
    fused_clear = channel_windows or compact_scope or short_reverse
    clear_gradients = cg_emit.CLEAR_GRADIENTS if fused_clear else ""
    if (order == 2 and compact_scope and covered >= max(meta["input_channels"])
            and sum(raw_widths.values()) == meta["input_dim"]):
        clear_gradients = cg_emit.clear_omitted_input(meta, raw_widths, full_inputs, compact_inputs)
    if element_size == 8:
        clear_gradients = clear_gradients.replace("float4", "double4")
    private_scalar = raw_weights and order == 0 and element_size == 4 and private_planes and 0 < max_repeats <= 2
    scalar_workspace = SCALAR_WORKSPACE if max_repeats else ""
    carveout = "100" if channel_windows else ("THREADS == CHANNEL_TILE ? 50 : 25" if shared_prefixes else "75")
    if shared_prefixes and not order and schedule.dominant_work:
        # Give the busiest cohort enough shared capacity for its planned resident work.
        workspace_bytes = cohorts[schedule.dominant_cohort][4]
        resident_ctas = min(target_ctas, shared_residency(workspace_bytes))
        resident_shared = resident_ctas * (workspace_bytes + SHARED_RESERVE)
        minimum_carveout = (100 * resident_shared + smem_per_sm - 1) // smem_per_sm
        if resident_ctas > 1 and minimum_carveout > (50 if threads == contract_tile else 25):
            carveout = str(minimum_carveout)
    if private_scalar:
        scalar_workspace = SCALAR_REGISTER_WORKSPACE
        carveout = "cudaSharedmemCarveoutDefault"
    warp_attrs = WARP_VALUE_ATTRS.substitute(
        cache_attrs=(""" else {
            const unsigned lanes = (0xffffffffu >> (32 - CHANNEL_TILE)) << tile_start;
            #pragma unroll
            for (int e = 0; e < NUM_ELEMENTS; ++e)
                params.active_attrs[e] = __shfl_sync(lanes, attribute, e, CHANNEL_TILE);
        }""" if forward_weight_cache else ""),
    )
    if group_weight_mix:
        warp_attrs = warp_attrs.replace(
            "if constexpr (!REVERSE && NUM_ELEMENTS <= CHANNEL_TILE)",
            "if (CHANNEL_TILE == 32 && NUM_ELEMENTS <= CHANNEL_TILE"
            " && !params.ra && !params.ba && !params.da && !params.dra)",
        )
    packed_layout = []
    for name, values in (
        ("VALUE_TILE_BASES", value_bands[:-1]),
        ("PARTIAL_TILE_BASES", partial_bands[:-1]),
        ("VALUE_TILE_COLUMNS", tuple(b-a for a, b in zip(value_bands, value_bands[1:]))),
    ):
        qualifier = "__constant__" if values else "constexpr"
        packed_layout.append(f"{qualifier} int {name}[] = {{{', '.join(map(str, values or (0,)))}}};")
    target_blocks = TARGET_WARPS * 32 // threads
    # Attribute adjoints occupy the tail of the standard shared workspace.
    # Leave layouts that use this tail for other live values to their own scheduler.
    trim_attributes = shared_private_attrs or (
        attribute_bytes > 0
        and not (private_planes or channel_windows or max_repeats or global_workspace or shared_adjoint_slots)
        and all(cohort[4] >= attribute_bytes for cohort in cohorts)
        and any(3 * shared_residency(cohort[4]) <= 2 * target_blocks
                and shared_residency(cohort[4] - attribute_bytes) > shared_residency(cohort[4])
                for cohort in cohorts)
    )
    split_condition = "resident_work < SPLIT_REGISTER_WORK"
    if regular_first and split_register_work:
        resident = ("std::min(resident_ctas[0][0], resident_ctas[1][0])"
                    if trim_attributes else "resident_ctas[0]")
        split_condition = f"2 * resident_work <= {resident} && (!NARROW_BATCH || n <= BATCH_LIMIT)"
    overlap_condition = "batch_for(nominal_budget / 4) < n"
    if overlap_packed:
        # Each half must expose a full wave even before the contraction is split.
        overlap_condition = f"""({overlap_condition} ||
                (n * CHANNELS >= Index(2 * THREADS) * {sm_count} &&
                 n * (unit_cells * CHANNELS / owner_unit) * sizeof(PackedJet) > Index({4 * cache_bytes})))"""
    pair_allocation = DEFAULT_PAIR_ALLOCATION
    if overlap_batches:
        pair_allocation = BATCHED_PAIR_ALLOCATION.substitute(
            workspaces=PAIR_WORKSPACE_COUNT, rounding=PAIR_WORKSPACE_COUNT - 1, overlap_condition=overlap_condition,
        )
    staged_channel = "    const int channel_begin = blockIdx.y * CHANNEL_TILE;"
    dynamic_walk = DYNAMIC_WALK
    if owner_plan:
        cohorts = [(base, *cohort[1:]) for base, cohort in zip(owner_plan[0], cohorts, strict=True)]
        select_cuts = select_cuts.replace("const int slices =", "const int level =", 1) + """                const int offset = CG_OWNER_OFFSETS[cohort.cut + level - 1];
                const int slices = CG_OWNER_OFFSETS[cohort.cut + level] - offset;
"""
        cohort_cuts = """                batch.cuts[position] = offset;
                batch.channel_tiles = cohort.channel_tiles;
"""
        staged_channel = """    const auto owner = CG_SLICE_OWNERS[launch.cuts[window] + int(blockIdx.z) - prior];
    const int channel_begin = owner.channel * CHANNEL_TILE;"""
        dynamic_walk = dynamic_walk.replace("blockIdx.y * CHANNEL_TILE", "channel - int(threadIdx.x) % CHANNEL_TILE", 1)
        contract_walk = """    for (int i = owner.begin; i < owner.end; ++i) {
        const int group = CG_SLICE_GROUPS[i];
        apply_group(group, params, atom, channel, valid && channel < LIMITS[group], jets, input_count, pair_values, pair_partial);
    }"""
    stream_double_pairs = order == 3 and element_size == 8 and bool(pairs)
    packed_loader = """__device__ __forceinline__ PackedJet load_packed(const PackedJet* ptr) {
    return *ptr;
}"""
    packed_store = "    if constexpr (std::is_same_v<Pack, double4>) *ptr = value;\n    else __stcs(ptr, value);"
    if stream_double_pairs:
        packed_loader = """template<bool Stream = false>
__device__ __forceinline__ PackedJet load_packed(const PackedJet* ptr) {
    if constexpr (Stream) {
        const auto* halves = reinterpret_cast<const double2*>(ptr);
        const auto lo = __ldcs(halves), hi = __ldcs(halves + 1);
        return {lo.x, lo.y, hi.x, hi.y};
    }
    return *ptr;
}"""
        packed_store = """    if constexpr (std::is_same_v<Pack, double4>) {
        auto* halves = reinterpret_cast<double2*>(ptr);
        __stcs(halves, make_double2(value.x, value.y));
        __stcs(halves + 1, make_double2(value.z, value.w));
    } else {
        __stcs(ptr, value);
    }"""
    # Bound repeated attribute-loop expansion along with the CG register window.
    outline_dense = (shared_private_attrs or expanded_windows or wide_attribute_row
                     or (private_input_adjoint and attribute_work > work_budget)
                     or (single_register_group and use_spine_budget and element_size > 4
                         and attribute_work > REGISTER_GROUP_WORK))
    # Keep wider Jets in the caller to avoid a per-root parameter copy.
    packed_attribute_work = (packed_register_walk and register_groups == len(ordered_groups)
                             and attribute_work > REGISTER_GROUP_WORK and jet_bytes <= 16)
    bound_attribute_unroll = global_workspace or shared_private_attrs or wide_attribute_row
    if order >= 2 and not bound_attribute_unroll:
        inline_calls = 0
        if not (outline_dense or group_weight_mix):
            inline_calls += len(re.findall(r"(?:root_mix|mix_weights)[(<]", register_walk))
        if not (outline_dense or packed_attribute_work):
            inline_calls += register_walk.count("parameter_gradients")
        # Each expanded body reads both its attribute and parameter jets.
        parameter_fields = 2 + (order == 3)
        expanded_work = attributes * inline_calls * 2 * parameter_fields * CACHE_ACCESS_COST
        bound_attribute_unroll = expanded_work > REVERSE_STATIC_WORK_LIMIT
    source = CUDA_SOURCE.substitute(
        staged_entry=staged_entry(order),
        attribute_init_guard="params.da || params.dra" if trim_attributes
                             else "!PRIVATE_OUTPUT_SEEDS || params.da || params.dra",
        attribute_plane="0, nullptr" if shared_private_attrs else "dg.offset + WRITE_OUTPUT * OUTPUT_COMPONENTS * THREADS, local",
        attribute_base="nullptr" if shared_private_attrs and order == 3 else "local",
        **cohort_residency_source(
            order, attribute_bytes, trim_attributes=trim_attributes, shared_private_attrs=shared_private_attrs,
            narrow_bands=narrow_bands, window_residency=window_partition and not (paired_windows or paired_bands),
        ),
        packed_layout="\n".join(packed_layout),
        **cg_emit.pair_launch_fragments(pair_workspace, batch_stream, batch_values, batch_partial),
        component=CUDA_COMPONENT,
        packed_loader=packed_loader,
        packed_store=packed_store,
        forward_weight_mix=FORWARD_WEIGHT_MIX if forward_weight_cache else "",
        **device_jet_products(fuse_walk=fuse_walk),
        storage_declaration=("__shared__ Element* storage;" if global_workspace
                             else "extern __shared__ __align__(16) Element storage[];"),
        workspace_parameter=", Element* workspace" if global_workspace else "",
        workspace_argument=", workspace.data_ptr<Element>()" if global_workspace else "",
        workspace_setup=GLOBAL_WORKSPACE_SETUP if global_workspace else "",
        workspace_batch_limit=GLOBAL_WORKSPACE_BATCH if global_workspace else "",
        workspace_allocation=GLOBAL_WORKSPACE_ALLOCATION if global_workspace else "",
        launch_smem="0" if global_workspace else "launch.shared",
        max_smem="0" if global_workspace else "SHARED_BYTES",
        cohort_smem="0" if global_workspace else "COHORTS[i].shared",
        element_unroll_width=" 1" if bound_attribute_unroll else "",
        attribute_scan=(TILE_ATTRIBUTE_SCAN
                        if first_owner or order == 3 or shared_private_attrs or wide_attribute_row
                        else Template(LANE_ATTRIBUTE_SCAN).substitute(unroll=" 1" if global_workspace else "")),
        element_type="double" if element_size == 8 else "float",
        root_mix_spacing="" if group_weight_mix else "\n",
        root_mix_signature=root_mix_signature, root_mix_suffix=root_mix_suffix,
        unfactored_weight="scale(base, root.scale)" if raw_weights else "base",
        unfactored_weight_adjoint="scale(seed, root.scale)" if raw_weights else "seed",
        cached_attributes=("    Element cached_attrs[NUM_ELEMENTS] = {};\n" if cache_attributes else
                           "    Element active_attrs[NUM_ELEMENTS] = {};\n" if forward_weight_cache else ""),
        attribute_jet=("Jet{params.cached_attrs[e], 0, 0, 0}" if cache_attributes else
                       "read_parameter(params.a, params.ra, params.ba, atom * NUM_ELEMENTS + e)"),
        warp_value_attrs=(warp_attrs if warp_projection or group_weight_mix else
                          warp_attrs.replace("!REVERSE && NUM_ELEMENTS <= CHANNEL_TILE",
                                                   "CHANNEL_TILE == 32 && NUM_ELEMENTS <= CHANNEL_TILE")
                          .replace("        if (__popc(live) == 1) {",
                                   "        if (__popc(live) == 1 && !params.da) {")
                          if short_reverse else ""),
        leaf_qualifier=("__forceinline__" if order == 0 or (
            shared_prefixes and order == 3 and meta["use_reduced_cg"]
        ) else "__noinline__"),
        walk_qualifier="__forceinline__" if order == 0 or (order == 3 and right_pairs) else "__noinline__",
        fixed_template=fixed_template, fixed_right_value=right_value,
        fixed_write_right=write_right,
        fixed_operand_dispatch=FIXED_OPERAND_DISPATCH if fixed_storage else "",
        group_pair_limit=", limit" if exact_pair_support else "",
        pair_limit_check="    if (RAGGED && owner.channel >= pair.limit) return;\n" if exact_pair_support else "",
        leaf_columns=", seed_rows, close_tile" if use_leaf_transpose else "",
        leaf_index_layout=LEAF_INDEX_LAYOUT if use_leaf_transpose else "",
        leaf_seed=LEAF_SEED_GATHER.replace("{left_value}", left_value) if use_leaf_transpose else LEAF_VALUE_INIT,
        leaf_end=LEAF_END if use_leaf_transpose else "",
        leaf_close=LEAF_CLOSE_TRANSPOSE if use_leaf_transpose else LEAF_CLOSE_VALUE.replace("{left_value}", left_value),
        packed_register_helper='' if shared_prefixes else PACKED_REGISTER_HELPER,
        register_walk=register_walk,
        contract_walk=contract_walk,
        dynamic_walk="" if channel_windows or (all_register_groups and register_groups == len(ordered_groups))
        else dynamic_walk,
        channel_windows=window_tables,
        channel_begin=("    const BandSlice slice = BAND_CUTS[launch.cuts[0] + blockIdx.y];\n"
                       "    const int channel_begin = slice.tile * CHANNEL_TILE;" if channel_windows else
                       staged_channel),
        store_parameter=", bool exclusive" if channel_windows else "",
        store_exclusive=("exclusive" if channel_windows else "gridDim.z == 1" if split_register_work
                         else "COMPLETE_OUTPUT || (COHORT_COUNT == 1 && gridDim.z == 1)"),
        store_argument=", slice.parts == 1" if channel_windows else "",
        input_loop=input_loop,
        input_index=input_index,
        static_input_count=str(len(input_layout)) if compact_scope else "INPUT_COMPONENTS",
        load_inputs=load_inputs,
        store_input_condition=store_input_condition, store_input_component=store_input_component,
        clear_gradients=clear_gradients, clear_unreachable=clear_unreachable,
        split_register_setup=f"""    const Index resident_work = ((n + THREADS / CHANNEL_TILE - 1) / (THREADS / CHANNEL_TILE))
                                * ((CHANNELS + CHANNEL_TILE - 1) / CHANNEL_TILE);
    const bool split_register_work = {split_condition};
""" if split_register_work else "",
        complete_input="COMPLETE_INPUT && !split_register_work" if split_register_work else "COMPLETE_INPUT",
        replica_count="constexpr int WEIGHT_REPLICAS = 32;\n\n" if short_reverse else "",
        replica_state="    unsigned replica_stride = 0;\n" if short_reverse else "",
        replica_offset=cg_emit.REPLICA_OFFSET if short_reverse else "",
        reduce_replicas=cg_emit.REDUCE_REPLICAS if short_reverse else "",
        allocate_replicas=cg_emit.ALLOCATE_REPLICAS if short_reverse else "",
        finalize_replicas=cg_emit.FINALIZE_REPLICAS if short_reverse else "",
        replica_params=", -1, 0, replicated_weights ? NUM_ELEMENTS * unsigned(WEIGHT_SIZE) : 0u" if short_reverse else "",
        parameter_gradient="replica_dw" if short_reverse else "dw",
        allocate_gradient="at::empty_like(data)" if fused_clear else "overwrite ? at::empty_like(data) : at::zeros_like(data)",
        joint_zero="" if fused_clear else "    if (joint_weights) at::_foreach_zero_({dw, drw});",
        clear_outputs=("    clear_gradients({COMPLETE_INPUT ? at::Tensor() : dx, replica_dw, da, COMPLETE_OUTPUT ? at::Tensor() : dg, COMPLETE_INPUT ? at::Tensor() : drx, drw, dra}, "
                       "at::cuda::getCurrentCUDAStream());\n" if short_reverse else
                       "    clear_gradients({dx, dw, da, COMPLETE_OUTPUT ? at::Tensor() : dg, drx, drw, dra}, "
                       "at::cuda::getCurrentCUDAStream());\n" if compact_scope else
                       "    clear_gradients({dx, dw, da, dg, drx, drw, dra}, at::cuda::getCurrentCUDAStream());\n"
                       if channel_windows else ""),
        unroll="    #pragma unroll\n" if private_planes else "",
        local_layouts=local_layouts,
        input_layout=input_layout_name,
        output_layout="output_layout" if private_planes else "OUTPUT",
        register_dispatch=(
            (cg_emit.DIRECT_REGISTER_DISPATCH if private_input_adjoint
             else cg_emit.REGISTER_DISPATCH).rstrip("\n")
            if channel_windows else ("" if shared_prefixes else (

            "    if (run_register_group(index, params, atom, channel, valid, jets, input_count, "
            "pairs, pair_partial" + (", nullptr, {}" if small_walk else "") + ")) return;"
        ))),
        contract_jets=("PackedJet jets[1 + REVERSE];" if packed_step_limits and register_groups == len(ordered_groups)
                       else "PackedJet jets[(1 + REVERSE) * LIVE_COMPONENTS];"),
        active_guard="" if shared_prefixes or channel_windows else "    if (!valid) return;\n",
        contract_bounds=contract_bounds,
        linear_pair_owner=LINEAR_PAIR_OWNER,
        raw_transpose_residency=384 if raw_group_work > 256 and not shared_prefixes else 512,
        select_cuts=select_cuts, cohort_cuts=cohort_cuts,
        contract_carveout=carveout,
        scalar_workspace=scalar_workspace,
        scalar_factor=SCALAR_FACTOR if max_repeats else "",
        scalar_adjoint=SCALAR_ADJOINT if max_repeats else "",
        scalar_initialize=SCALAR_INITIALIZE if max_repeats and not private_scalar else "",
        pair_allocation=pair_allocation,
        batch_workspaces=BATCH_WORKSPACES if overlap_batches else "",
        packed_operand_read=(
            "stride == 32 ? __ldcs(base + c * 32) : base[c * stride]" if stream_packed else "base[c * stride]"
        ),
        packed_load=packed_load, prefix_padding_setup=prefix_padding_setup, prefix_padding_store=prefix_padding_store,
        right_prefix_operand=RIGHT_PREFIX_OPERAND if pair_workspace.packed_right_partials else "",
        right_prefix_adjoint=RIGHT_PREFIX_ADJOINT if pair_workspace.packed_right_partials else "",
        allocator_header='#include <c10/cuda/CUDACachingAllocator.h>\n' if overlap_batches else "",
        stream_event=CUDA_STREAM_EVENT if overlap_batches or parallel_cohorts else "",
        batch_setup=BATCH_OVERLAP_SETUP if overlap_batches else "",
        batch_select=BATCH_OVERLAP_STREAM if overlap_batches else "",
        batch_join=BATCH_OVERLAP_JOIN if overlap_batches else "",
        batch_stream=batch_stream, batch_values=batch_values, batch_partial=batch_partial,
        cohort_fork=COHORT_FORK.substitute(batch_stream=batch_stream, batch_guard="!overlap_batches && " if overlap_batches else "") if parallel_cohorts else "",
        choose_cohort_stream=CHOOSE_COHORT_STREAM.substitute(batch_stream=batch_stream) if parallel_cohorts else "",
        cohort_stream="execution" if parallel_cohorts else batch_stream,
        cohort_join=COHORT_JOIN.substitute(batch_stream=batch_stream) if parallel_cohorts else "",
        constants="\n".join(f"constexpr int {key} = {value};" for key, value in constants.items()),
        metadata="\n".join(metadata),
        edge_index="uint16_t" if compact_edges else "int",
        coupling_index="int16_t" if compact_couplings else "int",
        coupling_alignment=16 if compact_couplings else 4,
        pair_kernels=emit_pair_kernels(pairs, static_raw_groups, pair_rows, pair_edges,
                                       pair_grad_rows, pair_grad_edges, meta["input_channels"], pair_users,
                                       pair_workspace.packed_parent_partials,
                                       tile_products=not shared_prefixes,
                                       packed_load="load_packed<true>" if stream_double_pairs else packed_load,
                                       value_limits=[(width + 31) // 32 * 32 for width in pair_workspace.stored_channels]
                                       if value_bands else ()),
        coupling_kernels=DYNAMIC_COUPLINGS, weight_projection=projection_source,
        cohorts="\n".join("    {" + ", ".join(map(str, c)) + "}," for c in cohorts) or "    {},",
    )
    if owner_plan:
        source = source.replace("dim3(tiles, launch.channel_tiles, launch.slices)", "dim3(tiles, 1, launch.slices)", 1)
    split_pairs = order == 3 and element_size == 4 and bounded_contract and pair_workspace.static_groups > 0
    if element_size == 4 and (large_workload or split_pairs):
        source = compact_float32_literals(source)
    if partition_bands or uniform_bands:
        regular_weights = False
        if projected_windows and uniform_bands:
            projection_bytes = projection_constant_bytes(meta, weight_paths)
            hot_edges = next((len(edges) for _, name, edges in data if name == "CG_HOT_EDGES"), 1)
            edge_bytes = hot_edges * (8 if compact_edges else 16)
            layout_bytes = 2048  # The constant input, output, and compact component tables.
            regular_weights = (
                projection is not None and projection_stride == "CHANNELS"
                and edge_bytes + projection_bytes + layout_bytes <= 64 * 1024
                and all(width == weight_channels for width in meta["path_channels"])
                and all(offset == i * weight_channels for i, offset in enumerate(meta["path_offsets"]))
                and all(limits[basis] == weight_channels for basis in range(len(weight_paths)))
            )
        specialize_whole = (uniform_bands and full_channel_tiles and shared_full_band and direct_row_fusion
                            and not (projected_windows or whole_bands or wide_masks))
        source = cg_emit.specialize_band_schedule(
            source, contract_bounds, input_layout, raw_widths, minimum_ctas,
            projected=projected_windows and uniform_bands, regular_weights=regular_weights,
            always_clear=minimum_slices > 1, whole_bands=whole_bands, specialize_whole=specialize_whole,
            channel_tile=channel_tile,
        )
        if (direct_row_fusion and channel_tile == 32
                and cg_emit.coalesced_streaming_fits(input_layout, raw_widths)):
            source = cg_emit.coalesce_band_inputs(source, input_layout, raw_widths)
    if shared_inputs:
        source = source.replace("struct Workspace {", cg_emit.STAGE_INPUT_ROW + "struct Workspace {", 1)
        source = source.replace("return (COMPACT_INPUT ? count : INPUT_COMPONENTS) * THREADS;",
                                f"return {shared_inputs} * THREADS;", 1)
        source = cg_emit.stream_window_adjoints(source, input_layout, raw_widths)
    if group_weight_mix:
        source = cg_emit.emit_group_weight_mix(source)
        if projection is not None:
            source = cg_emit.pack_projected_weights(source, element_size)
        source = cg_emit.stage_group_inputs(
            source, (len(meta["input_strides"]) + 63) // 64, wide_masks, meta.get("l2_cache_bytes", 0),
            coalesce_complete=meta["use_reduced_cg"],
        )
    if outline_dense and not group_weight_mix:
        source = cg_emit.outline_dense_weight_mix(source)
    if outline_dense or packed_attribute_work:
        source = cg_emit.outline_dense_parameter_gradients(source)
    if private_input_adjoint and wide_masks:
        # Expand the tested bit-scan form to the native word containing each component.
        source = re.sub(r"slice\.groups & \(1ull << (\d+)\)", r"slice.visits(\1)", source)
        source = source.replace("slice.inputs & (1ull << i)", "slice.reads(i)")
        source = re.sub(r"slice\.inputs & \(1ull << \((\d+) \+ c\)\)", r"slice.reads(\1 + c)", source)
    if shared_adjoint_slots:
        source = cg_emit.stage_shared_input_adjoints(
            source, shared_adjoint_slots, meta["input_dim"], adjoint_base,
        )
    staged_primals = False
    if stream_second:
        from .double_backward import stage_private_primals

        source, staged_primals = stage_private_primals(
            source, meta, constants, shared_private_attrs=shared_private_attrs, compact_scope=compact_scope,
            scope_work=scope_work, shared_limit=shared_limit, threads=threads, min_blocks=min_blocks,
        )
    cache_slices = group_weight_mix and not whole_bands
    if ((cache_slices or (input_lifetimes and shared_adjoint_slots))
            and full_channel_tiles and meta.get("l2_cache_bytes", 0)):
        source = cg_emit.order_projected_windows(source, meta["l2_cache_bytes"])
    if input_lifetimes:
        source = cg_emit.write_retired_input_adjoints(source, input_layout, raw_widths, channel_tile)
    if order == 1:
        from .backward import stage_short_adjoint_writeback

        source = stage_short_adjoint_writeback(
            source, meta, constants, contract_bounds, max(1, min_blocks), input_layout, raw_widths,
            threads=threads, channel_tile=channel_tile, sparse_channels=sparse_channels,
            private_scope=bool(private_planes) and not (compact_scope or split_register_work or max_repeats),
        )
    if staged_adjoints and constants["STREAM_GRADIENTS"] and not terminal_inputs:
        from .triple_backward import stage_streamed_adjoint_writeback

        staged_blocks = 0
        if inline_projection:
            staged_blocks = max(1, min(registers_per_sm // (192 * threads), smem_per_sm // staged_adjoint_bytes))
        source = stage_streamed_adjoint_writeback(source, input_layout, raw_widths, contract_bounds, staged_blocks)
    if paired_windows or paired_bands:
        source = cg_emit.pair_warp_owners(
            source, input_layout, raw_widths, packed_atoms=paired_bands, owners=warp_owners,
            attribute_owners=attribute_owners,
        )
    elif window_partition:
        source = cg_emit.schedule_window_partitions(source, window_partition)
    if split_pairs:
        source = split_static_pairs(source)
    direct_weight_bytes = meta["num_elements"] * meta["weight_numel"] * element_size
    # Keep the four-field weights within a quarter of L2 for the direct walk.
    if (direct_row_fusion and uniform_bands and smem_per_sm < direct_weight_bytes <= cache_bytes // 16
            and all(width == weight_channels for width in meta["path_channels"])
            and all(offset == i * weight_channels for i, offset in enumerate(meta["path_offsets"]))):
        source = cg_emit.pack_direct_weight_rows(source, element_size)
    return _CGLayout(source, schedule.dominant_partitions * contract_tile / threads,
                     bool(constants["STATIC_SCOPE"]), register_input_adjoint, staged_primals,
                     2 * (pair_components + partial_count) * owner_channels * element_size)


def compact_float32_literals(source):
    """Emit short FP32 values for the large generated coefficient tables."""
    @lru_cache(maxsize=65536)
    def literal(text):
        value = float(text) if "." in text or "e" in text else float(int(text))
        value = struct.unpack("=f", struct.pack("=f", value))[0]
        short = format(value, ".9g")
        if "." not in short and "e" not in short:
            short += ".0"
        return short + "f"

    return re.sub(r"Element\((-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\)", lambda match: literal(match[1]), source)
