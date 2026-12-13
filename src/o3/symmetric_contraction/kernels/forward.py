"""Generate symmetric contraction values."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate
from string import Template

from ..couplings import reuse_primitive_prefixes, select_private_bases
from .cg_emit import (
    ATTRIBUTE_SPAN, ENTER, LEAVE, SCAN_ATTRIBUTE_SPAN, bind_scope_loads, factored_row, prefix_keys,
    topological_lifetimes,
)
from .segmented import (
    INIT, NAMESPACE, TERMS_PER_SLICE, WEIGHT_MIX, balanced_cuts, channel_tile_work, compact_scope_tiles,
    contraction_initializer, make_plan,
)
from .utils import (
    BLOCK_SIZE, CACHE_ACCESS_COST, CGPreparation, CUDA_STREAM_EVENT, DEFAULT_BLOCK_SHARED_BYTES, HOT_PAIR_MIN_SLICES,
    PACK_FEATURES, PROJECTED_GRID_MIN_SLICES, SHARED_RESERVE, angular_rows, array, component_layout,
    cuda_opt_in_shared_memory, cuda_stream_events, local_components, reachable_cg_spines, shared_memory_budget,
)


WINDOW_CAPACITY = 8


def short_value_scope(meta, graph=None, *, max_slices=2):
    """Size a generated forward scope by raw planes and instruction demand."""
    fp32_reduced = meta.get("element_size", 4) == 4 and meta.get("use_reduced_cg", False)
    if not fp32_reduced and meta["input_dim"] + len(meta["output_offsets"]) > 64:
        return 0
    graph = meta["cg_dag"] if graph is None else graph
    nodes, roots, blocks = (graph[key] for key in ("nodes", "roots", "local_cg"))
    used = (nodes[i] for i in reachable_cg_spines(nodes, roots) if nodes[i]["kind"] != "input")
    couplings = tuple(used)
    edges = sum(len(blocks[node["cg_id"]]["coefficients"]) for node in couplings)
    mixing = sum(nodes[root["node_id"]]["irrep_dim"] for root in roots)
    widths = meta["input_channels"]
    # A private window repeats its instructions even for inactive channel lanes.
    if (edges + mixing) * (meta["channels"] * len(widths)) > max_slices * TERMS_PER_SLICE * sum(widths):
        return 0
    return max(64, sum(node["irrep_dim"] for node in couplings))


def private_weight_fields(roots, projection):
    offsets = tuple(dict.fromkeys(root[1] for root in roots))
    if projection is None:
        return len(offsets), len(offsets)
    rows = [projection[0][offset] for offset in offsets]
    uses = Counter(source for row in rows for source, _ in row)
    active = peak = len(uses)
    for row in rows:
        if len(row) == 1 and row[0][1] == 1.:
            continue
        active += 1
        peak = max(peak, active)
        for source, _ in row:
            uses[source] -= 1
            active -= uses[source] == 0
    return active, peak


def private_scope_work(plan, layout, projection, channel_tile, raw_widths=(), channels=0, setup=0):
    work, widths = plan[:2]
    if raw_widths:
        from .cg_emit import private_cg_work

        groups, nodes, roots = (layout[key] for key in ("CG_GROUPS", "CG_NODES", "CG_ROOTS"))
        rows, edges = layout["CG_ROWS"], layout["CG_EDGES"]
        group_rows = (sum(work) > 2 * TERMS_PER_SLICE or
                      channel_tile_work(work, widths, channel_tile) >= TERMS_PER_SLICE * ((channels + channel_tile - 1) // channel_tile))
        work = [setup + private_cg_work(nodes[n0:n1], roots[p0:p1], rows, edges, raw_widths, group_rows)
                for n0, n1, p0, p1 in groups]
    score = channel_tile_work(work, widths, channel_tile)
    roots = layout["CG_ROOTS"]
    for width, (_, _, first, last) in zip(widths, layout["CG_GROUPS"], strict=True):
        limits = {offset: limit for _, offset, limit, _, _ in roots[first:last]}
        if projection is not None:
            weights, support = projection
            rows = {offset: weights[offset] for offset in limits}
            terms = sum(len(row) for offset, row in rows.items() if row != ((offset, 1.),))
            score += terms * ((width + channel_tile - 1) // channel_tile)
            limits = {source: support[source] for row in rows.values() for source, _ in row}
        score += sum((limit + channel_tile - 1) // channel_tile for limit in limits.values())
    return score


def private_basis_candidates(cg_meta, paths, limits, offsets, factors, channel_tile):
    current = cg_meta["cg_dag"]
    roots = {root["selected_basis_id"]: root for root in current["roots"]}
    dtype = cg_meta.get("source_dtype", "float64")
    choices = select_private_bases(
        dict(current, roots=tuple(roots[basis] for basis in paths)), factors, limits,
        cg_meta["input_dim"], dtype, channel_tile)
    for i, selected in enumerate(choices):
        if selected is None or len(selected.weights) != len(paths):
            if i == 0:
                # A one-dimensional polynomial space needs only a reorientation.
                oriented = reuse_primitive_prefixes(current, limits, channel_tile, dtype)
                yield None if oriented is current else (dict(cg_meta, cg_dag=oriented), limits, factors, None)
            continue
        graph = dict(selected.graph, roots=tuple(
            dict(root, selected_basis_id=basis) for basis, root in zip(paths, selected.graph["roots"], strict=True)))
        support = {basis: selected.limits[i] for i, basis in enumerate(paths)}
        factor_table = {basis: selected.factors[i] for i, basis in enumerate(paths)}
        weights = {offsets[basis]: tuple((offsets[old], weight) for old, weight in row)
                   for basis, row in zip(paths, selected.weights, strict=True)}
        yield dict(cg_meta, cg_dag=graph), support, factor_table, (weights, {offsets[i]: limits[i] for i in paths})


@dataclass(frozen=True)
class PrivateValuePlan:
    basis: tuple
    windows: tuple
    threads: int
    compact_tiles: bool
    live_fields: int
    lane_budget: int
    long_register_scope: bool
    wide_private: bool
    private_register_pressure: bool
    register_attributes: int
    complete_attributes: int
    feature_prefix: int
    balance_values: bool
    output_spans: tuple


def plan_private_value_windows(
    cg_meta, basis_paths, offsets, limits, root_factors, *, short_scope, channel_tile, planes, requested_threads,
    forward, full_support, warp_attributes, compact_tiles, balanced_scope, output_scopes, partial_scopes,
):
    """Choose a value walk and CTA shape that fit the private register budget."""
    meta = cg_meta
    channels = meta["channels"]
    channel_tiles = (channels + channel_tile - 1) // channel_tile
    out_components = len(meta["output_offsets"])
    attributes = meta["num_elements"]
    element_size = meta.get("element_size", 4)
    words_per_element = element_size // 4
    inline_projection = None
    output_spans = ()
    register_attributes = complete_attributes = feature_prefix = 0
    wide_private = balance_values = False

    def plan_private_scope(capacity, channel_scopes=False, basis=None, pressure=None):
        topology, support, weights = (cg_meta, limits, inline_projection) if basis is None else basis
        for depth_first in (False, True):
            plan = make_plan(topology, basis_paths, offsets, support, capacity, single_scope=True,
                             depth_first=depth_first, output_scopes=output_scopes,
                             channel_scopes=channel_scopes)
            if plan is None:
                return None
            scopes = len(plan[0])
            if (not (output_scopes or partial_scopes) and scopes != 1) or (partial_scopes and scopes > 128):
                return None
            layout = {name: values for _, name, values in plan[3]}
            roots = layout["CG_ROOTS"]
            live_fields = planes
            for node_begin, node_end, root_begin, root_end in layout["CG_GROUPS"]:
                live = peak = 0
                nodes = layout["CG_NODES"][node_begin:node_end]
                for phase, node, _ in topological_lifetimes(nodes, {}):
                    if phase == ENTER:
                        live += node[3]
                        peak = max(peak, live)
                    elif phase == LEAVE:
                        live -= node[3]
                active, mix_peak = private_weight_fields(roots[root_begin:root_end], weights)
                # All projected weights exist during the CG walk. Their source weights
                # can be released at the last combination, before CG temporaries exist.
                live_fields = max(live_fields, planes + max(peak + active, mix_peak))
            if live_fields * words_per_element <= 255:
                return plan, layout, live_fields
            if pressure is not None:
                pressure.append(live_fields)
        return None

    def compact_private_scope(scope, basis=None):
        support = limits if basis is None else basis[1]
        if partial_scopes and not output_scopes and len(set(support.values())) > 1:
            supported = plan_private_scope(short_scope, channel_scopes=True, basis=basis)
            if supported and compact_scope_tiles(supported[0][1], channel_tile, channel_tiles):
                def active_work(plan):
                    return sum((work + planes) * ((width + channel_tile - 1) // channel_tile)
                               for work, width in zip(*plan[:2], strict=True))

                # Channel scopes repeat tile setup only on owners of useful work.
                if 5 * active_work(supported[0]) <= 4 * active_work(scope[0]):
                    return supported, True
        return scope, False

    def active_owners(scope):
        return sum((width + channel_tile - 1) // channel_tile for width in scope[0][1])

    private = plan_private_scope(short_scope)
    if private is None:
        return None
    finalized = None
    if forward and partial_scopes:
        candidates = private_basis_candidates(cg_meta, basis_paths, limits, offsets, root_factors, channel_tile)
        for index, candidate in enumerate(candidates):
            if candidate is None:
                continue
            topology, support, _, weights = candidate
            alternate = None
            capacities = (short_scope, 3 * short_scope // 4)
            if weights is not None:
                capacities = (short_scope, 7 * short_scope // 8, capacities[-1])
            sizes = iter(capacities)
            capacity = next(sizes)
            while capacity > 0:
                pressure = []
                alternate = plan_private_scope(
                    capacity, basis=(topology, support, weights), pressure=pressure)
                if alternate is not None:
                    break
                smaller = next(sizes, 0)
                if not smaller and weights is not None and pressure:
                    # Scale the CG window to the space its measured live values can occupy.
                    available = 255 // words_per_element - planes
                    needed = min(pressure) - planes
                    smaller = 8 * ((capacity * available // needed) // 8)
                capacity = smaller
            if alternate is not None:
                widths = tuple(stride for _, stride, _ in component_layout(meta, "input")) if index else ()
                setup = meta["input_dim"] + out_components + attributes
                old_work = private_scope_work(*private[:2], inline_projection, channel_tile, widths, channels, setup)
                new_work = private_scope_work(*alternate[:2], weights, channel_tile, widths, channels, setup)
                def resident(live):
                    registers = meta.get("regs_per_multiprocessor", 64 * 1024)
                    return max(1, registers // (32 * min(255, live * words_per_element)))
                improved = new_work < old_work
                if index and improved:
                    improved = (new_work * resident(private[2]) < old_work * resident(alternate[2]) and
                                new_work * alternate[2] < old_work * private[2])
                if index and improved:
                    prior_scope = compact_private_scope(private)
                    trial_scope = compact_private_scope(alternate, (topology, support, weights))
                    prior_plan, trial_plan = prior_scope[0], trial_scope[0]
                    if prior_plan is not private:
                        old_work = private_scope_work(*prior_plan[:2], inline_projection, channel_tile, widths, channels, setup)
                    if trial_plan is not alternate:
                        new_work = private_scope_work(*trial_plan[:2], weights, channel_tile, widths, channels, setup)
                    improved = (new_work < old_work and active_owners(trial_plan) <= active_owners(prior_plan) and
                                new_work * resident(prior_plan[2]) < old_work * resident(trial_plan[2]) and
                                new_work * trial_plan[2] < old_work * prior_plan[2])
                    finalized = trial_scope if improved else prior_scope
                if improved:
                    private = alternate
                    cg_meta, limits, root_factors, inline_projection = candidate
    private, compacted = finalized if finalized is not None else compact_private_scope(private)
    compact_tiles = compact_tiles or compacted
    cg_plan, layout, live_fields = private
    registers = meta.get("regs_per_multiprocessor", 64 * 1024)
    processors = meta.get("multiprocessor_count", 1)
    lane_budget = registers // (24 * 32 * words_per_element)
    scope_budget = registers // (16 * 32 * words_per_element)
    private_register_pressure = (
        (compact_tiles or words_per_element > 1) and not balanced_scope and live_fields > scope_budget)
    private_geometry = full_support and partial_scopes and warp_attributes and requested_threads > 64
    if private_geometry and lane_budget < live_fields <= scope_budget:
        # Lower repeated input traffic while preserving register residency.
        capacity = 16 * ((scope_budget - planes) // 16)
        wider = plan_private_scope(capacity) if capacity > short_scope else None
        if wider is not None:
            wider_plan, _, wider_fields = wider
            wider_scopes = len(wider_plan[0])
            if (processors <= wider_scopes * channel_tiles and wider_scopes < len(cg_plan[0])
                    and wider_fields <= scope_budget
                    and 2 * requested_threads * wider_fields * words_per_element <= registers):
                cg_plan, layout, live_fields = wider
    scopes = len(cg_plan[0])
    roots = layout["CG_ROOTS"]
    if output_scopes and not partial_scopes:
        spans = []
        for _, _, begin, end in layout["CG_GROUPS"]:
            outputs = {(root[3], root[3] + root[4]) for root in roots[begin:end]}
            if len(outputs) != 1:
                return None
            spans.append(outputs.pop())
        if [i for begin, end in spans for i in range(begin, end)] != list(range(out_components)):
            return None
        output_spans = tuple(spans)
    long_register_scope = live_fields > lane_budget
    # Use immediate lanes when the entire attribute row fits in four
    # registers and the CG scope has work to overlap the extra loads.
    attrs = meta["num_elements"]
    if (not long_register_scope and 1 < attrs <= 16 // element_size
            and layout["CG_NODES"] and not (output_scopes or partial_scopes)):
        register_attributes = attrs
        balance_values = not full_support
    if register_attributes and full_support:
        # Limit the input values that overlap the weight-row temporaries.
        feature_prefix = min(8, meta["input_dim"])
        nodes = layout["CG_NODES"]
        if all(lhs < 0 for _, lhs, _, _, _ in nodes):
            # A direct CG scope can reorder independent rows to shorten input live ranges.
            spare_registers = lane_budget - live_fields
            room_for_partials = spare_registers >= feature_prefix + 2 * attrs

            def locality(node):
                start, lhs, rhs, size, _ = node
                first, last = sorted((~lhs, rhs))
                locality = last if room_for_partials else last - first
                return (locality, first, last, -size, start)

            cg_plan = (*cg_plan[:3], tuple(
                (kind, name, sorted(values, key=locality) if name == "CG_NODES" else values)
                for kind, name, values in cg_plan[3]), cg_plan[4])
            row_offsets = layout["CG_ROWS"]
            # A scalar output has no independent row to overlap with its dot product.
            balance_values = room_for_partials and any(
                size == 1 and row_offsets[row + 1] - row_offsets[row] >= 10
                for _, _, _, size, row in nodes)
    threads = min(64, requested_threads) if long_register_scope else requested_threads
    # Amortize private dispatch when the independent scopes and registers can support wider CTAs.
    if long_register_scope and private_geometry and scopes * channel_tiles >= processors:
        threads = next((size for size in (requested_threads, requested_threads // 2)
                        if size > threads and 2 * size * live_fields * words_per_element <= registers), threads)
        wide_private = threads > 64
        if wide_private and live_fields <= scope_budget and 1 < attrs <= 16 // element_size:
            complete_attributes = attrs

    return PrivateValuePlan(
        (cg_meta, limits, root_factors, inline_projection), cg_plan, threads, compact_tiles, live_fields,
        lane_budget, long_register_scope, wide_private, private_register_pressure, register_attributes,
        complete_attributes, feature_prefix, balance_values, output_spans,
    )


def projected_subwarp_forward(meta, preparation):
    """Use one projected grid when four CTAs fit and the windows can fill it."""
    elements = meta["num_elements"]
    components = meta["input_dim"] + len(meta["output_offsets"])
    shared_bytes = (components + 16) * BLOCK_SIZE * meta.get("element_size", 4)
    if not 1 < elements <= 4 or shared_bytes > shared_memory_budget(meta, 4):
        return None
    source = preparation.segmented("forward", requested_threads=BLOCK_SIZE, prefix_intervals=True)
    if (not isinstance(source, str) or "constexpr int CHANNEL_TILE = 16;" not in source
            or f"constexpr int THREADS = {BLOCK_SIZE};" not in source):
        return None
    windows = int(re.search(r"constexpr int MAX_SLICES = (\d+);", source)[1])
    work = int(re.search(r"constexpr int WORK_SLICES = (\d+);", source)[1])
    slots = meta.get("regs_per_multiprocessor", 64 * 1024) // (32 * BLOCK_SIZE)
    owners = (meta["channels"] + 15) // 16
    if windows * owners < 2 * meta.get("multiprocessor_count", 1) or work > slots:
        return None

    preloaded = preload_forward_attributes(source, defer_single_scale=True)
    if preloaded == source:
        return None
    return coalesce_projected_prepare(preloaded, meta)


def budget_private_forward_registers(source, meta):
    """Make room for another resident CTA in the partitioned private forward walk."""
    kernel = "__global__ void contract("
    if not (meta.get("use_reduced_cg") and isinstance(source, str)
            and kernel in source and "constexpr int SHARED_BYTES = 0;" in source):
        return source
    slices = re.search(r"constexpr int WORK_SLICES = (\d+);", source)
    threads = re.search(r"constexpr int THREADS = (\d+);", source)
    if not (slices and threads and int(slices[1]) >= 3):
        return source
    block = int(threads[1])
    registers = meta.get("regs_per_multiprocessor", 64 * 1024)
    max_threads = meta.get("max_threads_per_multiprocessor", 2048)
    resident = registers // (256 * block) + 1
    if resident * block > max_threads:
        return source
    return source.replace(kernel, f"__global__ __launch_bounds__(THREADS, {resident}) void contract(", 1)


def make_forward_source(meta, dtype="float32", *, preparation=None):
    """Emit the forward contraction over tiled polynomial windows."""
    scalar = "double" if str(dtype) in ("float64", "torch.float64", "double") else "float"
    if preparation is None:
        preparation = CGPreparation(meta)
    root_count = len(meta.get("cg_dag", {}).get("roots", ()))
    short_components = short_value_scope(meta) if root_count else 0
    if short_components:
        source = preparation.segmented("forward", requested_threads=BLOCK_SIZE, short_scope=short_components)
        if source is not None:
            # Keep short scopes within the same issued 32-bit register-word budget.
            slices = re.search(r"constexpr int WORK_SLICES = (\d+);", source) if isinstance(source, str) else None
            words = meta.get("element_size", 4) // 4
            if slices is None or int(slices[1]) * words <= 2:
                return source
    use_compact = root_count >= 16 * WINDOW_CAPACITY
    widths = (*meta["input_channels"], *meta["output_channels"])
    if scalar == "float" and use_compact and meta.get("use_reduced_cg", False):
        planes = 2 * meta["input_dim"] + len(meta["output_offsets"])
        capacity = (planes + 7) // 8 * 8
        compact = preparation.segmented("forward", requested_threads=256, short_scope=capacity,
                                        output_scopes=True, partial_scopes=True, compact_tiles=True,
                                        balanced_scope=True)
        if compact:
            return compact
        projected = projected_subwarp_forward(meta, preparation)
        if projected:
            return projected
    if scalar == "float" and use_compact:
        control_wide = preparation.segmented("forward", forward_source_limit=12, pipeline_weights=True)

        full_width = min(widths) == meta["channels"]
        warp_aligned = all(width % 32 == 0 for width in widths)

        def assemble(wide, terminal_cohorts):
            if isinstance(wide, tuple):
                return wide
            match = re.search(r"constexpr int WORK_SLICES = (\d+);", wide or "")
            work = int(match[1]) if match else 0
            if work < 3:
                if match:
                    # A lightly partitioned projection limits independent work.
                    components = short_value_scope(meta, preparation.factored[0], max_slices=3)
                    if components:
                        lean = preparation.segmented("forward", requested_threads=64, short_scope=components,
                                                     output_scopes=True)
                        if lean is not None:
                            return lean
                    if not warp_aligned:
                        projected = preparation.segmented("forward", requested_threads=BLOCK_SIZE,
                                                         terminal_cohorts=terminal_cohorts)
                        if isinstance(projected, str) and "const Element* hot_pairs" not in projected:
                            projected = preload_forward_attributes(projected, shared_mix=True, defer_single_scale=True)
                            direct = coalesce_projected_prepare(projected, meta, direct_input=True)
                            if direct is not None:
                                return direct
                return preparation.segmented("forward", throughput=False) or wide
            if warp_aligned and work >= HOT_PAIR_MIN_SLICES:
                return wide

            shared_per_sm = meta.get("shared_memory_per_multiprocessor", 96 * 1024)
            feature_planes = meta["input_dim"] + len(meta["output_offsets"]) + 8
            bytes_per_cta = 64 * 4 * feature_planes + 1_024
            full_grid = None
            if 15 * bytes_per_cta <= shared_per_sm:
                full_grid = preparation.segmented("forward", requested_threads=64, terminal_cohorts=terminal_cohorts)
            if full_grid is None and 16 * (32 * 4 * (feature_planes + 8) + 1_024) <= shared_per_sm:
                full_grid = preparation.segmented("forward", prefix_intervals=True, terminal_cohorts=terminal_cohorts,
                                                  pipeline_weights=True)
            return select_forward_grid(wide, meta, full_grid, work)

        control = assemble(control_wide, False)
        if control:
            # A partitioned device program needs an inter-kernel dependency cost,
            # while this chooser compares native independent slices.
            if isinstance(control_wide, str):
                trial_wide = preparation.segmented("forward", forward_source_limit=12, terminal_cohorts=True,
                                                   pipeline_weights=True)
                if isinstance(trial_wide, str) and trial_wide != control_wide:
                    trial = assemble(trial_wide, True)
                    if trial and improves_forward_layout(control, trial):
                        control = trial
            registers = meta.get("regs_per_multiprocessor", 64 * 1024)
            control = specialize_forward_mix(control, register_file=registers, uniform=full_width)
            if full_width or warp_aligned:
                control = prepare_forward_grid(control, meta)
            return budget_private_forward_registers(control, meta)
    if root_count and meta.get("use_reduced_cg", False):
        # Bound partial CG windows by the register capacity of eight active warps.
        element_size = meta.get("element_size", 4)
        words = element_size // 4
        capacity = meta.get("regs_per_multiprocessor", 64 * 1024) // (8 * 32 * words)
        compact = None
        compact_threads = 64
        if min(widths) < meta["channels"]:
            # Compact scopes can omit inactive tiles before materializing weights.
            compact = preparation.segmented("forward", requested_threads=compact_threads, short_scope=capacity,
                                            partial_scopes=True, compact_tiles=True)
            if compact is not None and not use_compact:
                return compact
        cached = preparation.segmented("forward", requested_threads=32, forward_source_limit=12,
                                        recouple_cubic=True)
        if isinstance(cached, str):
            direct_input = "struct OutputAccumulator" in cached and "const Element* hot_pairs" not in cached
            if compact is not None:
                direct_cost = forward_cost(compact)
                cached_cost = forward_cost(cached, element_size=element_size) if direct_input else None
                if not prefer_cached_forward(direct_cost, cached_cost, words, compact_threads):
                    return compact
                cached = coalesce_projected_prepare(cached, meta, direct_input=True)
                if cached is None:
                    return compact
            elif scalar == "float":
                cached = coalesce_projected_prepare(cached, meta, direct_input=direct_input) or cached
            if scalar == "float":
                cached = preload_forward_attributes(cached, shared_mix=True, defer_single_scale=True)
                cached = cached.replace("__noinline__ OutputAccumulator group_", "__forceinline__ OutputAccumulator group_")
        elif compact is not None:
            return compact
        if cached is not None:
            return balance_forward_windows(cached, meta)
        source = preparation.segmented("forward", requested_threads=64, short_scope=capacity, partial_scopes=True)
        if source is not None:
            return source
    from .cg import make_cg_source

    return make_cg_source(meta, 0, preparation)


def specialize_forward_mix(source, *, register_file, uniform):
    """Reuse the sparse CG groups for a bounded, dense attribute specialization."""
    single = isinstance(source, str)
    if single and "project_weights<<<" in source and "namespace forward_full_grid {" not in source:
        return source

    resident_warps = register_file // (32 * 128)
    bound = f"__launch_bounds__(THREADS, {resident_warps + 1})"
    units = []
    for unit in (source,) if single else source:
        work = re.search(r"constexpr int WORK_SLICES = (\d+);", unit)
        windows = int(work[1]) if work else 0
        threads = re.search(r"constexpr int THREADS = (\d+);", unit)
        warps, tail = divmod(int(threads[1]), 32) if threads else (0, 0)
        full_warp = not tail and "constexpr int CHANNEL_TILE = 32;" in unit
        projected = "project_weights<<<" in unit
        roomy = ("namespace forward_full_grid {" in unit and full_warp and warps == 1
                 and bound in unit and 0 < windows <= 16)
        if roomy:
            mixed = specialize_forward_unit(unit)
            # One fewer resident warp crosses the 128-register allocation boundary.
            unit = mixed.replace(bound, f"__launch_bounds__(THREADS, {resident_warps})", 1) if mixed != unit else unit
        elif uniform and full_warp and warps and windows > resident_warps and (single or projected):
            bounds = re.search(r"__launch_bounds__\(THREADS, (\d+)\)", unit)
            cuts = re.search(r"constexpr int MAX_SLICES = (\d+);", unit)
            # The row stays live across a window and needs both short cuts and register headroom.
            if bounds and cuts and windows <= int(cuts[1]) and int(bounds[1]) * warps <= resident_warps:
                unit = preload_forward_attributes(unit, shared_mix=True, defer_single_scale=not projected)
        elif 3 <= windows <= 4 and projected:
            unit = preload_forward_attributes(unit)
        elif uniform and full_warp and projected and "namespace forward_full_grid {" in unit:
            unit = preload_forward_attributes(unit, shared_mix=True)
        units.append(unit)
    return units[0] if single else tuple(units)


def specialize_forward_calls(unit, dense_selector, groups=None):
    def call(match):
        label, code, name = match.groups()
        if groups is not None and name not in groups:
            return match[0]
        dense = code.replace(name + "(", name + "<true>(", 1)
        sparse = code.replace(name + "(", name + "<false>(", 1)
        return f"{label} if ({dense_selector}) {dense} else {sparse} break;"

    return re.sub(r"(case \d+:) ((?:accumulator = )?(group_\d+)\([^\n]*?\);) break;", call, unit)


def preload_forward_attributes(unit, *, defer_single_scale=False, shared_mix=False, pipeline_weights=False,
                               active_groups=False):
    elements = re.search(r"constexpr int NUM_ELEMENTS = ([234]);", unit)
    if not elements:
        return unit

    weight = r"mix_weights\(weights, nullptr, attrs, nullptr, node, ([^,\n]+), active\)\.x"
    if not pipeline_weights and not re.search(weight, unit):
        return unit
    method = "forward_weight" if shared_mix else "forward_weight<DenseAttributes>"
    template = "" if shared_mix else "template<bool DenseAttributes>\n"
    unit = re.sub(weight, rf"{method}(weights, \1, state)", unit)
    signature = (r"(^__device__ __noinline__ \w+ group_\d+\(\s*)"
                 r"const Element\* weights, const Element\* rw, const Element\* attrs, const Element\* ra,\s*"
                 r"Element\* sw, bool need_attrs, Index node, int channel, unsigned active, bool valid")
    unit = re.sub(signature, template + r"\1const Element* weights, int channel, "
                  r"ForwardAttributes state, bool valid", unit, flags=re.MULTILINE)
    unit = unit.replace("valid && (active || need_attrs)", "valid && state.first_weight >= 0")
    unit = unit.replace("valid && active ? weights + Index(__ffs(active) - 1) * WEIGHT_SIZE + channel : nullptr",
                        "valid && state.first_weight >= 0 ? weights + state.first_weight + channel : nullptr")
    if active_groups:
        unit = unit.replace("weights + Index(__ffs(active) - 1) * WEIGHT_SIZE + channel;",
                            "weights + state.first_weight + channel;")
    unit = unit.replace("(weights, rw, attrs, ra, sw, sa != nullptr, node, channel, active, valid",
                        "(weights, channel, state, valid")

    pipelined = pipeline_weights and not shared_mix
    dense_weight = "weights[Index(e) * WEIGHT_SIZE + path_channel]"
    first_weight = "weights[attrs.first_weight + path_channel]"
    helper_template = template
    leading_argument = load_leading = ""
    if pipelined:
        dense_weight = f"Loaded && e == 0 ? leading : {dense_weight}"
        first_weight = f"(Loaded ? leading : {first_weight})"
        helper_template = "template<bool DenseAttributes, bool Loaded = false>\n"
        leading_argument = ", Element leading = Element(0)"
        load_leading = """__device__ __forceinline__ Element load_forward_leading_weight(const Element* row, int path, bool supported) {
    Element value = 0;
    // Keep the issued load ahead of its independent CG work.
    if (row && supported)
        asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(value) : "l"(row + path));
    return value;
}

"""

    dense_mix = f"""    if constexpr (DenseAttributes) {{
        Element value = 0;
        #pragma unroll
        for (int e = 0; e < NUM_ELEMENTS; ++e)
            value = fma(attrs.row[e], {dense_weight}, value);
        return value;
    }}
"""
    guard = "" if active_groups else "    if (attrs.first_weight < 0) return Element(0);\n"
    leading = f"    Element value = attrs.first_value * {first_weight};\n"
    if defer_single_scale and not pipelined:
        leading = f"""    const Element leading = {first_weight};
    if (!attrs.remaining) return leading;
    Element value = attrs.first_value * leading;
"""
    sparse_mix = """    unsigned active = attrs.remaining;
    while (active) {
        const int element = __ffs(active) - 1;
        const Index address = Index(element) * WEIGHT_SIZE + path_channel;
        value = fma(attrs.row[element], weights[address], value);
        active &= active - 1;
    }
"""
    if shared_mix:
        dense_mix = ""
        sparse_mix = """    if (!attrs.remaining) return value;
    #pragma unroll
    for (int element = 0; element < NUM_ELEMENTS; ++element) {
        if (attrs.remaining & (1u << element)) {
            const Index address = Index(element) * WEIGHT_SIZE + path_channel;
            value = fma(attrs.row[element], __ldg(weights + address), value);
        }
    }
"""
    weight_size = int(re.search(r"constexpr int WEIGHT_SIZE = (\d+);", unit)[1])
    narrow_weight = int(elements[1]) * weight_size < 2**31
    helper = Template("""struct ForwardAttributes {
    const Element* row;
    $index_type first_weight;
    Element first_value;
    unsigned remaining;
};

$loader${signature}__device__ __forceinline__ Element forward_weight(
    const Element* weights, int path_channel, ForwardAttributes attrs$leading_argument
) {
${dense_mix}${guard}${leading}${sparse_mix}    return value;
}

""").substitute(index_type="int" if narrow_weight else "Index", loader=load_leading,
                signature=helper_template, leading_argument=leading_argument, dense_mix=dense_mix,
                guard=guard, leading=leading, sparse_mix=sparse_mix)
    unit = unit.replace("struct SparseAttributes {", helper + "struct SparseAttributes {", 1)
    switch = "    if (__any_sync(0xffffffffu, active != 0)) {"
    assert unit.count(switch) == 1
    first_index = "first_element" if narrow_weight else "Index(first_element)"
    classify = f"""    const int first_element = __ffs(active) - 1;
    const auto* row = attrs + (valid ? node : 0) * NUM_ELEMENTS;
    const ForwardAttributes state{{
        row, {first_index} * WEIGHT_SIZE,
        active ? row[first_element] : Element(0), active & (active - 1)
    }};
"""
    if not shared_mix:
        classify += "    const bool dense = __all_sync(0xffffffffu, !valid || active == (1u << NUM_ELEMENTS) - 1);\n"
    unit = unit.replace(switch, classify + switch, 1)

    if defer_single_scale:
        unit = re.sub(
            r"store\(sg \+ index, ((?:output_sum|accumulator\.values)\[i\])\);",
            "const Element scale = active && !state.remaining ? state.first_value : Element(1);\n"
            r"                store(sg + index, \1 * scale);", unit, count=1)
    if shared_mix:
        return unit
    return specialize_forward_calls(unit, "dense")


def specialize_forward_unit(unit):
    if not re.search(r"constexpr int NUM_ELEMENTS = [234];", unit):
        return unit

    groups = set()

    def specialize(match):
        name, body = match[2], match[3]
        if "mix_weights(" not in body:
            return match[0]
        groups.add(name)
        body = body.replace("mix_weights(", "forward_weights<DenseAttributes>(")
        return "template<bool DenseAttributes>\n" + match[1] + body

    unit = re.sub(r"(^__device__ [^\n]*?\b(group_\d+)\()(.*?^\})", specialize,
                  unit, flags=re.MULTILINE | re.DOTALL)
    if not groups:
        return unit

    helper = """template<bool DenseAttributes>
__device__ __forceinline__ float2 forward_weights(
    const Element* weights, const Element* rw, const Element* attrs, const Element* ra,
    Index node, int path_channel, unsigned active
) {
    if constexpr (!DenseAttributes)
        return mix_weights(weights, rw, attrs, ra, node, path_channel, active);
    const auto* row = attrs + node * NUM_ELEMENTS;
    float result = 0;
    #pragma unroll
    for (int element = 0; element < NUM_ELEMENTS; ++element) {
        const Index address = Index(element) * WEIGHT_SIZE + path_channel;
        result = fma(row[element], weights[address], result);
    }
    return {result, 0};
}

"""
    unit = unit.replace("struct SparseAttributes {", helper + "struct SparseAttributes {", 1)
    switch = "    if (__any_sync(0xffffffffu, active != 0)) {"
    assert unit.count(switch) == 1
    unit = unit.replace(switch, """    const bool dense_attributes = __all_sync(
        0xffffffffu, !valid || active == (1u << NUM_ELEMENTS) - 1);
""" + switch, 1)

    return specialize_forward_calls(unit, "dense_attributes", groups)



GROUP = re.compile(r"^__device__[^\n]*\bgroup_(\d+)\(\n(.*?)^\}", re.MULTILINE | re.DOTALL)
CHANNEL_GUARD = re.compile(r"if \(valid && channel < (\d+)\) \{$")
GEOMETRY = ("THREADS", "NODE_TILE", "CHANNEL_TILE", "CHANNELS", "NUM_ELEMENTS", "SHARED_BYTES")


def balance_forward_windows(source, meta):
    """Distribute the resident slice budget across tiles with unequal CG work."""
    dispatch = """    const int cut = (gridDim.z - 1) * (MAX_SLICES + 1) + blockIdx.z;
    if (__any_sync(0xffffffffu, active != 0)) {
        for (int group = CUTS[cut]; group < CUTS[cut + 1]; ++group) {
            if (channel_begin >= LIMITS[group]) continue;"""
    if not isinstance(source, str) or source.count(dispatch) != 1:
        return source
    signature = (r"(Index nodes(?:, bool packed_input)?(?:, const Element\* hot_pairs)?)\n\) \{\n"
                 r"    const int channel_begin = blockIdx.y \* CHANNEL_TILE;")
    launch = r"(            nodes(?:, packed_input)?(?:, hot_ptr)?)\);"
    if not (re.search(signature, source) and re.search(launch, source)):
        return source
    constants = {name: int(value) for name, value in re.findall(
        r"(?m)^constexpr int (CHANNEL_TILES|CHANNEL_TILE|MAX_SLICES) = (\d+);", source)}
    tiles, tile, max_slices = (constants[name] for name in ("CHANNEL_TILES", "CHANNEL_TILE", "MAX_SLICES"))
    if tiles < 2 or max_slices < 2:
        return source
    groups = GROUP.findall(source)
    limit_text = re.search(r"\bLIMITS\[\] = \{(.*?)\};", source, re.DOTALL)[1]
    limits = list(map(int, re.findall(r"\d+", limit_text)))
    costs = [max(1, body.count("fma(")) for _, body in groups]
    if not costs or len(limits) != len(costs):
        return source
    active = [[group for group, limit in enumerate(limits) if channel * tile < limit]
              for channel in range(tiles)]
    work = [sum(costs[group] for group in row) for row in active]
    if 2 * tiles * max(work) <= 3 * sum(work):
        return source
    # Bound the routing tables by the cache budget left over from the weight mix.
    tasks = tiles * max_slices * (max_slices + 1) // 2
    table_bytes = 4 * (4 * tasks + max_slices * sum(map(len, active)))
    cache_bytes = meta.get("l2_cache_bytes", 0)
    if cache_bytes and table_bytes > cache_bytes // 4:
        return source

    from .backward import channel_slice_counts, ordered_slices

    owners, group_ids, offsets = [], [], [0]
    for parts in channel_slice_counts(active, work, max_slices):
        for ch, (count, row) in enumerate(zip(parts, active, strict=True)):
            for window in ordered_slices(row, costs, count):
                begin = len(group_ids)
                group_ids.extend(window)
                owners.append((ch, begin, len(group_ids), int(count == 1)))
        offsets.append(len(owners))
    if max(b - a for a, b in zip(offsets, offsets[1:])) > 65535:
        return source

    schedule = "\n".join((
        "struct WindowOwner { int channel, begin, end, exclusive; };",
        array("WindowOwner", "WINDOW_OWNERS", owners),
        array("int", "WINDOW_GROUPS", group_ids),
        f"constexpr int WINDOW_OFFSETS[] = {{{', '.join(map(str, offsets))}}};",
    ))
    source = re.sub(r"__device__ const \w+ CUTS\[\] = \{.*?\};", lambda _: schedule, source,
                    count=1, flags=re.DOTALL)
    source = re.sub(signature, r"\1, int offset" "\n) {\n"
                    "    const auto owner = WINDOW_OWNERS[offset + blockIdx.y];\n"
                    "    const int channel_begin = owner.channel * CHANNEL_TILE;", source, count=1)
    source = source.replace(dispatch, """    if (__any_sync(0xffffffffu, active != 0)) {
        for (int i = owner.begin; i < owner.end; ++i) {
            const int group = WINDOW_GROUPS[i];""", 1)
    source = source.replace("dim3(tiles, CHANNEL_TILES, slices)",
                            "dim3(tiles, WINDOW_OFFSETS[slices] - WINDOW_OFFSETS[slices - 1])", 1)
    source = re.sub(launch, r"\1, WINDOW_OFFSETS[slices - 1]);", source, count=1)
    source = source.replace("void store(Element* target, Element value)",
                            "void store(Element* target, Element value, bool exclusive)", 1)
    source = source.replace("if (gridDim.z == 1) *target = value;", "if (exclusive) *target = value;", 1)
    return re.sub(r"store\((s[xg]) \+ index, (.+)\);", r"store(\1 + index, \2, owner.exclusive);", source)


def forward_cost(source, *, element_size=None):
    values = {key: int(value) for key, value in re.findall(r"(?m)^constexpr int (\w+) = (\d+);", source)}
    arrays = dict(re.findall(r"\b(LIMITS|INPUT|OUTPUT|CUTS)\[\] = \{(.*?)\};", source, re.DOTALL))
    groups = GROUP.findall(source)
    index = re.search(r"(?m)^using Index = (\w+);", source)
    if not (groups and index and len(arrays) == 4 and all(key in values for key in (*GEOMETRY, "MAX_SLICES"))):
        return None
    channels, tile, slices = (values[key] for key in ("CHANNELS", "CHANNEL_TILE", "MAX_SLICES"))
    limits, cuts = (list(map(int, re.findall(r"\d+", arrays[key]))) for key in ("LIMITS", "CUTS"))
    if len(groups) != len(limits) or not slices or len(cuts) != slices * (slices + 1):
        return None
    cuts = cuts[-slices - 1:]
    if cuts[0] != 0 or cuts[-1] != len(groups) or any(a >= b for a, b in zip(cuts, cuts[1:])):
        return None
    counts, prefix = Counter(), [0]
    staged_accesses = 0
    for (_, group), limit in zip(groups, limits, strict=True):
        _, signature, body = group.partition("\n) {\n")
        if not signature:
            return None
        caps = [min(channels, (limit + tile - 1) // tile * tile)]
        local = Counter()
        for statement in map(str.strip, body.splitlines()):
            if element_size is not None:
                staged_accesses += caps[-1] * (statement.count("feature[") + statement.count("shared_prefix["))
            if count := statement.count("fma("):
                local[caps[-1]] += count
            if statement.endswith("{"):
                guard = CHANNEL_GUARD.fullmatch(statement)
                caps.append(min(caps[-1], int(guard[1])) if guard else caps[-1])
            elif statement == "}":
                if len(caps) == 1:
                    return None
                caps.pop()
        if len(caps) != 1:
            return None
        # Base the storage geometry on the contraction before factoring its scalar expressions.
        adjustment = re.search(r"^    // Forward plan FMA adjustment: (-?\d+)$", body, re.MULTILINE)
        if adjustment:
            local[caps[0]] += int(adjustment[1])
        counts.update(local)
        prefix.append(prefix[-1] + sum(min(cap, tile) * n for cap, n in local.items()))
    geometry = tuple(values[key] for key in GEOMETRY)
    blocks = tuple(map(int, re.findall(r"__launch_bounds__\(THREADS, (\d+)\)", source)))
    layout = geometry, index[1], arrays["INPUT"], arrays["OUTPUT"], blocks
    peak = max(prefix[b] - prefix[a] for a, b in zip(cuts, cuts[1:]))
    work = sum(n * cap for cap, n in counts.items())
    if element_size is not None:
        # Price the CG arithmetic, staged operand accesses and input tile loads.
        elements_per_atom = values["SHARED_BYTES"] // (values["NODE_TILE"] * element_size)
        tiles = (channels + tile - 1) // tile
        work = (work * (element_size // 4) + staged_accesses
                + CACHE_ACCESS_COST * tiles * values["WORK_SLICES"] * elements_per_atom)
    return layout, counts, work, peak


def prefer_cached_forward(private, cached, words, requested_threads):
    if not (private and cached):
        return False
    private_work, cached_work = words * private[2], cached[2]
    private_geometry, *_, private_blocks = private[0]
    cached_geometry, *_, cached_blocks = cached[0]
    private_threads, cached_threads = private_geometry[0], cached_geometry[0]
    if private_threads > requested_threads and private_blocks and cached_blocks:
        # A wider private CTA can launch fewer independent owners through the register budget.
        resident_private = private_threads * min(private_blocks)
        resident_cached = cached_threads * min(cached_blocks)
        private_work *= max(resident_private, resident_cached)
        cached_work *= resident_private
    return cached_work < private_work


def improves_forward_layout(control, trial):
    if control == trial:
        return True
    old, new = forward_cost(control), forward_cost(trial)
    if old is None or new is None or old[0] != new[0] or new[2] >= old[2] or new[3] >= old[3]:
        return False
    before, after = old[1], new[1]
    return all(sum(n for cap, n in after.items() if cap > lower) <=
               sum(n for cap, n in before.items() if cap > lower)
               for lower in {0, *before, *after})


def forward_run_body(max_rows):
    if max_rows is None:
        return """    auto output = run(x, weights, attrs, {}, {}, {}, {}, false, false, false, true);
    return output[3].cast<at::Tensor>();"""
    return f"""    constexpr int64_t max_rows = {max_rows};
    const int64_t nodes = x.size(0);
    auto run_rows = [&](const at::Tensor& features, const at::Tensor& attributes) {{
        auto result = run(features, weights, attributes, {{}}, {{}}, {{}}, {{}}, false, false, false, true);
        return result[3].cast<at::Tensor>();
    }};
    if (nodes <= max_rows) return run_rows(x, attrs);

    auto result = at::empty({{nodes, OUTPUT_SIZE}}, x.options());
    const int64_t batches = 1 + (nodes - 1) / max_rows;
    const int64_t rows = 1 + (nodes - 1) / batches;
    for (int64_t first = 0; first < nodes; first += rows) {{
        const int64_t count = std::min(rows, nodes - first);
        result.narrow(0, first, count).copy_(run_rows(x.narrow(0, first, count), attrs.narrow(0, first, count)));
    }}
    return result;"""


def pack_for_windows(tables, pairs, work_slices, channels, channel_tile):

    entries = {name: values for _, name, values in tables}
    groups, nodes, roots, rows = (entries[k] for k in ("CG_GROUPS", "CG_NODES", "CG_ROOTS", "CG_ROWS"))
    hot = select_pairs(groups, nodes, rows, pairs) if work_slices >= 40 else {}
    return select_cache(groups, nodes, roots, rows, pairs, hot, channels, channel_tile)


def select_cache(groups, nodes, roots, rows, pairs, hot, channels, channel_tile, capacity=1536):
    if not pairs:
        return hot, {}
    # Charge each cached scalar access in units of CG coefficient terms.
    access_cost = CACHE_ACCESS_COST
    work = {k: len(pair.block["coefficients"]) for k, pair in pairs.items()}
    width = {k: pair.block["shape"][0] for k, pair in pairs.items()}
    deps = {k: () for k in pairs}
    windows = []
    for n0, n1, p0, p1 in groups:
        keys = prefix_keys(nodes[n0:n1])
        for key in keys.values():
            left, right, size, row = key
            work[key] = rows[row + size] - rows[row]
            width[key] = size
            deps[key] = tuple(source for source in (left, right) if source in work)
        support = max(root[2] for root in roots[p0:p1])
        active = min(channels, ((support + channel_tile - 1) // channel_tile) * channel_tile)
        targets = tuple(key for slot, *_ in roots[p0:p1]
                        if (key := keys[slot] if slot >= 0 else ~slot) in work)
        windows.append((active, targets))

    def closure(targets, cached):
        visited = set()
        pending = list(targets)
        while pending:
            key = pending.pop()
            if key in visited or key in cached:
                continue
            visited.add(key)
            pending.extend(deps[key])
        return visited

    uses = Counter()
    for active, targets in windows:
        for key in closure(targets, set()):
            uses[key] += active

    def cache_cost(cached):
        main = sum(active * work[key] for active, targets in windows for key in closure(targets, cached))
        prep = channels * sum(sum(work[key] for key in closure((target,), set())) for target in cached)
        return main + prep + access_cost * sum(uses[key] * width[key] for key in cached)

    slots = {}
    filled = 0
    order = sorted(uses, key=lambda key: (uses[key] - channels) * work[key] / width[key], reverse=True)
    for key in order:
        size = width[key]
        if filled + size <= capacity and (uses[key] - channels) * work[key] > access_cost * uses[key] * size:
            slots[key] = filled
            filled += size
    cost, hot_cost = cache_cost(slots), cache_cost(hot)
    if hot_cost <= cost:
        slots, cost = hot, hot_cost
    # The producer fills all channels, so charge output writes before enabling it.
    if cost + access_cost * channels * sum(width[key] for key in slots) >= sum(uses[key] * work[key] for key in uses):
        return {}, {}
    return ({key: start for key, start in slots.items() if isinstance(key, int)},
            {key: start for key, start in slots.items() if not isinstance(key, int)})


def emit_prefix(key, offset, case, rows, edges, pairs):
    code = [f"        case {case}: {{"]
    raw, computed = {}, {}

    def load(index):
        if index not in raw:
            name = raw[index] = f"raw_{index}"
            code.append(f"    const Element {name} = hot_input<Packed>(x, node, channel, {index});")
        return raw[index]

    def value(expr, component):
        if isinstance(expr, int) and expr not in pairs:
            return load(expr + component)
        if expr not in computed:
            number = len(computed)
            if isinstance(expr, int):
                pair = pairs[expr]
                block = pair.block
                offsets = block["output_offsets"]
                left, right = pair.left, pair.right
                entries = tuple((a, b, f"Element({c:.17g})") for a, b, c in zip(
                    block["left_components"], block["right_components"], block["coefficients"], strict=True))
                operand = load
            else:
                left, right, size, row = expr
                offsets = rows[row:row + size + 1]
                entries = edges
                operand = lambda index: value(right, index)
            variables = computed[expr] = [f"prefix_{number}_{i}" for i in range(len(offsets) - 1)]
            for out, first, last in zip(variables, offsets[:-1], offsets[1:], strict=True):
                code.append(f"    Element {out} = 0;")
                if isinstance(expr, int):
                    terms = factored_row(out, entries[first:last], left, right, load, load,
                                          same_input=left == right)
                else:
                    terms = factored_row(out, entries[first:last], 0, 0,
                                          lambda i: value(left, i), operand,
                                          same_input=left == right)
                code.extend(terms)
        return computed[expr][component]

    for component in range(key[2]):
        result = value(key, component)
        code.append(f"    tile[{offset + component} * HOT_STRIDE] = {result};")
    return "\n".join((*code, "            break;", "        }"))


def partition_windows(work, limits, outputs, channel_tiles, tile, parts, by_output):
    eligible = [tuple(i for i, limit in enumerate(limits) if column * tile < limit)
                for column in range(channel_tiles)]
    target = max(sum(work[i] for i in groups) for groups in eligible) / parts
    scheduled = []
    for column, groups in enumerate(eligible):
        spans = defaultdict(list)
        for group in groups:
            spans[outputs[group] if by_output else 0].append(group)
        entries = []
        for scopes in spans.values():
            count = min(len(scopes), max(1, round(sum(work[i] for i in scopes) / target)))
            sizes = [0] * count
            masks = [0] * count
            outputs_by_tile = [0] * count
            for group in sorted(scopes, key=work.__getitem__, reverse=True):
                i = min(range(count), key=sizes.__getitem__)
                sizes[i] += work[group]
                masks[i] |= 1 << group
                outputs_by_tile[i] |= outputs[group]
            entries.extend(zip(masks, outputs_by_tile, strict=True))
        for i, (mask, writes) in enumerate(entries):
            overlaps = 0
            for j, (_, other_writes) in enumerate(entries):
                if i != j:
                    overlaps |= writes & other_writes
            scheduled.append((column, mask, writes, overlaps))
    return scheduled


def schedule_compact_tiles(work, limits, tables, channel_tiles, tile, attrs, resident_blocks):
    layout = {name: values for _, name, values in tables}
    roots = layout["CG_ROOTS"]
    spans = [roots[begin:end] for _, _, begin, end in layout["CG_GROUPS"]]
    outputs = [sum(1 << i for i in {field for _, _, _, start, width in group
                                   for field in range(start, start + width)}) for group in spans]
    # Splitting an underfilled grid has to account for all attribute-row loads.
    dense_work = [cost + (3 * attrs - 1) * len(group) for cost, group in zip(work, spans, strict=True)]
    medium_work = [cost + (attrs - 1) * len(group) for cost, group in zip(work, spans, strict=True)]
    medium = partition_windows(medium_work, limits, outputs, channel_tiles, tile,
                               (resident_blocks + 1) // 2, False)
    moderate = partition_windows(dense_work, limits, outputs, channel_tiles, tile, 2 * resident_blocks, True)
    if len(medium) == channel_tiles or len(moderate) in (channel_tiles, len(medium)):
        return ()
    return medium, moderate


def render_compact_tiles(text, definitions, schedules, limits, attrs, tile):
    medium, moderate = schedules
    descriptor = ", ".join(f"{{{channel}, {mask}u, {outputs}u, {overlap}u}}"
                           for channel, mask, outputs, overlap in (*medium, *moderate))
    setup = f"""struct TileGroup {{ int channel; unsigned groups, outputs, overlaps; }};
__device__ __constant__ TileGroup WINDOW_TILES[] = {{{descriptor}}};

"""
    kernel = text.index("__global__")
    head, body = text[:kernel] + setup, text[kernel:]
    body = body.replace("    const int channel_begin = blockIdx.y * CHANNEL_TILE;", f"""    const bool sliced = gridDim.y != CHANNEL_TILES;
    const TileGroup tile = sliced ? WINDOW_TILES[blockIdx.y + (gridDim.y == {len(medium)} ? 0 : {len(medium)})]
        : TileGroup{{int(blockIdx.y), 0xffffffffu, 0, 0}};
    const int channel_begin = tile.channel * CHANNEL_TILE;""", 1)
    a = ", ".join(f"a{i}" for i in range(attrs))
    extra_parameters = ", ".join(f"Element a{i}" for i in range(attrs))
    definitions = definitions.replace("Element* output_sum, Element lane_attribute",
                                      f"Element* output_sum, Element lane_attribute, const Element* first_row, {extra_parameters}")
    attribute_state = """    const int first = active ? __ffs(active) - 1 : 0;
    const auto first_row = weights + Index(first) * WEIGHT_SIZE + channel;
    const bool single = active && !(active & (active - 1));
    const Element scale = single ? __shfl_sync(0xffffffffu, lane_attribute, first) : Element(1);
"""
    attribute_state += "".join(f"    Element a{i} = 0;\n" for i in range(attrs))
    attribute_state += "    if (!single) {\n" + "".join(
        f"        a{i} = __shfl_sync(0xffffffffu, lane_attribute, {i});\n" for i in range(attrs)) + "    }\n"
    begin = body.index("    switch (blockIdx.z) {")
    end = body.index("\n    }", begin) + len("\n    }")
    calls = re.findall(r"case (\d+): if \(channel_begin < \d+\) (group_\d+\([^\n]*); break;", body[begin:end])
    assert len(calls) == len(limits)
    by_channel = defaultdict(list)
    for group, call in calls:
        cutoff = (limits[int(group)] + tile - 1) // tile * tile
        by_channel[cutoff].append(f"        if (tile.groups & {1 << int(group)}u) {call[:-1]}, first_row, {a});\n")
    guards = "\n".join(f"    if (channel_begin < {limit}) {{\n{''.join(calls)}    }}"
                       for limit, calls in sorted(by_channel.items(), reverse=True))
    body = body[:begin] + attribute_state + guards + body[end:]

    marker = "            if (component.contains(channel)) {\n                const Index index = component.index(node, OUTPUT_SIZE"
    body = body.replace(marker, """            const unsigned component_bit = 1u << i;
            if ((!sliced || (tile.outputs & component_bit)) && component.contains(channel)) {
                const Index index = component.index(node, OUTPUT_SIZE""", 1)
    body = body.replace("store(sg + index, output_sum[i]);", """const Element value = output_sum[i] * scale;
                if (tile.overlaps & component_bit) atomicAdd(sg + index, value);
                else sg[index] = value;""", 1)
    output = "    if (need_grad_out) sg = at::zeros({nodes, OUTPUT_SIZE}, x.options());"
    body = body.replace(output, f"""    const Index node_tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
    const int64_t serial_tasks = int64_t(node_tiles) * CHANNEL_TILES;
    const int columns = serial_tasks < 2 * resident_ctas ? {len(moderate)}
                      : serial_tasks < 8 * resident_ctas ? {len(medium)} : CHANNEL_TILES;
    if (need_grad_out) sg = columns == CHANNEL_TILES
        ? at::empty({{nodes, OUTPUT_SIZE}}, x.options()) : at::zeros({{nodes, OUTPUT_SIZE}}, x.options());""", 1)
    body = body.replace(f"contract<<<dim3(tiles, CHANNEL_TILES, {len(limits)})", "contract<<<dim3(tiles, columns, 1)", 1)
    return head + body, definitions


PACK_SHAPE = """        const Index packing_elements = nodes * (Index(INPUT_COMPONENTS) * CHANNELS);
        const bool packed_input = slices > 1 && packing_elements >= 64 * 1024 &&
                                  packing_elements <= (128 * Index(1024) * 1024) / sizeof(Element);
"""

CALL = "\n" + PACK_SHAPE + """        at::Tensor packed;
        const Element* features = x.data_ptr<Element>();
        if (packed_input) {
            packed = at::empty({packing_elements}, x.options());
            auto* destination = packed.data_ptr<Element>();
            pack_features<<<std::min<Index>((packing_elements + 255) / 256, 65535), 256, 0, stream>>>(
                features, destination, packing_elements);
            features = destination;
        }
"""

ASYNC_LOAD = Template(r"""        if constexpr (CHANNELS % $vector_width == 0) {
            constexpr int vectors_per_tile = CHANNEL_TILE / $vector_width;
            const int lane = threadIdx.x % CHANNEL_TILE;
            const int tile_start = threadIdx.x - lane;
            const int vector_channel = channel - lane + $vector_width * (lane % vectors_per_tile);
            const bool live = node < nodes && vector_channel < CHANNELS;
            const Index base = live ? node * (Index(INPUT_COMPONENTS) * CHANNELS) + vector_channel : 0;
            for (int i = lane / vectors_per_tile; i < INPUT_COMPONENTS; i += $vector_width) {
                auto* destination = workspace + i * THREADS + tile_start + $vector_width * (lane % vectors_per_tile);
                const auto* source = x + base + Index(i) * CHANNELS;
                __pipeline_memcpy_async(destination, source, $vector_width * sizeof(Element), live ? 0 : $vector_width * sizeof(Element));
            }
        } else {
            const Index base = valid ? from : 0;
            for (int i = 0; i < INPUT_COMPONENTS; ++i) {
                auto* destination = workspace + i * THREADS + threadIdx.x;
                const auto* source = x + base + Index(i) * CHANNELS;
                __pipeline_memcpy_async(destination, source, sizeof(Element), valid ? 0 : sizeof(Element));
            }
        }
        __pipeline_commit();
""")

SYNC_LOAD = r"""        for (int i = 0; i < INPUT_COMPONENTS; ++i)
            feature[i] = valid ? x[from + Index(i) * CHANNELS] : Element(0);
"""

FEATURE_LOAD = Template(r"""    if (packed_input) {
        const Index from = node * (Index(INPUT_COMPONENTS) * CHANNELS) + channel;
${packed_load}    } else {
        for (int i = 0; i < INPUT_COMPONENTS; ++i) {
            const auto component = INPUT[i];
            const bool live = valid && component.contains(channel);
            const Index index = component.index(node, INPUT_SIZE, channel);
            feature[i] = live ? x[index] : Element(0);
        }
    }
""")


def with_feature_pack(source, *, element_size, asynchronous=True):
    vector_width = 16 // element_size
    source = source.replace("__global__ ${launch_bounds}void contract(", PACK_FEATURES + "\n__global__ ${launch_bounds}void contract(")
    source = source.replace("Element* sx, Element* sw, Element* sa, Element* sg, Index nodes",
                            "Element* sx, Element* sw, Element* sa, Element* sg, Index nodes, bool packed_input")
    if asynchronous:
        source = source.replace("#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n#include <cuda_pipeline.h>")
        source = source.replace("extern __shared__ Element workspace[];",
                                "extern __shared__ __align__(16) Element workspace[];")
        source = source.replace("    const int cut = (gridDim.z - 1)",
                                "    if (packed_input) {\n"
                                "        __pipeline_wait_prior(0);\n"
                                f"        if constexpr (CHANNELS % {vector_width} == 0) __syncwarp();\n"
                                "    }\n"
                                "    const int cut = (gridDim.z - 1)")
    first = source.index("    for (int i = 0; i < INPUT_COMPONENTS; ++i)")
    end = source.index("    for (int i = 0; i < OUTPUT_COMPONENTS; ++i)", first)
    packed_load = ASYNC_LOAD.substitute(vector_width=vector_width) if asynchronous else SYNC_LOAD
    source = source[:first] + FEATURE_LOAD.substitute(packed_load=packed_load) + source[end:]
    source = source.replace("        contract<<<dim3(", CALL + "        contract<<<dim3(")
    source = source.replace("            x.data_ptr<Element>(), contraction_weights,",
                            "            features, contraction_weights,")
    return source.replace("            nodes);", "            nodes, packed_input);")


def peak_live_input_fields(body):
    """Count overlapping input lifetimes in a generated CG window."""
    first, last = {}, {}
    for index, line in enumerate(body.splitlines()):
        for field in FEATURE_ACCESS.findall(line):
            first.setdefault(field, index)
            last[field] = index
    changes = Counter(first.values())
    changes.subtract(index + 1 for index in last.values())
    return max(accumulate(change for _, change in sorted(changes.items())), default=0)


def load_scope_features(definitions, meta, weight_peaks=()):
    """Read only the input components used by each private CG window."""
    windows = tuple(GROUP.finditer(definitions))
    groups = {}
    peak_fields = 0
    for match in windows:
        fields = sorted(set(map(int, FEATURE_ACCESS.findall(match[0]))))
        groups[match[1]] = fields
        mixed_weights = weight_peaks[int(match[1])] if weight_peaks else match[0].count("\n    Element mixed_")
        peak_fields = max(peak_fields, len(fields) + mixed_weights)
    if not groups:
        return definitions, False
    peak_words = (peak_fields + len(meta["output_offsets"])) * (meta["element_size"] // 4)
    register_words = min(255, meta["regs_per_multiprocessor"] // (8 * 32))
    # Reserve register room for CG values after inputs, mixed weights and outputs.
    delay_loads = 2 * peak_words > register_words
    coverage = 7 * len(windows) * meta["input_dim"]
    if 8 * sum(map(len, groups.values())) > coverage:
        if not delay_loads or 8 * sum(peak_live_input_fields(group[0]) for group in windows) > coverage:
            return definitions, False

    layout = tuple(component_layout(meta, "input"))
    guard = "    if (!valid || active.first < 0) return;"
    fields = re.compile(r"\bx\d+\b")

    def load(match):
        body = FEATURE_ACCESS.sub(lambda access: f"x{access[1]}", match[0])
        body = body.replace("const Element* feature, Element* output_sum",
                            "const Element* x, Element* output_sum")
        loads = {}
        for i in groups[match[1]]:
            offset, stride, channels = layout[i]
            value = f"__ldg(input + {offset} + channel * {stride})"
            if channels < meta["channels"]:
                value = f"channel < {channels} ? {value} : Element(0)"
            loads[f"x{i}"] = value
        setup = [guard, "    const Element* input = x + node * INPUT_SIZE;"]
        if not delay_loads:
            setup.extend(f"    const Element {name} = {value};" for name, value in loads.items())
        body = body.replace(guard, "\n".join(setup), 1)
        return bind_scope_loads(body, loads, fields) if delay_loads else body

    return GROUP.sub(load, definitions), True


COEFFICIENT = re.compile(r"\bElement\((-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\)")


def stage_scope_coefficients(definitions, shared_budget):
    """Keep common literals immediate and stage the other coefficients once per owner."""
    uses = Counter(number.removeprefix("-") for group in GROUP.finditer(definitions)
                   for number in COEFFICIENT.findall(group[0]))
    # Keep small constant pools immediate and preserve the most reused literals.
    hot_bytes = 1024
    if 8 * len(uses) <= 4 * hot_bytes:
        return definitions, "", ()
    immediate = {number for number, _ in uses.most_common(hot_bytes // 8)} | {"0", "1", "2", "4"}
    values, ranges = [], []

    def stage_group(group):
        fields = {}

        def coefficient(match):
            number = match[1]
            magnitude = number.removeprefix("-")
            if magnitude in immediate:
                return match[0]
            index = fields.setdefault(magnitude, len(fields))
            sign = "-" if number != magnitude else ""
            return f"{sign}coefficients[{index}]"

        body = COEFFICIENT.sub(coefficient, group[0])
        ranges.append((len(values), len(fields)))
        values.extend(fields)
        return body.replace("Element* output_sum", "Element* output_sum, const Element* coefficients", 1)

    staged = GROUP.sub(stage_group, definitions)
    if 8 * max(size for _, size in ranges) > shared_budget:
        return definitions, "", ()
    table = array("Element", "CG_COEFFICIENTS", values)
    load = """__device__ __forceinline__ void stage_coefficients(
    Element* coefficients, int start, int size
) {
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        coefficients[i] = CG_COEFFICIENTS[start + i];
    __syncthreads();
}
"""
    return staged, f"{table}\n\n{load}", ranges


def inline_value_scope(text, definitions, meta, channels, warp_attributes, output_spans, partial_limits,
                       wide_attributes=False, packed_tiles=(), feature_prefix=0, resident_blocks=1, weight_peaks=()):
    """Keep a single generated CG window's inputs and outputs private to its owner."""
    feature = "    const Plane feature{int(threadIdx.x)};"
    output = "    const Plane output_sum{int(threadIdx.x) + INPUT_COMPONENTS * THREADS};"
    attribute_arg = ", Element lane_attribute" if warp_attributes else ""
    feature_arg = "const Element* x, const Element* preload" if feature_prefix else "const Element* feature"
    definitions = (definitions.replace("__noinline__ void group_", "__forceinline__ void group_")
                   .replace("unsigned active, bool valid\n", "unsigned active, bool valid,\n"
                            f"    {feature_arg}, Element* output_sum{attribute_arg}\n")
                   .replace(feature + "\n", "").replace(output + "\n", "")
                   .replace(f"if (valid && channel < {channels}) {{", "{"))
    kernel = text.index("__global__ ${launch_bounds}void contract(")
    head, body = text[:kernel], text[kernel:]
    if wide_attributes:
        head = head.replace("$groups", ATTRIBUTE_SPAN + "$groups")
        definitions = definitions.replace("unsigned active, bool valid", "AttributeSpan active, bool valid")
    scope_features, coefficient_ranges = False, ()
    private_windows = partial_limits and not (packed_tiles or feature_prefix)
    if wide_attributes and private_windows:
        definitions, scope_features = load_scope_features(definitions, meta, weight_peaks)
    if wide_attributes and private_windows and meta["element_size"] == 8:
        budget = shared_memory_budget(meta, max(1, resident_blocks), opt_in=False)
        definitions, coefficient_source, coefficient_ranges = stage_scope_coefficients(definitions, budget)
        if coefficient_ranges:
            head += coefficient_source
            default_carveout = contraction_initializer("multiprocessors", carveout="cudaSharedmemCarveoutDefault")
            body = body.replace(contraction_initializer("multiprocessors", cache_local=True), default_carveout, 1)
    layouts = []
    for name in ("input", "output"):
        layouts.append(local_components(name, component_layout(meta, name)))
        body = body.replace(f"{name.upper()}[i]", f"{name}_layout[i]")
    storage = () if feature_prefix or scope_features else ("    Element feature[INPUT_COMPONENTS];",)
    body = body.replace(feature, "\n".join((*layouts, *storage)))
    body = body.replace(output, "    Element output_sum[OUTPUT_COMPONENTS]{};")
    body = body.replace("    for (int i = 0; i < INPUT_COMPONENTS; ++i)", "    #pragma unroll\n"
                        "    for (int i = 0; i < INPUT_COMPONENTS; ++i)")
    body = body.replace("        output_sum[i] = 0;\n", "")
    if scope_features:
        begin = body.index("    #pragma unroll\n    for (int i = 0; i < INPUT_COMPONENTS;")
        end = body.index("\n    }\n", begin) + len("\n    }\n")
        body = body[:begin] + body[end:]
    if feature_prefix:
        begin = body.index("    #pragma unroll\n    for (int i = 0; i < INPUT_COMPONENTS; ++i)")
        end = body.index("\n    }\n", begin) + len("\n    }\n")
        last_use = {int(field): position for position, field in
                    enumerate(re.findall(r"\bfeature\[(\d+)\]", definitions))}
        order = sorted(last_use, key=last_use.__getitem__)
        order.extend(field for field, _ in enumerate(component_layout(meta, "input")) if field not in last_use)
        read_order = f"    constexpr int prefetch_order[] = {{{', '.join(map(str, order))}}};"
        load = body[begin:end].replace("input_layout[i]", "input_layout[prefetch_order[i]]")
        body = body[:begin] + body[end:]
        preload = f"{read_order}\n    Element preload[{feature_prefix}];\n" + load.replace(
            "i < INPUT_COMPONENTS", f"i < {feature_prefix}").replace("feature[i]", "preload[i]")
        body = body.replace("    unsigned active = ", preload + "    unsigned active = ", 1)
        finish = "\n".join((
            layouts[0], "    Element feature[INPUT_COMPONENTS];", read_order, "    #pragma unroll",
            f"    for (int i = 0; i < {feature_prefix}; ++i) feature[prefetch_order[i]] = preload[i];",
            load.replace("i = 0;", f"i = {feature_prefix};").replace("feature[i]", "feature[prefetch_order[i]]").rstrip(),
        ))
        definitions = definitions.replace("    /* load remaining features */", finish)
    body = body.replace("        for (int i = 0; i < OUTPUT_COMPONENTS; ++i)",
                        "        #pragma unroll\n        for (int i = 0; i < OUTPUT_COMPONENTS; ++i)")
    first = body.index("    const int cut =")
    last = body.index("    if (false) {", first)
    if wide_attributes:
        first = body.index("    unsigned active =")
        setup = SCAN_ATTRIBUTE_SPAN
    elif warp_attributes:
        first = body.index("    unsigned active =")
        setup = """    const Element lane_attribute = node < nodes && channel_lane < NUM_ELEMENTS
        ? attrs[node * NUM_ELEMENTS + channel_lane] : Element(0);
    const unsigned active = __ballot_sync(0xffffffffu, lane_attribute != Element(0));
"""
    else:
        setup = ""
    argument = ", lane_attribute" if warp_attributes else ""
    load_args = "x, preload" if feature_prefix else ("x" if scope_features else "feature")
    parameters = f"weights, rw, attrs, ra, sw, false, node, channel, active, valid, {load_args}, output_sum{argument}"
    arguments = f"({parameters});"
    calls = f"    group_0{arguments}\n"
    if packed_tiles:
        calls = "".join(f"    if (owns_{i}) group_{i}{arguments}\n" for i in range(len(partial_limits)))
    elif partial_limits:
        cases = []
        for i, limit in enumerate(partial_limits):
            owner = f"        case {i}: if (channel_begin < {limit})"
            if coefficient_ranges:
                start, size = coefficient_ranges[i]
                cases.append(f"{owner} {{\n"
                             f"            stage_coefficients(coefficients, {start}, {size});\n"
                             f"            group_{i}({parameters}, coefficients);\n"
                             "        } break;\n")
            else:
                cases.append(f"{owner} group_{i}{arguments} break;\n")
        storage = (f"    __shared__ Element coefficients[{max(size for _, size in coefficient_ranges)}];\n"
                   if coefficient_ranges else "")
        calls = storage + "    switch (blockIdx.z) {\n" + "".join(cases) + "    }\n"
    elif output_spans:
        calls = "".join(f"    if (blockIdx.z == {i}) {{\n        group_{i}{arguments}\n    }}\n"
                        for i in range(len(output_spans)))
    prefix = body[:first]
    if warp_attributes and feature_prefix:
        preload = f"    Element preload[{feature_prefix}];\n"
        prefix = prefix.replace(preload, preload + setup, 1)
        setup = ""
    body = prefix + setup + calls + body[last:]
    if partial_limits:
        grid = f"tiles, CHANNEL_TILES, {len(partial_limits)}"
        if packed_tiles:
            head = head.replace("gridDim.z == 1", "gridDim.y == CHANNEL_TILES", 1)
            head += "\n" + array("uint32_t", "PRIVATE_TILES", packed_tiles) + "\n\n"
            body = body.replace("    const int channel_begin = blockIdx.y * CHANNEL_TILE;", """    const bool sliced = gridDim.y != CHANNEL_TILES;
    const uint32_t tile = sliced ? PRIVATE_TILES[blockIdx.y] : uint32_t(blockIdx.y) << 16;
    const int column = int(tile >> 16);
    const int channel_begin = column * CHANNEL_TILE;
    const int scope = tile & 65535u;""", 1)
            users = [[] for _ in meta["input_offsets"]]
            groups = re.split(r"__device__ __forceinline__ void group_(\d+)\(", definitions)
            for group, code in zip(groups[1::2], groups[2::2], strict=True):
                for field in set(map(int, FEATURE_ACCESS.findall(code))):
                    users[field].append(group)
            fields = {}
            for field, members in enumerate(users):
                if members:
                    fields.setdefault(tuple(members), []).append(field)
            loads = [f"    const bool owns_{i} = sliced ? scope == {i} : channel_begin < {limit};"
                     for i, limit in enumerate(partial_limits)]
            loads.append("""    const auto load_feature = [&](int i) {
        const auto component = input_layout[i];
        return valid && component.contains(channel) ? x[component.index(node, INPUT_SIZE, channel)] : Element(0);
    };""")
            for i, (members, group_fields) in enumerate(fields.items()):
                active = " || ".join(f"owns_{group}" for group in members)
                loads.append(f"    const bool reads_{i} = {active};")
                loads.extend(f"    feature[{field}] = reads_{i} ? load_feature({field}) : Element(0);"
                             for field in group_fields)
            begin = body.index("    #pragma unroll\n    for (int i = 0; i < INPUT_COMPONENTS; ++i)")
            end = body.index("\n    }\n", begin) + len("\n    }\n")
            body = body[:begin] + "\n".join((*loads, "")) + body[end:]
            output = "    if (need_grad_out) sg = at::zeros({nodes, OUTPUT_SIZE}, x.options());"
            body = body.replace(output, f"""    const Index node_tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
    // A filled atom grid can keep every channel tile's partial sums private.
    const int columns = int64_t(node_tiles) * CHANNEL_TILES >= 2 * int64_t(resident_ctas)
        ? CHANNEL_TILES : {len(packed_tiles)};
    if (need_grad_out) sg = columns == CHANNEL_TILES
        ? at::empty({{nodes, OUTPUT_SIZE}}, x.options()) : at::zeros({{nodes, OUTPUT_SIZE}}, x.options());""", 1)
            grid = "tiles, columns, 1"
        body = body.replace("contract<<<dim3(tiles, CHANNEL_TILES, slices)",
                            f"contract<<<dim3({grid})")
        return head + body, definitions
    body = body.replace("store(sg + index, output_sum[i]);", "sg[index] = output_sum[i];")
    body = body.replace("at::zeros({nodes, OUTPUT_SIZE}, x.options())", "at::empty({nodes, OUTPUT_SIZE}, x.options())")
    if output_spans:
        store = body.index("    if (valid && sg) {")
        active = " || ".join(f"(blockIdx.z == {scope} && i >= {begin} && i < {end})"
                             for scope, (begin, end) in enumerate(output_spans))
        loop = "        for (int i = 0; i < OUTPUT_COMPONENTS; ++i) {"
        body = body[:store] + body[store:].replace(loop, loop + f"\n            if (!({active})) continue;", 1)
        body = body.replace("contract<<<dim3(tiles, CHANNEL_TILES, slices)",
                            f"contract<<<dim3(tiles, CHANNEL_TILES, {len(output_spans)})")
    return head + body, definitions


def stage_static_features(source, components, channels):
    """Use the component offsets directly when the shared tile is loaded once."""
    begin = source.index("    for (int i = 0; i < INPUT_COMPONENTS; ++i)")
    end = source.index("    for (int i = 0; i < OUTPUT_COMPONENTS; ++i)", begin)
    loads = ["    const auto* input_row = valid ? x + node * INPUT_SIZE : x;"]
    for index, (offset, stride, limit) in enumerate(components):
        guard = "valid" if limit == channels else f"valid && channel < {limit}"
        address = f"input_row + {offset} + channel * {stride}"
        loads.append(f"    feature[{index}] = {guard} ? __ldg({address}) : Element(0);")
    return source[:begin] + "\n".join(loads) + "\n" + source[end:]


PROJECTED_PACK = r"""$bands

__device__ __forceinline__ void pack_features(
    const Element* input, Element* packed, Index elements, int block, int blocks, Element* scratch
) {
    constexpr int channel_tiles = (CHANNELS + 31) / 32;
    constexpr int tiles_per_node = PACK_BANDS * channel_tiles;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps = blockDim.x / 32;
    const Index nodes = elements / (Index(INPUT_COMPONENTS) * CHANNELS);
    auto* cache = scratch + warp * MAX_BAND * 32;
    for (Index tile = Index(block) * warps + warp; tile < nodes * tiles_per_node;
         tile += Index(blocks) * warps) {
        const Index node = tile / tiles_per_node;
        const auto band = BANDS[(tile / channel_tiles) % PACK_BANDS];
        const int channel = (tile % channel_tiles) * 32;
        const int active = max(0, min(32, band.channels - channel));
        const Index start = node * INPUT_SIZE + band.offset + Index(channel) * band.components;
        auto* to = packed + (node * INPUT_COMPONENTS + band.first) * CHANNELS + channel;
        if (active == 32 && reinterpret_cast<std::uintptr_t>(input + start) % alignof(float4) == 0) {
            const auto* from = reinterpret_cast<const float4*>(input + start);
            auto* vectors = reinterpret_cast<float4*>(cache);
            for (int i = lane; i < band.components * 8; i += 32) vectors[i] = from[i];
        } else {
            for (int i = lane; i < band.components * 32; i += 32)
                cache[i] = i < active * band.components ? input[start + i] : Element(0);
        }
        __syncwarp();
        // Angular bands have odd strides, so these shared reads use distinct banks.
        if (channel + lane < CHANNELS) {
            for (int i = 0; i < band.components; ++i)
                to[i * CHANNELS + lane] = cache[lane * band.components + i];
        }
        __syncwarp();
    }
}
"""

PROJECTED_PREPARE = Template(r"""
__global__ void prepare_forward(
    $parameters
) {
$scratch    const int block = blockIdx.x;
    if (block < project_blocks) {
        project_weights(weights, projected, block, project_blocks);
    }$pack else {
        const int output_blocks = gridDim.x - project_blocks$extra_blocks;
        const int output_block = block - project_blocks$extra_blocks;
        for (Index i = Index(output_block) * blockDim.x + threadIdx.x; i < outputs;
             i += Index(output_blocks) * blockDim.x) {
            output[i] = Element(0);
        }
    }
}
""")

PROJECTED_ALLOCATION = """        constexpr int prepare_threads = 256;
        auto prepare_blocks = [](Index items) {
            return int(std::min<Index>((items + prepare_threads - 1) / prepare_threads, 65535));
        };
        const auto projected = at::empty({BASIS_WEIGHT_SIZE}, weights.options());
        auto* projected_weights = projected.data_ptr<Element>();
        contraction_weights = projected_weights;
"""

CALL_PROJECTED = PROJECTED_ALLOCATION + PACK_SHAPE + """        at::Tensor packed;
        if (packed_input) packed = at::empty({packing_elements}, x.options());
        auto* packed_features = packed_input ? packed.data_ptr<Element>() : nullptr;
        const Element* input = x.data_ptr<Element>();
        const auto* features = packed_input ? packed_features : input;
        const int project_blocks = prepare_blocks(BASIS_WEIGHT_SIZE);
        const int packing_blocks = prepare_blocks(packed_input ? nodes * PACK_BANDS * CHANNELS : 0);
        const Index outputs = need_grad_out ? nodes * OUTPUT_SIZE : 0;
        const int shared_bytes = packed_input ? MAX_BAND * prepare_threads * sizeof(Element) : 0;
        auto* output = need_grad_out ? sg.data_ptr<Element>() : nullptr;
        prepare_forward<<<project_blocks + packing_blocks + prepare_blocks(outputs), prepare_threads,
                          shared_bytes, stream>>>(weights.data_ptr<Element>(), projected_weights, input,
                                                  packed_features, packing_elements, project_blocks,
                                                  packing_blocks, output, outputs);
"""


FORWARD_WINDOWS = re.compile(r"__device__ __noinline__ OutputAccumulator group_\d+\(.*?\n\}", re.DOTALL)
FEATURE_ACCESS = re.compile(r"feature\[(\d+)\]")


def fit_projected_inputs(source, bands, meta):
    """Retain the most-used angular bands when the full tile limits residency."""
    widths = (*meta["input_channels"], *meta["output_channels"])
    if (min(widths) != meta["channels"] or "using Element = float;" not in source
            or "constexpr int CHANNEL_TILE = 32;" not in source
            or "constexpr int THREADS = 32;" not in source or "shared_prefix[" in source):
        return source, ()
    groups = FORWARD_WINDOWS.findall(source)
    if not groups or len(groups) != source.count("valid, accumulator);"):
        return source, ()

    use = Counter(map(int, FEATURE_ACCESS.findall("".join(groups))))
    rates = {first: sum(use[i] for i in range(first, first + width)) / width for _, first, width, _ in bands}
    peak = max(rates.values())
    cold = {first for first, rate in rates.items() if 2 * rate < peak}
    retained = sum(width for _, first, width, _ in bands if first not in cold)
    shared = 4 * 32 * retained
    allocated = int(re.search(r"constexpr int SHARED_BYTES = (\d+);", source)[1])
    capacity = meta.get("shared_memory_per_multiprocessor", 96 * 1024)
    max_blocks = meta.get("regs_per_multiprocessor", 64 * 1024) // (128 * 32)
    blocks = min(max_blocks, capacity // (shared + SHARED_RESERVE))
    if not cold or blocks < capacity // (allocated + SHARED_RESERVE) + 2:
        return source, ()

    # Balance the issued operations and weight reads within each window.
    work = [max(1, group.count("fma(") + group.count(" * feature[") + 2 * group.count("mix_weights(")
                + 4 * (group.count("prefetch.global") + group.count("\n    if ("))) for group in groups]
    slices = int(re.search(r"constexpr int MAX_SLICES = (\d+);", source)[1])
    cuts = array("int", "CUTS", balanced_cuts(work, slices))
    source = re.sub(r"__device__ const int CUTS\[\] = \{.*?\};", lambda _: cuts, source, count=1, flags=re.DOTALL)
    source = source.replace(f"constexpr int SHARED_BYTES = {allocated};", f"constexpr int SHARED_BYTES = {shared};")
    source = re.sub(r"__launch_bounds__\(THREADS, \d+\)", f"__launch_bounds__(THREADS, {blocks})", source, count=1)
    # Avoid another cold-input replay when the unsplit grid fills the GPU.
    source = source.replace(
        "const int slices = std::clamp(wave_slices, 1, MAX_SLICES);",
        "const int window_floor = (WORK_SLICES + 1) / 2 + 1;\n"
        "        const int resident_windows = std::max(window_floor, wave_slices - (tasks > resident_ctas));\n"
        "        const int slices = std::clamp(std::min(wave_slices, resident_windows), 1, MAX_SLICES);",
        1,
    )
    source = source.replace(", OutputAccumulator accumulator\n)", ", OutputAccumulator accumulator, const Element* cold\n)")
    return source.replace("valid, accumulator);", "valid, accumulator, cold);"), cold


def stage_projected_inputs(source, bands, meta):
    """Read contiguous angular bands directly into the shared contraction tile."""
    source, cold = fit_projected_inputs(source, bands, meta)
    tile = int(re.search(r"constexpr int CHANNEL_TILE = (\d+);", source)[1])
    if (meta["channels"] % tile == 0 and f"constexpr int THREADS = {tile};" in source
            and "constexpr int NODE_TILE = 1;" in source):
        source = source.replace("const bool valid = node < nodes && channel < CHANNELS;",
                                "constexpr bool valid = true;", 1)
    components, packed = {}, {}
    next_slot = 0
    for base, first, width, _ in bands:
        packed[first] = next_slot
        for i in range(width):
            components[first + i] = first, base, width, i
        if first not in cold:
            next_slot += width

    def address(index):
        first, base, width, offset = components[index]
        if first in cold:
            return f"(valid ? __ldg(cold + {base} + channel * {width} + {offset}) : Element(0))"
        return f"workspace[{packed[first]} * THREADS + int(threadIdx.x) * {width} + {offset}]"

    def bind_cold_values(match):
        uses = Counter(map(int, FEATURE_ACCESS.findall(match[0])))
        names, lines = {}, []
        for line in match[0].splitlines():
            if line.startswith("    ") and line[4:5] not in ("", " "):
                for index in map(int, FEATURE_ACCESS.findall(line)):
                    first, base, _, offset = components[index]
                    if index not in names and first in cold and uses[index] > 1:
                        name = names[index] = f"retained_cold_{base}_{offset}"
                        lines.append(f"    const Element {name} = {address(index)};")
            lines.append(FEATURE_ACCESS.sub(lambda load: names.get(int(load[1]), load[0]), line))
        return "\n".join(lines)

    if cold:
        source = FORWARD_WINDOWS.sub(bind_cold_values, source)
    # Odd angular widths permute the banks within each channel tile.
    source = FEATURE_ACCESS.sub(lambda match: address(int(match[1])), source)
    begin = source.index("    if (packed_input) {", source.index("void contract("))
    end = source.index("    for (int i = 0; i < OUTPUT_COMPONENTS;", begin)
    loads = ["    const int tile = threadIdx.x / CHANNEL_TILE;"]
    if cold:
        loads.insert(0, "    const auto* cold = valid ? x + node * INPUT_SIZE : x;")
    for offset, first, width, channels in bands:
        if first in cold:
            continue
        loads.append(f"""    {{
        constexpr int extent = {width} * CHANNEL_TILE;
        const int active = min(CHANNEL_TILE, max(0, {channels} - channel_begin)) * {width};
        const Index start = node < nodes ? node * INPUT_SIZE + {offset} + Index(channel_begin) * {width} : 0;
        auto* destination = workspace + {packed[first]} * THREADS + tile * extent;
        #pragma unroll
        for (int i = channel_lane; i < extent; i += CHANNEL_TILE)
            destination[i] = node < nodes && i < active ? x[start + i] : Element(0);
    }}""")
    source = source[:begin] + "\n".join((*loads, "    __syncwarp();", "")) + source[end:]
    begin = source.index("    if (packed_input) {", begin)
    end = source.index("    const int cut =", begin)
    return (source[:begin] + source[end:]).replace(", bool packed_input", "", 1).replace("nodes, packed_input);", "nodes);", 1)


def coalesce_projected_prepare(source, meta, *, direct_input=False):
    """Fuse weight projection and output initialization for a projected contraction."""
    rows = angular_rows(tuple(component_layout(meta, "input")))
    if not rows:
        return None
    bands = [(offset, first, width, channels) for first, width, offset, channels in rows]
    largest_band = max(width for _, _, width, _ in bands)
    shared_bytes = 0 if direct_input else largest_band * 256 * meta.get("element_size", 4)
    if shared_bytes > shared_memory_budget(meta, 4):
        return None

    signature = "__global__ void project_weights(const Element* __restrict__ weights, Element* __restrict__ output) {"
    contract = "void contract(" if direct_input else "__global__ __launch_bounds__(THREADS,"
    wave = "const int slices = std::clamp(wave_slices, 1, MAX_SLICES);"
    markers = (signature, PACK_FEATURES.strip(), contract, wave, "project_weights<<<", "pack_features<<<")
    if any(source.count(marker) != 1 for marker in markers):
        return None
    start = source.index(signature)
    end = source.index("\n}\n", start) + len("\n}\n")
    projection = (source[start:end].replace("__global__", "__device__ __forceinline__", 1)
                  .replace("output) {", "output, int block, int blocks) {", 1)
                  .replace("blockIdx.x", "block").replace("gridDim.x", "blocks"))
    source = source[:start] + projection + source[end:]

    if direct_input:
        prepare = PROJECTED_PREPARE.substitute(
            parameters="const Element* weights, Element* projected, int project_blocks, Element* output, Index outputs",
            scratch="", pack="", extra_blocks="")
        call = PROJECTED_ALLOCATION + """        const auto* features = x.data_ptr<Element>();
        const int project_blocks = prepare_blocks(BASIS_WEIGHT_SIZE);
        const Index outputs = need_grad_out ? nodes * OUTPUT_SIZE : 0;
        auto* output = need_grad_out ? sg.data_ptr<Element>() : nullptr;
        prepare_forward<<<project_blocks + prepare_blocks(outputs), prepare_threads, 0, stream>>>(
            weights.data_ptr<Element>(), projected_weights, project_blocks, output, outputs);
"""
        source = stage_projected_inputs(source, bands, meta)
    else:
        fields = "\n".join(f"    {{{offset}, {first}, {width}, {extent}}}," for offset, first, width, extent in bands)
        band_table = f"""constexpr int PACK_BANDS = {len(bands)};
constexpr int MAX_BAND = {largest_band};
struct InputBand {{ int offset, first, components, channels; }};
__device__ const InputBand BANDS[] = {{
{fields}
}};"""
        prepare = PROJECTED_PACK.replace("$bands", band_table) + PROJECTED_PREPARE.substitute(
            parameters="const Element* weights, Element* projected, const Element* input, Element* packed,\n"
                       "    Index features, int project_blocks, int packing_blocks, Element* output, Index outputs",
            scratch="    extern __shared__ __align__(16) Element scratch[];\n",
            pack=" else if (block < project_blocks + packing_blocks) {\n"
                 "        pack_features(input, packed, features, block - project_blocks, packing_blocks, scratch);\n"
                 "    }", extra_blocks=" - packing_blocks")
        call = CALL_PROJECTED
    source = source.replace(PACK_FEATURES.strip(), prepare.strip(), 1)
    if shared_bytes > meta.get("shared_memory_per_block", DEFAULT_BLOCK_SHARED_BYTES):
        binding = '    m.def("run",'
        assert source.count(binding) == 1
        source = source.replace(binding, cuda_opt_in_shared_memory("prepare_forward", shared_bytes) + binding, 1)
    source = source.replace("sg = at::zeros({nodes, OUTPUT_SIZE}, x.options())",
                            "sg = at::empty({nodes, OUTPUT_SIZE}, x.options())", 1)
    start = source.index("        const auto projected = at::empty({BASIS_WEIGHT_SIZE}")
    end = source.index("        contract<<<", start)
    return source[:start] + call + source[end:]


def select_pairs(groups, nodes, rows, pairs, *, max_components=256):
    if not pairs:
        return {}
    uses = Counter()
    work = 0
    for start, stop, _, _ in groups:
        used = set()
        for _, lhs, rhs, width, row in nodes[start:stop]:
            work += rows[row + width] - rows[row]
            if lhs < 0 and ~lhs in pairs:
                used.add(~lhs)
            if rhs in pairs:
                used.add(rhs)
        uses.update(used)
    proposals = []
    for key, count in uses.items():
        block = pairs[key].block
        width = len(block["output_offsets"]) - 1
        edges = len(block["coefficients"])
        saved = (count - 1) * edges
        work += count * edges
        if saved:
            proposals.append((saved / width, saved, width, key))
    live = {}
    offset = saved = 0
    for _, benefit, width, key in sorted(proposals, reverse=True):
        if offset + width <= max_components:
            live[key] = offset
            offset += width
            saved += benefit
    return live if saved * 6 >= work else {}


BODY = r"""
constexpr int HOT_COMPONENTS = HOT_WIDTH;HOT_CHANNELS_DECLARATION

template<bool Packed>
__device__ __forceinline__ Element hot_input(const Element* x, Index node, int channel, int slot) {
    if constexpr (Packed)
        return x[(node * INPUT_COMPONENTS + slot) * CHANNELS + channel];
    const auto item = INPUT[slot];
    return channel < item.channels
        ? x[node * INPUT_SIZE + item.offset + Index(channel) * item.stride] : Element(0);
}

template<bool Packed>
__global__ __launch_bounds__(128, 4) void compute_hot_pairs(const Element* x, Element* values, Index items) {
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < items;
         i += Index(blockDim.x) * gridDim.x) {
        const Index node = i / HOT_STRIDE;
        const int channel = i % HOT_STRIDE;
        Element* tile = values + (node * HOT_COMPONENTS) * HOT_STRIDE + channel;
        switch (blockIdx.y) {
HOT_CASES
        }
    }
}
"""


def emit_pair(pair, offset, index):
    block = pair.block
    rows = block["output_offsets"]
    left, right = block["left_components"], block["right_components"]
    inputs = sorted({pair.left + i for i in left} | {pair.right + j for j in right})
    lines = [f"        case {index}: {{"]
    lines.extend(f"            const Element a{i} = hot_input<Packed>(x, node, channel, {i});" for i in inputs)
    for k, (lo, hi) in enumerate(zip(rows, rows[1:])):
        lines.append("            {")
        lines.append("                Element value = 0;")
        for i in range(lo, hi):
            a, b, coef = pair.left + left[i], pair.right + right[i], block["coefficients"][i]
            lines.append(f"                value = fma(Element({coef:.17g}) * a{a}, a{b}, value);")
        lines.append(f"                tile[{offset + k} * HOT_STRIDE] = value;")
        lines.append("            }")
    return "\n".join((*lines, "            break;", "        }"))


def hot_cache_width(hot, pairs, prefixes):
    width = max((offset + pairs[key].block["shape"][0] for key, offset in hot.items()), default=0)
    return max(width, max((offset + key[2] for key, offset in prefixes.items()), default=0))


def add_hot_pair_cache(source, definitions, calls, hot, pairs, prefixes, rows, edges, *, cache_channels=0):
    width = hot_cache_width(hot, pairs, prefixes)
    cases = [emit_pair(pairs[key], offset, i) for i, (key, offset) in enumerate(hot.items())]
    if prefixes:

        cases.extend(emit_prefix(key, offset, i, rows, edges, pairs)
                     for i, (key, offset) in enumerate(prefixes.items(), len(cases)))
    count = len(cases)
    cases = "\n".join(cases)
    stride = "HOT_CHANNELS" if cache_channels else "CHANNELS"
    declaration = f"\nconstexpr int HOT_CHANNELS = {cache_channels};" if cache_channels else ""
    body = (BODY.replace("HOT_WIDTH", str(width)).replace("HOT_CHANNELS_DECLARATION", declaration)
            .replace("HOT_CASES", cases).replace("HOT_STRIDE", stride))
    definitions = definitions.replace("HOT_STRIDE", stride)
    source = source.replace("$groups", body + "\n$groups", 1)
    source = source.replace("bool packed_input\n) {", "bool packed_input, const Element* hot_pairs\n) {", 1)
    call = f"""        const Index hot_tiles = nodes * Index({stride});
        auto hot_values = at::empty({{int64_t(hot_tiles) * HOT_COMPONENTS}}, x.options());
        auto* hot_ptr = hot_values.data_ptr<Element>();
        const dim3 hot_grid(std::min<Index>((hot_tiles + 127) / 128, 65535), {count});
        if (packed_input)
            compute_hot_pairs<true><<<hot_grid, 128, 0, stream>>>(features, hot_ptr, hot_tiles);
        else
            compute_hot_pairs<false><<<hot_grid, 128, 0, stream>>>(features, hot_ptr, hot_tiles);
        contract<<<dim3("""
    source = source.replace("        contract<<<dim3(", call, 1)
    source = source.replace("            nodes, packed_input);", "            nodes, packed_input, hot_ptr);", 1)
    source = source.replace("    const int cut = (gridDim.z - 1)",
                            "    const auto* cached_pairs = valid ? hot_pairs + "
                            f"(node * Index(HOT_COMPONENTS)) * {stride} + channel : nullptr;\n"
                            "    const int cut = (gridDim.z - 1)", 1)
    for result in ("", ", OutputAccumulator accumulator"):
        signature = f"unsigned active, bool valid{result}"
        definitions = definitions.replace(signature + "\n", signature + ", const Element* cached_pairs\n")
    for result in ("", ", accumulator"):
        call = f"node, channel, active, valid{result}"
        calls = calls.replace(call + ");", call + ", cached_pairs);")
    return source, definitions, calls


ARGS = ("const float* features, const float* weights, const float* attrs, float* output, "
        "int64_t nodes, bool packed_input, const float* hot, cudaStream_t stream")
PARTITION_GROUP = re.compile(r"__device__ __noinline__ (?:void|OutputAccumulator) group_\d+\(")
PACK = "__global__ void pack_features("
CONTRACT = "        contract<<<dim3(tiles, CHANNEL_TILES, slices), THREADS, SHARED_BYTES, stream>>>("
RUN = "pybind11::tuple run("


def remove_device_preparation(source, *, hot):
    projection = source.find("constexpr bool UNIFORM_CHANNELS =")
    if projection >= 0:
        end = source.index(WEIGHT_MIX, projection)
        source = source[:projection] + source[end:]
    if hot:
        constant = source.index("constexpr int HOT_COMPONENTS")
        start = source.index("template<bool Packed>", constant)
        stop = PARTITION_GROUP.search(source, start).start()
        source = source[:start] + source[stop:]
    pack = source.index(PACK)
    contract = source.index("__global__ ", pack + len(PACK))
    return source[:pack] + source[contract:]


def split_forward(pieces, *, hot, geometry, element_type):
    declarations, launches, initializers, devices = [], [], [], []
    arguments = ARGS.replace("float", element_type)
    for i, (source, active) in enumerate(zip(pieces, geometry, strict=True)):
        space = f"{NAMESPACE}_{i}"
        prefix = remove_device_preparation(source[:source.index(RUN)], hot=hot)
        prefix = prefix.replace(f"namespace {NAMESPACE}", f"namespace {space}", 1)
        prefix = prefix.replace("    if (gridDim.z == 1) *target = value;\n    else if", "    if")
        channel_tiles = active[0] if active is not None else "CHANNEL_TILES"
        launch = f"""void launch({arguments}) {{
    const Index tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
    const Index tasks = tiles * CHANNEL_TILES;
    const int waves = int(std::ceil(WORK_SLICES * std::sqrt(double(resident_ctas) / tasks)));
    const int slices = std::clamp(waves, 1, MAX_SLICES);
    contract<<<dim3(tiles, {channel_tiles}, slices), THREADS, SHARED_BYTES, stream>>>(
        features, weights, attrs, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, output, nodes, packed_input{", hot" if hot else ""});
}}
void initialize() {{{INIT}}}
}}
"""
        devices.append(prefix + launch)
        declarations.append(f"namespace {space} {{\nvoid launch({arguments});\nvoid initialize();\n}}\n")
        launches.append(f"        {space}::launch(features, contraction_weights, attrs.data_ptr<Element>(), "
                        f"sg.data_ptr<Element>(), nodes, packed_input, {'hot_ptr' if hot else 'nullptr'}, stream);")
        initializers.append(f"    {space}::initialize();")

    source = pieces[0]
    index = source.index(f"namespace {NAMESPACE}")
    group = PARTITION_GROUP.search(source, index).start()
    pack = source.index(PACK, group)
    contract = source.index("__global__ ", pack + len(PACK))
    helpers = source[index:group] + source[pack:contract]
    body = source[source.index(RUN):source.index("PYBIND11_MODULE")]
    start, end = body.index("        const Index tiles ="), body.index("        const auto* rx_ptr")
    body = body[:start] + body[end:]
    body = body.replace("const bool packed_input = slices > 1 &&", "const bool packed_input =", 1)
    begin = body.index(CONTRACT)
    end = body.index(");", begin) + len(");")
    midpoint = (len(launches) + 1) // 2
    ready, done = cuda_stream_events("ready", "done", "stream", "worker")
    schedule = ["        const auto worker = at::cuda::getStreamFromPool(false, stream.device_index());\n" + ready.rstrip()]
    for i, launch in enumerate(launches[:midpoint]):
        schedule.append(launch)
        if i + midpoint < len(launches):
            schedule.append(launches[i + midpoint].replace(", stream);", ", worker);"))
    schedule.append(done.rstrip())
    body = body[:begin] + "\n".join(schedule) + body[end:]
    binding = "\n".join((
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {",
        *initializers, f'    m.def("run", &{NAMESPACE}::run_forward);', "}", "",
    ))
    host = source[:index] + CUDA_STREAM_EVENT
    return host + "".join(declarations) + helpers + body + binding, *devices


def compact_projected_grid(source, meta, work, *, prepared=False):
    """Schedule occupied channel tiles when a wide plan has many empty CTAs."""
    tiles = (meta["channels"] + 31) // 32
    marker = "__device__ const int LIMITS[]"
    if tiles < 2 or "const Element* hot_pairs" in source or marker not in source:
        return None

    def indices(name):
        values = source.split(f"const int {name}[] = {{", 1)[1].split("};", 1)[0]
        return tuple(map(int, re.findall(r"\d+", values)))

    cuts, limits = indices("CUTS"), indices("LIMITS")
    maximum = int(re.search(r"constexpr int MAX_SLICES = (\d+);", source)[1])
    if maximum * tiles > 65535 or all(extent > (tiles - 1) * 32 for extent in limits):
        return None
    offsets, tasks = [0], []
    for count in range(1, maximum + 1):
        first = (count - 1) * (maximum + 1)
        for cut in range(first, first + count):
            extent = max(limits[cuts[cut]:cuts[cut + 1]], default=0)
            tasks.extend(cut * tiles + tile for tile in range((extent + 31) // 32))
        offsets.append(len(tasks))
    representative = min(maximum, 2 * work)
    if 4 * (offsets[representative] - offsets[representative - 1]) > 3 * representative * tiles:
        return None
    text = source if prepared else coalesce_projected_prepare(source, meta, direct_input=True)
    if text is None:
        return None

    tables = ("__device__ const int ACTIVE_CUTS[] = {" + ", ".join(map(str, tasks)) + "};\n"
              "constexpr int ACTIVE_OFFSETS[] = {" + ", ".join(map(str, offsets)) + "};\n")
    text = text.replace(marker, tables + marker, 1)
    text = text.replace("Index nodes\n) {\n    const int channel_begin",
                        "Index nodes, int active_offset, int slices\n) {\n    const int channel_begin", 1)
    text = text.replace("    const int cut = (gridDim.z - 1) * (MAX_SLICES + 1) + blockIdx.z;\n", "", 1)
    text = text.replace("    const int channel_begin = blockIdx.y * CHANNEL_TILE;",
                        "    const int task = ACTIVE_CUTS[active_offset + blockIdx.y];\n"
                        "    const int channel_begin = (task % CHANNEL_TILES) * CHANNEL_TILE;\n"
                        "    const int cut = task / CHANNEL_TILES;", 1)
    text = text.replace("void store(Element* target, Element value)",
                        "void store(Element* target, Element value, int slices)", 1)
    text = text.replace("if (gridDim.z == 1) *target = value;", "if (slices == 1) *target = value;", 1)
    text = re.sub(r"store\(s([gx]) \+ index, ([^;]+)\);", r"store(s\1 + index, \2, slices);", text)
    text = text.replace("        contract<<<dim3(tiles, CHANNEL_TILES, slices)",
                        "        const int active_offset = ACTIVE_OFFSETS[slices - 1];\n"
                        "        const int active_count = ACTIVE_OFFSETS[slices] - active_offset;\n"
                        "        contract<<<dim3(tiles, active_count)", 1)
    return text.replace("            nodes);", "            nodes, active_offset, slices);", 1)


def select_forward_grid(wide, meta, full_grid, work):
    bounds = re.search(r"__launch_bounds__\(THREADS, (\d+)\)", wide)
    if (work >= PROJECTED_GRID_MIN_SLICES and bounds
            and "constexpr int CHANNEL_TILE = 32;" in wide
            and "struct OutputAccumulator" in wide and "project_weights<<<" in wide):
        # Give the output accumulator room and expose independent windows.
        headroom = max(1, int(bounds[1]) - 4)
        wide = wide[:bounds.start(1)] + str(headroom) + wide[bounds.end(1):]
        wide = wide.replace("WORK_SLICES * std::sqrt(", "2 * WORK_SLICES * std::sqrt(", 1)
        return compact_projected_grid(wide, meta, work) or coalesce_projected_prepare(wide, meta) or wide
    if full_grid is not None:
        return full_grid.replace("symmetric_double_segmented", "forward_full_grid")
    return wide.replace("symmetric_double_segmented", "forward_throughput")


def prepare_forward_grid(source, meta):
    if (not isinstance(source, str) or "namespace forward_full_grid {" not in source
            or "project_weights<<<" not in source):
        return source
    if "constexpr int CHANNEL_TILE = 32;" in source and "struct OutputAccumulator" not in source:
        single_warp = "constexpr int THREADS = 32;" in source
        widths = (*meta["input_channels"], *meta["output_channels"])
        direct_input = min(widths) < meta["channels"] and "const Element* hot_pairs" not in source
        if single_warp or direct_input:
            fused = coalesce_projected_prepare(source, meta, direct_input=direct_input)
            if fused is not None:
                if direct_input:
                    work = int(re.search(r"constexpr int WORK_SLICES = (\d+);", fused)[1])
                    fused = compact_projected_grid(fused, meta, work, prepared=True) or fused
                if single_warp:
                    return fused
                source = fused
    # Increase slice parallelism while L2 has room for repeated tile reads.
    budget = 7 * meta.get("l2_cache_bytes", 0) // 8
    return source.replace(
        "const int slices = std::clamp(wave_slices, 1, MAX_SLICES);",
        f"""constexpr int64_t row_words = int64_t(INPUT_COMPONENTS) * CHANNELS + OUTPUT_SIZE + NUM_ELEMENTS;
        constexpr int64_t cache_rows = std::max<int64_t>(1,
            (int64_t({budget}) / int64_t(sizeof(Element)) - BASIS_WEIGHT_SIZE) / row_words);
        constexpr int split_limit = (4 * MAX_SLICES + 4) / 5;
        const int64_t reusable_rows = std::clamp<int64_t>(2 * (cache_rows - nodes), 0, cache_rows);
        const int floor = split_limit * reusable_rows * reusable_rows / (cache_rows * cache_rows);
        const int slices = std::clamp(std::max(wave_slices, floor), 1, MAX_SLICES);""",
        1,
    )


ATTRIBUTE_TILE = """struct AttributeTile {
    const Element* first;
    unsigned remaining;
    Element scale;
    Element values[NUM_ELEMENTS];
};
"""

LOAD_ATTRIBUTE_TILE = """    AttributeTile attribute{};
    unsigned active = 0;
    if (valid) {
        #pragma unroll
        for (int i = 0; i < NUM_ELEMENTS; ++i) {
            const Element value = attrs[node * NUM_ELEMENTS + i];
            attribute.values[i] = value;
            if (!active && value != Element(0)) attribute.scale = value;
            if (value != Element(0)) active |= 1u << i;
        }
        if (active) {
            const int first = __ffs(active) - 1;
            attribute.first = weights + Index(first) * WEIGHT_SIZE + channel;
            attribute.remaining = active & (active - 1);
        }
    }
"""


def render_segmented_values(source, definitions, calls, meta, tables, *,
                            projected_forward, throughput, compresses_weights, work_slices,
                            register_outputs, attribute_tile, value_projection, forward_cache,
                            pairs, cache_channels, tiled_forward, mask_forward_groups):
    hot, prefixes = forward_cache
    channels = meta["channels"]
    element_size = meta.get("element_size", 4)
    if projected_forward:
        rendered = stage_static_features(source, component_layout(meta, "input"), channels)
    else:
        rendered = with_feature_pack(source, element_size=element_size, asynchronous=throughput)
    if compresses_weights:
        processors = meta["multiprocessor_count"]
        ctas_per_sm = 12 if attribute_tile else 8
        rendered = rendered.replace(
            "const int wave_slices = int(std::ceil(WORK_SLICES * std::sqrt(double(resident_ctas) / tasks)));",
            f"const int wave_slices = int(({ctas_per_sm} * Index({processors}) + tasks - 1) / tasks);")
        if attribute_tile:
            rendered = rendered.replace(
                "const int slices = std::clamp(wave_slices, 1, MAX_SLICES);",
                "const int work_slices = WORK_SLICES - int(tasks / resident_ctas);\n"
                "        const int slices = std::clamp(std::max(work_slices, wave_slices), 1, MAX_SLICES);", 1)
    elif work_slices == 1:
        rendered = rendered.replace("const bool packed_input = slices > 1 &&",
                                    "const bool packed_input = false &&", 1)
        rendered = rendered.replace(
            "std::ceil(WORK_SLICES * std::sqrt",
            "std::ceil(2 * WORK_SLICES * std::sqrt", 1)
    if register_outputs:
        rendered, definitions, calls = use_register_outputs(rendered, definitions, calls)
        if attribute_tile:
            rendered, definitions, calls = preload_attribute_tile(rendered, definitions, calls)
    if attribute_tile or value_projection:
        rendered = rendered.replace(
            "if (need_grad_out) sg = at::zeros({nodes, OUTPUT_SIZE}, x.options());",
            "if (need_grad_out) sg = at::empty({nodes, OUTPUT_SIZE}, x.options());", 1)
    if hot or prefixes:
        entries = {name: values for _, name, values in tables}
        rendered, definitions, calls = add_hot_pair_cache(
            rendered, definitions, calls, hot, pairs, prefixes, entries["CG_ROWS"], entries["CG_EDGES"],
            cache_channels=cache_channels)
    if tiled_forward:
        rendered, definitions, calls = tile_register_windows(
            rendered, definitions, calls, mask_forward_groups)
    return rendered, definitions, calls


def preload_attribute_tile(source, definitions, calls):
    """Use one attribute scan for every projected window in an owner tile."""
    source = source.replace("struct OutputAccumulator", ATTRIBUTE_TILE + "struct OutputAccumulator", 1)
    start = source.index("    unsigned active = 0;", source.index("void contract("))
    stop = source.index("    const int cut =", start)
    source = source[:start] + LOAD_ATTRIBUTE_TILE + source[stop:]
    source = source.replace(
        "store(sg + index, accumulator.values[i]);",
        "store(sg + index, accumulator.values[i] * (attribute.remaining ? Element(1) : attribute.scale));",
        1)
    definitions = re.sub(
        r"(OutputAccumulator group_\d+)\(\n.*?\n\) \{",
        r"\1(" + "\n    const Element* weights, int channel, bool valid, AttributeTile attribute,\n"
        "    OutputAccumulator accumulator\n) {", definitions, flags=re.DOTALL)
    calls = calls.replace("weights, rw, attrs, ra, sw, sa != nullptr, node, channel, active, valid, accumulator",
                          "weights, channel, valid, attribute, accumulator")
    return source, definitions, calls


def use_register_outputs(source, definitions, calls):
    prefix = "__device__ __noinline__ "
    groups = re.split(r"(?=__device__ __noinline__ void group_\d+\()", definitions)
    rendered = []
    for group in groups:
        if not group.startswith(prefix):
            rendered.append(group)
            continue
        group = group.replace("void group_", "OutputAccumulator group_", 1)
        group = group.replace("unsigned active, bool valid\n",
                              "unsigned active, bool valid, OutputAccumulator accumulator\n")
        group = re.sub(r"(?m)^\s*const Plane output_sum\{[^\n]+\n", "\n", group)
        group = group.replace("output_sum[", "accumulator.values[")
        group = group.replace(") return;", ") return accumulator;", 1)
        end = group.rfind("}")
        group = group[:end] + "    return accumulator;\n" + group[end:]
        group = group.replace("(INPUT_COMPONENTS + OUTPUT_COMPONENTS) * THREADS", "INPUT_COMPONENTS * THREADS")
        rendered.append(group)
    definitions = "".join(rendered)
    calls = re.sub(r"case (\d+): (group_\d+)", r"case \1: accumulator = \2", calls)
    calls = calls.replace("node, channel, active, valid);", "node, channel, active, valid, accumulator);")
    source = source.replace("$groups", """struct OutputAccumulator { Element values[OUTPUT_COMPONENTS]; };
$groups""", 1)
    begin = source.index("__global__ ${launch_bounds}void contract(")
    body = source[begin:]
    old = "    const Plane output_sum{int(threadIdx.x) + INPUT_COMPONENTS * THREADS};"
    assert body.count(old) == 1
    body = body.replace(old, "    OutputAccumulator accumulator{};")
    body = body.replace("        output_sum[i] = 0;", "")
    body = body.replace("store(sg + index, output_sum[i]);", "store(sg + index, accumulator.values[i]);")
    body = body.replace("    if (valid && sg) {\n        for",
                        "    if (valid && sg) {\n        #pragma unroll\n        for", 1)
    return source[:begin] + body, definitions, calls


def tile_register_windows(source, definitions, calls, mask_groups):
    """Schedule register windows using the resident grid of the common block."""
    definitions = definitions.replace("__device__ __noinline__ OutputAccumulator group_",
                                      "__device__ __forceinline__ OutputAccumulator group_")
    source = source.replace("${launch_bounds}", "__launch_bounds__(THREADS, 5) ", 1)
    if mask_groups:
        calls = re.sub(r"^case (\d+): (.*) break;$", r"        if (groups & (1ull << \1)) \2",
                       calls, flags=re.MULTILINE)
        start = source.index("        for (int group = CUTS[cut];")
        stop = source.index("\n    }", start)
        source = source[:start] + """        const int first = CUTS[cut], last = CUTS[cut + 1];
        const unsigned long long groups = (1ull << last) - (1ull << first);
$calls""" + source[stop:]
    start = source.index("\n", source.index("        const Index tasks =")) + 1
    stop = source.index("        const auto* rx_ptr", start)
    source = source[:start] + """        // Fill the grid without an extra wave of repeated tile loads.
        const int initial_slices = std::min(int(resident_ctas / tasks),
            int(std::ceil(0.75 * WORK_SLICES * std::sqrt(double(resident_ctas) / tasks))));
        const Index target_ctas = (WORK_SLICES + 1) * Index(resident_ctas);
        const int steady_slices = std::min(WORK_SLICES + 1, int((target_ctas + 2 * tasks - 1) / (2 * tasks)));
        const int wave_slices = tasks * WORK_SLICES < resident_ctas ? initial_slices : steady_slices;
        const int slices = std::clamp(wave_slices, 1, MAX_SLICES);
""" + source[stop:]
    return source, definitions, calls


def closure(targets, stop, dependencies):
    seen = set()
    todo = list(targets)
    while todo:
        key = todo.pop()
        if key not in seen:
            seen.add(key)
            if key not in stop:
                todo.extend(dependencies[key])
    return seen


def live_words(root_order, target, cache, deps, widths):
    order, refs, visited = [], Counter(), set()

    def visit(key):
        if key in visited:
            return
        visited.add(key)
        if key not in cache:
            for parent in deps[key]:
                visit(parent)
                refs[parent] += 1
        order.append(key)

    for root_id in root_order:
        key = target[root_id]
        if key is not None:
            visit(key)
    peak = active = 0
    for key in order:
        peak = max(peak, active + widths[key])
        if refs[key] > 0:
            active += widths[key]
        if key not in cache:
            for parent in deps[key]:
                refs[parent] -= 1
                if refs[parent] == 0:
                    active -= widths[parent]
        assert active >= 0
    assert active == 0
    return peak


def slice_limits(costs, rows):
    prefix = [0]
    for cost in costs:
        prefix.append(prefix[-1]+cost)
    bounds = {}
    for slices in rows:
        peak = max(prefix[b] - prefix[a] for a,b in slices)
        for span in slices:
            bounds[span] = min(bounds.get(span, peak), peak)
    changes = [[] for _ in costs]
    ledger = []
    for (first,last), bound in bounds.items():
        number = len(ledger)
        ledger.append([first,last,bound,prefix[last]-prefix[first]])
        for i in range(first,last):
            changes[i].append(number)
    return changes, ledger


def within_slice_limits(affected, ledger, source, dest, removed, added):
    if added <= 0:
        return True
    for number in affected[dest]:
        first, last, bound, current = ledger[number]
        change = added + (removed if first <= source < last else 0)
        if current + change > bound:
            return False
    return True


def update_slice_load(affected, ledger, source, dest, removed, added):
    for window, change in ((source, removed), (dest, added)):
        for number in affected[window]:
            ledger[number][3] += change


def move_families(plan, cache, slice_by_window, cuts):
    pairs, rows = plan["pairs"], plan["rows"]
    work = {key: item["work"] for key, item in pairs.items()}
    widths = {key: item["width"] for key, item in pairs.items()}
    deps = {key: () for key in pairs}
    windows, targets, supports = [], {}, {}
    for begin, end, first, last in plan["groups"]:
        owners = prefix_keys(plan["nodes"][begin:end])
        for key in owners.values():
            left, right, size, row = key
            work[key] = rows[row + size] - rows[row]
            widths[key] = size
            deps[key] = tuple(operand for operand in (left, right) if operand in work)
        window = list(range(first, last))
        assert window
        windows.append(window)
        for root in window:
            slot, _, width, *_ = plan["roots"][root]
            key = owners[slot] if slot >= 0 else ~slot
            targets[root] = key if key in work else None
            supports[root] = width

    values = {key: widths[key] if key in cache else cost for key, cost in work.items()}
    requirements = {root: closure((key,), cache, deps) if key is not None else set()
                    for root, key in targets.items()}

    assert len(windows)==len(slice_by_window)
    assert set(slice_by_window)==set(range(max(slice_by_window)+1))
    root_window = {root:index for index,window in enumerate(windows) for root in window}
    assert set(root_window)==set(range(len(plan["roots"])))
    old_limits = [max(supports[root] for root in window) for window in windows]
    max_roots = max(map(len,windows))
    peak_windows = [live_words(window,targets,cache,deps,widths) for window in windows]
    max_live = max(peak_windows)
    percentile = sorted(peak_windows)[len(windows) * 95 // 100]
    capacities = [max(peak, percentile) for peak in peak_windows]
    families = defaultdict(list)
    for root, ancestors in requirements.items():
        for key in ancestors:
            if key not in cache:
                families[key].append(root)

    def cost(index, roots):
        dependencies = set().union(*(requirements[root] for root in roots))
        return (sum(values[key] for key in dependencies) + len(roots)) * old_limits[index]

    result = [cost(index,roots) for index,roots in enumerate(windows)]
    affected, ledger = slice_limits(result, cuts)
    initial_peak_window = max(result)
    slice_cost = [0]*(max(slice_by_window)+1)
    for index,amount in enumerate(result):
        slice_cost[slice_by_window[index]] += amount
    initial_peak_slice = max(slice_cost)

    # Every channel in a band sees the same windows and root masks. Keep each
    # native slice balanced in that band, independently of the weighted total.
    band_starts = sorted({0, *supports.values()})[:-1]
    band_limits = []
    if len(band_starts) > 1:
        for start in band_starts:
            loads = [
                amount // limit - sum(supports[root] <= start for root in roots)
                if start < limit else 0
                for amount, limit, roots in zip(result, old_limits, windows, strict=True)
            ]
            band_limits.append((start, *slice_limits(loads, cuts)))

    changed = False
    for key, consumers in sorted(families.items(), key=lambda pair: -work[pair[0]] * len(pair[1])):
        families_in_windows = defaultdict(list)
        for root in consumers:
            families_in_windows[root_window[root]].append(root)
        if len(families_in_windows)<2:
            continue
        for source,family in sorted(families_in_windows.items(), key=lambda item: len(item[1])):
            if root_window[family[0]]!=source:
                continue
            removed = set(family)
            retained = [root for root in windows[source] if root not in removed]
            if not retained or old_limits[source]!=max(supports[root] for root in retained):
                continue
            if live_words(retained, targets, cache, deps, widths) > capacities[source]:
                continue
            remainder = cost(source,retained)
            source_slice = slice_by_window[source]
            limit = old_limits[source]
            family_bands = [
                (indices, loads, sum(supports[root] <= start for root in family))
                for start, indices, loads in band_limits if start < limit
            ]
            best = None
            for dest in families_in_windows:
                if dest == source or old_limits[dest] != limit:
                    continue
                if len(windows[dest])+len(family)>max_roots:
                    continue
                expanded = windows[dest]+family
                expanded_cost = cost(dest,expanded)
                saving = result[source]+result[dest]-remainder-expanded_cost
                if saving<=0 or expanded_cost>initial_peak_window:
                    continue
                dest_slice = slice_by_window[dest]
                if dest_slice!=source_slice and slice_cost[dest_slice] + expanded_cost-result[dest]>initial_peak_slice:
                    continue
                delta_dst = expanded_cost-result[dest]
                delta_src = remainder-result[source]
                if not within_slice_limits(affected, ledger, source, dest, delta_src, delta_dst):
                    continue
                if any(
                    not within_slice_limits(
                        indices, loads, source, dest, delta_src // limit + masked, delta_dst // limit - masked)
                    for indices, loads, masked in family_bands
                ):
                    continue
                expanded_live = live_words(expanded,targets,cache,deps,widths)
                if expanded_live>capacities[dest]:
                    continue
                if best is None or saving>best[0]:
                    best = (saving,dest,expanded,expanded_cost)
            if best is None:
                continue
            saving,dest,expanded,expanded_cost=best
            windows[source],windows[dest]=retained,expanded
            delta_src = remainder - result[source]
            delta_dst = expanded_cost - result[dest]
            slice_cost[source_slice] += delta_src
            slice_cost[slice_by_window[dest]] += delta_dst
            update_slice_load(affected, ledger, source, dest, delta_src, delta_dst)
            for indices, loads, masked in family_bands:
                update_slice_load(
                    indices, loads, source, dest, delta_src // limit + masked, delta_dst // limit - masked)
            result[source],result[dest]=remainder,expanded_cost
            for root in family:
                root_window[root]=dest
            changed = True
    assert all(windows)
    assert sorted(root for window in windows for root in window)==list(range(len(plan["roots"])))
    assert max(slice_cost)<=initial_peak_slice
    peak_after=max(live_words(window,targets,cache,deps,widths) for window in windows)
    assert peak_after<=max_live
    assert all(current <= bound for _, _, bound, current in ledger)
    assert all(current <= bound for _, _, loads in band_limits for _, _, bound, current in loads)
    return windows if changed else None


def rebuild_windows(tables, root_groups):
    """Recreate local slots from recursive CG signatures without changing roots."""
    entries = {name: values for _, name, values in tables}
    old_nodes = entries["CG_NODES"]
    old_roots = entries["CG_ROOTS"]
    keys = {}
    for begin, end, first, last in entries["CG_GROUPS"]:
        scoped = prefix_keys(old_nodes[begin:end])
        for index in range(first, last):
            slot = old_roots[index][0]
            if slot >= 0:
                keys[index] = scoped[slot]

    groups, nodes, roots = [], [], []
    for root_ids in root_groups:
        slots = {}
        first_node, first_root = len(nodes), len(roots)
        output_slot = 0

        def install(key):
            nonlocal output_slot
            if isinstance(key, int):
                return ~key
            if key not in slots:
                left, right, width, row = key
                parent = install(left)
                slots[key] = output_slot
                nodes.append((output_slot, parent, right, width, row))
                output_slot += width
            return slots[key]

        for index in root_ids:
            slot, *parameters = old_roots[index]
            new_slot = install(keys[index]) if slot >= 0 else slot
            roots.append((new_slot, *parameters))
        groups.append((first_node, len(nodes), first_root, len(roots)))
    assert len(roots) == len(old_roots)
    replacement = {"CG_GROUPS": groups, "CG_NODES": nodes, "CG_ROOTS": roots}
    return tuple((kind, name, replacement.get(name, values)) for kind, name, values in tables)


def reuse_forward_families(tables, pairs, cache, work, boundaries, terms_per_slice, balanced_cuts):
    """Share repeated CG values without increasing an original slice row's peak cost."""
    entries = {name: values for _, name, values in tables}
    snapshot = dict(groups=entries["CG_GROUPS"], nodes=entries["CG_NODES"],
                    roots=entries["CG_ROOTS"], rows=entries["CG_ROWS"],
                    pairs={key: {"width": pair.block["shape"][0], "work": len(pair.block["coefficients"])}
                           for key, pair in pairs.items()})
    native_rows, slice_by_window = [], []
    next_slice = 0
    for low, high in zip(boundaries, boundaries[1:]):
        local = work[low:high]
        target = max(1, (sum(local) + terms_per_slice - 1) // terms_per_slice)
        maximum = min(128, 5 * target, len(local))
        cuts = balanced_cuts(local, maximum)
        for count in range(1, maximum + 1):
            begin = (count - 1) * (maximum + 1)
            ends = cuts[begin:begin + count + 1]
            spans = tuple((low + first, low + last) for first, last in zip(ends, ends[1:]))
            native_rows.append(spans)
        for first, last in spans:
            slice_by_window.extend([next_slice] * (last - first))
            next_slice += 1
    root_groups = move_families(snapshot, cache[0] | cache[1], slice_by_window, native_rows)
    return tables if root_groups is None else rebuild_windows(tables, root_groups)
