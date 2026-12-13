"""Plan and emit CUDA contractions over bounded CG groups."""

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import cache
from heapq import heappop, heappush
from itertools import accumulate
from string import Template

from ..couplings import (
    balanced_associations, cache_first_couplings, compact_right_pairs, orient_pair_families,
    reuse_primitive_prefixes, select_bases, select_private_bases, select_reassociated_pair_basis,
)
from .cg_emit import (
    ATTRIBUTE_SPAN, ENTER, FIRST_PAIR_ADJOINT_SLOTS, LEAVE, PREPARE_VALUES, SCAN_ATTRIBUTE_SPAN, group_kernels,
    projection_constant_bytes, rewrite_retained_operands, segmented_input_order,
    shard_projected_backward, share_reverse_attribute_state,
    specialize_attribute_output, specialize_initialization,
    specialize_launch, topological_lifetimes, use_contiguous_weight_rows, value_projection_kernel,
    weight_projection_kernel,
)
from .utils import (
    CUDA_COMPONENT, DEFAULT_BLOCK_SHARED_BYTES, HOT_PAIR_MIN_SLICES, PACK_FEATURES, PROJECTED_GRID_MIN_SLICES,
    REVERSE_STATIC_WORK_LIMIT, SHARED_RESERVE, array, cg_block_rows,
    cg_left_spine, component_layout, cuda_sm_query, cuda_store,
    opt_in_contract_shared_memory, segmented_workspace_planes, shared_memory_budget,
)


def shared_windows(required, edge_counts, component_counts, capacity, affinity=None, *, root_capacity=64,
                   channel_support=None, fill=False):
    affinity = affinity or {}
    channel_support = channel_support or dict.fromkeys(required, 1)
    consumers = defaultdict(set)
    by_support = defaultdict(set)
    for basis, dependencies in required.items():
        by_support[channel_support[basis]].add(basis)
        for node in dependencies:
            consumers[node].add(basis)

    families = defaultdict(set)
    for basis, weights in affinity.items():
        for key in weights:
            families[key].add(basis)

    total_edges = {basis: sum(edge_counts[i] for i in dependencies)
                   for basis, dependencies in required.items()}
    total_width = {basis: sum(component_counts[i] for i in dependencies)
                   for basis, dependencies in required.items()}
    order = sorted(required, key=lambda basis: (-total_edges[basis] * channel_support[basis], basis))
    remaining = set(required)
    windows = []
    for first in order:
        if first not in remaining:
            continue
        bases, nodes = [first], set(required[first])
        width, edges, support = total_width[first], total_edges[first], channel_support[first]
        if width > capacity:
            return None
        remaining.remove(first)
        by_support[support].remove(first)
        saved_edges, saved_width, reuse = defaultdict(int), defaultdict(int), {}
        matched, queue = set(), []

        def priority(basis):
            active = channel_support[basis]
            extra = total_edges[basis] - saved_edges[basis]
            separate = (edges + 16) * support + (total_edges[basis] + 16) * active
            joined = (edges + extra + 16) * max(support, active)
            return joined - separate - reuse.get(basis, 0) * active, extra, basis

        def fits(basis):
            return width + total_width[basis] - saved_width[basis] <= capacity

        def push(affected):
            for basis in affected:
                if fits(basis):
                    entry = priority(basis)
                    if entry[0] < 0:
                        heappush(queue, entry)

        def update(added, weights):
            affected = set()
            for node in added:
                for basis in consumers[node] & remaining:
                    saved_edges[basis] += edge_counts[node]
                    saved_width[basis] += component_counts[node]
                    affected.add(basis)
            for key in weights:
                if key in matched:
                    continue
                matched.add(key)
                for basis in families[key] & remaining:
                    bonus = affinity[basis][key]
                    reuse[basis] = max(reuse.get(basis, bonus), bonus)
                    affected.add(basis)
            push(affected)

        update(nodes, affinity.get(first, ()))
        while len(bases) < root_capacity:
            while queue:
                entry = heappop(queue)
                basis = entry[-1]
                if basis not in remaining or not fits(basis):
                    continue
                updated = priority(basis)
                if entry == updated:
                    break
                if updated[0] < 0:
                    heappush(queue, updated)
            else:
                # Independent roots of the same support use the same active channels.
                if not fill:
                    break
                basis = next((candidate for candidate in sorted(by_support[support],
                              key=lambda b: (-total_edges[b], b)) if fits(candidate)), None)
                if basis is None:
                    break
            added = required[basis] - nodes
            width += total_width[basis] - saved_width[basis]
            edges += total_edges[basis] - saved_edges[basis]
            bases.append(basis)
            remaining.remove(basis)
            by_support[channel_support[basis]].remove(basis)
            nodes.update(added)
            old_support = support
            support = max(support, channel_support[basis])
            update(added, affinity.get(basis, ()))
            if old_support != support:
                queue.clear()
                push((set(saved_edges) | set(reuse)) & remaining)
        windows.append((bases, sorted(nodes)))
    return windows


def window_dependencies(nodes, roots, pairs):
    chains = {basis: [index for index in cg_left_spine(nodes, root["node_id"])
                      if nodes[index]["kind"] != "input"] for basis, root in roots.items()}

    def pair_dependencies(basis, chain):
        left = nodes[chain[-1]]["left_id"] if chain else roots[basis]["node_id"]
        inputs = [left, *(nodes[index]["right_id"] for index in chain)]
        return {i for i in inputs if nodes[i]["input_start"] in pairs}

    local_pairs = {basis: pair_dependencies(basis, chain) for basis, chain in chains.items()} if pairs else {}
    return chains, local_pairs


def widest_window_path(nodes, chains, local_pairs):
    return max(sum(nodes[i]["irrep_dim"] for i in set(chain).union(local_pairs.get(basis, ())))
               for basis, chain in chains.items())


def make_plan(meta, basis_paths, offsets, limits, max_components, *, pairs=None, depth_first=True, terminal_affinity=False,
              root_capacity=64, fit_longest_path=False, single_scope=False, output_scopes=False,
              pack_families=False, channel_scopes=False, support_tile=1, scope_work_limit=0,
              dependencies=None, weighted_support=False):
    graph = meta["cg_dag"]
    nodes = graph["nodes"]
    blocks = graph["local_cg"]
    roots = {root["selected_basis_id"]: root for root in graph["roots"]}
    chains, local_pairs = dependencies if dependencies is not None else window_dependencies(nodes, roots, pairs)

    def width(node):
        return nodes[node]["irrep_dim"]

    if fit_longest_path:
        # A group's dependency count guides reuse. The recursive emitter only
        # holds the live subtree in registers.
        max_components = max(max_components, widest_window_path(nodes, chains, local_pairs))

    families = defaultdict(list)
    for basis in basis_paths:
        chain = tuple(reversed(chains[basis]))
        # Neighbors in this order keep the longest common CG prefix.
        families[chain[:1]].append((chain, basis))
    if single_scope:
        scoped = defaultdict(list)
        for neighbors in families.values():
            for chain, basis in neighbors:
                out = roots[basis]["output_component_offset"] if output_scopes else 0
                support = limits[basis] if channel_scopes else 0
                scoped[support, out].append((chain, basis))
        families = dict(sorted(scoped.items()))
    plans = []
    for paths in families.values():
        bases, selected, size = [], set(), 0
        for _, basis in sorted(paths):
            needed = set(chains[basis]).union(local_pairs.get(basis, ()))
            added = needed - selected
            extra = sum(map(width, added))
            if bases and size + extra > max_components:
                plans.append((bases, sorted(selected)))
                bases, selected, size = [], set(), 0
                added = needed
                extra = sum(map(width, added))
            if extra > max_components:
                return None
            bases.append(basis)
            selected.update(added)
            size += extra
        if bases:
            plans.append((bases, sorted(selected)))

    aligned_channels = False
    if pairs or pack_families:

        edge_counts, component_counts = {}, {}
        required = {basis: set(chains[basis]).union(local_pairs.get(basis, ())) for basis in roots}
        for index in set().union(*required.values()):
            node = nodes[index]
            block = pairs[node["input_start"]].block if node["kind"] == "input" else blocks[node["cg_id"]]
            edge_counts[index] = len(block["coefficients"])
            component_counts[index] = width(index)
        affinity = {}
        for basis, root in (roots.items() if terminal_affinity else ()):
            node = nodes[root["node_id"]]
            if node["kind"] == "input":
                continue
            cg = node["cg_id"]
            left, right = node["left_id"], node["right_id"]
            common = (cg, limits[basis], root["output_component_offset"])
            work = len(blocks[cg]["coefficients"])
            affinity[basis] = {
                ("left", left, *common): max(0, work - width(right)),
                ("right", right, *common): max(0, work - width(left)),
            }
        shared = shared_windows(required, edge_counts, component_counts, max_components, affinity,
                                root_capacity=root_capacity)
        plan_cost = lambda items: sum(sum(edge_counts[i] for i in selected) + 16 for _, selected in items)
        if pairs and weighted_support:
            # Price all active channels, including the wider root that activates a window.
            def plan_cost(items):
                return sum((sum(edge_counts[i] for i in selected) + 16)
                           * max(limits[b] for b in bases) for bases, selected in items)

            weighted = shared_windows(required, edge_counts, component_counts, max_components, affinity,
                                      root_capacity=root_capacity, channel_support=limits, fill=True)
            if weighted and plan_cost(weighted) < min(plan_cost(plans), plan_cost(shared) if shared else float("inf")):
                shared = weighted
        if shared and plan_cost(shared) < plan_cost(plans):
            plans = shared

        def emitted_work(items):
            return sum(len(bases) + sum(edge_counts[i] for i in selected) for bases, selected in items)

        mixed_support = len({limits[basis] for basis in required}) > 1
        if mixed_support and (not depth_first or support_tile > 1 and emitted_work(plans) < scope_work_limit):
            by_limit = defaultdict(dict)
            for basis, dependencies in required.items():
                by_limit[limits[basis]][basis] = dependencies
            aligned = []
            for subset in by_limit.values():
                scopes = shared_windows(subset, edge_counts, component_counts, max_components, affinity,
                                        root_capacity=root_capacity)
                if scopes is None:
                    break
                aligned.extend(scopes)
            else:
                def channel_work(items):
                    return sum(((max(limits[basis] for basis in bases) + support_tile - 1) // support_tile)
                               * (sum(edge_counts[node] for node in dependencies) + 16)
                               for bases, dependencies in items)

                fits = (emitted_work(aligned) < scope_work_limit if depth_first
                        else len(aligned) <= len(plans) or (fit_longest_path and support_tile > 1))
                if fits and channel_work(aligned) < channel_work(plans):
                    plans, aligned_channels = aligned, True

    groups, couplings, paths = [], [], []
    cg_rows, cg_edges, block_rows = [], [], {}
    costs, group_limits = [], []
    count = 0
    for bases, selected in plans:
        first_node, first_path = len(couplings), len(paths)
        starts, position, work = {}, 0, 0

        def value_at(index):
            node = nodes[index]
            return ~node["input_start"] if node["kind"] == "input" else starts[index]

        paired = set().union(*(local_pairs.get(basis, ()) for basis in bases))
        work += sum(len(pairs[nodes[index]["input_start"]].block["coefficients"]) for index in paired)
        if depth_first and (pairs or single_scope):
            order = dict.fromkeys(node for basis in bases for node in reversed(chains[basis]))
        elif pairs:
            order = sorted(set(selected) - paired)
        else:
            order = sorted(selected, key=lambda i: (nodes[i]["degree"], i))
        for index in order:
            node = nodes[index]
            block = blocks[node["cg_id"]]
            row = cg_block_rows(node["cg_id"], block, block_rows, cg_rows, cg_edges)
            work += len(block["coefficients"])
            starts[index] = position
            couplings.append((position, value_at(node["left_id"]), nodes[node["right_id"]]["input_start"],
                              width(index), row))
            position += width(index)
        for basis in bases:
            root = roots[basis]
            paths.append((value_at(root["node_id"]), offsets[basis], limits[basis],
                          root["output_component_offset"], width(root["node_id"])))
        groups.append((first_node, len(couplings), first_path, len(paths)))
        group_limits.append(max(limits[basis] for basis in bases))
        costs.append(max(1, work + len(bases)))
        count = max(count, position + sum(map(width, paired)))

    arrays = (
        ("Group", "CG_GROUPS", groups), ("Coupling", "CG_NODES", couplings),
        ("Root", "CG_ROOTS", paths), ("int", "CG_ROWS", cg_rows), ("Edge", "CG_EDGES", cg_edges),
    )
    return costs, group_limits, count, arrays, aligned_channels


NAMESPACE = "symmetric_double_segmented"
WEIGHT_MIX = "// Mix weights across active attributes."
# The wide attribute lowering replaces the mixing code after this boundary.
PROJECTION_END = "// End partition weight projection.\n"
ARGS = """const float* x, const float* w, const float* attrs, const float* go,
    const float* rx, const float* rw, const float* ra,
    float* sx, float* sw, float* sa, float* sg, int64_t nodes, cudaStream_t stream"""
LAUNCH = """
    const Index tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
    const Index tasks = tiles * CHANNEL_TILES;
    const bool multiple_waves = 3 * tasks >= resident_ctas && 2 * tasks <= 3 * Index(resident_ctas);
    const int slices = multiple_waves ? MAX_SLICES
        : std::min<Index>(std::min(4, MAX_SLICES),
                          std::max<Index>(WORK_SLICES, 4 * Index(resident_ctas) / tasks));
    contract<<<dim3(tiles, CHANNEL_TILES, slices), THREADS, SHARED_BYTES, stream>>>(
        x, w, attrs, go, rx, rw, ra, sx, sw, sa, sg, nodes);
"""
BACKWARD_LAUNCH = """
    const Index tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
    const Index tasks = tiles * CHANNEL_TILES;
    const int work_windows = std::max(4, (WORK_SLICES + 1) / 2);
    const int wave_slices = int(std::ceil(work_windows * std::sqrt(double(resident_ctas) / tasks)));
    const int slices = std::clamp(wave_slices, 1, MAX_SLICES);
    contract<<<dim3(tiles, CHANNEL_TILES, slices), THREADS, SHARED_BYTES, stream>>>(
        x, w, attrs, go, rx, rw, ra, sx, sw, sa, sg, nodes);
"""
WINDOW_WORK = """    const int window_work = std::max(1, WORK_SLICES / 2);
    const double occupancy = std::sqrt(double(resident_ctas) / tasks);
    const double full_slices = std::max(16, window_work) * occupancy;
    const double active_slices = std::max(WINDOW_FLOOR, window_work) * occupancy;
    const int wave_slices = int(std::ceil(std::min(full_slices, std::max(double(window_work), active_slices))));
"""


def contraction_initializer(processors, *, cache_local=False, prefer_l1=False, carveout="cudaSharedmemCarveoutMaxShared"):
    local_attributes = ""
    if cache_local:
        # Private forward scopes can offer their unused shared capacity to L1.
        local_attributes = """
    cudaFuncAttributes attributes{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, contract));"""
        free_shared = "SHARED_BYTES == 0 || " if prefer_l1 else ""
        carveout = (f"({free_shared}attributes.localSizeBytes > sizeof(uint4) "
                    "? cudaSharedmemCarveoutMaxL1 : cudaSharedmemCarveoutMaxShared)")
    return local_attributes + f"""
    C10_CUDA_CHECK(cudaFuncSetAttribute(contract, cudaFuncAttributePreferredSharedMemoryCarveout,
                                       {carveout}));
""" + cuda_sm_query(processors, "blocks") + f"""
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, contract, THREADS, SHARED_BYTES));
    resident_ctas = std::max(1, blocks) * {processors};
"""


INIT = contraction_initializer("processors")
BINDING = """
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace symmetric_double_segmented;
    $init_functions
    m.def("run", &run);
}
"""
LOOP_BEGIN = "        contract<<<dim3(tiles, CHANNEL_TILES, slices), THREADS, SHARED_BYTES, stream>>>("
PACK_INPUTS = "__global__ void pack_features("
PARTITION_STREAMS = """
            const auto device = stream.device_index();
            constexpr size_t stream_count = std::min<size_t>(launches.size(), STREAM_LIMIT);
            std::array streams{stream, stream, stream};
            for (size_t i = 1; i < stream_count; ++i)
                streams[i] = c10::cuda::getStreamFromPool(false, device);
            c10::cuda::CUDAEvent ready;
            std::array<c10::cuda::CUDAEvent, stream_count - 1> done;
            ready.record(stream);
            for (size_t i = 1; i < stream_count; ++i)
                ready.block(streams[i]);
            for (size_t i = 0; i < launches.size(); ++i)
                launch(launches[i], streams[i % stream_count].stream());
            for (size_t i = 1; i < stream_count; ++i) {
                done[i - 1].record(streams[i]);
                done[i - 1].block(stream);
            }
"""


TERMINAL_ROWS = """
int choose_terminal_rows(int64_t nodes) {
    const Index tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
    const Index tasks = tiles * CHANNEL_TILES;
    if (tasks > resident_ctas || tasks + CHANNEL_TILES <= resident_ctas) return 0;
    const int live = nodes - (tiles - 1) * NODE_TILE;
    return std::max(0, live - (NODE_TILE - 32 / CHANNEL_TILE));
}
"""

TERMINAL_LAUNCH = """
            auto tail_streams = streams;
            std::array<c10::cuda::CUDAEvent, stream_count> tail_done;
            if (terminal_rows) {
                const auto offset = [leading_rows](auto* ptr, Index stride) {
                    return ptr ? ptr + leading_rows * stride : nullptr;
                };
                auto* tail_weights = contraction_sw
                    ? contraction_sw + gradient_shards * BASIS_WEIGHT_SIZE : nullptr;
                for (size_t i = 0; i < stream_count; ++i) {
                    tail_streams[i] = c10::cuda::getStreamFromPool(false, device);
                    ready.block(tail_streams[i]);
                }
                for (size_t i = 0; i < launches.size(); ++i)
                    launches[i](
                        offset(x.data_ptr<Element>(), INPUT_SIZE), contraction_weights,
                        offset(attrs.data_ptr<Element>(), NUM_ELEMENTS),
                        offset(grad_out.data_ptr<Element>(), OUTPUT_SIZE),
                        offset(rx_ptr, INPUT_SIZE), contraction_rw, offset(ra_ptr, NUM_ELEMENTS),
                        offset(need_x ? sx.data_ptr<Element>() : nullptr, INPUT_SIZE), tail_weights,
                        offset(need_attrs ? sa.data_ptr<Element>() : nullptr, NUM_ELEMENTS),
                        offset(need_grad_out ? sg.data_ptr<Element>() : nullptr, OUTPUT_SIZE),
                        terminal_rows, gradient_shards, tail_streams[i % stream_count].stream());
                for (size_t i = 0; i < stream_count; ++i)
                    tail_done[i].record(tail_streams[i]);
            }
"""


def partition_launch(calls, params, *, staged_weights=False, stream_limit=3):
    functions = ", ".join(f"&{call}" for call in calls)
    streams = PARTITION_STREAMS.replace("STREAM_LIMIT", str(stream_limit)).rstrip()
    concurrent = "at::cuda::getCurrentDeviceProperties()->concurrentKernels"
    if staged_weights:
        params = params.replace("nodes, gradient_shards", "leading_rows, gradient_shards", 1)
        streams = streams.replace("            ready.record(stream);\n",
                                  "            ready.record(stream);\n" + TERMINAL_LAUNCH, 1)
        streams += """
            if (terminal_rows)
                for (auto& event : tail_done)
                    event.block(stream);"""
        concurrent = "concurrent_kernels"
    return f"""        const auto launches = std::array{{{functions}}};
        const auto launch = [&](auto kernel, cudaStream_t execution) {{
            kernel({params}, execution);
        }};
        if ({concurrent}) {{
{streams}
        }} else {{
            for (auto kernel : launches)
                launch(kernel, stream);
        }}
"""


def pack_bounds(source):
    begin = source.index(PACK_INPUTS)
    return begin, source.index("\n}\n", begin) + 3


def supported_backward_launch(layout):
    if layout is None:
        return BACKWARD_LAUNCH
    tiles, active_tiles = layout
    return BACKWARD_LAUNCH.replace(
        "    const int slices = std::clamp(wave_slices, 1, MAX_SLICES);",
        f"""    constexpr int active_tiles[] = {{{", ".join(map(str, active_tiles))}}};
    const int slice_limit = std::clamp(wave_slices, 1, MAX_SLICES);
    int slices = 1;
    while (slices < slice_limit && tiles * active_tiles[slices - 1] < 4 * Index(resident_ctas))
        ++slices;""", 1,
    ).replace("dim3(tiles, CHANNEL_TILES, slices)", f"dim3(tiles, {tiles}, slices)", 1)


def compact_attribute_launch(code, *, value_kernel="contract<false>"):
    occupancy = "    const int available_ctas = with_attributes ? resident_ctas_attrs : resident_ctas;"
    code = code.replace(
        occupancy, occupancy + "\n    const int dynamic_shared = with_attributes ? SHARED_BYTES : VALUE_SHARED_BYTES;", 1)
    code = code.replace(f"{value_kernel}, THREADS, SHARED_BYTES));",
                        f"{value_kernel}, THREADS, VALUE_SHARED_BYTES));", 1)
    return re.sub(r"THREADS, SHARED_BYTES, (execution|stream)", r"THREADS, dynamic_shared, \1", code, count=1)


def split_cg(pieces, *, projection=False, stage="double_backward", attribute_variants=False,
             min_grid_waves=0, register_costs=None, max_rows=None, staged_weights=False,
             default_shared=DEFAULT_BLOCK_SHARED_BYTES,
             window_floors=None, first_launches=None, element_type="float"):
    declarations, calls, initializers, result = [], [], [], []
    packed_inputs = "pack_features<<<" in pieces[0]
    shorter = min(range(len(register_costs)), key=register_costs.__getitem__) if register_costs else None
    arguments = ARGS.replace("float", element_type)
    if staged_weights:
        arguments = arguments.replace("cudaStream_t stream", "int gradient_shards, cudaStream_t stream")
    for i, source in enumerate(pieces):
        space = f"{NAMESPACE}_{i}"
        launch = f"launch_{i}"
        init = f"init_{i}"
        definitions = source[:source.index("pybind11::tuple run(")]
        if packed_inputs:
            begin, end = pack_bounds(definitions)
            definitions = definitions[:begin] + definitions[end:]
        if projection:
            begin = definitions.index("constexpr int ORIGINAL_PATHS")
            end = definitions.index(PROJECTION_END, begin)
            definitions = definitions[:begin] + definitions[end + len(PROJECTION_END):]
        definitions = definitions.replace(f"namespace {NAMESPACE}", f"namespace {space}", 1)
        definitions = definitions.replace("    if (gridDim.z == 1) *target = value;\n    else if",
                                          "    if")
        if register_costs:
            from .double_backward import launch_register_partition

            launch_code = launch_register_partition(LAUNCH, shorter == i, staged_weights=staged_weights)
        elif stage == "backward":
            launch_code = supported_backward_launch(first_launches[i] if first_launches is not None else None)
        elif min_grid_waves:
            launch_code = LAUNCH
        else:
            floor, tiles = (16, None) if window_floors is None else window_floors[i]
            launch_code = BACKWARD_LAUNCH.replace("std::max(4,", "std::max(16,", 1)
            if floor < 16:
                begin = launch_code.index("    const int work_windows")
                end = launch_code.index("    const int slices", begin)
                launch_code = launch_code[:begin] + WINDOW_WORK.replace("WINDOW_FLOOR", str(floor)) + launch_code[end:]
            if tiles is not None:
                launch_code = launch_code.replace("dim3(tiles, CHANNEL_TILES, slices)", f"dim3(tiles, {tiles}, slices)")
            definitions = definitions.replace("#include <cstdint>", "#include <cstdint>\n#include <cmath>", 1)
        if min_grid_waves:
            launch_code = launch_code.replace("const int slices =", "const int base_slices =")
            launch_code = launch_code.replace("    contract<<<", f"""    // Keep static partitions busy even when a batch has few feature tiles.
    const int grid_slices = std::min<Index>(MAX_SLICES, ({min_grid_waves} * Index(resident_ctas) + tasks - 1) / tasks);
    const int slices = std::max(base_slices, grid_slices);
    contract<<<""", 1)
        if staged_weights:
            from .double_backward import layout_staged_partition

            definitions, launch_code = layout_staged_partition(definitions, launch_code)
        init_code = INIT
        compact_attributes = "constexpr int VALUE_SHARED_BYTES =" in definitions
        shared_entry = stage == "backward" and compact_attributes
        if attribute_variants or shared_entry:
            if shared_entry:
                definitions = definitions.replace("int resident_ctas = 0;",
                                                  "int resident_ctas = 0;\nint resident_ctas_attrs = 0;", 1)
            launch_code = specialize_launch(launch_code, "ra || sa", shared_entry=shared_entry)
            init_code = specialize_initialization(init_code, "processors", shared_entry=shared_entry)
            if compact_attributes:
                value_kernel = "contract" if shared_entry else "contract<false>"
                launch_code = compact_attribute_launch(launch_code, value_kernel=value_kernel)
                init_code = compact_attribute_launch(init_code, value_kernel=value_kernel)
        if int(re.search(r"^constexpr int SHARED_BYTES = (\d+);", source, re.MULTILINE)[1]) > default_shared:
            init_code = opt_in_contract_shared_memory(init_code)
        extra = f"void {launch}({arguments}) {{\n{launch_code}}}\nvoid {init}() {{\n{init_code}}}\n"
        declaration = f"void {launch}({arguments});\nvoid {init}();\n"
        if staged_weights and i == 0:
            extra += TERMINAL_ROWS
            declaration += "int choose_terminal_rows(int64_t nodes);\n"
        result.append(definitions + extra + "}\n")
        declarations.append(f"namespace {space} {{\n{declaration}}}\n")
        calls.append(f"{space}::{launch}")
        initializers.append(f"{space}::{init}();")
    source = pieces[0]
    weight_helpers = ""
    if projection:
        layout_constants = ("constexpr int CHANNELS =", "constexpr int NUM_ELEMENTS =")
        if staged_weights:
            layout_constants += ("constexpr int INPUT_SIZE =", "constexpr int OUTPUT_SIZE =")
        constants = [line for line in source.splitlines() if line.startswith(layout_constants)]
        begin = source.index("constexpr int ORIGINAL_PATHS")
        end = source.index(PROJECTION_END, begin)
        weight_helpers = "\n".join(constants) + "\n" + source[begin:end]
    input_helpers = ""
    if packed_inputs:
        input_constants = ("constexpr int INPUT_COMPONENTS =", "constexpr int INPUT_SIZE =")
        if not projection:
            input_constants += ("constexpr int CHANNELS =",)
        constants = [line for line in source.splitlines() if line.startswith(input_constants)]
        start = source.index("struct Component ")
        finish = source.index("};", source.index("const Component INPUT[]", start)) + 2
        begin, end = pack_bounds(source)
        input_helpers = "\n".join((*constants, source[start:finish], source[begin:end], ""))
    includes = source[:source.index(f"namespace {NAMESPACE}")]
    body = source[source.index("pybind11::tuple run("):source.index("PYBIND11_MODULE")]
    head, body = body.split("        const Index tiles = ", 1)
    body = head + "        const auto* rx_ptr" + body.split("        const auto* rx_ptr", 1)[1]
    begin = body.index(LOOP_BEGIN)
    end = body.index("            nodes);", begin) + len("            nodes);")
    params = body[begin + len(LOOP_BEGIN):end - 2]
    if staged_weights:
        params += ", gradient_shards"
        body = body.replace(
            "        auto basis_grad = need_weights ? at::empty({BASIS_WEIGHT_SIZE}",
            "        const bool concurrent_kernels = at::cuda::getCurrentDeviceProperties()->concurrentKernels;\n"
            f"        const int terminal_rows = concurrent_kernels ? {NAMESPACE}_0::choose_terminal_rows(nodes) : 0;\n"
            "        const Index leading_rows = nodes - terminal_rows;\n"
            "        const int gradient_shards = 2, total_shards = gradient_shards + bool(terminal_rows);\n"
            "        auto basis_grad = need_weights ? at::empty({total_shards * BASIS_WEIGHT_SIZE}",
            1,
        ).replace("contraction_sw, nullptr, 1);", "contraction_sw, nullptr, total_shards);", 1).replace(
            "sw.data_ptr<Element>(), nullptr, 1);", "sw.data_ptr<Element>(), nullptr, total_shards);", 1)
        begin = body.index(LOOP_BEGIN)
        end = body.index("            nodes);", begin) + len("            nodes);")
    # Many independent reverse ranges can share the same ready and done events.
    separate_streams = stage == "double_backward" or (stage == "backward" and len(calls) >= 8)
    if separate_streams and len(calls) > 1:
        includes += "#include <array>\n#include <c10/cuda/CUDAEvent.h>\n"
        launch = partition_launch(calls, params, staged_weights=staged_weights,
                                  stream_limit=2 if stage == "backward" else 3)
    else:
        launch = "\n".join(f"        {name}({params}, stream);" for name in calls)
    body = body[:begin] + launch + body[end:]
    binding = BINDING.replace("$init_functions", "\n    ".join(initializers))
    if max_rows is not None:
        from .double_backward import bounded_second_entry

        body = bounded_second_entry(body, max_rows)
        binding = binding.replace("&run);", "&run_bounded);")
    if stage == "backward":
        binding = binding.replace("&run);", "&run_backward);")
    host = (includes + "\n".join(declarations) + f"namespace {NAMESPACE} {{\n"
            f"using Element = {element_type};\nusing Index = int64_t;\n" + weight_helpers + input_helpers + body + binding)
    return host, *result


PAIR_DECLARATIONS = """
void launch_pair_pack(dim3 grid, cudaStream_t stream, const float* x, const float* rx,
                      const float* bx, float4* packed, int64_t atoms);
void launch_pair_transpose(dim3 grid, cudaStream_t stream, const float* x, const float* rx,
                           const float* bx, const float4* packed, float4* partial,
                           float* dx, float* drx, int64_t atoms);
"""

PAIR_LAUNCHERS = """
namespace symmetric_cg_third {
void launch_pair_pack(dim3 grid, cudaStream_t stream, const float* x, const float* rx,
                      const float* bx, float4* packed, int64_t atoms) {
    using namespace symmetric_cg_pair_preparation;
    pack_right_pairs<<<grid, PAIR_THREADS, 0, stream>>>(x, rx, bx, packed, atoms, 0);
}

void launch_pair_transpose(dim3 grid, cudaStream_t stream, const float* x, const float* rx,
                           const float* bx, const float4* packed, float4* partial,
                           float* dx, float* drx, int64_t atoms) {
    using namespace symmetric_cg_pair_preparation;
    differentiate_right_pairs<<<grid, PAIR_THREADS, 0, stream>>>(x, rx, bx, packed, partial, dx, drx, atoms, 0);
}
}
"""


def split_static_pairs(source):
    """Keep the compiler scope for raw pair preparation independent of the contraction."""
    begin = source.index("__device__ __noinline__ void pair_transpose_0(")
    end = source.index("template<int Warps, bool Raw>\n__device__ __forceinline__ void cache_prefix_operands(", begin)
    raw_begin = source.index("__global__ __launch_bounds__(PAIR_THREADS, 512 / PAIR_THREADS) void pack_right_pairs(")
    raw_end = source.index("\nint resident_ctas[", raw_begin)
    metadata_start = source.index("__device__ const Component INPUT[]")
    jet_start = source.index("struct Jet {", metadata_start)
    jet_end = source.index("struct JetPlane {", jet_start)
    raw_input = source.index("__device__ __forceinline__ Jet global_raw(", jet_end)
    code = source[jet_start:jet_end] + source[raw_input:end] + source[raw_begin:raw_end]
    names = set(re.findall(r"\b\w+\b", code))
    tables = source[metadata_start:jet_start]
    metadata = []
    for match in re.finditer(r"(?m)^(?:__device__ const|__constant__) \w+ (\w+)\[\] = \{", tables):
        if match[1] in names:
            metadata.append(tables[match.start():tables.index("};", match.end()) + 2])
    device = (source[:metadata_start] + "\n".join(metadata) + "\n" + code + "\n}\n").replace(
        "namespace symmetric_cg_third {", "namespace symmetric_cg_pair_preparation {", 1)
    main = source[:begin] + source[end:raw_begin] + PAIR_DECLARATIONS + source[raw_end:]
    main = main.replace(
        "pack_right_pairs<<<dim3(pair_blocks, STATIC_PAIR_GROUPS), PAIR_THREADS, 0, batch_stream>>>(xp, r_x, b_x, batch_values, count, 0);",
        "launch_pair_pack(dim3(pair_blocks, STATIC_PAIR_GROUPS), batch_stream, xp, r_x, b_x, batch_values, count);", 1)
    main = main.replace(
        "differentiate_right_pairs<<<dim3(pair_blocks, STATIC_PAIR_GROUPS), PAIR_THREADS, 0, batch_stream>>>(\n"
        "                            xp, r_x, b_x, batch_values, batch_partial, dxp, drxp, count, 0);",
        "launch_pair_transpose(dim3(pair_blocks, STATIC_PAIR_GROUPS), batch_stream,\n"
        "                                              xp, r_x, b_x, batch_values, batch_partial, dxp, drxp, count);", 1)
    return main, device + PAIR_LAUNCHERS


# Small expansions stay in the fused kernel. Bound the suffix work in one CTA
# even when the atom/channel grid already fills the device.
TERMS_PER_SLICE = 3072
FIRST_REVERSE_UNIT_WORK = 64 * 1024
FIRST_REVERSE_SPLIT_WORK = 100_000
FIRST_REVERSE_MAX_UNITS = 16
MAX_SLICES = 16
INDEX_HEADROOM = 2**31 - 1 - 2**24
CHANNEL_TILE = 8
TARGET_WARPS = 12


CUDA_SOURCE = Template(r"""
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
$zero_headers
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>$math_header

namespace symmetric_double_segmented {
using Element = float;
using Index = int64_t;
$constants

$component
$metadata
$packed_helpers
extern __shared__ Element workspace[];
struct Plane {
    int offset;
    __device__ __forceinline__ Element& operator[](int i) const {
        return workspace[offset + i * THREADS];
    }
};

$weight_projection

$projection_end// Mix weights across active attributes.
template<bool ReadOnly>
__device__ __forceinline__ Element read_mix_value(const Element* value, Index row = 0, int column = 0) {
    if constexpr (ReadOnly) return __ldg(value + row + column);
    return value[row + column];
}

template<bool ReadOnly = false>
__device__ __forceinline__ float2 mix_weights(
    const Element* weights, const Element* rw, const Element* attrs, const Element* ra,
    Index node, int path_channel, unsigned active
) {
    float2 mixed{0, 0};
    while (active) {
        const int element = __ffs(active) - 1;
        const Index index = Index(element) * WEIGHT_SIZE + path_channel;
        const Element value = read_mix_value<ReadOnly>(weights + index);
        const Element a = read_mix_value<ReadOnly>(attrs, node * NUM_ELEMENTS, element);
        mixed.x = fma(a, value, mixed.x);
        if (rw) mixed.y = fma(a, read_mix_value<ReadOnly>(rw + index), mixed.y);
        if (ra) mixed.y = fma(read_mix_value<ReadOnly>(ra, node * NUM_ELEMENTS, element), value, mixed.y);
        active &= active - 1;
    }
    return mixed;
}

__device__ __forceinline__ void path_gradients(
    const Element* weights, const Element* rw, const Element* attrs, const Element* ra,
    Element* sw, Plane attr_sum, bool need_attrs, Index node, int path_channel, bool valid,
    Element product, Element tangent
) {
    #pragma unroll
    for (int element = 0; element < NUM_ELEMENTS; ++element) {
        const Index index = Index(element) * WEIGHT_SIZE + path_channel;
        if (need_attrs && valid) {
            Element contribution = weights[index] * tangent;
            if (rw) contribution = fma(rw[index], product, contribution);
            attr_sum[element] += contribution;
        }
        if (sw) {
            const Index attribute = node * NUM_ELEMENTS + element;
            Element grad = valid ? attrs[attribute] * tangent : Element(0);
            if (valid && ra) grad = fma(ra[attribute], product, grad);
            #pragma unroll
            for (int offset = CHANNEL_TILE; offset < 32; offset *= 2)
                grad += __shfl_xor_sync(0xffffffffu, grad, offset);
            if (threadIdx.x % 32 < CHANNEL_TILE && grad != Element(0))
                atomicAdd(sw + index, grad);
        }
    }
}

struct SparseAttributes {
    bool enabled;
    bool leader;
    int element;
    unsigned peers;
    Element value;
};

__device__ __forceinline__ SparseAttributes sparse_attributes(
    const Element* attrs, const Element* ra, Element* sw,
    bool need_attrs, Index node, unsigned active, bool valid
) {
    constexpr unsigned warp = 0xffffffffu;
    const bool enabled = __all_sync(warp, sw && !need_attrs && !ra && !(active & (active - 1)));
    const int element = __ffs(active) - 1;
    const int lane = threadIdx.x % 32;
    const unsigned peers = __match_any_sync(warp, (element + 1) * CHANNEL_TILE + lane % CHANNEL_TILE);
    const bool leader = element >= 0 && lane == __ffs(peers) - 1;
    return {enabled, leader, element, peers, valid && active ? attrs[node * NUM_ELEMENTS + element] : Element(0)};
}

__device__ __forceinline__ float2 jet_weights(
    const Element* weights, const Element* rw, const Element* attrs, const Element* ra,
    SparseAttributes a, Index node, int address, unsigned active
) {
    if (!a.enabled)
        return mix_weights(weights, rw, attrs, ra, node, address, active);
    if (a.element < 0)
        return {0, 0};
    const Index i = Index(a.element) * WEIGHT_SIZE + address;
    return {a.value * read_mix_value<SECOND_BACKWARD>(weights + i),
            rw ? a.value * read_mix_value<SECOND_BACKWARD>(rw + i) : Element(0)};
}

__device__ __forceinline__ void jet_weight_gradient(
    const Element* weights, const Element* rw, const Element* attrs, const Element* ra,
    Element* sw, Plane attr_sum, bool need_attrs, SparseAttributes a, Index node,
    int address, bool valid, Element product, Element tangent
) {
    if (!a.enabled) {
        path_gradients(weights, rw, attrs, ra, sw, attr_sum, need_attrs, node, address,
                       valid, product, tangent);
        return;
    }
    const int lane = threadIdx.x % 32;
    const Element local = valid ? a.value * tangent : Element(0);
    Element total = local;
    #pragma unroll
    for (int step = CHANNEL_TILE; step < 32; step += CHANNEL_TILE) {
        const Element peer = __shfl_xor_sync(0xffffffffu, local, step);
        if ((a.peers >> (lane ^ step)) & 1u)
            total += peer;
    }
    if (a.leader && total != Element(0))
        atomicAdd(sw + Index(a.element) * WEIGHT_SIZE + address, total);
}

$groups

""" + cuda_store("target", "gridDim.z == 1", zero="Element(0)") + r"""

__global__ ${launch_bounds}void contract(
    const Element* x, const Element* weights, const Element* attrs, const Element* grad_out,
    const Element* rx, const Element* rw, const Element* ra,
    Element* sx, Element* sw, Element* sa, Element* sg, Index nodes
) {
    const int channel_begin = blockIdx.y * CHANNEL_TILE;
    const int channel_lane = threadIdx.x % CHANNEL_TILE;
    const int channel = channel_begin + channel_lane;
    const Index node = Index(blockIdx.x) * NODE_TILE + threadIdx.x / CHANNEL_TILE;
    const bool valid = node < nodes && channel < CHANNELS;
${workspace}    for (int i = 0; i < INPUT_COMPONENTS; ++i) {
${load_input}${initialize_input}    }
${initialize_adjoint}    for (int i = 0; i < OUTPUT_COMPONENTS; ++i) {
        const auto component = OUTPUT[i];
        const bool live = valid && component.contains(channel);
        const Index index = component.index(node, OUTPUT_SIZE, channel);
${initialize_output}    }
    unsigned active = 0;
    #pragma unroll
    for (int element = 0; element < NUM_ELEMENTS; ++element) {
        if ($write_attributes) attr_sum[element] = 0;
        const Index attr = node * NUM_ELEMENTS + element;
        if (valid && (attrs[attr] != Element(0) || (ra && ra[attr] != Element(0))))
            active |= 1u << element;
    }
    const int cut = (gridDim.z - 1) * (MAX_SLICES + 1) + blockIdx.z;
    if (__any_sync(0xffffffffu, $active)) {
        for (int group = CUTS[cut]; group < CUTS[cut + 1]; ++group) {
            if (channel_begin >= LIMITS[group]) continue;
            switch (group) {
$calls
            }
        }
    }
${store_input}${store_output}    if ($write_attributes) {
        #pragma unroll
        for (int element = 0; element < NUM_ELEMENTS; ++element) {
            Element grad = attr_sum[element];
            #pragma unroll
            for (int offset = CHANNEL_TILE / 2; offset; offset /= 2)
                grad += __shfl_down_sync(0xffffffffu, grad, offset, CHANNEL_TILE);
            if (channel_lane == 0 && node < nodes && grad != Element(0))
                atomicAdd(sa + node * NUM_ELEMENTS + element, grad);
        }
    }
}

int resident_ctas = 0;

pybind11::tuple run(
    at::Tensor x, at::Tensor weights, at::Tensor attrs, at::Tensor grad_out,
    c10::optional<at::Tensor> rx, c10::optional<at::Tensor> rw, c10::optional<at::Tensor> ra,
    bool need_x, bool need_weights, bool need_attrs, bool need_grad_out
) {
    c10::cuda::CUDAGuard guard(x.device());
    const Index nodes = x.size(0);
    at::Tensor sx, sw, sa, sg;
    if (need_x) sx = at::zeros_like(x);
    if (need_weights) sw = at::zeros_like(weights);
    if (need_attrs) sa = at::zeros_like(attrs);
    if (need_grad_out) sg = $allocate_output;
    if (nodes > 0 && (need_x || need_weights || need_attrs || need_grad_out)${reverse_guard}) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        const Index tiles = (nodes + NODE_TILE - 1) / NODE_TILE;
        const Index tasks = tiles * CHANNEL_TILES;
        // Use short CTA windows while the atom-channel grid still fits a few waves.
$wave_schedule
        const auto* rx_ptr = rx ? rx->data_ptr<Element>() : nullptr;
        const auto* rw_ptr = rw ? rw->data_ptr<Element>() : nullptr;
        const auto* ra_ptr = ra ? ra->data_ptr<Element>() : nullptr;
        const Element* contraction_weights = weights.data_ptr<Element>();
        const Element* contraction_rw = rw_ptr;
        Element* contraction_sw = need_weights ? sw.data_ptr<Element>() : nullptr;
$projection_prepare
${pack_input}        contract<<<dim3(tiles, CHANNEL_TILES, slices), THREADS, SHARED_BYTES, stream>>>(
            $input_pointer, contraction_weights, attrs.data_ptr<Element>(), $gradient_output,
            rx_ptr, contraction_rw, ra_ptr, need_x ? sx.data_ptr<Element>() : nullptr, contraction_sw,
            need_attrs ? sa.data_ptr<Element>() : nullptr, need_grad_out ? sg.data_ptr<Element>() : nullptr,
            nodes);
$projection_finalize
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return pybind11::make_tuple(need_x ? pybind11::cast(sx) : pybind11::none(),
                                need_weights ? pybind11::cast(sw) : pybind11::none(),
                                need_attrs ? pybind11::cast(sa) : pybind11::none(),
                                need_grad_out ? pybind11::cast(sg) : pybind11::none());
}

${entry_wrapper}} // namespace symmetric_double_segmented

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace symmetric_double_segmented;${initializer}    m.def("run", &$entry);
}
""")


STORE_INPUT = Template("""    if ($write_input) {
${adjoint_range}        for (int i = 0; i < $adjoint_count; ++i) {
            const auto component = $adjoint_component;
            if (component.contains(channel)) {
                const Index index = component.index(node, INPUT_SIZE, channel);
                store(sx + index, feature_sum[i]);
            }
        }
    }
""")

STORE_OUTPUT = """    if (valid && sg) {
        for (int i = 0; i < OUTPUT_COMPONENTS; ++i) {
            const auto component = OUTPUT[i];
            if (component.contains(channel)) {
                const Index index = component.index(node, OUTPUT_SIZE, channel);
                store(sg + index, output_sum[i]);
            }
        }
    }
"""

FORWARD_WRAPPER = """at::Tensor run_forward(
    at::Tensor x, at::Tensor weights, at::Tensor attrs
) {
$forward_run_body
}

"""

BACKWARD_WRAPPER = """pybind11::tuple run_backward(
    at::Tensor x, at::Tensor weights, at::Tensor attrs, at::Tensor grad_out,
    bool need_x, bool need_weights, bool need_attrs
) {
    auto grads = run(x, weights, attrs, grad_out, {}, {}, {}, need_x, need_weights, need_attrs, false);
    return pybind11::make_tuple(grads[0], grads[1], grads[2]);
}

"""

FORWARD_WAVES = """        // Balance repeated tile setup against the work left in each CTA.
        const int wave_slices = int(std::ceil(WORK_SLICES * std::sqrt(double(resident_ctas) / tasks)));
        const int slices = std::clamp(wave_slices, 1, MAX_SLICES);"""

REVERSE_WAVES = """        const Index wave_slices = 4 * Index(resident_ctas) / tasks;
        const int slices = std::min<Index>(MAX_SLICES, std::max<Index>(WORK_SLICES, wave_slices));"""

SECOND_WAVES = """        const int waves = 2 * std::clamp(WORK_SLICES, 2, 5);
        const Index wave_slices = waves * Index(resident_ctas) / tasks;
        const int slices = std::min<Index>(MAX_SLICES, std::max<Index>(WORK_SLICES, wave_slices));"""

ADAPTIVE_SECOND_WAVES = """        const Index wave_slices = Index(resident_ctas) / tasks;
        const int slices = std::min<Index>(MAX_SLICES, std::max<Index>(tasks >= resident_ctas / 2 ? (WORK_SLICES + 1) / 2 : WORK_SLICES, wave_slices));"""


LOAD_SEGMENTED_INPUT = Template("""        const auto component = INPUT[i];
        const bool live = valid && component.contains(channel);
        const Index index = component.index(node, INPUT_SIZE, channel);
        feature[i] = live ? $load : Element(0);
""")

LOAD_PACKED_INPUT = """        const int shared_slot = SHARED_INPUT_SLOT[i];
        if (shared_slot >= 0)
            feature[shared_slot] = valid ? x[(node * INPUT_COMPONENTS + i) * CHANNELS + channel] : Element(0);
"""

PACK_RETAINED_INPUT = """        const Index packed_size = nodes * (INPUT_COMPONENTS * Index(CHANNELS));
        const auto packed_inputs = at::empty({packed_size}, x.options());
        auto* packed_ptr = packed_inputs.data_ptr<Element>();
        pack_features<<<std::min<Index>((packed_size + 127) / 128, 65535), 128, 0, stream>>>(
            x.data_ptr<Element>(), packed_ptr, packed_size);
"""


def segmented_template(stage, wave_schedule, *, cache_local=False, cache_reads=False, compact_adjoints=False,
                       packed_slots=()):
    """Choose the workspace, loads, and binding before applying layout-specific edits."""
    forward = stage == "forward"
    first = stage == "backward"
    zero_headers = "#include <ATen/ops/zeros_like.h>"
    if forward:
        zero_headers = "#include <ATen/ops/zeros.h>\n" + zero_headers + "\n#include <cmath>"
    packed_helpers = ""
    if packed_slots:
        packed_helpers = (
            f"\nconstexpr int SHARED_INPUT_COMPONENTS = {sum(slot >= 0 for slot in packed_slots)};\n"
            "__device__ const int SHARED_INPUT_SLOT[] = {" + ", ".join(map(str, packed_slots)) + "};\n"
            + PACK_FEATURES
        )

    initialize_input = "" if compact_adjoints else "        feature_sum[i] = 0;\n"
    initialize_adjoint = ""
    adjoint_range, adjoint_count, adjoint_component = "", "INPUT_COMPONENTS", "INPUT[i]"
    if compact_adjoints:
        initialize_adjoint = ("    #pragma unroll\n"
                              "    for (int i = 0; i < ADJOINT_FIELDS; ++i) feature_sum[i] = 0;\n")
        adjoint_range = "        const auto range = ADJOINT_RANGES[CUTS[cut]];\n"
        adjoint_count, adjoint_component = "range.y", "ADJOINT_COMPONENTS[range.x + i]"
    initialize_output = "        output_gradient[i] = live ? grad_out[index] : Element(0);\n"
    if forward:
        # Keep the generated whitespace for existing JIT cache keys.
        initialize_input = initialize_output = "        \n"
    elif not first:
        initialize_input = "        direction[i] = live && rx ? rx[index] : Element(0);\n" + initialize_input
    if not first:
        initialize_output += "        output_sum[i] = 0;\n"

    entry, wrapper = "run", ""
    if forward:
        entry, wrapper = "run_forward", FORWARD_WRAPPER
    elif first:
        entry, wrapper = "run_backward", BACKWARD_WRAPPER
    load = "__ldcs(x + index)" if cache_reads else "x[index]"
    input_load = LOAD_PACKED_INPUT if packed_slots else LOAD_SEGMENTED_INPUT.substitute(load=load)
    return CUDA_SOURCE.safe_substitute(
        workspace=segmented_workspace_planes(stage, "ADJOINT_FIELDS" if compact_adjoints else "INPUT_COMPONENTS",
                                             packed_input=bool(packed_slots)),
        zero_headers=zero_headers,
        math_header="\n#include <cmath>" if first else "",
        load_input=input_load,
        initialize_input=initialize_input,
        initialize_adjoint=initialize_adjoint,
        initialize_output=initialize_output,
        store_input=STORE_INPUT.substitute(write_input="false" if forward else "valid && sx",
                                           adjoint_range=adjoint_range, adjoint_count=adjoint_count,
                                           adjoint_component=adjoint_component),
        store_output="" if first else STORE_OUTPUT,
        write_attributes="false" if forward else "sa",
        active="active != 0" if forward else "active != 0 || sa",
        allocate_output="at::zeros({nodes, OUTPUT_SIZE}, x.options())" if forward else "at::zeros_like(grad_out)",
        gradient_output="nullptr" if forward else "grad_out.data_ptr<Element>()",
        reverse_guard="" if forward or first else " && (rx || rw || ra)",
        wave_schedule=wave_schedule,
        packed_helpers=packed_helpers,
        pack_input=PACK_RETAINED_INPUT if packed_slots else "",
        input_pointer="packed_ptr" if packed_slots else "x.data_ptr<Element>()",
        initializer=contraction_initializer("multiprocessors", cache_local=cache_local, prefer_l1=cache_reads),
        entry=entry,
        entry_wrapper=wrapper,
    )


PROJECTION_PREPARE = """
        auto projected = at::empty({2, BASIS_WEIGHT_SIZE}, weights.options());
        auto basis_grad = need_weights ? at::empty({BASIS_WEIGHT_SIZE}, weights.options()) : at::Tensor();
        auto* projected_ptr = projected.data_ptr<Element>();
        contraction_weights = projected_ptr;
        contraction_rw = rw_ptr ? projected_ptr + BASIS_WEIGHT_SIZE : nullptr;
        contraction_sw = need_weights ? basis_grad.data_ptr<Element>() : nullptr;
        project_weights<<<std::min<Index>((BASIS_WEIGHT_SIZE + 127) / 128, 65535), 128, 0, stream>>>(
            weights.data_ptr<Element>(), rw_ptr, nullptr, projected_ptr, contraction_sw, nullptr, 1);
"""

PROJECTION_FINALIZE = """
        if (need_weights) {
            unproject_gradients<<<std::min<Index>((ORIGINAL_GRID_SIZE + 127) / 128, 65535), 128, 0, stream>>>(
                contraction_sw, nullptr, sw.data_ptr<Element>(), nullptr, 1);
        }
"""


def balanced_cuts(work, max_slices, *, refine=False, initial=()):
    prefix = [0]
    for cost in work:
        prefix.append(prefix[-1] + cost)

    def nearest(target, start, stop):
        right = min(stop - 1, bisect_left(prefix, target, start, stop))
        left = max(start, right - 1)
        return min((left, right), key=lambda position: abs(prefix[position] - target))

    cuts = [0] * ((len(initial) - 2) * (max_slices + 1)) if initial else []
    if initial:
        # Subdivide within each owner so its local adjoint indices stay valid.
        offsets = list(initial)
        for count in range(len(offsets) - 1, max_slices + 1):
            cuts.extend(offsets + [0] * (max_slices - count))
            if count < max_slices:
                start, end = max(((a, b) for a, b in zip(offsets, offsets[1:]) if b > a + 1),
                                 key=lambda interval: prefix[interval[1]] - prefix[interval[0]])
                split = nearest((prefix[start] + prefix[end]) / 2, start + 1, end)
                offsets.insert(bisect_left(offsets, split), split)
        return cuts
    for count in range(1, max_slices + 1):
        offsets = [0]
        for index in range(1, count):
            start, stop = offsets[-1] + 1, len(work) - count + index + 1
            offsets.append(nearest(index * prefix[-1] // count, start, stop))
        offsets.append(len(work))
        if refine:
            for index in range(1, count):
                left, right = offsets[index - 1], offsets[index + 1]
                offsets[index] = nearest((prefix[left] + prefix[right]) / 2, left + 1, right)
        cuts.extend(offsets)
        cuts.extend([0] * (max_slices - count))
    return cuts


def sparse_channel_windows(work, limits, channel_tile, channel_tiles, *, refine=False):
    """Estimate empty channel tiles at the slice count required by the CG work."""
    slices = min(len(work), (sum(work) + TERMS_PER_SLICE - 1) // TERMS_PER_SLICE)
    if slices < 2:
        return False
    cuts = balanced_cuts(work, slices, refine=refine)[-slices - 1:]
    active = sum((max(limits[first:last]) + channel_tile - 1) // channel_tile
                 for first, last in zip(cuts, cuts[1:]))
    return 2 * active <= slices * channel_tiles


def first_reverse_fields(meta, paired):
    return (2 * meta["input_dim"] + len(meta["output_offsets"]) + meta["num_elements"]
            + (FIRST_PAIR_ADJOINT_SLOTS if paired else 0))


def first_reverse_requires_compact_workspace(meta):
    """Check whether a complete feature tile and one angular jet fit at three resident blocks."""
    field_bytes = meta.get("warp_size", 32) * meta.get("element_size", 4)
    fields = first_reverse_fields(meta, paired=True) + 2 * max(meta["input_strides"], default=0)
    return fields * field_bytes > shared_memory_budget(meta, 3)


def first_reverse_partitions(work):
    if work < FIRST_REVERSE_SPLIT_WORK:
        return 0
    if work <= 2 * 64 * TERMS_PER_SLICE:
        return 2
    return min(FIRST_REVERSE_MAX_UNITS, (work + FIRST_REVERSE_UNIT_WORK - 1) // FIRST_REVERSE_UNIT_WORK)


def channel_tile_work(work, limits, channel_tile):
    return sum(size * ((limit + channel_tile - 1) // channel_tile)
               for size, limit in zip(work, limits, strict=True))


def reverse_window_pressure(plan, pairs, channel_tile):
    from .cg_emit import derivative_forest, schedule_pair_forest

    work, limits, _, tables, _ = plan
    data = {name: values for _, name, values in tables}
    nodes, roots = data["CG_NODES"], data["CG_ROOTS"]
    peak = weighted = 0
    for (nb, ne, rb, re), cost, limit in zip(data["CG_GROUPS"], work, limits, strict=True):
        heads, children, _ = derivative_forest(nodes[nb:ne], roots[rb:re])
        live = schedule_pair_forest(heads, children, pairs)
        peak = max(peak, live)
        weighted += live * cost * ((limit + channel_tile - 1) // channel_tile)
    return peak, weighted


def supported_launch_geometry(cuts, limits, channel_tile, channel_tiles, max_slices):
    group_tiles = [(limit + channel_tile - 1) // channel_tile for limit in limits]
    width = max(group_tiles, default=0)
    if not 0 < width < channel_tiles:
        return None
    active_tiles = []
    for count in range(1, max_slices + 1):
        start = (count - 1) * (max_slices + 1)
        row = cuts[start:start + count + 1]
        active_tiles.append(sum(max(group_tiles[a:b], default=0) for a, b in zip(row, row[1:])))
    return width, active_tiles


def wide_reverse_attributes(code):
    """Use the forward attribute span when a row exceeds one warp mask."""
    code = code.replace(WEIGHT_MIX, ATTRIBUTE_SPAN, 1)
    start = code.index("    unsigned active = 0;")
    stop = code.index("\n    }", start) + len("\n    }")
    scan = SCAN_ATTRIBUTE_SPAN.replace(
        "        const unsigned mask", """        const bool direction = ra && node < nodes && element < NUM_ELEMENTS
            && ra[node * NUM_ELEMENTS + element] != Element(0);
        const unsigned mask"""
    ).replace("attr != Element(0))", "attr != Element(0) || direction)")
    code = code[:start] + """    if (sa)
        for (int element = 0; element < NUM_ELEMENTS; ++element) attr_sum[element] = 0;
""" + scan.rstrip() + code[stop:]
    code = code.replace("unsigned active", "AttributeSpan active")
    start = code.index("    while (active) {")
    stop = code.index("\n    return mixed;", start)
    mix = code[start:stop].replace(
        "        const Element a = read_mix_value<ReadOnly>(attrs, node * NUM_ELEMENTS, element);\n", "", 1
    ).replace("        active &= active - 1;\n", "", 1).replace(
        "read_mix_value<ReadOnly>(ra, node * NUM_ELEMENTS, element)", "direction", 1
    )
    mix = mix.replace("""    while (active) {
        const int element = __ffs(active) - 1;
""", """    for (int element = max(0, active.first); element <= active.last; ++element) {
        const Index attribute = node * NUM_ELEMENTS + element;
        const Element a = read_mix_value<ReadOnly>(attrs + attribute);
        const Element direction = ra ? read_mix_value<ReadOnly>(ra + attribute) : Element(0);
        if (a == Element(0) && direction == Element(0)) continue;
""", 1)
    code = code[:start] + mix + code[stop:]
    code = (code.replace("!(active & (active - 1))", "active.first == active.last")
                .replace("__ffs(active) - 1", "active.first")
                .replace("valid && active ? attrs[node * NUM_ELEMENTS + element] : Element(0)",
                         "valid ? active.value : Element(0)")
                .replace("active != 0", "active.first >= 0")
                .replace("(active ||", "(active.first >= 0 ||"))
    if "mix_shared_weight_jet(" in code:
        # Staged weights use the same active span and keep the sparse-row load.
        code = re.sub(r"    if \(valid && active == \(0xffffffffu >> \(32 - NUM_ELEMENTS\)\)\) \{.*?\n    \}\n",
                      "", code, flags=re.S)
        code = re.sub(r"    if \(!ra && active == full\) \{.*?\n    \}\n", "", code, flags=re.S)
        code = (code.replace("    Element dense[NUM_ELEMENTS];\n", "")
                    .replace("peer_valid, {}};", "peer_valid};")
                    .replace("    constexpr unsigned full = 0xffffffffu >> (32 - NUM_ELEMENTS);\n", "")
                    .replace("        if (!active) return {0, 0};", "        if (active.first < 0) return {0, 0};")
                    .replace("""    for (int e = 0; e < NUM_ELEMENTS; ++e) {
        if (!(active & (1u << e))) continue;
        const float2 pair = row[e * CHANNEL_TILE];
        const Index attr = node * NUM_ELEMENTS + e;
        const Element scale = active == full ? a.dense[e] : attrs[attr];""", """    for (int e = max(0, active.first); e <= active.last; ++e) {
        const Index attr = node * NUM_ELEMENTS + e;
        const Element scale = attrs[attr];
        if (scale == Element(0) && (!ra || ra[attr] == Element(0))) continue;
        const float2 pair = row[e * CHANNEL_TILE];"""))
    # Attribute output and dense reductions remain valid, without duplicating their loop bodies.
    return re.sub(r"#pragma unroll\n(\s+for \(int \w+ = 0; \w+ < NUM_ELEMENTS;)", r"#pragma unroll 1\n\1", code)


def render_backward_range(calls, limits, channels):
    lines = ["        switch (first) {"]
    for i, (limit, call) in enumerate(zip(limits, calls.splitlines(), strict=True)):
        body = call.split(": ", 1)[1].removesuffix(" break;")
        condition = "" if limit == channels else f"if (channel_begin < {limit}) "
        lines.extend((f"        case {i}:", f"            {condition}{body}"))
        if i + 1 < len(limits):
            lines.extend((f"            if (last == {i + 1}) break;", "            [[fallthrough]];"))
    return "\n".join((*lines, "        }"))



def projected_wave_exceeds_cache(meta, basis_width, threads, channels, tile, element_size):
    cache = meta.get("l2_cache_bytes", 0)
    channel_tiles = (channels + tile - 1) // tile
    wave = 4 * meta.get("multiprocessor_count", 0)
    resident_rows = (wave + channel_tiles - 1) // channel_tiles * (threads // tile)
    return 0 < cache < 2 * basis_width * resident_rows * element_size


def compact_scope_tiles(limits, tile, tiles):
    owners = tuple((channel << 16) | scope for scope, limit in enumerate(limits)
                   for channel in range((limit + tile - 1) // tile))
    if len(limits) < 2 or len(owners) > 65535 or 4 * len(owners) > 3 * tiles * len(limits):
        return ()
    return owners


def staged_second_geometry(meta, basis_width):
    """Choose wide CTA staging when the jets fit shared memory and pressure is high."""
    threads, blocks = 5 * 32, 2
    channel_width = 16
    element_size = meta.get("element_size", 4)
    channels = meta["channels"]
    if projected_wave_exceeds_cache(meta, basis_width, 96, channels, channel_width, element_size):
        return None
    components = meta["input_dim"]
    auxiliary = 2 * len(meta["output_offsets"]) + meta["num_elements"]
    # Reserve room for the input jets and an aligned coalesced gradient tile.
    transpose_width = (max(meta["input_strides"]) + 3) // 4 * 4
    live_shared = (2 * components + auxiliary + transpose_width) * threads * element_size
    shared = shared_memory_budget(meta, blocks)
    if live_shared > shared:
        return None
    # Budget registers in groups of four warps to account for uneven residency.
    active_warps = threads // 32 * blocks
    warps_per_scheduler = (active_warps + 3) // 4
    available = meta.get("regs_per_multiprocessor", 64 * 1024) // (4 * 32 * warps_per_scheduler)
    if 3 * components + auxiliary + 32 <= available:
        return None
    return threads, blocks


def staged_weight_geometry(meta, tables, threads, tile, shared_width, resident_blocks=4):
    # Leave registers for the transient CG subtree after reserving projected jets.
    table = {name: values for _, name, values in tables}
    roots = table["CG_ROOTS"]
    paths = max((len({weight for _, weight, *_ in roots[begin:end]})
                 for _, _, begin, end in table["CG_GROUPS"]), default=0)
    weight_planes = (2 * meta["num_elements"] * tile * paths + threads - 1) // threads
    private = 3 * meta["input_dim"] - 2 * shared_width + weight_planes
    register_budget = min(255, meta.get("regs_per_multiprocessor", 64 * 1024) // (resident_blocks * threads))
    return 0 < weight_planes < 2 * shared_width and private + 32 <= register_budget


def plan_second_workspace(meta, definitions, work, coverage, threads, shared_bytes, shared_limit, *,
                          wide, dense_reload, long_scope, value_scope, value_budget, slices):
    from .double_backward import adjoint_work, partition_adjoints, second_reload_test

    inputs, attributes = meta["input_dim"], meta["num_elements"]
    value_fields = inputs + 2 * len(meta["output_offsets"])
    dense_fields = value_fields + attributes
    field_bytes = threads * meta.get("element_size", 4)
    register_blocks = meta.get("regs_per_multiprocessor", 64 * 1024) // (threads * 256)
    shared_per_sm = meta.get("shared_memory_per_multiprocessor", 96 * 1024)

    def resident(size):
        return shared_per_sm // (size + SHARED_RESERVE)

    def raw_capacity(budget, fields=dense_fields):
        return (budget // field_bytes - fields) // 2

    @cache
    def reload_test():
        return second_reload_test(definitions, inputs, work, coverage)

    storage = None
    if wide:
        limit = shared_memory_budget(meta, max(2, (TARGET_WARPS // 2) * 32 // threads))
        storage = min(shared_limit, limit) if limit // field_bytes >= dense_fields + inputs else shared_limit
    elif dense_reload:
        previous = inputs
        for blocks in range(resident(shared_bytes) + 1, register_blocks + 1):
            limit = shared_memory_budget(meta, blocks)
            extra = (storage or shared_bytes) - limit
            keep = raw_capacity(limit)
            if extra <= 0 or (extra > 16 * threads and not (
                long_scope and 0 < keep < previous and reload_test()(previous, keep, blocks - 1)
            )):
                break
            storage, previous = limit, keep
            if not long_scope:
                break
    attr_bytes = attributes * field_bytes
    if value_budget and "pair_workspace" not in definitions:
        ordinary = min(shared_bytes, storage or shared_bytes) - attr_bytes
        minimum = (3 * inputs + 4) // 5
        blocks = min(TARGET_WARPS * 32 // threads, register_blocks,
                     resident((value_fields + 2 * minimum) * field_bytes))
        if ordinary > 0 and blocks and 5 * blocks >= 6 * resident(ordinary):
            storage = min(storage or shared_limit, shared_memory_budget(meta, blocks) + attr_bytes)

    retained = inputs if storage is None else max(0, min(inputs, raw_capacity(storage)))
    if retained < inputs and value_scope:
        blocks = resident((value_fields + 2 * retained) * field_bytes)
        stop = min(register_blocks, blocks + 1) if threads > meta.get("warp_size", 32) else register_blocks
        choices = ((target, raw_capacity(shared_memory_budget(meta, target), value_fields))
                   for target in range(blocks + 1, stop + 1))
        retained = min((keep for target, keep in choices if 0 < keep < retained
                        and reload_test()(retained, keep, blocks, target - blocks)), default=retained)

    if slices <= 1:
        return retained, ()
    size = (dense_fields + 2 * retained) * field_bytes if retained < inputs else shared_bytes
    value_bytes = size - attr_bytes
    blocks = resident(value_bytes) + 1
    threads_limit = meta.get("max_threads_per_multiprocessor", 2048) // threads
    if blocks <= min(register_blocks, threads_limit):
        capacity = inputs + (shared_memory_budget(meta, blocks) - value_bytes) // field_bytes
        layout = None
        for keep in range(retained, 0, -1):
            width = capacity + 2 * (retained - keep)
            if not 0 < width < inputs:
                continue
            if layout is None:
                layout = adjoint_work(definitions, work, coverage)
            compact = partition_adjoints(*layout, width, slices)
            if compact:
                if keep == retained or reload_test()(retained, keep, blocks - 1):
                    return keep, compact
                break
    return retained, ()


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


def prepare_paired_basis(basis, meta, remap_roots):
    inputs, channels = meta["input_dim"], meta["channels"]
    graph, pairs = compact_right_pairs(basis.graph, basis.pairs, inputs)
    graph, pairs = cache_first_couplings(graph, pairs, inputs, channels, remap_roots=remap_roots)
    return basis._replace(graph=graph, pairs=pairs)


def prefer_cached_basis(meta, current, alternate):
    from .cg import contraction_work

    if len(alternate.weights) > len(current.weights):
        return current

    def price(basis):
        issued, staged, values = contraction_work(meta, basis[:5])
        projection = sum(basis.limits[i] * len(row) for i, row in enumerate(basis.weights))
        return issued + staged + projection, staged, values

    before, after = (price(basis) for basis in (current, alternate))
    return alternate if after[0] < before[0] and all(a <= b for a, b in zip(after[1:], before[1:])) else current


def make_segmented_source(preparation, *,
                          stage="double_backward", partition=None, allow_recoupling=True,
                          throughput=True, requested_threads=32, retain_features=True, prefix_intervals=False,
                          window_plan=None, forward_cache=None, cache_channels=0,
                          forward_source_limit=0, grouped_geometry=False, terminal_cohorts=False,
                          short_scope=False, short_backward=False, output_scopes=False,
                          partial_scopes=False, recouple_cubic=False, compact_tiles=False, balanced_scope=False,
                          value_projection=False, register_second=False, resident_second=False, staged_geometry=None,
                          pipeline_weights=False, choose_cohorts=False, plan_only=False, partition_launches=None):
    meta = preparation.meta
    element_size = meta.get("element_size", 4)
    words_per_element = element_size // 4
    forward = stage == "forward"
    wide_attributes = (meta["num_elements"] > 32 and forward and short_scope
                       and meta.get("use_reduced_cg", False))
    second = stage == "double_backward"
    wide_reverse = not forward and meta["num_elements"] > 32
    wide_first = stage == "backward" and first_reverse_requires_compact_workspace(meta)
    if meta["num_elements"] > 32 and not (wide_attributes or wide_reverse):
        return None
    large_first = (stage == "backward" and element_size == 4 and meta.get("use_reduced_cg")
                   and meta["num_paths"] * meta["input_dim"] > REVERSE_STATIC_WORK_LIMIT)
    basis_paths, weight_paths, limits = preparation.segmented_bases
    if not basis_paths:
        return None
    projection = len(weight_paths) != meta["num_paths"] or any(
        members != ((basis, 1.),) for basis, members in enumerate(weight_paths))
    compresses_weights = 2 * len(weight_paths) <= meta["num_paths"]
    projected_forward = forward and compresses_weights and not meta.get("use_reduced_cg", False)
    shared_per_sm = meta.get("shared_memory_per_multiprocessor", 96 * 1024)
    default_shared = meta.get("shared_memory_per_block", DEFAULT_BLOCK_SHARED_BYTES)
    attributes = meta["num_elements"]
    planes = 3 * meta["input_dim"] + 2 * len(meta["output_offsets"]) + attributes
    basis_width = len(weight_paths) * meta["channels"]
    channel_widths = (*meta["input_channels"], *meta["output_channels"])
    uniform_channels = all(width == meta["channels"] for width in channel_widths)
    if register_second:
        register_threads = 256 // words_per_element
        register_words = min(255, meta.get("regs_per_multiprocessor", 64 * 1024) // (2 * register_threads))
        table_words = 4 * (len(weight_paths) + meta["num_paths"] + sum(map(len, weight_paths)))
        regular_weights = all(width == meta["channels"] and offset == i * width
                              for i, (width, offset) in enumerate(zip(meta["path_channels"], meta["path_offsets"])))
        full_basis = all(limit == meta["channels"] for limit in limits.values())
        if not (second and projection and uniform_channels and regular_weights and full_basis and
                meta["channels"] % 32 == 0 and planes * words_per_element + 32 <= register_words and table_words < 8192):
            return None
    regular_first = (stage == "backward" and partition is None and recouple_cubic and uniform_channels
                     and not meta.get("use_reduced_cg", False))
    packed_candidate = (second and element_size == 4 and compresses_weights and projection
                        and not meta.get("use_reduced_cg", False)
                        and all(width % 16 == 0 for width in channel_widths))
    stage_projected = packed_candidate and uniform_channels and projected_wave_exceeds_cache(
        meta, basis_width, 96, meta["channels"], 16, element_size,
    )
    staged_threads, staged_residency = staged_geometry or (96, 4)
    if staged_geometry is not None:
        stage_projected = packed_candidate and uniform_channels
        if not stage_projected:
            return None
    if resident_second:
        # Retain the input directions and terminal adjoints over all weight windows.
        feature_tile = (planes - meta["input_dim"]) * 96 * element_size
        if not (packed_candidate and uniform_channels and
                planes * TARGET_WARPS * 32 * element_size > shared_per_sm and
                feature_tile + SHARED_RESERVE <= shared_per_sm // 4):
            return None
        stage_projected = True
    packed_reverse = packed_candidate and (4 * planes * 128 * element_size > 3 * shared_per_sm or stage_projected)
    if packed_reverse:
        packed_reverse = attributes * max(basis_width, meta["weight_numel"]) < INDEX_HEADROOM
    if short_scope and projection:
        return None
    channels = meta["channels"]
    channel_tile = 32 if regular_first else CHANNEL_TILE
    boundaries = (*channel_widths, channels)
    out_components = len(meta["output_offsets"])
    if stage == "forward":
        planes = meta["input_dim"] + out_components
        boundaries = (*limits.values(), *boundaries)
        channel_tile = next((width for width in (32, 16) if all(n % width == 0 for n in boundaries)),
                            CHANNEL_TILE)
    elif second:
        tile_sizes = (16,) if packed_reverse else (32, 16)
        if resident_second:
            tile_sizes = (8,)
        channel_tile = next((tile for tile in tile_sizes if all(width % tile == 0 for width in boundaries)),
                            CHANNEL_TILE)
    elif not regular_first:
        channel_tile = next((tile for tile in (32, 16) if all(width % tile == 0 for width in boundaries)),
                            CHANNEL_TILE)
    if compact_tiles and not balanced_scope and channel_tile < 16:
        # For large feature tiles, keep half-warp rows if padding is cheap.
        feature_budget = meta.get("regs_per_multiprocessor", 64 * 1024) // (32 * 32 * words_per_element)
        tiles = sum((width + 15) // 16 for width in boundaries)
        if planes > feature_budget and sum(boundaries) >= 15 * tiles:
            channel_tile = 16
    channel_tiles = (channels + channel_tile - 1) // channel_tile
    warp_attributes = short_scope and not wide_attributes and channel_tile == 32 and channels % channel_tile == 0
    if channel_tiles > 65535:
        return None
    offsets = tuple(basis * channels for basis in range(len(weight_paths))) if projection else meta["path_offsets"]
    prefix_slots = (16 if prefix_intervals else 8) if forward else 0
    if short_scope:
        prefix_slots = 0
    # Favor wider register windows when the input tile cannot sustain sixteen active warps.
    input_block_bytes = (meta["input_dim"] + prefix_slots) * requested_threads * element_size + SHARED_RESERVE
    wide_projected_scope = projected_forward and (
        meta.get("forward_register_windows", False)
        or 16 * 32 * input_block_bytes > requested_threads * shared_per_sm)
    adaptive_second = second and recouple_cubic
    shared_limit = shared_memory_budget(meta, 3)
    partial_second = adaptive_second and any(width < channels for width in boundaries)
    extend_second = adaptive_second and not partial_second and planes * 32 * element_size > shared_limit
    wide_second = partial_second or extend_second
    if wide_second:
        shared_limit = shared_memory_budget(meta, 2)
    cg_plan = None
    topology_cache = preparation.topologies
    topology_key = stage, throughput, allow_recoupling, terminal_cohorts, short_scope, recouple_cubic
    if topology_key in topology_cache:
        (cg_meta, basis_paths, weight_paths, offsets, limits, root_factors, pairs, projection,
         mixed_pair_windows, cohort_candidate) = (
            topology_cache[topology_key])
    else:
        pairs = None
        mixed_pair_windows = False
        cohort_candidate = False
        graph, root_factors = preparation.factored
        if not projection and allow_recoupling and not short_scope:
            minimum_degree = 3 if recouple_cubic else 4
            recoupled = preparation.recouple(
                limits, minimum_degree=minimum_degree,
                work_budget=85 if recouple_cubic else 80,
            )
            if recoupled is not None:
                alternative = None
                # Reserve space for one raw input tile and the widest angular
                # input when selecting additional compact derivative trees.
                wide_associations = throughput
                if second:
                    component_budget = (shared_limit // (32 * element_size) - planes) // 4
                    largest_input = max(node["irrep_dim"] for node in graph["nodes"]
                                        if node["kind"] == "input")
                    paired_prefixes = any(root["degree"] - len(root_factors[root["selected_basis_id"]][0]) >= 5
                                          for root in graph["roots"])
                    wide_associations = paired_prefixes and component_budget >= largest_input
                mixed_pair_windows = second and not (uniform_channels or adaptive_second or wide_associations)
                if stage == "backward" and recouple_cubic:
                    recoupled = select_reassociated_pair_basis(recoupled, graph, root_factors, limits, meta["input_dim"])
                else:
                    recoupled, alternatives = balanced_associations(
                        recoupled, graph, root_factors, limits, meta["input_dim"],
                        budget=8 if wide_associations else 4,
                        diverse=wide_associations, paired_prefix=wide_associations,
                        paired_chains=wide_associations,
                        minimum_degree=minimum_degree if adaptive_second else 4)
                    cost_power = 1.1
                    if wide_associations:
                        path_work = len(graph["roots"]) * meta["input_dim"]
                        large_projection = path_work >= 20 * TERMS_PER_SLICE
                        cost_power = 1.7 if not second or large_projection else 1.45
                        cohort_candidate = second and not uniform_channels and large_projection
                    account_alternative_uses = (forward or large_first) and wide_associations and path_work >= 40 * TERMS_PER_SLICE
                    power = 1.0 if account_alternative_uses else cost_power
                    powers = (power, 2.25) if forward and recouple_cubic and wide_associations else (power,)
                    recoupled, *choices = select_bases(
                        recoupled, graph, root_factors, limits, meta["input_dim"], cost_powers=powers,
                        cost_cap=64, alternatives=alternatives, account_alternative_uses=account_alternative_uses,
                        prune_roundoff=forward and element_size == 4, terminal_cohorts=terminal_cohorts)
                    if choices:
                        alternative, = choices
                if stage != "backward":
                    recoupled = prepare_paired_basis(recoupled, meta, forward)
                    if alternative is not None:
                        alternate = prepare_paired_basis(alternative, meta, forward)
                        recoupled = prefer_cached_basis(meta, recoupled, alternate)
                graph, cached = recoupled.graph, recoupled.pairs
                root_factors = recoupled.factors
                limits, weight_paths = recoupled.limits, recoupled.weights
                if second and not wide_associations:
                    graph, weight_paths = orient_pair_families(graph, weight_paths, limits, meta["input_dim"])
                basis_paths = tuple(limits)
                offsets = tuple(basis * channels for basis in limits)
                projection = True
                pairs = {meta["input_dim"] + pair.offset: pair for pair in cached}
        cg_meta = dict(meta, cg_dag=graph)
        topology_cache[topology_key] = (
            cg_meta, basis_paths, weight_paths, offsets, limits, root_factors, pairs, projection,
            mixed_pair_windows, cohort_candidate)
    full_support = all(width == channels for width in boundaries)
    if not (projection or short_scope or short_backward or recouple_cubic):
        return None
    # Mixed-width second reverse can plan bounded windows over the original CG graph.
    if recouple_cubic and not pairs and not (wide_second or stage == "backward" and full_support):
        return None
    # Wider CTAs amortize repeated tile setup for full-warp atom rows or cached pairs.
    adaptive_second = adaptive_second and (channel_tile == 32 or bool(pairs))
    wide_second = wide_second and adaptive_second
    wide_cta = wide_second and (planes - meta["input_dim"]) * 256 * element_size <= shared_limit
    terminal_affinity = adaptive_second or stage == "backward" or (forward and throughput)
    long_register_scope = False
    wide_private = False
    private_register_pressure = False
    register_attributes = complete_attributes = 0
    feature_prefix = 0
    balance_values = False
    output_spans = ()
    inline_projection = None
    if window_plan is None:
        if short_scope:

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
                    topology, support, factors, weights = candidate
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
        else:

            support_budget = FIRST_REVERSE_SPLIT_WORK if stage == "backward" else 0
            dependencies = None
            if extend_second:
                graph = cg_meta["cg_dag"]
                roots = {root["selected_basis_id"]: root for root in graph["roots"]}
                dependencies = window_dependencies(graph["nodes"], roots, pairs)
                minimum_width = widest_window_path(graph["nodes"], *dependencies)

            def plan_windows(capacity, root_capacity=64, scope_work_limit=support_budget):
                layout = dict(pairs=pairs, depth_first=not second, root_capacity=root_capacity,
                              pack_families=wide_projected_scope, scope_work_limit=scope_work_limit,
                              support_tile=channel_tile if scope_work_limit else 1, dependencies=dependencies,
                              weighted_support=forward)
                plan = make_plan(cg_meta, basis_paths, offsets, limits, capacity,
                                 terminal_affinity=terminal_affinity or mixed_pair_windows, **layout)
                if mixed_pair_windows and plan and not sparse_channel_windows(
                        *plan[:2], channel_tile, channel_tiles, refine=plan[4]):
                    plan = make_plan(cg_meta, basis_paths, offsets, limits, capacity,
                                     terminal_affinity=terminal_affinity, **layout)
                return plan

            jet_planes = {"forward": 1, "backward": 2, "double_backward": 4}[stage]
            first_planes = first_reverse_fields(meta, pairs)
            live_planes = planes
            compact_first = stage == "backward" and not retain_features
            if large_first or compact_first:
                # Budget room for the wide attribute scan when the full
                # workspace and an angular operand fit at the target residency.
                widest = max(node["irrep_dim"] for node in cg_meta["cg_dag"]["nodes"] if node["kind"] == "input")
                if large_first or not wide_reverse or (planes + jet_planes * widest) * 32 * element_size > shared_limit:
                    live_planes = first_planes
            register_windows = False
            if stage == "backward" and projection and (recouple_cubic or wide_first):
                graph = cg_meta["cg_dag"]
                roots = {root["selected_basis_id"]: root for root in graph["roots"]}
                dependencies = window_dependencies(graph["nodes"], roots, pairs)
                widest = widest_window_path(graph["nodes"], *dependencies)
                available = (shared_memory_budget(meta, 3) // (32 * element_size) - live_planes) // jet_planes
                register_windows = widest > available
                if register_windows:
                    live_planes = first_planes
            plans = []
            sizes = ((requested_threads,) if throughput else (128, 64, 32)) if forward else (64, 32)
            if wide_cta:
                sizes = (32, 64, 128, 256)
            elif (adaptive_second and not wide_second) or short_backward:
                sizes = (128, 64, 32)
            residency = (8, 6, 5, 4, 3, 2) if wide_second or register_windows else (8, 6, 5, 4, 3)
            jet_words = jet_planes * (words_per_element if register_windows or extend_second else 1)
            # A larger budget can produce a more expensive CG partition.
            budgets = dict.fromkeys((resident, shared_memory_budget(meta, resident, opt_in=opt_in))
                                    for opt_in in (False, True) for resident in residency)
            for size in sizes:
                for resident, budget in budgets:
                    if adaptive_second or register_windows:
                        # Budget persistent shared planes and register-resident CG jets separately.
                        min_planes = live_planes - meta["input_dim"] if wide_second and pairs else live_planes
                        shared_planes = min(live_planes, budget // (size * element_size))
                        if shared_planes < min_planes:
                            continue
                        registers = meta.get("regs_per_multiprocessor", 64 * 1024) // (size * resident)
                        register_budget = min(255, registers) - 40
                        capacity = register_budget // jet_words
                        if extend_second:
                            # Reserve registers for inputs that cannot fit the shared tile at all.
                            shared_capacity = shared_limit // (size * element_size)
                            reload_words = max(0, live_planes - shared_capacity) * words_per_element
                            budgeted = (register_budget - reload_words) // jet_words
                            capacity = min(capacity, max(minimum_width, budgeted))
                    else:
                        capacity = (budget // (size * element_size) - live_planes) // jet_planes
                    if capacity <= 0:
                        continue
                    register_limited = wide_first and register_windows and widest > capacity
                    if register_limited:
                        # Bound the nominal register excess by the space left in both launch modes.
                        field_bytes = size * element_size
                        dense_fields = budget // field_bytes - shared_planes
                        value_fields = shared_memory_budget(meta, resident + 1) // field_bytes - shared_planes + attributes
                        if (widest - capacity) * jet_planes > min(dense_fields, value_fields):
                            continue
                    plan = plan_windows(widest if register_limited else capacity)
                    if plan is None:
                        continue
                    work, _, aux, _, _ = plan
                    if not (adaptive_second or register_windows):
                        shared_planes = live_planes + jet_planes * aux
                    block_bytes = shared_planes * size * element_size + SHARED_RESERVE
                    active_blocks = shared_per_sm // block_bytes
                    if adaptive_second or register_windows:
                        active_blocks = min(resident, active_blocks)
                    active_warps = min(TARGET_WARPS, (size // 32) * active_blocks)
                    # Fewer occupied warps can only pay if that tile avoids enough repeated CG work.
                    uncached = 4 * (planes - shared_planes) if wide_second else 0
                    score = (sum(work) + 16 * len(work) + uncached) / active_warps
                    plans.append((score, size, capacity, plan, register_limited))
            if plans:
                _, threads, capacity, cg_plan, register_limited = min(plans, key=lambda proposal: proposal[0])
                if not register_limited and (forward or pairs or (stage == "backward" and sum(cg_plan[0]) >= 150_000)):
                    components = (4 if prefix_intervals or large_first else 2) * capacity
                    if wide_projected_scope:
                        # The forward transient prefixes occupy registers.
                        registers = meta.get("regs_per_multiprocessor", 64 * 1024)
                        register_components = min(255, registers // (16 * 32)) - 32
                        components = max(components, register_components)
                    wider = plan_windows(components, root_capacity=96 if prefix_intervals else 64)
                    if forward or (wider is not None and (not pairs or sum(wider[0]) * 7 < sum(cg_plan[0]) * 6)):
                        cg_plan = wider
                    if stage == "backward" and pairs and components == 2 * capacity:
                        window_work = sum(cg_plan[0])
                        if window_work < FIRST_REVERSE_SPLIT_WORK:
                            extended = plan_windows(4 * capacity)
                            if extended is not None and sum(extended[0]) + TERMS_PER_SLICE <= window_work:
                                cg_plan = extended
                if (stage == "backward" and not register_limited and pairs and first_reverse_partitions(sum(cg_plan[0]))
                        and len(set(limits.values())) > 1):
                    # Compare support at the chosen live footprint and respect each TU's code budget.
                    unit_budget = 3 * FIRST_REVERSE_UNIT_WORK
                    aligned = plan_windows(cg_plan[2], scope_work_limit=FIRST_REVERSE_MAX_UNITS * unit_budget)
                    if aligned is not None and aligned[4]:
                        count = min(len(aligned[0]), first_reverse_partitions(sum(aligned[0])))
                        if count:
                            boundary = balanced_cuts(aligned[0], count)[-count - 1:]
                            if (all(sum(aligned[0][a:b]) <= unit_budget for a, b in zip(boundary, boundary[1:]))
                                    and channel_tile_work(*aligned[:2], channel_tile)
                                    < channel_tile_work(*cg_plan[:2], channel_tile)):
                                cg_plan = aligned
            if packed_reverse:
                cg_plan = make_plan(
                    cg_meta, basis_paths, offsets, limits, 48, pairs=pairs,
                    depth_first=False, fit_longest_path=True, terminal_affinity=True, pack_families=True,
                )
                threads = staged_threads
        long_scope = False
        if cg_plan is None and second and planes * 32 * element_size <= shared_limit:
            threads = 32
            capacity = max(1, (shared_limit // (threads * element_size) - planes) // jet_planes)
            cg_plan = make_plan(cg_meta, basis_paths, offsets, limits, capacity, pairs=pairs,
                               depth_first=False, fit_longest_path=True, support_tile=channel_tile)
            long_scope = cg_plan is not None
            if long_scope and pairs:
                # Sequential branches can share a window without overlapping their live jets.
                wider = make_plan(cg_meta, basis_paths, offsets, limits, 3 * cg_plan[2] // 2,
                                  pairs=pairs, depth_first=False, fit_longest_path=True, support_tile=channel_tile)
                if (wider is not None
                        and 8 * channel_tile_work(*wider[:2], channel_tile)
                        <= 7 * channel_tile_work(*cg_plan[:2], channel_tile)):
                    before = reverse_window_pressure(cg_plan, pairs, channel_tile)
                    after = reverse_window_pressure(wider, pairs, channel_tile)
                    if all(new <= old for old, new in zip(before, after, strict=True)):
                        cg_plan = wider
    else:
        cg_plan, threads, long_scope = window_plan
    if cg_plan is None:
        if plan_only or forward or not pairs:
            return None
        return make_segmented_source(
            preparation, stage=stage, partition=partition, allow_recoupling=False,
            terminal_cohorts=terminal_cohorts)
    value_projection = value_projection and forward and projection
    work, group_limits, aux_components, tables, aligned_channels = cg_plan
    if large_first and partition is None:
        unit_work_limit = 3 * FIRST_REVERSE_UNIT_WORK
        max_units = FIRST_REVERSE_MAX_UNITS if pairs and len(work) >= 4 else 1
        if sum(work) > max_units * unit_work_limit:
            return None
    if register_second and (packed_reverse or partition is not None or sum(work) >= 150_000):
        return None
    if resident_second and sum(work) > TERMS_PER_SLICE:
        return None
    if packed_reverse and partition is None and len(work) < 4:
        return None
    if plan_only:
        return (cg_plan, threads, long_scope), topology_cache[topology_key]
    if choose_cohorts and cohort_candidate and not packed_reverse:
        alternative = make_segmented_source(preparation, stage=stage, plan_only=True,
                                            terminal_cohorts=True, recouple_cubic=recouple_cubic)
        if alternative is not None:
            windows, topology = alternative
            if (channel_tile_work(*windows[0][:2], channel_tile) < channel_tile_work(work, group_limits, channel_tile)
                    and (not topology[7] or len(topology[2]) * channels < 2**31)):
                cg_plan, threads, long_scope = windows
                (cg_meta, basis_paths, weight_paths, offsets, limits, root_factors, pairs, projection,
                 mixed_pair_windows, _) = topology
                work, group_limits, aux_components, tables, aligned_channels = cg_plan
                terminal_cohorts = True
    packed_tiles = ()
    if compact_tiles:
        packed_tiles = compact_scope_tiles(group_limits, channel_tile, channel_tiles)
        if not packed_tiles:
            return None
    if (balanced_scope and packed_tiles and channel_tile < 32 and 1 < meta["num_elements"] <= 4
            and len(work) >= 4 * channel_tile and 2 * len(packed_tiles) <= channel_tiles * len(work)):
        # Many narrow output windows repeat input staging and atomic output updates.
        projected = make_segmented_source(
            preparation, stage=stage, throughput=False, value_projection=True)
        if isinstance(projected, str) and "project_weights<<<" in projected:
            from .forward import preload_forward_attributes

            preloaded = preload_forward_attributes(projected)
            if preloaded != projected:
                return preloaded.replace(
                    "const int slices = std::clamp(wave_slices, 1, MAX_SLICES);",
                    "const int slices = int64_t(tasks) * 4 < resident_ctas ? MAX_SLICES : "
                    "std::clamp(wave_slices, 1, MAX_SLICES);", 1)
    if balanced_scope and (not packed_tiles or channel_tile != 32 or len(work) > 32 or out_components > 32
                           or not warp_attributes or attributes <= 1 or threads < 128):
        return None
    if root_factors is not None:
        factor_map = {offsets[basis]: value for basis, value in root_factors.items()}
        tables = (*tables, ("RootFactor", "CG_FACTORS", factor_map))
    if forward and throughput and partition is None and forward_source_limit:
        total_work = sum(work)
        # Bound each device translation unit once the emitted graph is large.
        source_budget = 48 * TERMS_PER_SLICE
        if total_work >= forward_source_limit * source_budget and len(work) >= 12:
            from .forward import pack_for_windows, reuse_forward_families, split_forward

            if not aligned_channels and len(set(limits.values())) > 1:
                # Leave room at the compilation boundary for one indivisible window.
                budget = ((total_work + source_budget - 1) // source_budget) * source_budget
                aligned = plan_windows(aux_components, scope_work_limit=budget + max(work) + 1)
                if (aligned is not None and aligned[4]
                        and channel_tile_work(*aligned[:2], channel_tile)
                        < channel_tile_work(work, group_limits, channel_tile)):
                    work, group_limits, aux_components, tables, aligned_channels = aligned
                    total_work = sum(work)
            total_slices = (total_work + TERMS_PER_SLICE - 1) // TERMS_PER_SLICE
            shared_cache = pack_for_windows(tables, pairs, total_slices, channels, channel_tile)
            count = min(16, len(work), (total_work + source_budget - 1) // source_budget)
            bounds = balanced_cuts(work, count)[-count - 1:]
            cache_width = ((max(group_limits) + channel_tile - 1) // channel_tile) * channel_tile
            cache_width = cache_width if 0 < cache_width < channels else 0
            tables = reuse_forward_families(
                tables, pairs, shared_cache, work, bounds, TERMS_PER_SLICE, balanced_cuts)
            windows = (work, group_limits, aux_components, tables, aligned_channels), threads, long_scope
            launch_geometry = [None] * count
            sources = tuple(make_segmented_source(
                preparation, stage=stage, partition=(i, count, lo, hi), allow_recoupling=allow_recoupling, throughput=throughput,
                requested_threads=requested_threads, prefix_intervals=prefix_intervals,
                window_plan=windows, forward_cache=shared_cache, cache_channels=cache_width,
                grouped_geometry=grouped_geometry, terminal_cohorts=terminal_cohorts,
                pipeline_weights=pipeline_weights, recouple_cubic=recouple_cubic,
                partition_launches=launch_geometry)
                for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])))
            return split_forward(sources, hot=any(shared_cache), geometry=launch_geometry,
                                 element_type="double" if element_size == 8 else "float")
    staged_reverse = False
    if packed_reverse:
        other_planes = 2 * out_components + attributes
        shared_budget = shared_memory_budget(meta, staged_residency)
        input_dim = meta["input_dim"]
        shared_features = 3 * input_dim // 2 if staged_geometry is not None else input_dim - 1
        shared_width = min(shared_features, (shared_budget // (threads * element_size) - other_planes) // 2)
        staged_reverse = stage_projected and staged_weight_geometry(
            meta, tables, threads, channel_tile, shared_width, staged_residency,
        )
    if (resident_second or staged_geometry is not None) and not staged_reverse:
        return None
    if partition is not None:
        _, _, lo, hi = partition
        work = work[lo:hi]
        group_limits = group_limits[lo:hi]
        tables = tuple((kind, name, values[lo:hi] if name == "CG_GROUPS" else values)
                       for kind, name, values in tables)
    elif len(work) >= 4:
        pieces = 2 if packed_reverse and not resident_second else 0
        code_work = sum(work)
        if stage == "backward" and pairs:
            pieces = first_reverse_partitions(code_work)
        elif second and not packed_reverse and code_work >= (72_000 if pairs else 150_000):
            pieces = 2
            if long_scope:
                # Bound the compiled derivative scope while preserving independent windows.
                pieces = min(12, max(4, (code_work + 65535) // 65536))
        if pieces:
            if large_first:
                pieces = min(pieces, len(work))
            bounds = balanced_cuts(work, pieces)[-pieces - 1:]
            if large_first and any(sum(work[a:b]) > unit_work_limit for a, b in zip(bounds, bounds[1:])):
                return None

            windows = cg_plan, threads, long_scope
            first_launches = [None] * pieces if stage == "backward" else None
            sources = tuple(make_segmented_source(
                preparation, stage=stage, partition=(i, pieces, lo, hi), allow_recoupling=allow_recoupling, throughput=throughput,
                requested_threads=requested_threads, window_plan=windows,
                terminal_cohorts=terminal_cohorts,
                recouple_cubic=recouple_cubic, staged_geometry=staged_geometry, partition_launches=first_launches)
                for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])))
            if any(source is None for source in sources):
                return None
            costs = max_rows = None
            window_floors = None
            if packed_reverse:
                costs = tuple(sum(work[a:b]) for a, b in zip(bounds, bounds[1:]))
                largest_row = max(meta["input_size"], meta["output_dim"], attributes, basis_width)
                memory_budget = max(128 * 1024 * 1024, 4 * meta.get("l2_cache_bytes", 0))
                max_rows = INDEX_HEADROOM // largest_row
                if staged_reverse:
                    max_rows = min(max_rows, 65535 * (threads // channel_tile))
                else:
                    max_rows = min(max_rows, max(1, memory_budget // (2 * element_size * basis_width)))
            elif second and not long_scope:
                # A partition's global channel tiles can leave many narrow groups idle.
                window_floors = []
                for first, last in zip(bounds, bounds[1:]):
                    sizes = work[first:last]
                    active = channel_tile_work(sizes, group_limits[first:last], channel_tile)
                    dense = max(1, sum(sizes) * channel_tiles)
                    floor = max(4, (16 * active + dense - 1) // dense)
                    tiles = (max(group_limits[first:last]) + channel_tile - 1) // channel_tile
                    window_floors.append((floor, tiles if tiles < channel_tiles else None))
            return split_cg(sources, projection=projection, stage=stage,
                            attribute_variants=not packed_reverse and stage != "backward",
                            min_grid_waves=(32 + pieces - 1) // pieces if long_scope else 0,
                            register_costs=costs, max_rows=max_rows, staged_weights=staged_reverse,
                            default_shared=default_shared, window_floors=window_floors,
                            first_launches=first_launches, element_type="double" if element_size == 8 else "float")
    # More atom rows per CTA amortize shared input setup for narrow channel tiles.
    if value_projection and (planes + prefix_slots) * 128 * element_size <= shared_limit:
        threads = max(128, threads)
    register_tile = requested_threads == 32 or (grouped_geometry and requested_threads == 64)
    register_outputs = forward and throughput and register_tile and not prefix_intervals and out_components <= 8 and not short_scope
    attribute_count = meta["num_elements"]
    attribute_tile = (attribute_count if wide_projected_scope and register_outputs
                      and attribute_count * element_size <= 16 else 0)
    projected_first = (stage == "backward" and partition is None and recouple_cubic and projection
                       and channel_tile >= 16)
    if projected_first:
        live_planes = 2 * meta["input_dim"] + out_components + attributes + (FIRST_PAIR_ADJOINT_SLOTS if pairs else 0)
        shared_budget = shared_memory_budget(meta, 2)
        if live_planes * 128 * element_size <= shared_budget:
            threads = max(128, threads)
    # A large collection of private output tiles repeats the attribute loads.
    # With a two-vector attribute row, cover more atoms per block while keeping
    # twenty resident warps for the window work.
    wider_output_tiles = (packed_tiles and not balanced_scope and channel_tile == 32
                          and threads == 2 * channel_tile and len(packed_tiles) > 4 * channel_tiles
                          and 16 < attributes * element_size <= 32)
    if wider_output_tiles:
        threads *= 2
    shared_planes = planes + prefix_slots - (out_components if register_outputs else 0)
    shared_bytes = 0 if short_scope else shared_planes * threads * element_size
    if register_second:
        threads = register_threads
        shared_bytes = meta["input_dim"] * threads * element_size
    if wide_second:
        shared_bytes = min(shared_bytes, shared_limit)
    target_warps = (24 if throughput else 20) if forward and not long_register_scope else TARGET_WARPS
    if wide_private:
        target_warps = max(target_warps, 2 * threads // 32)
    if wide_second:
        target_warps = max(16, target_warps)
    if output_spans:
        target_warps = min(8, target_warps)
    if wider_output_tiles:
        target_warps = 20
    target_blocks = min(target_warps * 32 // threads, shared_per_sm // (shared_bytes + SHARED_RESERVE))
    private_register_limit = False
    if long_register_scope and full_support and threads == 64 and element_size == 4:
        # Round down to an even CTA count to budget complete four-warp groups.
        # Leave registers for attribute mixing to limit private-scope spills.
        per_lane = min(255, live_fields + 32)
        scheduler_registers = meta.get("regs_per_multiprocessor", 64 * 1024) // 4
        blocks = max(1, 2 * (scheduler_registers // (32 * per_lane)))
        private_register_limit = blocks < target_blocks
        target_blocks = min(target_blocks, blocks)
    # Limit registers when the shared planes leave room for another resident block.
    register_limited_blocks = meta.get("regs_per_multiprocessor", 64 * 1024) // (threads * 256)
    if private_register_pressure:
        # Give input and output state retained across windows more registers.
        target_blocks = max(1, min(target_blocks, register_limited_blocks))
        private_register_limit = True
    trim_backward = stage == "backward"
    retained_inputs = None
    adjoint_registers = 0
    native_first = trim_backward and recouple_cubic and not projection and full_support
    if trim_backward:
        other_planes = (meta["input_dim"] + out_components + meta["num_elements"]
                        + (FIRST_PAIR_ADJOINT_SLOTS if pairs else 0))
        if retain_features and not native_first:
            warp_targets = (16, 12, 10) if partition else (16,)
            for warps in warp_targets:
                budget = shared_memory_budget(meta, warps * 32 // threads)
                available = budget // (threads * element_size) - other_planes
                if available >= meta["input_dim"]:
                    break
                if available >= (meta["input_dim"] + 1) // 2:
                    retained_inputs = available
                    break
        input_dim = meta["input_dim"]
        plane_bytes = threads * element_size
        shared_bytes = (other_planes + (retained_inputs or input_dim)) * plane_bytes
        target_blocks = min(16 * 32 // threads, shared_per_sm // (shared_bytes + SHARED_RESERVE))
        if projected_first and retained_inputs is None and target_blocks:
            register_file = meta.get("regs_per_multiprocessor", 64 * 1024)
            register_reserve = register_file // (16 * 32)
            live_cg, _ = reverse_window_pressure(cg_plan, pairs, channel_tile)
            # Short windows keep only their live primal and adjoint CG state.
            window_words = 40 + (2 * live_cg + out_components) * words_per_element
            working_registers = min(register_reserve, window_words)
            vector_width = 16 // element_size
            for blocks in range(16 * 32 // threads, target_blocks, -1):
                shared_budget = shared_memory_budget(meta, blocks)
                needed = max(0, (shared_bytes - shared_budget + plane_bytes - 1) // plane_bytes)
                needed = (needed + vector_width - 1) // vector_width * vector_width
                registers = min(255, register_file // (blocks * threads))
                if 0 < needed <= min(input_dim, (registers - working_registers) // words_per_element):
                    adjoint_registers = needed
                    break
            if words_per_element > 1 and adjoint_registers and full_support:
                # Complete tiles share one CG footprint. Exclude optional attribute adjoints from value residency.
                live_words = 64 + words_per_element * (input_dim + (min(input_dim, aux_components) + 3) // 4)
                attribute_bytes = meta["num_elements"] * plane_bytes
                limit = shared_memory_budget(meta)

                def residency(count):
                    dense = shared_bytes - count * plane_bytes
                    words = live_words + count * words_per_element
                    if dense > limit:
                        return 0, 0, False
                    register_blocks = register_file // (threads * min(255, words))
                    dense_blocks = shared_per_sm // (dense + SHARED_RESERVE)
                    value_blocks = shared_per_sm // (dense - attribute_bytes + SHARED_RESERVE)
                    return min(value_blocks, register_blocks), min(dense_blocks, register_blocks), count == adjoint_registers

                # Only move more adjoints to shared memory if they increase estimated residency.
                adjoint_registers = max(range(0, adjoint_registers + 1, vector_width), key=residency)
            if adjoint_registers:
                shared_bytes -= adjoint_registers * plane_bytes
                target_blocks = min(16 * 32 // threads, shared_per_sm // (shared_bytes + SHARED_RESERVE))
    bound_blocks = target_blocks
    if adjoint_registers and (input_dim + adjoint_registers) * words_per_element > register_reserve:
        # Keep room for attribute adjoints when the input planes already fill the reserve.
        bound_blocks = f"WithAttributes ? {max(1, register_limited_blocks)} : {target_blocks}"
    launch_bounds = (f"__launch_bounds__(THREADS, {bound_blocks}) "
                     if private_register_limit or target_blocks > register_limited_blocks else "")
    issued_work = sum(work)
    if adaptive_second and words_per_element > 1:
        covered_work = sum(cost * ((limit + channel_tile - 1) // channel_tile)
                           for cost, limit in zip(work, group_limits, strict=True))
        issued_work += (words_per_element - 1) * ((covered_work + channel_tiles - 1) // channel_tiles)
    work_slices = max(1, (issued_work + TERMS_PER_SLICE - 1) // TERMS_PER_SLICE)
    if short_backward and (not trim_backward or projection or pairs
                           or channel_tile != 32 or work_slices != 1 or len(work) < 2):
        return None
    slice_limit = min(128, 5 * work_slices) if forward else (32 if partition or second else MAX_SLICES)
    if trim_backward:
        # The compiler partition does not reduce the independent CUDA work in this partition.
        slice_limit = max(64 // partition[1], (work_slices + 1) // 2) if partition else 64
    max_slices = min(slice_limit, len(work))
    tiled_forward = (attribute_tile and full_support and 1 < work_slices < 40
                     and not any(forward_cache or ()) and threads == 2 * channel_tile == 64
                     and 5 * (2 * shared_bytes + SHARED_RESERVE) <= shared_per_sm)
    mask_forward_groups = tiled_forward and len(work) < 64 and all(limit == channels for limit in group_limits)
    cut_metadata = None
    if short_backward:
        from .backward import channel_windows

        short_windows = channel_windows(work, group_limits, channel_tiles, channel_tile,
                                       meta["input_dim"], max_slices, array)
        if short_windows is None:
            return None
        cut_metadata, max_slices, direct_windows = short_windows
    weight_size = len(weight_paths) * channels if projection else meta["weight_numel"]
    if max(weight_size, meta["weight_numel"], meta["input_size"], meta["output_dim"]) >= 2**31:
        return None
    short_rows = None
    if short_scope:
        channel_padding = channel_tiles * channel_tile - channels
        last_lane = channel_tiles * channel_tile - 1
        inactive_extent = max(
            offset + last_lane * stride + 1
            for name in ("input", "output")
            for offset, stride in zip(meta[f"{name}_offsets"], meta[f"{name}_strides"], strict=True)
        )
        row_size = max(meta["input_size"] + channel_padding * max(meta["input_strides"]),
                       meta["output_dim"] + channel_padding * max(meta["output_strides"]),
                       meta["num_elements"], inactive_extent)
        # Permit the padded final CTA to form addresses without integer overflow.
        short_rows = (2**31 - 1) // row_size - threads // channel_tile
        if short_rows <= 0 or weight_size < channels or meta["num_elements"] * weight_size >= 2**31:
            return None
    block_threads = 2 * threads if tiled_forward else threads
    block_bytes = 2 * shared_bytes if tiled_forward else shared_bytes
    constants = dict(THREADS=block_threads, CHANNEL_TILE=channel_tile, NODE_TILE=block_threads // channel_tile,
                     CHANNELS=channels, CHANNEL_TILES=channel_tiles, NUM_ELEMENTS=meta["num_elements"],
                     INPUT_COMPONENTS=meta["input_dim"], OUTPUT_COMPONENTS=out_components,
                     INPUT_SIZE=meta["input_size"], OUTPUT_SIZE=meta["output_dim"], WEIGHT_SIZE=weight_size,
                     SHARED_BYTES=block_bytes, MAX_SLICES=max_slices, WORK_SLICES=work_slices)

    hot, prefixes = forward_cache or ({}, {})
    if forward_cache is None and forward and throughput and work_slices * words_per_element >= HOT_PAIR_MIN_SLICES:
        from .forward import hot_cache_width, select_cache, select_pairs

        entries = {name: values for _, name, values in tables}
        groups, nodes, roots, rows = (entries[key] for key in ("CG_GROUPS", "CG_NODES", "CG_ROOTS", "CG_ROWS"))
        if work_slices >= HOT_PAIR_MIN_SLICES:
            hot = select_pairs(groups, nodes, rows, pairs)
        if not hot and projection and recouple_cubic and pairs:
            wave_bytes = 4 * meta.get("multiprocessor_count", 1) * block_threads * element_size
            capacity = meta.get("l2_cache_bytes", 0) // wave_bytes
            hot, prefixes = select_cache(groups, nodes, roots, rows, pairs, hot, channels, channel_tile, capacity)
        if (hot or prefixes) and channel_tile < 32:
            # Check the staged values for a resident grid before choosing this layout.
            rows_per_grid = (4 * meta.get("multiprocessor_count", 1) * (threads // channel_tile)
                             + channel_tiles - 1) // channel_tiles
            row_values = (hot_cache_width(hot, pairs, prefixes) + meta["input_dim"]) * channels
            row_values += meta["output_dim"] + attributes
            cache_bytes = (rows_per_grid * row_values + attributes * weight_size) * element_size
            if cache_bytes > meta.get("l2_cache_bytes", 0) // 4:
                hot, prefixes = {}, {}
    bounded_pair_windows = False
    if stage == "backward" and retained_inputs is not None and partition is None and uniform_channels:
        from .forward import select_pairs

        # Reverse windows keep input adjoints live alongside the packed features.
        entries = {name: values for _, name, values in tables}
        bounded_pair_windows = bool(select_pairs(
            entries["CG_GROUPS"], entries["CG_NODES"], entries["CG_ROWS"], pairs, max_components=128))
    constants.update(FORWARD_ONLY=int(stage == "forward"), FIRST_BACKWARD=int(stage == "backward"),
                     SECOND_BACKWARD=int(stage == "double_backward"))
    schedules = ()
    if balanced_scope:
        from .forward import schedule_compact_tiles

        schedules = schedule_compact_tiles(work, group_limits, tables, channel_tiles, channel_tile,
                                           meta["num_elements"], target_blocks)
        if not schedules:
            return None
    # Retain projected values in bounded windows that have one atom per warp.
    pipeline_weights = (pipeline_weights and forward and projection and element_size == 4
                        and not short_scope and not projected_forward and 2 <= attributes <= 4
                        and block_threads == channel_tile == 32
                        and bound_blocks != meta.get("regs_per_multiprocessor", 64 * 1024) // (32 * 128) + 1)
    batch_weights = register_outputs and (
        partition is not None or (forward_source_limit
                                  and PROJECTED_GRID_MIN_SLICES <= work_slices < HOT_PAIR_MIN_SLICES))
    defer_single_scale = batch_weights and partition is not None
    weight_batch = 4 if batch_weights else 1
    pipeline_weights = pipeline_weights and (weight_batch > 1 or not forward_source_limit and 3 <= work_slices <= 4)
    projected_limits = ({offsets[basis]: limits[basis] for basis in range(len(weight_paths))}
                        if pipeline_weights else None)
    # This grid dispatches independent whole warps for active atoms and filters
    # each tile against the group's support before calling the generated body.
    active_groups = (pipeline_weights and batch_weights and partition is None
                     and all(limit % channel_tile == 0 for limit in group_limits))
    raw_widths, group_raw_products = (), False
    # Budget both the busiest channel tile and the average supported tile.
    # Finishing each angular family together shortens product lifetimes in long walks.
    if forward:
        raw_widths = tuple(stride for _, stride, _ in component_layout(meta, "input"))
        group_raw_products = (work_slices > 2 or
                              channel_tile_work(work, group_limits, channel_tile) >= TERMS_PER_SLICE * channel_tiles)

    packed_inputs = retained_inputs is not None
    cache_local = bool(short_scope and not (register_attributes or schedules))
    # Stream features and retain weights in L1 for a private window with modest live state.
    cache_reads = (forward and cache_local and len(group_limits) == 1
                   and live_fields <= lane_budget * words_per_element)

    def emit_groups(group_tables):
        return group_kernels(group_tables, stage, pairs=pairs, forward_throughput=throughput,
                                       prefix_slots=prefix_slots, prefix_intervals=prefix_intervals,
                                       hot_pairs=hot, cached_prefixes=prefixes,
                                       inline_weights=channels if short_scope or projected_forward else 0,
                                       warp_attributes=warp_attributes, wide_attributes=wide_attributes,
                                       register_attributes=meta["num_elements"] if schedules else register_attributes,
                                       feature_prefix=feature_prefix, balance_values=balance_values,
                                       preloaded_rows=bool(schedules), attribute_tile=attribute_tile, complete_attributes=complete_attributes,
                                       share_parameter_roots=work_slices <= 6, projected_limits=projected_limits,
                                       weight_batch=weight_batch, defer_single_scale=defer_single_scale,
                                       raw_widths=raw_widths, group_raw_products=group_raw_products,
                                       launched_limits=group_limits if active_groups else None,
                                       inline_projection=inline_projection, packed_input=packed_inputs,
                                       cache_weights=cache_reads)

    definitions, calls = emit_groups(tables)
    packed_slots = ()
    if packed_inputs:
        input_dim = meta["input_dim"]
        ordered = segmented_input_order(definitions, input_dim, scalar=True)[:retained_inputs]
        slots = {component: slot for slot, component in enumerate(ordered)}
        packed_slots = tuple(slots.get(i, -1) for i in range(input_dim))
        definitions = rewrite_retained_operands(
            definitions, slots,
            lambda _, i: f"valid ? __ldg(raw_input + {i} * CHANNELS) : Element(0)",
            scalar=True,
        )
    waves = FORWARD_WAVES if forward else REVERSE_WAVES
    if trim_backward:
        from .backward import segmented_wave_schedule

        waves = segmented_wave_schedule(
            work, group_limits, channel_tile, channel_tiles, work_slices,
            recouple_cubic=recouple_cubic, words_per_element=words_per_element,
        )
    elif second and partition is None and not packed_reverse:
        waves = ADAPTIVE_SECOND_WAVES if adaptive_second else SECOND_WAVES
    source = segmented_template(stage, waves, cache_local=cache_local, cache_reads=cache_reads,
                                packed_slots=packed_slots)
    if packed_reverse:
        from .double_backward import render_packed_reverse

        constants["SHARED_BYTES"] = (2 * shared_width + other_planes) * threads * element_size
        launch_bounds = f"__launch_bounds__(THREADS, {staged_residency}) "
        source, definitions, calls = render_packed_reverse(
            source, definitions, calls, meta, group_limits,
            shared_width, threads, channel_tile, staged=staged_reverse,
        )

    if short_scope:
        from .forward import inline_value_scope, render_compact_tiles

        full_support = all(width == channels for width in (*meta["input_channels"], *meta["output_channels"]))
        weight_peaks = ()
        if inline_projection is not None:
            layout = {name: values for _, name, values in tables}
            roots = layout["CG_ROOTS"]
            weight_peaks = tuple(private_weight_fields(roots[begin:end], inline_projection)[1]
                                 for _, _, begin, end in layout["CG_GROUPS"])
        rendered, definitions = inline_value_scope(
            source, definitions, meta, channels, warp_attributes, output_spans,
            group_limits if partial_scopes and len(group_limits) > 1 else (), wide_attributes=wide_attributes,
            packed_tiles=() if schedules else packed_tiles, feature_prefix=feature_prefix,
            resident_blocks=target_blocks, weight_peaks=weight_peaks)
        if schedules:
            rendered, definitions = render_compact_tiles(
                rendered, definitions, schedules, group_limits, meta["num_elements"], channel_tile)
        widths = sorted(set(boundaries))
        if (register_attributes and not full_support and all(width % channel_tile == 0 for width in widths)
                and len(widths) * sum(work) <= TERMS_PER_SLICE):
            # Use narrower CTAs after the atom-channel grid fills a resident wave.
            max_threads = min(threads, 4 * channel_tile)
            wave_warps = target_warps * meta["multiprocessor_count"]
            launch_geometry = f"""constexpr int rows_per_warp = 32 / CHANNEL_TILE;
        const int64_t atom_warps = (int64_t(nodes) + rows_per_warp - 1) / rows_per_warp;
        const int launch_threads = atom_warps * CHANNEL_TILES >= {wave_warps}
            ? {min(64, max_threads)} : {max_threads};
        const int rows = launch_threads / CHANNEL_TILE;
        const Index tiles = (nodes + rows - 1) / rows;"""
            rendered = (rendered.replace("Index(blockIdx.x) * NODE_TILE",
                                         "Index(blockIdx.x) * (blockDim.x / CHANNEL_TILE)")
                        .replace("const Index tiles = (nodes + NODE_TILE - 1) / NODE_TILE;", launch_geometry)
                        .replace("THREADS, SHARED_BYTES, stream", "launch_threads, SHARED_BYTES, stream"))
        if register_attributes or schedules:
            rendered = rendered.replace("cudaSharedmemCarveoutMaxShared", "cudaSharedmemCarveoutMaxL1")
        source = rendered.replace("using Index = int64_t;", "using Index = int32_t;")
    elif forward:
        from .forward import render_segmented_values

        source, definitions, calls = render_segmented_values(
            source, definitions, calls, meta, tables, projected_forward=projected_forward,
            throughput=throughput, compresses_weights=compresses_weights, work_slices=work_slices,
            register_outputs=register_outputs, attribute_tile=attribute_tile, value_projection=value_projection,
            forward_cache=(hot, prefixes), pairs=pairs, cache_channels=cache_channels,
            tiled_forward=tiled_forward, mask_forward_groups=mask_forward_groups,
        )
    compact_bounds, adjoint_metadata = (), ""
    if second:
        from .double_backward import retain_second_features

        inputs = meta["input_dim"]
        value_scope = adaptive_second and projection
        slices = 0
        if partition is None and not (packed_reverse or register_second or resident_second):
            slices = min(max_slices, (work_slices + 1) // 2 if adaptive_second else work_slices)
        coverage = [(limit + channel_tile - 1) // channel_tile for limit in group_limits]
        retained, compact = plan_second_workspace(
            meta, definitions, work, coverage, threads, shared_bytes, shared_limit,
            wide=wide_second, dense_reload=not (packed_reverse or register_second or short_scope),
            long_scope=long_scope and projection, value_scope=value_scope,
            value_budget=value_scope and not (packed_reverse or register_second), slices=slices,
        )
        field_bytes = threads * element_size
        if retained < inputs:
            constants["SHARED_BYTES"] = (inputs + 2 * out_components + attributes + 2 * retained) * field_bytes
        if compact:
            layout = tuple(component_layout(meta, "input"))
            order, indices, ranges, placed = [], [], [], []
            for part, mask in compact:
                columns = [i for i in range(inputs) if mask & (1 << i)]
                order.extend(part)
                indices.extend([{component: i for i, component in enumerate(columns)}] * len(part))
                ranges.extend([(len(placed), len(columns))] * len(part))
                placed.extend(layout[i] for i in columns)
            width = max(count for _, count in ranges)
            compact_bounds = tuple(accumulate((len(part) for part, _ in compact), initial=0))
            adjoint_metadata = "\n" + array("int2", "ADJOINT_RANGES", ranges) + "\n" + array("Component", "ADJOINT_COMPONENTS", placed)
            constants["ADJOINT_FIELDS"] = width
            constants["SHARED_BYTES"] -= (inputs - width) * field_bytes
            tables = tuple((kind, name, tuple(values[i] for i in order) if name == "CG_GROUPS" else values)
                           for kind, name, values in tables)
            definitions, calls = emit_groups((*tables, ("", "CG_ADJOINTS", indices)))
            source = segmented_template(stage, waves, compact_adjoints=True)
            group_limits, work = (tuple(values[i] for i in order) for values in (group_limits, work))
        if retained < inputs:
            source, definitions, calls = retain_second_features(source, definitions, calls, meta, retained)
    direct_backward = trim_backward and (native_first or projected_first) and partition is None
    projected_shards = (direct_backward and projected_first and uniform_channels and element_size == 4
                        and not (short_backward or bounded_pair_windows))
    if not (forward or packed_reverse):
        if direct_backward or (wide_second and partition is None):
            source = (source
                .replace("#include <ATen/ops/empty.h>", "#include <ATen/ops/empty.h>\n#include <ATen/ops/empty_like.h>", 1)
                .replace("if (need_x) sx = at::zeros_like(x);", "if (need_x) sx = at::empty_like(x);", 1)
                .replace("if (need_grad_out) sg = at::zeros_like(grad_out);",
                         "if (need_grad_out) sg = at::empty_like(grad_out);", 1)
                .replace("        contract<<<dim3(tiles, CHANNEL_TILES, slices)",
                         "        if (slices > 1) {\n"
                         "            if (sx.defined()) sx.zero_();\n"
                         "            if (sg.defined()) sg.zero_();\n"
                         "        }\n"
                         "        contract<<<dim3(tiles, CHANNEL_TILES, slices)", 1)
                .replace("    }\n    return pybind11::make_tuple(need_x",
                         "    } else {\n"
                         "        if (sx.defined()) sx.zero_();\n"
                         "        if (sg.defined()) sg.zero_();\n"
                         "    }\n    return pybind11::make_tuple(need_x", 1))

        text, definitions, calls = specialize_attribute_output(
            source, definitions, calls, stage=stage, host_binding=partition is None,
            projected_shards=projected_shards, aligned_scopes=aligned_channels, wide_attributes=wide_reverse)
        if wide_second or direct_backward or short_backward:
            text, definitions, calls = share_reverse_attribute_state(text, definitions, calls, second=wide_second)
        if short_backward:
            from .backward import launch_short_backward

            source = launch_short_backward(text, calls, direct_windows)
        else:
            source = text
    projection_source = prepare = finalize = ""
    if projection:
        if wide_second and partition is None and not packed_reverse:
            # Unprojection writes every compact original weight slot.
            source = (source.replace(
                "if (need_weights) sw = at::zeros_like(weights);",
                "if (need_weights) sw = at::empty_like(weights);", 1,
            ).replace(
                "    } else {\n        if (sx.defined()) sx.zero_();",
                "    } else {\n        if (sw.defined()) sw.zero_();\n        if (sx.defined()) sx.zero_();", 1,
            ))
        if forward and (throughput or value_projection):
            initialize_output = bool(attribute_tile or value_projection)
            projection_source = value_projection_kernel(meta, weight_paths, limits, initialize_output=initialize_output)
            prepare = PREPARE_VALUES
            if initialize_output:
                prepare = prepare.replace(
                    "weights.data_ptr<Element>(), destination);",
                    "weights.data_ptr<Element>(), destination,\n"
                    "            sg.data_ptr<Element>(), slices > 1 ? nodes * OUTPUT_SIZE : 0);", 1)
        else:
            projection_source = weight_projection_kernel(
                meta, weight_paths, limits, initialize_input=projected_first, compact=register_second)
            prepare, finalize = PROJECTION_PREPARE, PROJECTION_FINALIZE
            if projected_first:
                prepare = prepare.replace(
                    "contraction_sw, nullptr, 1);",
                    "contraction_sw, nullptr, 1,\n"
                    "            need_x ? sx.data_ptr<Element>() : nullptr, need_x && slices > 1 ? nodes * Index(INPUT_SIZE) : 0);",
                    1,
                )
                source = (source.replace(
                    "        if (slices > 1) {\n"
                    "            if (sx.defined()) sx.zero_();\n"
                    "            if (sg.defined()) sg.zero_();\n"
                    "        }\n",
                    "        if (slices > 1 && sg.defined()) sg.zero_();\n", 1,
                ))
                contiguous = (all(width == channels for width in meta["path_channels"])
                              and all(offset == i * channels for i, offset in enumerate(meta["path_offsets"]))
                              and all(limits[basis] == channels for basis in range(len(weight_paths))))
                # Leave room in constant memory for other lookup tables.
                if contiguous and projection_constant_bytes(meta, weight_paths) <= 48 * 1024:
                    projection_source = use_contiguous_weight_rows(projection_source)
                    source = (source.replace(
                        "if (need_weights) sw = at::zeros_like(weights);",
                        "if (need_weights) sw = nodes ? at::empty_like(weights) : at::zeros_like(weights);", 1,
                    ))
            if staged_reverse:
                # Retain the ordinary projection planes for attribute gradients.
                projection_source = projection_source.replace(
                    "if (bw) projected[2 * BASIS_WEIGHT_SIZE + index] = second;",
                    "reinterpret_cast<float2*>(projected + 2 * BASIS_WEIGHT_SIZE)[index] = {value, direction};",
                    1,
                )
                prepare = prepare.replace("at::empty({2, BASIS_WEIGHT_SIZE}", "at::empty({4, BASIS_WEIGHT_SIZE}", 1)
            elif packed_reverse:
                from .double_backward import PACK_WEIGHT_JETS

                projection_source += PACK_WEIGHT_JETS
                prepare = prepare.replace(
                    "        auto projected = at::empty({2, BASIS_WEIGHT_SIZE}, weights.options());",
                    """        const Index mixed_count = nodes * (BASIS_WEIGHT_SIZE / NUM_ELEMENTS);
        auto projected = at::empty({2 * (BASIS_WEIGHT_SIZE + mixed_count)}, weights.options());"""
                ) + """        auto* mixed = reinterpret_cast<float2*>(projected_ptr + 2 * BASIS_WEIGHT_SIZE);
        pack_weight_jets<<<std::min<Index>((mixed_count + 255) / 256, 65535), 256, 0, stream>>>(
            attrs.data_ptr<Element>(), ra_ptr, projected_ptr, contraction_rw, mixed, mixed_count);
"""
    max_rows = short_rows
    if forward and not short_scope and (work_slices >= 16 or hot or prefixes or attribute_tile):
        # A grid-stride loop may advance one capped 256-thread grid past its last item.
        index_limit = 2**31 - 1 - 2**24
        weight_elements = meta["num_elements"] * max(weight_size, meta["weight_numel"])
        largest_row = max(meta["input_size"], meta["output_dim"], meta["input_dim"] * channels,
                          meta["num_elements"])
        if max(weight_elements, largest_row) <= index_limit:
            max_rows = index_limit // largest_row
            if hot or prefixes:
                from .forward import hot_cache_width

                width = hot_cache_width(hot, pairs, prefixes)
                if width:
                    per_atom = 4 * width * (cache_channels or channels)
                    max_rows = min(max_rows, max(1, (96 * 1024 * 1024) // per_atom))
    if forward:
        from .forward import forward_run_body

        forward_wrapper = forward_run_body(max_rows)
    else:
        forward_wrapper = ""
    component_metadata = (array("Component", "INPUT", component_layout(meta, "input")),
                          array("Component", "OUTPUT", component_layout(meta, "output")))
    if short_backward or direct_backward or packed_reverse or (wide_second and partition is None):
        component_metadata = tuple(table.replace("__device__ const ", "__device__ constexpr ", 1)
                                   for table in component_metadata)
    if attribute_tile:
        input_table, output_table = component_metadata
        component_metadata = input_table, output_table.replace("__device__ const ", "__device__ constexpr ", 1)
    if cut_metadata is None:
        cuts = balanced_cuts(work, max_slices, refine=aligned_channels, initial=compact_bounds)
        cut_metadata = array("int", "CUTS", cuts) + adjoint_metadata
        if partition_launches is not None:
            partition_launches[partition[0]] = supported_launch_geometry(
                cuts, group_limits, channel_tile, channel_tiles, max_slices)
        if mixed_pair_windows and partition is None and sparse_channel_windows(
                work, group_limits, channel_tile, channel_tiles, refine=aligned_channels):
            live_channels = [max(group_limits[first:last], default=0)
                             for first, last in zip(cuts, cuts[1:])]
            cut_metadata += "\n" + array("int", "CUT_LIMITS", live_channels)
            cut = "    const int cut = (gridDim.z - 1) * (MAX_SLICES + 1) + blockIdx.z;\n"
            channel = "    const int channel_begin = blockIdx.y * CHANNEL_TILE;\n"
            source = (source.replace(cut, "").replace(
                channel, channel + cut + "    if (channel_begin >= CUT_LIMITS[cut]) return;\n", 1))
    group_metadata = "" if mask_forward_groups else array("int", "LIMITS", group_limits)
    table_bytes = 4 * (max_slices * (max_slices + 1) + len(group_limits))
    if attribute_tile and table_bytes <= 16 * 1024:
        cut_metadata = cut_metadata.replace("__device__ const ", "__constant__ ", 1)
        group_metadata = group_metadata.replace("__device__ const ", "__constant__ ", 1)
    if direct_backward or (wide_second and partition is None):
        dispatch = "        for (int group = CUTS[cut]; group < CUTS[cut + 1]; ++group) {"
        if dispatch in source:
            loop_begin = source.index(dispatch)
            loop_end = source.index("\n    }", loop_begin)
            source = (source[:loop_begin] +
                              "        const int first = CUTS[cut], last = CUTS[cut + 1];\n$calls" +
                              source[loop_end:])
            calls = "\n".join(
                f"        if ({i} >= first && {i} < last && channel_begin < {limit}) "
                + code.split(": ", 1)[1].removesuffix(" break;")
                for i, (limit, code) in enumerate(zip(group_limits, calls.splitlines(), strict=True))
            ) if not direct_backward else render_backward_range(calls, group_limits, channels)
        source = (source.replace(
            "    for (int i = 0; i < INPUT_COMPONENTS; ++i)", "    #pragma unroll\n    for (int i = 0; i < INPUT_COMPONENTS; ++i)"
        ).replace("__device__ const int RETAINED_SLOT[]", "__device__ constexpr int RETAINED_SLOT[]"))
    if register_second:
        launch_bounds = "__launch_bounds__(THREADS, 2) "
    if projected_first or (wide_cta and partition is None and work_slices == 1):
        definitions = definitions.replace("__device__ __noinline__ void group_", "__device__ __forceinline__ void group_")
    if projected_first:
        from .double_backward import coalesced_adjoint, register_input_adjoint

        inputs = list(component_layout(meta, "input"))
        text = coalesced_adjoint(source, inputs, len(inputs), end_marker="    if (sa) {")
        if adjoint_registers:
            text, definitions, calls = register_input_adjoint(text, definitions, calls, adjoint_registers)
        # A complete channel warp reaching the contraction always has a live atom.
        if channel_tile == 32 and channels % channel_tile == 0:
            calls = calls.replace("channel, active, valid,", "channel, active, true,")
            definitions = re.sub(rf"\bvalid && channel < {channels}\b", "valid", definitions)
        source = text
    rendered = Template(source).substitute(
        component=CUDA_COMPONENT,
        launch_bounds=launch_bounds,
        constants="\n".join(f"constexpr int {name} = {value};" for name, value in constants.items()),
        metadata="\n".join((*component_metadata, cut_metadata, group_metadata)),
        weight_projection=projection_source,
        projection_end=PROJECTION_END if projection and partition is not None and not forward else "",
        projection_prepare=prepare,
        projection_finalize=finalize,
        groups=definitions,
        calls=calls,
        forward_run_body=forward_wrapper,
    )
    if max_rows is not None or packed_reverse:
        rendered = rendered.replace("using Index = int64_t;", "using Index = int32_t;", 1)
    if element_size == 8:
        rendered = rendered.replace("using Element = float;", "using Element = double;")
        rendered = rendered.replace("float2", "double2").replace("float4", "double4")
    if pipeline_weights:
        from .forward import preload_forward_attributes

        rendered = preload_forward_attributes(rendered, shared_mix=weight_batch > 1, pipeline_weights=True,
                                              defer_single_scale=defer_single_scale, active_groups=active_groups)
    if projected_shards:
        rendered = shard_projected_backward(rendered)
    register_first_adjoint = projected_first and adjoint_registers
    compact_first_attributes = projected_first or (wide_first and partition is not None)
    pair_planes = FIRST_PAIR_ADJOINT_SLOTS if compact_first_attributes and "pair_workspace" in definitions else 0
    if ((compact_first_attributes or second) and not (packed_reverse or register_second)
            and (register_first_adjoint or not projected_shards)):
        full_bytes = constants["SHARED_BYTES"]
        value_bytes = full_bytes - attributes * threads * element_size
        value_storage = str(value_bytes)
        if register_first_adjoint:
            value_bytes = (2 * input_dim - adjoint_registers + out_components + pair_planes) * plane_bytes
            tail = f" + {pair_planes}" if pair_planes else ""
            value_storage = (f"(2 * INPUT_COMPONENTS - {adjoint_registers} "
                             f"+ OUTPUT_COMPONENTS{tail}) * THREADS * sizeof(Element)")
        if 0 < value_bytes and shared_per_sm // (value_bytes + SHARED_RESERVE) > shared_per_sm // (full_bytes + SHARED_RESERVE):
            if pair_planes:
                # Pair adjoints are live even when the attribute gradient is absent.
                pair_anchor = r"(volatile Element\* pair_workspace = [^\n]+) \+ NUM_ELEMENTS(\) \* THREADS;)"
                attribute_anchor = r"(const Plane attr_sum\{[^\n]+)(\) \* THREADS\};)"
                rendered, moved = re.subn(pair_anchor, r"\1\2", rendered)
                assert moved == definitions.count("volatile Element* pair_workspace = ")
                rendered, moved = re.subn(attribute_anchor, rf"\g<1> + {pair_planes}\2", rendered)
                assert moved > 0
            rendered = rendered.replace(
                f"constexpr int SHARED_BYTES = {full_bytes};",
                f"constexpr int SHARED_BYTES = {full_bytes};\n"
                f"constexpr int VALUE_SHARED_BYTES = {value_storage};", 1)
            if partition is None:
                rendered = rendered.replace(
                    "Element* sa, Element* sg, Index nodes\n) {",
                    "Element* sa_arg, Element* sg, Index nodes\n) {\n"
                    "    auto* sa = WithAttributes ? sa_arg : nullptr;", 1)
                rendered = compact_attribute_launch(rendered)
                # Keep room for L1 when the value tile can meet its launch bound
                # with half the shared capacity. The dense entry keeps its budget.
                if (adaptive_second and launch_bounds
                        and 2 * target_blocks * (value_bytes + SHARED_RESERVE) <= shared_per_sm):
                    rendered = rendered.replace(
                        "contract<false>, cudaFuncAttributePreferredSharedMemoryCarveout,\n"
                        "                                       cudaSharedmemCarveoutMaxShared",
                        "contract<false>, cudaFuncAttributePreferredSharedMemoryCarveout,\n"
                        "                                       50", 1)
    if bounded_pair_windows:
        from .backward import schedule_resident_windows

        rendered = schedule_resident_windows(rendered, attributes, element_size)
    if register_second or resident_second:
        from .double_backward import bounded_second_entry, interleave_channels, private_second_source

        if register_second:
            rendered = private_second_source(rendered, meta, group_limits)
            rendered = rendered.replace("using Index = int64_t;", "using Index = int32_t;", 1)
        else:
            rendered = rendered.replace("4 * Index(resident_ctas) / tasks", "Index(resident_ctas) / tasks", 1)
            rendered = interleave_channels(rendered)
        largest_row = max(meta["input_size"], meta["output_dim"], attributes)
        rendered = bounded_second_entry(rendered, INDEX_HEADROOM // largest_row)
        rendered = rendered.replace('m.def("run", &run);', 'm.def("run", &run_bounded);', 1)
    if wide_reverse:
        rendered = wide_reverse_attributes(rendered)
    if constants["SHARED_BYTES"] > shared_memory_budget(meta):
        return None
    if partition is None and constants["SHARED_BYTES"] > default_shared:
        rendered = opt_in_contract_shared_memory(rendered)
    return rendered
