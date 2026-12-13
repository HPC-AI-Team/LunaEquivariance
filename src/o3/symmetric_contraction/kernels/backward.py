"""Generate first derivatives of symmetric contractions."""

import re
from math import isqrt

from . import cg_emit
from .utils import (
    CGPreparation, REVERSE_STATIC_WORK_LIMIT, angular_rows, cg_path_limits, shared_memory_budget,
)


def make_backward_source(meta, dtype="float32", *, preparation=None):
    """Emit feature and parameter gradients of the factored contraction."""
    from .cg import make_cg_source
    from .segmented import FIRST_REVERSE_SPLIT_WORK, first_reverse_requires_compact_workspace

    if preparation is None:
        preparation = CGPreparation(meta)
    fp32 = str(dtype).removeprefix("torch.") not in ("float64", "double")
    has_dag = "cg_dag" in meta
    reduced = has_dag and meta.get("use_reduced_cg")
    work = meta["num_paths"] * meta["input_dim"] if reduced else 0
    short_work = work <= 8192
    degree = max((root["degree"] for root in meta["cg_dag"]["roots"]), default=0) if reduced else 0
    words = work * meta.get("element_size", 4) // 4
    # Wide-element projections expand the generated reverse walk. Keep the
    # existing bounded walk when a private projection exceeds a compile unit.
    cubic = degree >= 3 and (fp32 or words <= FIRST_REVERSE_SPLIT_WORK)
    short_double = reduced and not fp32 and short_work
    segmented_first = fp32 and work > REVERSE_STATIC_WORK_LIMIT
    if segmented_first:
        source = preparation.segmented("backward")
        if source is not None:
            return source
    prefer_projection = (short_double and degree == 3
                         and preparation.cubic_projection_saves_work(cg_path_limits(meta), weight_passes=2))
    projected = preparation.segmented("backward", recouple_cubic=True) if prefer_projection else None
    if isinstance(projected, str):
        return projected
    def select_segmented(cg_layout):
        compact = not fp32 and not short_work if cg_layout is None else short_work and all(
            width == meta["channels"] for width in (*meta["input_channels"], *meta["output_channels"])
        )
        if cubic and compact:
            limits = cg_path_limits(meta)
            weight_passes = 2 if cg_layout is None else meta["num_elements"]
            if ((cg_layout is None or preparation.recouple(limits) is None)
                    and preparation.cubic_projection_saves_work(limits, weight_passes=weight_passes)):
                source = preparation.segmented("backward", recouple_cubic=True, retain_features=False)
                if source is not None:
                    return source
        if cg_layout is not None:
            return None
        wide_walk = words > FIRST_REVERSE_SPLIT_WORK and first_reverse_requires_compact_workspace(meta)
        if not segmented_first and has_dag and (fp32 or short_double or wide_walk):
            source = preparation.segmented("backward")
            if source is not None and (fp32 or wide_walk or isinstance(source, str)):
                return source
        if reduced and (not fp32 or (cubic and short_work)):
            source = preparation.segmented("backward", short_backward=True, allow_recoupling=False)
            if source is not None:
                return source
        if cubic:
            return projected if prefer_projection else preparation.segmented("backward", recouple_cubic=True)
        return None

    return make_cg_source(meta, 1, preparation, select_source=select_segmented)


def stage_short_adjoint_writeback(source, meta, constants, bounds, minimum_blocks, layout, widths, *,
                                  threads, channel_tile, sparse_channels, private_scope):
    """Coalesce input gradient stores when a private walk leaves room for a shared tile."""
    element_size = meta.get("element_size", 4)
    if not (element_size == 4 and sparse_channels and private_scope and constants["COMPLETE_INPUT"]
            and not constants["STREAM_GRADIENTS"] and channel_tile == threads == 32
            and constants["SHARED_BYTES"] == 0
            and 2 * meta["input_dim"] * threads * element_size <= shared_memory_budget(meta, 2)):
        return source

    rows = angular_rows(layout, widths)
    if not cg_emit.coalescing_reduces_sectors(rows):
        return source

    # Store the tile through shared memory with one or two atom rows per block.
    kernel = f"__global__ {bounds} void contract("
    staged_bounds = f"__launch_bounds__(2 * THREADS, {max(1, minimum_blocks // 2)})"
    source = source.replace(kernel, f"__global__ {staged_bounds} void contract(", 1)
    source = source.replace("BatchIndex(blockIdx.x) * (THREADS / CHANNEL_TILE)",
                            "BatchIndex(blockIdx.x) * (int(blockDim.x) / CHANNEL_TILE)", 1)
    staging_bytes = "2 * THREADS * INPUT_COMPONENTS * sizeof(Element)"
    source = re.sub(
        r"^    C10_CUDA_CHECK\(cudaFuncSetAttribute\(contract, cudaFuncAttributePreferredSharedMemoryCarveout, [^)]+\)\);\n",
        "", source, count=1, flags=re.MULTILINE,
    )
    source = source.replace(
        "cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES)",
        f"cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES + {staging_bytes})",
        1,
    )
    source = source.replace("(&ctas, contract, THREADS, COHORTS[i].shared)",
                            "(&ctas, contract, THREADS, COHORTS[i].shared "
                            "+ THREADS * INPUT_COMPONENTS * sizeof(Element))")
    raw = "const RawFeatures raw{x, rx, bx, dx, drx, atom, channel, valid};"
    source = source.replace(
        raw, raw + "\n    Element* const gradient_tile = storage + launch.shared / sizeof(Element) + "
        "(threadIdx.x / CHANNEL_TILE) * INPUT_COMPONENTS * CHANNEL_TILE;", 1,
    )
    source = cg_emit.replace_finish_input(source, """    __device__ __forceinline__
    void finish_input(int i, Component c, RawFeatures raw, Element* tile, int first, int component) const {
        if (raw.dx && c.contains(raw.channel)) {
            const int lane = threadIdx.x % CHANNEL_TILE;
            tile[first * CHANNEL_TILE + lane * c.stride + component] = dx.read(i).x;
        }
    }""", rows, arguments="gradient_tile, ")
    begin = source.index("void register_group_0(")
    end = source.index(") {", begin)
    source = source[:end] + ", Element* gradient_tile = nullptr" + source[end:]
    source = source.replace("PRIVATE_PLANES ? local_planes : nullptr, raw);",
                            "PRIVATE_PLANES ? local_planes : nullptr, raw, gradient_tile);")
    source = source.replace("if constexpr (STREAM_GRADIENTS) {", "{")
    stores = cg_emit.coalesced_adjoint_writes(rows, scalar=True)
    code = "    if (dx && atom < atoms) {\n        __syncwarp();\n" + stores + "\n    }\n"
    begin = source.index("    if (REVERSE && !STREAM_GRADIENTS && valid && (dx")
    end = source.index("    if (WRITE_OUTPUT && valid && dg)", begin)
    source = source[:begin] + code + source[end:]
    return source.replace(
        "contract<<<dim3(tiles, launch.channel_tiles, launch.slices), THREADS, launch.shared,",
        "const Index owner_ctas = tiles * launch.channel_tiles;\n"
        "                const int rows = 1 + (owner_ctas > 2 * launch.resident);\n"
        "                const int threads = rows * THREADS;\n"
        "                const auto blocks = (tiles + rows - 1) / rows;\n"
        "                contract<<<dim3(blocks, launch.channel_tiles, launch.slices), threads, "
        "launch.shared + threads * INPUT_COMPONENTS * sizeof(Element),",
        1,
    )



def segmented_wave_schedule(work, limits, channel_tile, channel_tiles, work_slices, *,
                            recouple_cubic, words_per_element=1):
    total_work = sum(work)
    covered_work = sum(cost * ((limit + channel_tile - 1) // channel_tile)
                       for cost, limit in zip(work, limits, strict=True))
    if recouple_cubic:
        # Splitting duplicates the raw adjoint plane. Fill a resident grid with productive tiles first.
        waves = f"""        const int work_windows = {total_work};
        const double productive_tiles = double(tiles) * {covered_work} / work_windows;
        const int wave_slices = int(resident_ctas / productive_tiles);"""
        slices = "wave_slices"
        if words_per_element > 1:
            from .segmented import TERMS_PER_SLICE

            useful_work = (covered_work + channel_tiles - 1) // channel_tiles
            issued_work = total_work + (words_per_element - 1) * useful_work
            if issued_work > TERMS_PER_SLICE:
                waves += f"""
        const double occupancy = resident_ctas / productive_tiles;
        const double workload = double({issued_work}) / {TERMS_PER_SLICE};"""
                support = TERMS_PER_SLICE * channel_tiles * total_work
                useful_replay = (issued_work - TERMS_PER_SLICE) * covered_work
                # Below this bound the new allowance fits the original cap at every occupancy.
                if useful_replay**2 > 3 * support**2:
                    waves += """
        const double concurrency = std::sqrt(occupancy);
        const double replay_work = (workload - 1) * productive_tiles / tasks;
        const int replay_limit = std::max(1 + int(3 * occupancy), int(std::ceil(replay_work * concurrency)));
        const int contraction_slices = std::min(int(std::ceil(workload * concurrency)), replay_limit);"""
                else:
                    waves += """
        const int contraction_slices = std::min(int(std::ceil(workload * std::sqrt(occupancy))),
                                                1 + int(3 * occupancy));"""
                slices = "std::max(wave_slices, contraction_slices)"
        return waves + f"\n        const int slices = std::clamp({slices}, 1, MAX_SLICES);"

    dense_work = channel_tiles * total_work
    supported_windows = (16 * covered_work + dense_work - 1) // dense_work
    window_floor = min(16, max(work_slices, supported_windows))
    short_work = work_slices <= 6
    if short_work and 4 * covered_work > 3 * dense_work:
        schedule = """        const int resident_slices = int((resident_ctas + 2 * tasks - 1) / (2 * tasks));
        const int work_slices = tasks >= resident_ctas / 2 ? WORK_SLICES : WORK_SLICES / 2;
        const int short_slices = std::max(3, std::max(resident_slices, work_slices));
        const int wave_slices = 8 * tasks >= resident_ctas ? short_slices : parallel_slices;"""
    else:
        # Multiple atom rows repeat feature and adjoint traffic when the grid is split.
        waves = 16 if short_work else 8
        bounded = ("std::min(parallel_slices, resident_waves)" if short_work else
                   "NODE_TILE == 1 ? parallel_slices : std::min(parallel_slices, std::max(WORK_SLICES, resident_waves))")
        schedule = f"""        const int resident_waves = int(({waves} * Index(resident_ctas) + tasks - 1) / tasks);
        const int wave_slices = {bounded};"""
    return f"""        const int work_windows = std::max({window_floor}, (WORK_SLICES + 1) / 2);
        const int parallel_slices = int(std::ceil(work_windows * std::sqrt(double(resident_ctas) / tasks)));
{schedule}
        const int slices = std::clamp(wave_slices, 1, MAX_SLICES);"""


SHORT_CLEAR = r"""
struct ZeroRange { Element* values; Index size; };

__global__ void clear_gradients(
    ZeroRange x, ZeroRange w, ZeroRange a, Index x_blocks, Index w_blocks
) {
    constexpr int width = 4;
    Index block = blockIdx.x;
    ZeroRange range = x;
    if (block >= x_blocks) {
        block -= x_blocks;
        range = w;
        if (block >= w_blocks) {
            block -= w_blocks;
            range = a;
        }
    }
    const Index first = width * (block * blockDim.x + threadIdx.x);
    if (first + width <= range.size) {
        reinterpret_cast<float4*>(range.values)[first / width] = make_float4(0, 0, 0, 0);
    } else {
        for (Index i = first; i < range.size; ++i) range.values[i] = 0;
    }
}

void clear_gradients(at::Tensor x, at::Tensor w, at::Tensor a, bool clear_x, cudaStream_t stream) {
    auto range = [](const at::Tensor& tensor, bool clear) -> ZeroRange {
        if (!clear || !tensor.defined()) return {nullptr, 0};
        return {tensor.data_ptr<Element>(), tensor.numel()};
    };
    constexpr Index stride = 128 * 4;
    auto blocks = [&](Index size) { return (size + stride - 1) / stride; };
    const auto dx = range(x, clear_x), dw = range(w, true), da = range(a, true);
    const Index x_blocks = blocks(dx.size), w_blocks = blocks(dw.size);
    const Index total = x_blocks + w_blocks + blocks(da.size);
    if (total)
        clear_gradients<<<total, 128, 0, stream>>>(dx, dw, da, x_blocks, w_blocks);
}
"""


def channel_slice_counts(live, work, levels):
    """Reassign each slice increment to the channel tile with the most work per slice."""
    parts = [1] * len(live)
    for level in range(levels):
        if level:
            for _ in live:
                available = (ch for ch, groups in enumerate(live) if parts[ch] < len(groups))
                channel = max(available, key=lambda ch: work[ch] / parts[ch], default=None)
                if channel is None:
                    break
                parts[channel] += 1
        yield tuple(parts)


def ordered_slices(live, work, count):
    buckets = [[] for _ in range(count)]
    costs = [0] * count
    for group in sorted(live, key=lambda group: (-work[group], group)):
        part = costs.index(min(costs))
        buckets[part].append(group)
        costs[part] += work[group]
    return [tuple(sorted(groups)) for groups in buckets]


def channel_windows(work, limits, channel_tiles, channel_tile, input_dim, max_slices, array):
    live = [[i for i, limit in enumerate(limits) if ch * channel_tile < limit]
            for ch in range(channel_tiles)]
    active_work = [sum(work[i] for i in groups) for groups in live]
    dominant = max(active_work)
    # Balance per-slice CG work with replication of input and adjoint planes.
    plane_work = 2 * input_dim
    level = max(1, min(max_slices, (isqrt(4 * dominant // plane_work) + 1) // 2))
    # Keep the call sites static while they fit a short instruction window.
    direct = level * sum(map(len, live)) <= 96
    if direct:
        level = max(1, min(level, isqrt(dominant // plane_work)))

    entries, offsets, order, planned = [], [0], [], []
    for width in range(1, level + 1):
        for ch, (groups, cost) in enumerate(zip(live, active_work, strict=True)):
            count = min(len(groups), max(1, (width * cost + dominant // 2) // dominant))
            for group in ordered_slices(groups, work, count) if count else [()]:
                start = len(order)
                order.extend(group)
                entries.append((ch, start, len(order), max(1, count)))
                planned.append(group)
        offsets.append(len(entries))
    if max(b - a for a, b in zip(offsets, offsets[1:])) > 65535:
        return None
    sources = ["struct Slice { int channel, begin, end, parts; };\n", array("Slice", "CUTS", entries),
               f"constexpr int CUT_OFFSETS[] = {{{', '.join(map(str, offsets))}}};\n"]
    if not direct:
        sources.append(array("int", "GROUP_ORDER", order))
    return "".join(sources), level, planned if direct else None


def schedule_resident_windows(rendered, attributes, element_size):
    if attributes <= 8:
        # Dense rows share the same weight mix without a per-element bit scan.
        mixed = "double2" if element_size == 8 else "float2"
        start = rendered.index("    while (active) {", rendered.index(f"{mixed} mixed{{0, 0}};"))
        begin = rendered.index("        const Index index", start)
        end = rendered.index("        active &= active - 1;", begin)
        row = "".join("    " + line for line in rendered[begin:end].splitlines(keepends=True))
        dense = ("    if (active == (1u << NUM_ELEMENTS) - 1) {\n"
                 "        #pragma unroll\n"
                 "        for (int element = 0; element < NUM_ELEMENTS; ++element) {\n"
                 + row + "        }\n        return mixed;\n    }\n")
        rendered = rendered[:start] + dense + rendered[start:]
    # Bound the smallest grid by the ready CTAs before creating more code windows.
    standard = "const int slices = std::clamp(wave_slices, 1, MAX_SLICES);"
    policy = """const int quantum = work_windows / 2;
        const int remainder = wave_slices % quantum;
        const bool align_windows = wave_slices >= 3 * work_windows + quantum && remainder <= quantum / 2;
        auto wave_slack = [tasks, available_ctas](int cuts) {
            const auto tail = (tasks * cuts) % available_ctas;
            return std::min(tail, Index(available_ctas) - tail);
        };
        int scheduled_slices = wave_slices;
        for (int next : {wave_slices - 1, wave_slices + 1})
            if (next > 0 && next <= MAX_SLICES && wave_slack(next) < wave_slack(scheduled_slices))
                scheduled_slices = next;
        const int cuts = tasks <= available_ctas / (3 * work_windows) ? 2 * work_windows
            : scheduled_slices - (align_windows ? remainder : 0);
        const int slices = std::clamp(cuts, 1, MAX_SLICES);"""
    assert rendered.count(standard) == 1
    rendered = rendered.replace(standard, policy, 1)
    return rendered


def launch_short_backward(text, calls, direct_windows):
    begin = text.index("        const int work_windows = ")
    end = text.index("        const int slices = ", begin)
    text = text[:begin] + (
        "        const int wave_slices = int((3 * Index(available_ctas) + 2 * tiles - 1) / (2 * tiles));\n"
    ) + text[end:]
    text = text.replace("        const Index tasks = tiles * CHANNEL_TILES;\n", "", 1)
    text = text.replace("Element value) {\n    if (gridDim.z == 1)",
                        "Element value, bool exclusive) {\n    if (exclusive)", 1)
    text = text.replace("Element* sg, Index nodes\n)", "Element* sg, Index nodes, int cut_start\n)", 1)
    text = text.replace("const int channel_begin = blockIdx.y * CHANNEL_TILE;",
                        "const Slice slice = CUTS[cut_start + blockIdx.y];\n    const int channel_begin = slice.channel * CHANNEL_TILE;", 1)
    text = text.replace("    const int cut = (gridDim.z - 1) * (MAX_SLICES + 1) + blockIdx.z;\n", "", 1)
    if direct_windows is None:
        text = text.replace(
            "for (int group = CUTS[cut]; group < CUTS[cut + 1]; ++group) {\n"
            "            if (channel_begin >= LIMITS[group]) continue;",
            "for (int window = slice.begin; window < slice.end; ++window) {\n"
            "            const int group = GROUP_ORDER[window];", 1)
    else:
        begin = text.index("        for (int group = CUTS[cut]")
        end = text.index("    if (valid && sx)", begin)
        group_calls = [line.strip().split(": ", 1)[1].removesuffix(" break;")
                       for line in calls.splitlines()]
        cases = {}
        for index, groups in enumerate(direct_windows):
            cases.setdefault(groups, []).append(index)
        body = ["        switch (cut_start + blockIdx.y) {"]
        for groups, indices in cases.items():
            body.extend(f"        case {i}:" for i in indices)
            body.extend("            " + group_calls[i] for i in groups)
            body.append("            break;")
        body.extend(("        }", "    }", ""))
        text = text[:begin] + "\n".join(body) + text[end:]
    text = text.replace("store(sx + index, feature_sum[i]);", "store(sx + index, feature_sum[i], slice.parts == 1);", 1)
    text = text.replace("dim3(tiles, CHANNEL_TILES, slices)", "dim3(tiles, CUT_OFFSETS[slices] - CUT_OFFSETS[slices - 1])")
    text = text.replace("            nodes);", "            nodes, CUT_OFFSETS[slices - 1]);")
    text = text.replace("#include <ATen/ops/empty.h>", "#include <ATen/ops/empty.h>\n#include <ATen/ops/empty_like.h>", 1)
    text = text.replace("int resident_ctas = 0;", SHORT_CLEAR + "\nint resident_ctas = 0;")
    text = text.replace(
        "    if (need_x) sx = at::zeros_like(x);\n"
        "    if (need_weights) sw = at::zeros_like(weights);\n"
        "    if (need_attrs) sa = at::zeros_like(attrs);",
        "    if (need_x) sx = at::empty_like(x);\n"
        "    if (need_weights) sw = at::empty_like(weights);\n"
        "    if (need_attrs) sa = at::empty_like(attrs);", 1)
    text = text.replace(
        "    if (nodes > 0 && (need_x || need_weights || need_attrs || need_grad_out)) {\n"
        "        const auto stream = at::cuda::getCurrentCUDAStream();",
        "    const auto stream = at::cuda::getCurrentCUDAStream();\n"
        "    if (nodes == 0) clear_gradients(sx, sw, sa, true, stream);\n"
        "    if (nodes > 0 && (need_x || need_weights || need_attrs || need_grad_out)) {", 1)
    text = text.replace("        const auto* rx_ptr =",
                        "        clear_gradients(sx, sw, sa, slices > 1, stream);\n        const auto* rx_ptr =", 1)
    for limit in ("INPUT_COMPONENTS", "OUTPUT_COMPONENTS"):
        loop = f"for (int i = 0; i < {limit}; ++i)"
        for leading in ("    ", "        "):
            text = text.replace(f"\n{leading}{loop}", f"\n{leading}#pragma unroll\n{leading}{loop}")
    return text
