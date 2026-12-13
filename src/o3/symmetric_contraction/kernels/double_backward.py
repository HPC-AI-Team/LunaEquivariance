"""Generate second derivatives of symmetric contractions."""

import re
from collections import Counter
from itertools import accumulate
from string import Template
from textwrap import indent

from . import cg_emit
from .cg_emit import (
    SEGMENTED_GROUP as GROUP, SEGMENTED_OPERAND as OPERAND, rewrite_retained_operands,
    segmented_input_order as second_input_order,
)
from .utils import (
    CACHE_ACCESS_COST, CGPreparation, angular_rows, angular_spans, cg_path_limits,
    channel_tile_loop, component_layout, shared_memory_budget,
)


def make_double_backward_source(meta, dtype="float32", *, preparation=None):
    """Emit the second derivative over the shared CG layouts."""
    from .cg import plan_contraction, make_cg_source

    if preparation is None:
        preparation = CGPreparation(meta)

    def single_slice(source):
        return isinstance(source, str) and "constexpr int WORK_SLICES = 1;" in source

    def select_source(cg_layout):
        if cg_layout is None and "cg_dag" in meta:
            cache = meta.get("l2_cache_bytes", 0)
            work = 2 * meta["num_paths"] * meta["input_dim"]
            if cache and work >= 1 << 18:
                staged = plan_contraction(dict(meta, fill_staged_grid=True), 2, preparation)
                # The live pair values and adjoints share cache during the prefix walk.
                if staged is not None and 0 < 2 * staged.pair_bytes_per_atom <= cache:
                    return staged.source
        if cg_layout is not None and not cg_layout.register_waves:
            if (cg_layout.staged_primals
                    and preparation.cubic_projection_saves_work(cg_path_limits(meta), weight_passes=3)):
                source = preparation.segmented("double_backward", recouple_cubic=True, choose_cohorts=True)
                if single_slice(source):
                    return source
            return None
        if "cg_dag" in meta:
            source = preparation.segmented("double_backward", choose_cohorts=True)
            if source is None:
                return preparation.segmented("double_backward", recouple_cubic=True, choose_cohorts=True)
            if cg_layout is None or single_slice(source):
                return source
        return None

    return make_cg_source(meta, 2, preparation, select_source=select_source)


def stage_private_primals(source, meta, constants, *, shared_private_attrs, compact_scope, scope_work,
                          shared_limit, threads, min_blocks):
    """Move long-lived, infrequently read primal Jets into spare shared slots."""
    from .cg import PROJECTED_VALUE_GROUP_WORK

    if not (shared_private_attrs and constants["COMPLETE_INPUT"] and not compact_scope
            and scope_work > PROJECTED_VALUE_GROUP_WORK):
        return source, False

    # Retain the register-limited residency even with attribute gradients.
    available = min(shared_limit, shared_memory_budget(meta, max(1, min_blocks)))
    element_size = meta.get("element_size", 4)
    components = meta["input_dim"]
    capacity = min(components // 3, (available - constants["SHARED_BYTES"]) // (2 * threads * element_size))
    if capacity <= 0:
        return source, False

    register_walk = cg_emit.REGISTER_GROUP.search(source)[3]
    reads = {i: [] for i in range(components)}
    for position, match in enumerate(cg_emit.INPUT_READ.finditer(register_walk)):
        reads[int(match[1])].append(position)
    used = [i for i, positions in reads.items() if positions]
    slots = sorted(used, key=lambda i: (len(reads[i]), reads[i][0] - reads[i][-1]))[:capacity]
    if not slots:
        return source, False
    source = cg_emit.stage_shared_input_adjoints(source, slots, components, 0, primal=True)
    shared = f"{2 * len(slots)} * THREADS * sizeof(Element)"
    source = re.sub(r"(constexpr int SHARED_BYTES = \d+);", rf"\1 + {shared};", source, count=1)
    start = source.index("static constexpr Cohort COHORTS[]")
    end = source.index("};", start)
    cohort = re.sub(r"(\{0, \d+, \d+, \d+, )\d+(, \d+, \d+\},)",
                    r"\g<1>SHARED_BYTES\2", source[start:end], count=1)
    return source[:start] + cohort + source[end:], True



def second_reload_test(definitions, inputs, work, coverage):
    """Price additional cold loads once for a sequence of residency trials."""
    groups = GROUP.split(definitions)[1:]
    if len(groups) != len(work):
        return lambda *_: False
    loads = Counter()
    for group, tiles in zip(groups, coverage, strict=True):
        for _, component in {(field, int(i)) for field, i in OPERAND.findall(group)}:
            loads[component] += tiles
    prefix = tuple(accumulate((loads[i] for i in second_input_order(definitions, inputs)), initial=0))
    active_terms = sum(cost * tiles for cost, tiles in zip(work, coverage, strict=True))

    def fits(previous, retained, resident, extra_blocks=1):
        # Each primal and directional product takes three fused multiply-adds.
        return CACHE_ACCESS_COST * resident * (prefix[previous] - prefix[retained]) <= 3 * extra_blocks * active_terms

    return fits


def adjoint_work(definitions, work, coverage):
    bodies = GROUP.split(definitions)[1:]
    supports = [sum(1 << int(i) for i in set(re.findall(r"\bfeature_sum\[(\d+)\]", body))) for body in bodies]
    emitted = (body.count("fma(") + body.count(" * ") + body.count("feature_sum[") + body.count("output_sum[")
               for body in bodies)
    logical = [cost * tiles for cost, tiles in zip(work, coverage, strict=True)]
    issued = [cost * tiles for cost, tiles in zip(emitted, coverage, strict=True)]
    logical_total, issued_total = sum(logical), sum(issued)
    return supports, [a * issued_total + b * logical_total for a, b in zip(logical, issued, strict=True)]


def partition_adjoints(supports, costs, width, max_slices):
    """Pack constrained groups first and balance the work among fitting slices."""
    if any(mask.bit_count() > width for mask in supports):
        return ()
    order = sorted(range(len(supports)), key=lambda i: (
        -sum((supports[i] | mask).bit_count() > width for mask in supports),
        -supports[i].bit_count(), -costs[i], i,
    ))
    parts = []
    for i in order:
        support = supports[i]
        fitting = (j for j, (mask, _, _) in enumerate(parts) if (mask | support).bit_count() <= width)
        owner = min(fitting, key=lambda j: (parts[j][1], (support & ~parts[j][0]).bit_count(), j),
                    default=len(parts))
        if owner == len(parts):
            if len(parts) == max_slices:
                return ()
            parts.append((0, 0, []))
        mask, load, groups = parts[owner]
        parts[owner] = mask | support, load + costs[i], [*groups, i]
    return tuple((sorted(groups), mask) for mask, _, groups in parts) if len(parts) > 1 else ()


def retain_second_features(text, definitions, calls, meta, capacity):
    kept = second_input_order(definitions, meta["input_dim"])[:capacity]
    slots = {i: j for j, i in enumerate(kept)}

    def remap_planes(code):
        return (code.replace("2 * INPUT_COMPONENTS", "2 * RETAINED_INPUT")
                .replace("3 * INPUT_COMPONENTS", "(2 * RETAINED_INPUT + INPUT_COMPONENTS)")
                .replace("const Plane direction{int(threadIdx.x) + INPUT_COMPONENTS * THREADS}",
                         "const Plane direction{int(threadIdx.x) + RETAINED_INPUT * THREADS}"))

    descriptors = tuple(component_layout(meta, "input"))

    def load(field, component):
        offset, stride, width = descriptors[component]
        array = "x" if field == "feature" else "rx"
        valid = "valid" if array == "x" else "valid && rx"
        return (f"{valid} && channel < {width}"
                f" ? __ldg({array} + node * INPUT_SIZE + {offset} + Index(channel) * {stride}) : Element(0)")

    definitions = remap_planes(rewrite_retained_operands(definitions, slots, load))
    definitions = definitions.replace("unsigned active, bool valid\n",
                                      "unsigned active, bool valid, const Element* x, const Element* rx\n")
    calls = calls.replace("channel, active, valid);", "channel, active, valid, x, rx);")
    ids = ", ".join(str(slots.get(i, -1)) for i in range(meta["input_dim"]))
    text = remap_planes(text).replace(
        "$metadata\n",
        f"$metadata\nconstexpr int RETAINED_INPUT = {capacity};\n"
        f"__device__ const int RETAINED_SLOT[] = {{{ids}}};\n",
        1,
    )
    old = (
        "        feature[i] = live ? x[index] : Element(0);\n"
        "        direction[i] = live && rx ? rx[index] : Element(0);"
    )
    new = (
        "        const int slot = RETAINED_SLOT[i];\n"
        "        if (slot >= 0) {\n"
        "            feature[slot] = live ? x[index] : Element(0);\n"
        "            direction[slot] = live && rx ? rx[index] : Element(0);\n"
        "        }"
    )
    return once(text, old, new), definitions, calls


def once(code, old, new):
    assert code.count(old) == 1, (old[:80], code.count(old))
    return code.replace(old, new, 1)


def packed_weight_reads(code, pair_type):
    mark = f"template<bool ReadOnly = false>\n__device__ __forceinline__ {pair_type} mix_weights("
    loader = """__device__ __forceinline__ $pair_type projected_at(const Element* weights, Index index) {
    return __ldg(reinterpret_cast<const $pair_type*>(weights) + index);
}

"""
    code = once(code, mark, Template(loader).substitute(pair_type=pair_type) + mark)
    code = once(code, "        const Element value = read_mix_value<ReadOnly>(weights + index);", """        const auto projected = projected_at(weights, index);
        const Element value = projected.x;""")
    code = once(code, "        if (rw) mixed.y = fma(a, read_mix_value<ReadOnly>(rw + index), mixed.y);", "        if (rw) mixed.y = fma(a, projected.y, mixed.y);")
    code = once(code, """            Element contribution = weights[index] * tangent;
            if (rw) contribution = fma(rw[index], product, contribution);""",
        """            const auto projected = projected_at(weights, index);
            Element contribution = projected.x * tangent;
            if (rw) contribution = fma(projected.y, product, contribution);""")
    code = once(code, """    return {a.value * read_mix_value<SECOND_BACKWARD>(weights + i),
            rw ? a.value * read_mix_value<SECOND_BACKWARD>(rw + i) : Element(0)};""",
                "    const auto projected = projected_at(weights, i);\n    return {a.value * projected.x, a.value * projected.y};")
    return code

def share_sparse_state(code):
    code = re.sub(r"\n    if \(!__any_sync\(0xffffffffu, valid && \(active \|\| need_attrs\)\)\) return;\n"
                  r"    const auto attributes = sparse_attributes\(attrs, ra, sw, need_attrs, node, active, valid\);\n",
                  "\n", code)
    code = re.sub(r"(void group_\d+\([^}]+?Element\* planes)\n", r"\1, SparseAttributes attributes\n", code)
    code = re.sub(r"(group_\d+<WithAttributes>\([^;]+valid, planes)\);", r"\1, attributes);", code)
    code = once(code, "    if (__any_sync(0xffffffffu, active != 0 || sa)) {", """    if (__any_sync(0xffffffffu, active != 0 || sa)) {
        const auto attributes = sparse_attributes(attrs, WithAttributes ? ra : nullptr, sw, WithAttributes && sa, node, active, valid);""")
    return code

def scalar_private_planes(code):
    start = code.index("struct Plane {")
    end = code.index("\n};", start) + 3
    code = code[:start] + """struct Plane {
    Element* local;
    __device__ __forceinline__ Plane(Element* local_) : local(local_) {}
    __device__ __forceinline__ Element& operator[](int i) const {
        return local[i];
    }
};""" + code[end:]
    return code

def matching_peers(code):
    return once(code, "    const unsigned peers = __match_any_sync(warp, (element + 1) * CHANNEL_TILE + lane % CHANNEL_TILE);",
        """    const unsigned peers = CHANNEL_TILE == 32 ? 1u << lane
        : __match_any_sync(warp, (element + 1) * CHANNEL_TILE + lane % CHANNEL_TILE);""")

def interleave_channels(code):
    code = once(code, "const int channel_begin = blockIdx.y * CHANNEL_TILE;",
                "const int channel_begin = (blockIdx.x % CHANNEL_TILES) * CHANNEL_TILE;")
    code = once(code, "const Index node = Index(blockIdx.x) * NODE_TILE",
                "const Index node = Index(blockIdx.x / CHANNEL_TILES) * NODE_TILE")
    assert "dim3(tiles, CHANNEL_TILES, slices)" in code
    return code.replace("dim3(tiles, CHANNEL_TILES, slices)", "dim3(tiles * CHANNEL_TILES, 1, slices)")

def independent_sparse_mixing(code):
    code = once(code, "__all_sync(warp, sw && !need_attrs", "__all_sync(warp, !need_attrs")
    start = code.index("__device__ __forceinline__ void jet_weight_gradient(")
    head = code[:start]
    body = code[start:]
    mark = '    if (!a.enabled) {\n        gradient_without_attributes'
    body = once(body, mark, '    if (!sw) return;\n' + mark)
    return head + body

def adjoint_writeback(rows, element_size):
    staging, vector, scalar = [], [], []
    vector_width = 16 // element_size
    vector_type = "float4" if element_size == 4 else "double2"
    for first, width, offset, channels in rows:
        assert offset % vector_width == 0 and channels % vector_width == 0
        staging.append(f"""        #pragma unroll
        for (int i = 0; i < {width}; ++i)
            tile[{first} * CHANNEL_TILE + channel_lane * {width} + i] = feature_sum[{first} + i];
""")
        vector_store = channel_tile_loop(f"({width} + {vector_width - 1}) / {vector_width}",
                                         f"if (item < active * {width} / {vector_width}) dst[item] = src[item];",
                                         lane="channel_lane")
        vector.append(f"""            {{
                const int active = min(CHANNEL_TILE, {channels} - channel_begin);
                const auto* src = reinterpret_cast<const {vector_type}*>(tile + {first} * CHANNEL_TILE);
                auto* dst = reinterpret_cast<{vector_type}*>(sx + node * INPUT_SIZE + {offset} + channel_begin * {width});
{indent(vector_store, '                ')}
            }}
""")
        scalar_store = channel_tile_loop(width, f"""if (item < active * {width}) {{
    const Index address = node * INPUT_SIZE + {offset} + channel_begin * {width} + item;
    store(sx + address, tile[{first} * CHANNEL_TILE + item]);
}}""", lane="channel_lane")
        scalar.append(f"""                {{
                    const int active = min(CHANNEL_TILE, {channels} - channel_begin);
{indent(scalar_store, '                    ')}
                }}
""")
    return f"""    if (sx) {{
        auto* tile = workspace + (threadIdx.x / CHANNEL_TILE) * INPUT_COMPONENTS * CHANNEL_TILE;
{''.join(staging)}        __syncwarp(mask);
        if (node < nodes) {{
            if (gridDim.z == 1) {{
{''.join(vector)}            }} else {{
{''.join(scalar)}            }}
        }}
    }}
"""

def private_second_source(code, meta, group_limits):
    # Reuse the segmented contraction's CG bodies in a single private scope.
    first = code.index("    if (__any_sync(0xffffffffu, active != 0 || sa)) {\n        for (int group")
    end = code.index("    if (valid && sx)", first)
    calls = re.findall(r"case (\d+): (group_\d+<WithAttributes>\([^;]+\)); break;", code[first:end])
    assert len(calls) == len(group_limits)
    walk = "\n".join(
        f"        if (first_group <= {i} && {i} < last_group)\n            {call};"
        for i, call in calls
    )
    code = (code[:first] + f"""    const int first_group = gridDim.z == 1 ? 0 : CUTS[cut];
    const int last_group = gridDim.z == 1 ? {len(calls)} : CUTS[cut + 1];
    if (__any_sync(0xffffffffu, active != 0 || sa)) {{
{walk}
    }}
""" + code[end:])
    fields = ("feature", "direction", "feature_sum", "output_gradient", "output_sum", "attr_sum")
    width = (meta["input_dim"],) * 3 + (len(meta["output_offsets"]),) * 2 + (meta["num_elements"],)
    offsets = dict(zip(fields, accumulate(width[:-1], initial=0), strict=True))
    code = re.sub(r"const Plane (\w+)\{[^}]+\};",
                  lambda m: f"auto* {m[1]} = planes + {offsets[m[1]]};", code)
    code = code.replace("__noinline__ void group_", "__forceinline__ void group_")
    code = re.sub(r"(void group_\d+\([^}]+?unsigned active, bool valid)\n",
                  r"\1, Element* planes\n", code)
    code = re.sub(r"(group_\d+<WithAttributes>\([^;]+active, valid)\);", r"\1, planes);", code)
    code = scalar_private_planes(share_sparse_state(code))
    head, kernel = code.split("__global__ __launch_bounds__", 1)
    local = [f"    Element planes[{sum(width)}];"]
    for kind in ("INPUT", "OUTPUT"):
        data = head.split(f"__device__ const Component {kind}[] = {{", 1)[1].split("};", 1)[0]
        name = f"{kind.lower()}_layout"
        local.append(f"    constexpr Component {name}[] = {{{data}}};")
        kernel = kernel.replace(f"const auto component = {kind}[i];", f"const auto component = {name}[i];")
    mark = "    const bool valid = node < nodes && channel < CHANNELS;"
    kernel = once(kernel, mark, mark + "\n" + "\n".join(local))
    kernel = re.sub(r"(^ +)(for \(int i = 0; i < (?:INPUT|OUTPUT)_COMPONENTS)",
                    r"\1#pragma unroll\n\1\2", kernel, flags=re.M)
    kernel = once(kernel, "    const int channel_lane = threadIdx.x % CHANNEL_TILE;",
                  "    const int channel_lane = threadIdx.x % CHANNEL_TILE;\n    constexpr unsigned mask = 0xffffffffu;")
    start = kernel.index("    if (valid && sx) {")
    end = kernel.index("    if (valid && sg) {", start)
    rows = angular_rows(tuple(component_layout(meta, "input")))
    assert rows or not meta["input_dim"]
    element_size = meta["element_size"]
    kernel = kernel[:start] + adjoint_writeback(rows, element_size) + kernel[end:]
    code = head + "__global__ __launch_bounds__" + kernel
    code = matching_peers(code)
    code = independent_sparse_mixing(code)
    code = interleave_channels(code)
    code = once(code, "extern __shared__ Element workspace[];",
                "extern __shared__ __align__(16) Element workspace[];")
    # The first store owns each physical entry in an unsplit work tile.
    code = once(code, "#include <ATen/ops/empty.h>",
                "#include <ATen/ops/empty.h>\n#include <ATen/ops/empty_like.h>")
    code = once(code, "    at::Tensor sx, sw, sa, sg;",
                "    at::Tensor sx, sw, sa, sg;\n    const bool compute = nodes > 0 && (rx || rw || ra);")
    for out, inp in (("sx", "x"), ("sw", "weights"), ("sg", "grad_out")):
        code = code.replace(f"{out} = at::zeros_like({inp});",
                            f"{out} = compute ? at::empty_like({inp}) : at::zeros_like({inp});")
    code = re.sub(r"        const int waves = 2 \* std::clamp\(WORK_SLICES, 2, 5\);\n", "", code)
    code = code.replace("waves * Index(available_ctas) / tasks", "Index(available_ctas) / tasks")
    # A single planned slice only needs enough CTAs to cover the SMs.
    code = code.replace("std::max(1, blocks) * multiprocessors",
                        "(WORK_SLICES == 1 ? 1 : std::max(1, blocks)) * multiprocessors")
    code = once(code, "        const auto* rx_ptr", """        if (slices > 1) {
            if (need_x) sx.zero_();
            if (need_grad_out) sg.zero_();
        }
        const auto* rx_ptr""")
    # This scope uses shared memory only for the final physical stores.
    code = code.replace("cudaSharedmemCarveoutMaxShared", "cudaSharedmemCarveoutDefault")
    return packed_weight_reads(code, "float2" if element_size == 4 else "double2")


PACK_WEIGHT_JETS = r"""
__global__ void pack_weight_jets(
    const Element* attrs, const Element* ra, const Element* weights, const Element* rw,
    float2* mixed, Index count
) {
    constexpr Index row_size = BASIS_WEIGHT_SIZE / NUM_ELEMENTS;
    for (Index index = Index(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += Index(gridDim.x) * blockDim.x) {
        const Index owner = index / row_size;
        const Index address = index % row_size;
        float2 value{0, 0};
        #pragma unroll
        for (int e = 0; e < NUM_ELEMENTS; ++e) {
            const Element a = attrs[owner * NUM_ELEMENTS + e];
            const Element da = ra ? ra[owner * NUM_ELEMENTS + e] : Element(0);
            if (a || da) {
                const Index slot = e * row_size + address;
                const Element w = weights[slot];
                value.x = fma(a, w, value.x);
                if (rw) value.y = fma(a, rw[slot], value.y);
                if (ra) value.y = fma(da, w, value.y);
            }
        }
        mixed[index] = value;
    }
}

"""


SHARED_WEIGHT_JETS = r"""
__device__ __noinline__ float2 mix_weight_span(
    const float2* row, SparseAttributes a, const Element* attrs, const Element* ra,
    Index node, unsigned active
) {
    constexpr unsigned full = 0xffffffffu >> (32 - NUM_ELEMENTS);
    float2 mixed{0, 0};
    #pragma unroll
    for (int e = 0; e < NUM_ELEMENTS; ++e) {
        if (!(active & (1u << e))) continue;
        const float2 pair = row[e * CHANNEL_TILE];
        const Index attr = node * NUM_ELEMENTS + e;
        const Element scale = active == full ? a.dense[e] : attrs[attr];
        mixed.x = fma(scale, pair.x, mixed.x);
        mixed.y = fma(scale, pair.y, mixed.y);
        if (ra) mixed.y = fma(ra[attr], pair.x, mixed.y);
    }
    return mixed;
}

__device__ __forceinline__ float2 mix_shared_weight_jet(
    const float2* staged, int path, SparseAttributes a,
    const Element* attrs, const Element* ra, Index node, unsigned active
) {
    const int lane = threadIdx.x % CHANNEL_TILE;
    const auto* row = staged + path * NUM_ELEMENTS * CHANNEL_TILE + lane;
    if (!ra && !(active & (active - 1))) {
        if (!active) return {0, 0};
        const float2 pair = row[a.element * CHANNEL_TILE];
        return {a.value * pair.x, a.value * pair.y};
    }
    constexpr unsigned full = 0xffffffffu >> (32 - NUM_ELEMENTS);
    if (!ra && active == full) {
        float2 mixed{0, 0};
        #pragma unroll
        for (int e = 0; e < NUM_ELEMENTS; ++e) {
            const float2 pair = row[e * CHANNEL_TILE];
            mixed.x = fma(a.dense[e], pair.x, mixed.x);
            mixed.y = fma(a.dense[e], pair.y, mixed.y);
        }
        return mixed;
    }
    return mix_weight_span(row, a, attrs, ra, node, active);
}
"""

WEIGHT_TILE_LOAD = Template(r"""
    auto* staged = reinterpret_cast<float2*>(
        workspace + (DERIVATIVE_SHARED + 2 * OUTPUT_COMPONENTS + NUM_ELEMENTS) * THREADS);
    const auto* projected = reinterpret_cast<const float2*>(weights + 2 * NUM_ELEMENTS * WEIGHT_SIZE);
    const int channel_base = channel - threadIdx.x % CHANNEL_TILE;
    __syncthreads();
    for (int lane = threadIdx.x; lane < $paths * NUM_ELEMENTS * CHANNEL_TILE; lane += THREADS) {
        const int path = lane / (NUM_ELEMENTS * CHANNEL_TILE);
        const int element = (lane / CHANNEL_TILE) % NUM_ELEMENTS;
        const int ch = channel_base + lane % CHANNEL_TILE;
        const Index address = Index(element) * WEIGHT_SIZE + $table[path] + ch;
        staged[lane] = ch < CHANNELS ? __ldg(projected + address) : float2{0, 0};
    }
    __syncthreads();
""")

ROOT_ADDRESS = re.compile(
    r"(const int address = (\d+) \+ channel;\s*(?:(?!const int address).)*?)"
    r"jet_weights\(weights, rw, attrs, ra, attributes, node, address, active\)",
    re.DOTALL,
)


GROUP_DEFINITION = re.compile(r"(?m)(?=^__device__ __(?:noinline|forceinline)__ void group_\d+\()")


def render_packed_reverse(source, definitions, calls, meta, limits, shared_width, threads, tile, *, staged):
    windows = weight_windows(definitions) if staged else ()
    staged_paths = max(map(len, windows), default=0)
    weight_planes = (2 * meta["num_elements"] * tile * staged_paths + threads - 1) // threads
    source, definitions, calls, input_planes = balance_derivative_planes(
        source, definitions, calls, shared_width, meta["input_dim"], weight_planes=weight_planes,
    )
    source, definitions, calls = share_attribute_state(source, definitions, calls)
    source = prepare_packed_weight_jets(source, staged=staged)
    if staged:
        source, definitions = stage_weight_windows(source, definitions, windows)
        source = coalesced_adjoint(source, list(component_layout(meta, "input")), input_planes)
    source, calls = render_register_ranges(source, calls, limits, meta["channels"])
    return source, definitions, calls


def weight_windows(definitions):
    """Keep the projected roots in the same order as their generated uses."""
    return tuple(tuple(dict.fromkeys(match[1] for match in ROOT_ADDRESS.findall(group)))
                 for group in GROUP_DEFINITION.split(definitions)[1:])


def stage_weight_windows(text, definitions, paths):
    groups = GROUP_DEFINITION.split(definitions)
    staged = [groups[0]]
    tables = []
    for index, (group, addresses) in enumerate(zip(groups[1:], paths, strict=True), start=1):
        if addresses:
            table = f"WEIGHT_WINDOW_{index}"
            tables.append(f"__device__ const int {table}[] = {{{', '.join(addresses)}}};")
            slots = {address: slot for slot, address in enumerate(addresses)}
            group = ROOT_ADDRESS.sub(
                lambda m: f"{m[1]}mix_shared_weight_jet(staged, {slots[m[2]]}, attributes, attrs, ra, node, active)",
                group,
            )
            start = group.index("{\n") + 2
            group = group[:start] + WEIGHT_TILE_LOAD.substitute(paths=len(addresses), table=table) + group[start:]
        staged.append(group)
    text = text.replace("extern __shared__ Element workspace[];", "extern __shared__ __align__(8) Element workspace[];", 1)
    text = text.replace("if (__any_sync(0xffffffffu, valid && (active != 0 || sa))) {", "{", 1)
    return text, SHARED_WEIGHT_JETS + "\n".join(tables) + "\n\n" + "".join(staged)


def coalesced_adjoint(text, inputs, input_planes, *, end_marker="    if (valid && sg) {"):
    """Reuse expired feature planes while keeping each warp's row disjoint."""
    spans = tuple(angular_spans(inputs))
    pitch = max((width for _, _, _, _, width in spans if 1 < width <= input_planes), default=0)
    if not pitch:
        return text
    code = ["    if (sx) {", "        __syncthreads();", "        const int row = threadIdx.x / CHANNEL_TILE;"]
    for first, offset, stride, channels, width in spans:
        if not (1 < width <= pitch):
            code.extend(
                f"        if (valid && channel < {channels})\n"
                f"            store(sx + node * INPUT_SIZE + {offset + i} + channel * {stride}, feature_sum[{first + i}]);"
                for i in range(width)
            )
            continue
        code += [
            "        {",
            f"            auto* exchange = workspace + row * CHANNEL_TILE * {pitch};",
            f"            if (channel_begin < {channels}) {{",
            "                __syncwarp();",
        ]
        code.extend(f"                exchange[channel_lane * {stride} + {i}] = feature_sum[{first + i}];"
                    for i in range(stride))
        code += [
            "                __syncwarp();",
            "                if (node < nodes) {",
            "                    #pragma unroll",
            f"                    for (int i = 0; i < {stride}; ++i) {{",
            "                        const int index = channel_lane + i * CHANNEL_TILE;",
            f"                        const int relative = channel_begin * {stride} + index;",
            f"                        if (relative < {channels} * {stride})",
            f"                            store(sx + node * INPUT_SIZE + {offset} + relative, exchange[index]);",
            "                    }",
            "                }",
            "            }",
            "        }",
        ]
    code += ["    }"]
    start = text.index("    if (valid && sx) {")
    end = text.index(end_marker, start)
    return text[:start] + "\n".join(code) + "\n" + text[end:]

def register_input_adjoint(text, definitions, calls, count):
    """Move a contiguous prefix of per-lane adjoints out of shared memory."""
    static_slot = re.compile(r"\bfeature_sum\[(\d+)\]")

    def remap(match):
        i = int(match[1])
        return f"local_dx[{i}]" if i < count else f"feature_sum[{i - count}]"

    text, definitions = (static_slot.sub(remap, code) for code in (text, definitions))
    anchor = "    const Plane feature_sum{int(threadIdx.x) + INPUT_COMPONENTS * THREADS};"
    text = text.replace(anchor, anchor + f"\n    Element local_dx[{count}]{{}};", 1)
    text = text.replace("feature_sum[i] = 0;", f"if (i >= {count}) feature_sum[i - {count}] = 0;", 1)
    text = text.replace("store(sx + index, feature_sum[i]);",
                        f"store(sx + index, i < {count} ? local_dx[i] : feature_sum[i - {count}]);")
    definitions = definitions.replace("SparseAttributes attributes\n) {",
                                      "SparseAttributes attributes, Element* local_dx\n) {")
    calls = calls.replace("valid, attributes);", "valid, attributes, local_dx);")
    # The attribute and pair planes follow the same shortened adjoint prefix.
    text, definitions = (
        code.replace("int(threadIdx.x) + 2 * INPUT_COMPONENTS * THREADS",
                     f"int(threadIdx.x) + (2 * INPUT_COMPONENTS - {count}) * THREADS")
            .replace("(2 * INPUT_COMPONENTS + OUTPUT_COMPONENTS",
                     f"(2 * INPUT_COMPONENTS - {count} + OUTPUT_COMPONENTS")
        for code in (text, definitions)
    )
    return text, definitions, calls


def share_attribute_state(text, definitions, calls):
    setup = (
        "    if (!__any_sync(0xffffffffu, valid && (active || need_attrs))) return;\n"
        "    const auto attributes = sparse_attributes(attrs, ra, sw, need_attrs, node, active, valid);\n"
    )
    definitions = definitions.replace(setup, "")
    definitions = definitions.replace("JetPlane<2> feature_sum\n",
                                      "JetPlane<2> feature_sum, SparseAttributes attributes\n")
    calls = calls.replace("feature, direction, feature_sum);", "feature, direction, feature_sum, attributes);")
    text = text.replace("    if (__any_sync(0xffffffffu, active != 0 || sa)) {",
                        """    if (__any_sync(0xffffffffu, valid && (active != 0 || sa))) {
        const auto attributes = sparse_attributes(attrs, ra, sw, sa != nullptr, node, active, valid);""", 1)
    return text, definitions, calls


def balance_derivative_planes(text, definitions, calls, shared_width, width, *, weight_planes=0):
    fields = ("feature", "direction", "feature_sum")
    uses = [Counter(map(int, re.findall(rf"\b{field}\[(\d+)\]", definitions))) for field in fields]
    ranked = sorted(((plane, i) for plane in range(3) for i in range(width)),
                    key=lambda item: (-uses[item[0]][item[1]], item))
    shared_fields = 2 * shared_width - weight_planes
    local = set(ranked[:-shared_fields]) if shared_fields else set(ranked)
    sizes, maps = [], []
    for plane in range(3):
        reg, smem = 0, 0
        slots = []
        for component in range(width):
            if (plane, component) in local:
                slots.append(~reg)
                reg += 1
            else:
                slots.append(smem)
                smem += 1
        assert reg + smem == width
        sizes.append((reg, smem))
        maps.append("{" + ", ".join(map(str, slots)) + "}")
    declaration = (
        f"constexpr int DERIVATIVE_SHARED = {shared_fields};\n"
        "__device__ constexpr int DERIVATIVE_SLOT[3][INPUT_COMPONENTS] = {" + ", ".join(maps) + "};\n"
    )
    text = text.replace("$constants\n", "$constants\n" + declaration, 1)
    text = text.replace("$weight_projection", """
template<int PlaneIndex>
struct JetPlane {
    Element* local;
    int offset;
    __device__ __forceinline__ Element& operator[](int component) const {
        const int slot = DERIVATIVE_SLOT[PlaneIndex][component];
        return slot < 0 ? local[~slot] : workspace[offset + slot * THREADS];
    }
};

$weight_projection""", 1)
    previous = """    const Plane feature{int(threadIdx.x)};
    const Plane direction{int(threadIdx.x) + INPUT_COMPONENTS * THREADS};
    const Plane feature_sum{int(threadIdx.x) + 2 * INPUT_COMPONENTS * THREADS};
"""
    local_fields, shared_offset = [], 0
    for i, (name, (registers, shared)) in enumerate(zip(fields, sizes, strict=True)):
        local_fields.append(f"    Element {name}_local[{max(1, registers)}];")
        local_fields.append(f"    const JetPlane<{i}> {name}{{{name}_local, int(threadIdx.x) + {shared_offset} * THREADS}};")
        shared_offset += shared
    text = text.replace(previous, "\n".join(local_fields) + "\n", 1)
    text = text.replace("3 * INPUT_COMPONENTS", "DERIVATIVE_SHARED")
    definitions = definitions.replace(previous, "").replace("3 * INPUT_COMPONENTS", "DERIVATIVE_SHARED")
    definitions = definitions.replace("__device__ __noinline__ void group_", "__device__ __forceinline__ void group_")
    definitions = definitions.replace("unsigned active, bool valid\n",
        "unsigned active, bool valid, JetPlane<0> feature, JetPlane<1> direction, JetPlane<2> feature_sum\n")
    calls = calls.replace("channel, active, valid);", "channel, active, valid, feature, direction, feature_sum);")
    for line in ("    for (int i = 0; i < INPUT_COMPONENTS; ++i) {",
                 "        for (int i = 0; i < INPUT_COMPONENTS; ++i) {"):
        text = text.replace("\n" + line, "\n" + line[:len(line)-len(line.lstrip())] + "#pragma unroll\n" + line)
    return text, definitions, calls, sizes[0][1] + sizes[1][1]


DENSE_WARP_GRADIENT = r"""        if constexpr (CHANNEL_TILE == 16) {
            if (sw && !need_attrs && !ra) {
                // The partner contributes the same derivative to each attribute row.
                const auto peer = __shfl_xor_sync(0xffffffffu, tangent, 16);
                if (valid && (threadIdx.x & 31) < CHANNEL_TILE) {
                    #pragma unroll
                    for (int element = 0; element < NUM_ELEMENTS; ++element) {
                        const auto row = node * NUM_ELEMENTS + element;
                        Element grad = attrs[row] * tangent;
                        if (a.peer_valid) grad = fma(attrs[row + NUM_ELEMENTS], peer, grad);
                        if (grad != Element(0)) atomicAdd(sw + Index(element) * WEIGHT_SIZE + address, grad);
                    }
                }
                return;
            }
        }
"""


def prepare_packed_weight_jets(text, *, staged=False):
    start = text.index("struct SparseAttributes {")
    end = text.index("$groups", start)
    attributes = text[start:end]
    attributes = attributes.replace("    Element value;\n};", "    Element value;\n    bool peer_valid;\n};", 1)
    attributes = attributes.replace(
        "    const unsigned peers = __match_any_sync(warp, (element + 1) * CHANNEL_TILE + lane % CHANNEL_TILE);",
        "    const unsigned peers = CHANNEL_TILE == 32 ? 1u << lane\n"
        "        : __match_any_sync(warp, (element + 1) * CHANNEL_TILE + lane % CHANNEL_TILE);", 1)
    attributes = attributes.replace(
        "    return {enabled, leader, element, peers, valid && active ? attrs[node * NUM_ELEMENTS + element] : Element(0)};",
        "    const bool peer_valid = CHANNEL_TILE == 16 && __shfl_xor_sync(warp, int(valid), 16);\n"
        "    return {enabled, leader, element, peers, valid && active ? attrs[node * NUM_ELEMENTS + element] : Element(0),\n"
        "            peer_valid};", 1)
    dispatch = "    if (!a.enabled) {\n"
    attributes = attributes.replace(dispatch, dispatch + DENSE_WARP_GRADIENT, 1)
    if not staged:
        direct_mix = "    if (!a.enabled)\n        return mix_weights(weights, rw, attrs, ra, node, address, active);"
        load = attributes.index(direct_mix)
        done = attributes.index("\n}", load)
        packed = """    const auto* mixed = reinterpret_cast<const float2*>(weights + 2 * NUM_ELEMENTS * WEIGHT_SIZE);
    return mixed[node * WEIGHT_SIZE + address];"""
        return text[:start] + attributes[:load] + packed + attributes[done:] + text[end:]

    text = text[:start] + attributes + text[end:]
    text = text.replace("__forceinline__ void path_gradients(", "__noinline__ void path_gradients(", 1)
    # Keep the coefficients needed at every root in registers.
    text = text.replace("    bool peer_valid;\n};", "    bool peer_valid;\n    Element dense[NUM_ELEMENTS];\n};", 1)
    start = text.index("    return {enabled, leader, element, peers,")
    end = text.index("\n}", start)
    text = text[:start] + """    SparseAttributes state{enabled, leader, element, peers,
                           valid && active ? attrs[node * NUM_ELEMENTS + element] : Element(0), peer_valid, {}};
    if (valid && active == (0xffffffffu >> (32 - NUM_ELEMENTS))) {
        #pragma unroll
        for (int e = 0; e < NUM_ELEMENTS; ++e)
            state.dense[e] = attrs[node * NUM_ELEMENTS + e];
    }
    return state;""" + text[end:]
    return text


def render_register_ranges(source, calls, limits, channels):
    loop = "        for (int group = CUTS[cut]; group < CUTS[cut + 1]; ++group) {"
    begin = source.index(loop)
    end = source.index("\n    }", begin)
    declarations = "        const int first = CUTS[cut], last = CUTS[cut + 1];\n$calls"
    calls = "\n".join(
        f"        if (first <= {i} && {i} < last"
        + (f" && channel_begin < {limit}" if limit < channels else "")
        + ") " + call.split(": ", 1)[1].removesuffix(" break;")
        for i, (limit, call) in enumerate(zip(limits, calls.splitlines(), strict=True))
    )
    return source[:begin] + declarations + source[end:], calls

def launch_register_partition(launch, shorter, *, staged_weights=False):
    begin = launch.index("    const bool multiple_waves")
    end = launch.index("    contract<<<", begin)
    wave_slices = "(3 * Index(resident_ctas) + 4 * tasks - 1) / (4 * tasks)"
    if staged_weights:
        extra = ("2 * tasks > 3 * Index(resident_ctas) && tasks <= 2 * Index(resident_ctas)"
                 if shorter else "false")
        schedule = f"""    const int desired = {extra} ? 2 : {wave_slices};
    const int slices = std::clamp(desired, 1, MAX_SLICES);
"""
    else:
        partial = 3 if shorter else 1
        schedule = f"""    const bool partial_wave = 4 * tasks >= 3 * Index(resident_ctas) &&
        tasks + CHANNEL_TILES < resident_ctas;
    const int desired = partial_wave ? {partial} : {wave_slices};
    const int slices = std::clamp(desired, 1, MAX_SLICES);
"""
    return launch[:begin] + schedule + launch[end:]


def layout_staged_partition(device, launch):
    """Keep the terminal atom warp separate when the resident wave has room."""
    signature = """Element* sx, Element* sw, Element* sa, Element* sg, Index nodes
) {"""
    parameters = """Element* sx, Element* sw, Element* sa, Element* sg, Index nodes, int gradient_shards
) {
    const int node_cta = blockIdx.y;
    if (sw) sw += (node_cta % gradient_shards) * NUM_ELEMENTS * WEIGHT_SIZE;"""
    device = device.replace(signature, parameters, 1)
    device = device.replace("const int channel_begin = blockIdx.y * CHANNEL_TILE;",
                            "const int channel_begin = blockIdx.x * CHANNEL_TILE;", 1)
    begin = device.index("    const Index node = Index(blockIdx.x) * NODE_TILE")
    end = device.index("\n    Element feature_local", begin)
    kernel = """    constexpr int first_rows = NODE_TILE - 32 / CHANNEL_TILE;
    const Index final_tile = (nodes - 1) / NODE_TILE;
    const bool split_tail = gridDim.y > final_tile + 1;
    const bool last_half = split_tail && node_cta > final_tile;
    const Index begin = last_half ? final_tile * NODE_TILE + first_rows : Index(node_cta) * NODE_TILE;
    const int row_lane = threadIdx.x / CHANNEL_TILE;
    const Index node = begin + row_lane;
    const bool first_half_ok = !split_tail || node_cta != final_tile || row_lane < first_rows;
    const bool valid = first_half_ok && node < nodes && channel < CHANNELS;"""
    device = device[:begin] + kernel + device[end:].replace("node < nodes", "first_half_ok && node < nodes")

    launch = launch.replace("    contract<<<dim3(tiles, CHANNEL_TILES, slices)", """    constexpr int regular_rows = NODE_TILE - 32 / CHANNEL_TILE;
    const int live_rows = nodes - (tiles - 1) * NODE_TILE;
    const bool split_tail = tasks + CHANNEL_TILES <= resident_ctas && live_rows > regular_rows;
    contract<<<dim3(CHANNEL_TILES, tiles + split_tail, slices)""", 1)
    return device, launch.replace("sg, nodes);", "sg, nodes, gradient_shards);", 1)


def bounded_second_entry(body, max_rows):
    close = "} // namespace symmetric_double_segmented"
    wrapper = f"""
pybind11::tuple run_bounded(
    at::Tensor x, at::Tensor w, at::Tensor a, at::Tensor g,
    c10::optional<at::Tensor> rx, c10::optional<at::Tensor> rw, c10::optional<at::Tensor> ra,
    bool need_x, bool need_weights, bool need_attrs, bool need_grad_out
) {{
    constexpr int64_t max_rows = {max_rows};
    const int64_t n = x.size(0);
    if (n <= max_rows)
        return run(x, w, a, g, rx, rw, ra, need_x, need_weights, need_attrs, need_grad_out);

    c10::cuda::CUDAGuard guard(x.device());
    const auto allocate = [](const at::Tensor& tensor, bool requested) {{
        return requested ? at::empty(tensor.sizes(), tensor.options()) : at::Tensor();
    }};
    auto dx = allocate(x, need_x), da = allocate(a, need_attrs), dg = allocate(g, need_grad_out);
    auto dw = need_weights ? at::zeros_like(w) : at::Tensor();
    const auto slice = [](const c10::optional<at::Tensor>& t, int64_t begin, int64_t count) {{
        return t ? c10::optional<at::Tensor>(t->narrow(0, begin, count)) : c10::nullopt;
    }};
    for (int64_t begin = 0; begin < n; begin += max_rows) {{
        const auto count = std::min(max_rows, n - begin);
        auto outputs = run(x.narrow(0, begin, count), w, a.narrow(0, begin, count), g.narrow(0, begin, count),
                           slice(rx, begin, count), rw, slice(ra, begin, count),
                           need_x, need_weights, need_attrs, need_grad_out);
        if (need_x) dx.narrow(0, begin, count).copy_(outputs[0].cast<at::Tensor>());
        if (need_weights) dw.add_(outputs[1].cast<at::Tensor>());
        if (need_attrs) da.narrow(0, begin, count).copy_(outputs[2].cast<at::Tensor>());
        if (need_grad_out) dg.narrow(0, begin, count).copy_(outputs[3].cast<at::Tensor>());
    }}
    const auto result = [](const at::Tensor& tensor) -> pybind11::object {{
        if (tensor.defined()) return pybind11::cast(tensor);
        return pybind11::none();
    }};
    return pybind11::make_tuple(result(dx), result(dw), result(da), result(dg));
}}

"""
    return body.replace(close, wrapper + close, 1)
