"""Add the shared-bias derivatives to the UVW projection gradients."""

from struct import pack
from textwrap import indent

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension
from .....utils.precision import float_literal
from ....utils.contractions import INPUTS, PROGRAMS
from ..kernels.backward import without_zero_directions
from .utils import RECEIVER_ROWS, forward_shards


def contraction_program(order, values, targets):
    program = without_zero_directions(
        PROGRAMS[order], {role for role, value in values.items() if value is None},
    )
    x = {k: v for k, v in program["x"].items() if k in targets}
    y = {k: v for k, v in program["y"].items() if k in targets}
    w = {k: v for k, v in program["w"].items() if k in targets}
    forward = program["forward"] if "gg" in targets else ()
    q_used = {q for terms in w.values() for q, _ in terms} | {q for q, _ in forward}
    z_used = {z for terms in (*x.values(), *y.values()) for _, z in terms}
    return dict(
        x=x, y=y, w=w, forward=forward,
        cg={q: v for q, v in program["cg"].items() if q in q_used},
        z={z: v for z, v in program["z"].items() if z in z_used},
    )


def coefficient_loops(path, terms, axis, components, definitions, packed):
    # Large CG blocks keep coefficient data in read-only CUDA storage.
    # Grouping by the destination component leaves each accumulator static.
    name = f"cg_{path}_{axis}"
    records, ranges = [], []
    groups = [[] for _ in range(components)]
    for i, j, m, c in terms:
        if packed:
            indices = i | j << 8 | m << 16
            bits = int.from_bytes(pack("<f", c), "little")
            value = f"{{{indices}u,{bits}u}}"
        else:
            value = f"{{{i},{j},{m},{float_literal(c)}}}"
        groups[(i, j, m)[axis]].append(value)
    for group in groups:
        first = len(records)
        records.extend(group)
        ranges.append((first, len(records)))
    empty = "{0u,0u}" if packed else "{0,0,0,0.f}"
    table = ",".join(records) or empty
    record = "uint2" if packed else "Term"
    definitions.append(f"__device__ const {record} {name}[] = {{ {table} }};")
    for component, (first, end) in enumerate(ranges):
        if first != end:
            yield component, [
                "        #pragma unroll 1",
                f"        for (int t = {first}; t < {end}; ++t) {{",
                f"            const auto term = read_term({name} + t);",
            ]


def table_input(role, base, index, panel):
    if role in panel:
        return f"features[{panel[role]} + {index}][threadIdx.x]"
    return f"__ldg(in.{role} + {base} + {index})"


def table_queries(queries, path, terms, d3, definitions, panel, packed):
    x_roles = sorted({x for pairs in queries.values() for x, _ in pairs})
    y_roles = sorted({y for pairs in queries.values() for _, y in pairs})
    lines = []
    for m, loop in coefficient_loops(path, terms, 2, d3, definitions, packed):
        lines += loop
        for roles, base, index in ((x_roles, 'xb', 'term.i'), (y_roles, 'yb', 'term.j')):
            lines += [f"            const float {role}_value = {table_input(role, base, index, panel)};"
                      for role in roles]
        for q, products in queries.items():
            lines += [f"            {q}[{m}] = fmaf(term.c * {x}_value, {y}_value, {q}[{m}]);"
                      for x, y in products]
        lines.append("        }")
    return lines


def publish_feature_gradient(name, side, c, grouped):
    value = f"{name}_{c}"
    if grouped and side == "y":
        return [
            f"        {{ float total = {value};",
            "          float other = __shfl_down_sync(active_edges, total, 8);",
            "          if (pair_lane + 1 < valid_pairs) total += other;",
            "          other = __shfl_down_sync(active_edges, total, 16);",
            "          if (pair_lane + 2 < valid_pairs) total += other;",
            f"          if (pair_lane == 0) atomicAdd(out.{name} + yb + {c}, total); }}",
        ]
    return [f"        atomicAdd(out.{name} + {side}b + {c}, {value});"]


def table_feature_gradients(targets, side, path, terms, dim, contractions, definitions, panel, grouped, packed):
    axis = 0 if side == "x" else 1
    opposite_index = "j" if side == "x" else "i"
    opposite_offset = "yb" if side == "x" else "xb"
    z_index = {z: i for i, z in enumerate(contractions)}
    roles = sorted({role for products in targets.values() for role, _ in products})
    lines = []
    for c, loop in coefficient_loops(path, terms, axis, dim, definitions, packed):
        lines += [f"        float {output}_{c} = 0.f;" for output in targets]
        lines += loop
        lines += [f"            const float {role}_value = "
                  f"{table_input(role, opposite_offset, 'term.' + opposite_index, panel)};"
                  for role in roles]
        for output, products in targets.items():
            lines += [f"            {output}_{c} = fmaf(term.c * {role}_value,"
                      f" z_panel[pair_group][{z_index[z]}][term.m], {output}_{c});"
                      for role, z in products]
        lines.append("        }")
        for output in targets:
            lines += publish_feature_gradient(output, side, c, grouped)
    return lines


def feature_roles(program):
    queries = program["cg"]
    x_roles = {x for pairs in queries.values() for x, _ in pairs}
    x_roles.update(x for products in program["y"].values() for x, _ in products)
    y_roles = {y for pairs in queries.values() for _, y in pairs}
    y_roles.update(y for products in program["x"].values() for y, _ in products)
    return sorted(x_roles), sorted(y_roles)


def bias_case(path, spec, program, *, grouped, definitions, panel, packed):
    d1, d2, d3, u, v, w = (spec[name] for name in
                           ("d1", "d2", "d3", "in_channels", "edge_channels", "out_channels"))
    x_terms, y_terms, w_terms = (program[axis] for axis in ("x", "y", "w"))
    queries, contractions, forward = (program[name] for name in ("cg", "z", "forward"))
    use_table = definitions is not None
    width = 8 if grouped else 32
    lines = [
        f"case {path}: {{",
        (f"    const bool active = pair < {u*v};" if grouped else
         f"    if (pair >= {u*v}) return;"),
        f"    const int64_t wb = {spec['weight_offset']}ll + int64_t(pair) * {w};",
        f"    const int64_t gb = row.node * OutputDim + {spec['out_offset']}ll;",
    ]
    lines += [f"    float {z}[{d3}] = {{}};" for z in contractions]
    if contractions:
        condition = f"active && column < {w}" if grouped else f"column < {w}"
        lines += [f"    for (int column = lane; {condition}; column += {width}) {{"]
        for z, products in contractions.items():
            for weight, grad in products:
                lines.append(f"        {{ const float p = __ldg(in.{weight} + wb + column);")
                for m in range(d3):
                    lines.append(f"          {z}[{m}] = fmaf(p, __ldg(in.{grad} + gb + column * {d3} + {m}), {z}[{m}]);")
                lines.append("        }")
        lines.append("    }")
        for z in contractions:
            lines += [f"    {z}[{m}] = warp_sum({z}[{m}]);" for m in range(d3)]
        if use_table:
            for i, z in enumerate(contractions):
                lines += [f"    if (lane == 0) z_panel[pair_group][{i}][{m}] = {z}[{m}];" for m in range(d3)]
            lines.append("    __syncwarp(0xffu << ((threadIdx.x % 32) & 24));" if grouped else
                         "    __syncwarp();")

    lines += [f"    float {q}[{d3}] = {{}};" for q in queries]
    x_roles, y_roles = feature_roles(program)
    if grouped:
        lines += [
            f"    const int valid_pairs = min(4, {u} - tile.pair / {v} - warp * 4);",
            f"    for (int64_t first = row.first; first < row.last; first += {width}) {{",
            "        const int64_t edge = first + lane;",
            "        const unsigned active_edges = __ballot_sync(0xffffffffu, active && edge < row.last);",
            "        if (active && edge < row.last) {",
        ]
    else:
        lines.append("    for (int64_t edge = int64_t(row.first) + lane; edge < row.last; edge += 32) {")
    if x_roles or x_terms:
        lines += [f"        const int64_t xb = int64_t(__ldg(src + edge)) * InputDim + {spec['x_offset']}ll"
                  f" + int64_t(pair / {v}) * {d1};"]
    if y_roles or y_terms:
        lines += [f"        const int64_t yb = edge * EdgeDim + {spec['y_offset']}ll + int64_t(pair % {v}) * {d2};"]
    if use_table:
        # Each lane owns the same shared column throughout this edge contraction.
        for roles, base, dim in ((x_roles, "xb", d1), (y_roles, "yb", d2)):
            for role in roles:
                if role in panel:
                    lines += [
                        f"        features[{panel[role] + i}][threadIdx.x] = __ldg(in.{role} + {base} + {i});"
                        for i in range(dim)
                    ]
        if queries:
            lines += table_queries(queries, path, spec["terms"], d3, definitions, panel, packed)
    else:
        terms = [(i, j, m, float_literal(c)) for i, j, m, c in spec["terms"]]
        for names, base, dims in ((x_roles, "xb", d1), (y_roles, "yb", d2)):
            for name in names:
                lines += [f"        const float {name}_{i} = __ldg(in.{name} + {base} + {i});" for i in range(dims)]
        for q, products in queries.items():
            for x, y in products:
                lines += [f"        {q}[{m}] = fmaf({c} * {x}_{i}, {y}_{j}, {q}[{m}]);"
                          for i, j, m, c in terms]
    for side, targets, dimension in (
        ("x", x_terms, d1), ("y", y_terms, d2),
    ):
        if use_table and targets:
            lines += table_feature_gradients(targets, side, path, spec["terms"],
                                            dimension, contractions, definitions, panel, grouped, packed)
            continue
        for name, products in targets.items():
            lines += [f"        float {name}_{i} = 0.f;" for i in range(dimension)]
            for role, z in products:
                for i, j, m, c in terms:
                    dest, source = (i, j) if side == "x" else (j, i)
                    lines.append(f"        {name}_{dest} = fmaf({c} * {role}_{source}, {z}[{m}], {name}_{dest});")
            for i in range(dimension):
                lines += publish_feature_gradient(name, side, i, grouped)
    if grouped:
        lines.append("        }")
    lines.append("    }")
    if grouped:
        lines.append("    if (!active) return;")
    for q in queries:
        lines += [f"    {q}[{m}] = warp_sum({q}[{m}]);" for m in range(d3)]
    if w_terms or forward:
        lines += [f"    for (int column = lane; column < {w}; column += {width}) {{"]
        for name, products in w_terms.items():
            lines.append(f"        float {name} = 0.f;")
            for q, grad in products:
                lines += [f"        {name} = fmaf({q}[{m}], __ldg(in.{grad} + gb + column * {d3} + {m}), {name});"
                          for m in range(d3)]
            lines.append(f"        atomicAdd(out.{name} + wb + column, {name});")
        if forward:
            for m in range(d3):
                lines.append("        { float gg = 0.f;")
                lines += [f"          gg = fmaf({q}[{m}], __ldg(in.{weight} + wb + column), gg);"
                          for q, weight in forward]
                lines.append(f"          atomicAdd(out.gg + gb + column * {d3} + {m}, gg); }}")
        lines.append("    }")
    lines.extend(("    break;", "}"))
    return "\n".join(lines)


def make_source(meta, program, inputs, outputs, *, shared_limit):
    cases, tiles = [], []
    max_angular = max(max(spec[k] for k in ("d1", "d2", "d3")) for spec in meta["generated_specs"])
    # Four input channels share the edge gradient over the same eight edges.
    definitions = [] if max_angular > 7 else None
    packed = max_angular <= 256
    grouped = bool(program["y"])
    groups = 16 if grouped else 4
    panel, panel_rows = {}, 0
    if definitions is not None:
        for roles, dim in zip(feature_roles(program), ("d1", "d2")):
            size = max(spec[dim] for spec in meta["generated_specs"])
            for role in roles:
                panel[role] = panel_rows
                panel_rows += size
        if 4 * (panel_rows * 128 + groups * len(program["z"]) * max_angular) > shared_limit:
            panel, panel_rows = {}, 0
    for path, spec in enumerate(meta["generated_specs"]):
        cases.append(bias_case(path, spec, program, grouped=grouped, definitions=definitions,
                               panel=panel, packed=packed))
        u, v = spec["in_channels"], spec["edge_channels"]
        if grouped:
            tiles.extend(f"{{{path}, {pair*v + edge}, {v}}}"
                         for edge in range(v) for pair in range(0, u, 16))
        else:
            tiles.extend(f"{{{path}, {pair}}}" for pair in range(0, u*v, 4))
    tile_fields = "int path, pair, stride;" if grouped else "int path, pair;"
    if grouped:
        threads = (
            "    const int warp = threadIdx.x / 32, lane = threadIdx.x % 8;\n"
            "    const int pair_lane = (threadIdx.x % 32) / 8;\n"
            "    const int pair_group = warp * 4 + pair_lane;\n"
            "    const int pair = tile.pair + pair_group * tile.stride;"
        )
    elif definitions is not None:
        threads = ("    const int pair_group = threadIdx.x / 32, lane = threadIdx.x % 32;\n"
                   "    const int pair = tile.pair + pair_group;")
    else:
        threads = "    const int pair = tile.pair + threadIdx.x / 32, lane = threadIdx.x % 32;"
    if definitions is not None and program["z"]:
        threads += f"\n    __shared__ float z_panel[{groups}][{len(program['z'])}][{max_angular}];"
    if panel_rows:
        threads += f"\n    __shared__ float features[{panel_rows}][128];"
    coefficient_source = ""
    if definitions:
        coefficient_source = "struct Term { int i, j, m; float c; };\n"
        if packed:
            coefficient_source += r"""__device__ __forceinline__ Term read_term(const uint2* address) {
    const uint2 value = __ldg(address);
    return {int(value.x & 255u), int((value.x >> 8) & 255u), int(value.x >> 16), __uint_as_float(value.y)};
}
"""
        else:
            coefficient_source += "__device__ __forceinline__ Term read_term(const Term* address) { return *address; }\n"
        coefficient_source += "\n".join(definitions) + "\n"
    width = 8 if grouped else 32
    shuffle = ("__shfl_xor_sync(0xffu << ((threadIdx.x % 32) & 24), value, stride, 8)"
               if grouped else "__shfl_xor_sync(0xffffffff, value, stride)")
    return f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

namespace {{
constexpr int64_t InputDim = {meta['in1_dim']}ll, EdgeDim = {meta['in2_dim']}ll, OutputDim = {meta['out_dim']}ll;
{coefficient_source}constexpr int Tiles = {len(tiles)};
struct Tile {{ {tile_fields} }};
__device__ const Tile tiles[] = {{ {', '.join(tiles)} }};
{RECEIVER_ROWS}
struct Inputs {{ {''.join(f'const float* {k}; ' for k in inputs)} }};
struct Outputs {{ {''.join(f'float* {k}; ' for k in outputs)} }};

__device__ __forceinline__ float warp_sum(float value) {{
    #pragma unroll
    for (int stride = {width // 2}; stride > 0; stride /= 2)
        value += {shuffle};
    return value;
}}

__global__ __launch_bounds__(128, 2) void uvwconv_weight_bias_gradient(
    Inputs in, Outputs out, const int32_t* src, const EdgeIndex* rowptr,
    int64_t nodes, int64_t tasks, const int32_t* order, int64_t split_nodes, int split_shift) {{
    const int64_t block = blockIdx.x;
    const auto row = receiver_row(rowptr, order, block % tasks, nodes, split_nodes, split_shift);
    if (row.first == row.last) return;
    const auto tile = tiles[block / tasks];
{threads}
    switch (tile.path) {{
{indent(chr(10).join(cases), '    ')}
    }}
}}
}}

void accumulate(const std::vector<torch::Tensor>& inputs, const std::vector<torch::Tensor>& outputs,
    const torch::Tensor& src, const torch::Tensor& rowptr, int64_t nodes,
    const c10::optional<torch::Tensor>& order, int64_t split_nodes, int split_shift) {{
    const c10::cuda::CUDAGuard guard(src.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t tasks = nodes + split_nodes * ((int64_t(1) << split_shift) - 1);
    const Inputs in{{{', '.join(f'inputs[{i}].data_ptr<float>()' for i in range(len(inputs)))}}};
    const Outputs out{{{', '.join(f'outputs[{i}].data_ptr<float>()' for i in range(len(outputs)))}}};
    uvwconv_weight_bias_gradient<<<dim3(tasks * Tiles), 128, 0, stream>>>(
        in, out, src.data_ptr<int32_t>(), rowptr.data_ptr<EdgeIndex>(), nodes, tasks,
        order ? order->data_ptr<int32_t>() : nullptr, split_nodes, split_shift);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{ m.def("accumulate", &accumulate); }}
"""


def accumulate(order, op, graph, inputs, targets):
    nodes = inputs[0].size(0)
    if not nodes or not graph.src.numel() or not targets or not op.meta["generated_specs"]:
        return
    values = dict(zip(INPUTS, inputs))
    program = contraction_program(order, values, targets)
    outputs = tuple(
        key for key in targets
        if key in program["x"] or key in program["y"] or key in program["w"]
        or (key == "gg" and program["forward"])
    )
    if not outputs:
        return
    inputs = tuple(key for key, value in values.items() if value is not None)
    device = values["x"].device
    arch = get_cuda_arch(device)
    shared_limit = get_device_properties(device).shared_memory_per_block
    cache = getattr(op, "weight_bias_gradient_extensions", None)
    if cache is None:
        cache = op.weight_bias_gradient_extensions = {}
    key = (arch, shared_limit, order, inputs, outputs)
    native = cache.get(key)
    if native is None:
        has_large_blocks = any(max(spec[k] for k in ("d1", "d2", "d3")) > 7
                               for spec in op.meta["generated_specs"])
        native = load_cuda_extension(
            f"lunatp_uvwconv_weight_bias_{('unused', 'bwd', 'double_bwd', 'triple_bwd')[order]}",
            make_source(op.meta, program, inputs, outputs, shared_limit=shared_limit),
            arch=arch, index_bits=op.index_bits, use_fast_math=False, minimal_headers=True,
            compact_native=op.index_bits == 32 and has_large_blocks,
        )
        cache[key] = native
    native.accumulate(
        [values[key] for key in inputs], [targets[key] for key in outputs],
        graph.src, graph.dst_rowptr, nodes, *forward_shards(graph, graph.src.numel(), nodes),
    )
