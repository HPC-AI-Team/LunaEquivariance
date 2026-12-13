"""UUU backward CUDA templates."""

from textwrap import indent

import torch
from ....utils.contractions import INPUTS, PROGRAMS
from ....utils.layout import build_signed_ij_classes
from .....utils.precision import float_literal, cuda_source_for_dtype
from .....utils.extension import get_device_properties
from ....utils.runtime import registers_per_thread
from .utils import (
    UUU_THREADS,
    UUU_GROUP_MAJOR_SOURCE_BYTES,
    CUDA_HEADERS,
    make_channel_schedule,
    connected_path_groups,
    prepare_fused_group,
    input_slice,
    output_slice,
    build_uuu_groups,
    contraction_dependencies,
    cg_product_source,
    load_uuu_extension,
    make_thread_launch,
)


WEIGHT_REDUCTION_SOURCE = r"""
__device__ __forceinline__ void add_compensated(float value, float& sum, float& error) {
    const float adjusted = value - error;
    const float next = sum + adjusted;
    error = isfinite(next) ? (next - sum) - adjusted : 0.0f;
    sum = next;
}

__device__ __forceinline__ float reduce_weight_tile(const volatile float* tile, int column) {
    float sum = 0.0;
    #pragma unroll
    for (int row = 0; row < GEN_WEIGHT_ROWS; ++row)
        sum += tile[row * GEN_WARP_COLUMNS + column];
    return sum;
}

// Reduce row tiles in a fixed tree without atomic accumulation.
template<int N_GRADS, int WARPS = 8>
__global__ __launch_bounds__(32 * WARPS)
void lunatp_uuu_reduce_weight_fp32(
    const float* __restrict__ partial0,
    const float* __restrict__ partial1,
    float* __restrict__ output0,
    float* __restrict__ output1,
    int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int column = blockIdx.x * 32 + lane;
    int64_t begin = 0, end = rows;
    if constexpr (WARPS == 4) {
        const int64_t length = (rows + gridDim.y - 1) / gridDim.y;
        begin = int64_t(blockIdx.y) * length;
        end = min(rows, begin + length);
    }
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (column < GEN_WEIGHT_NUMEL) {
        for (int64_t row = begin + warp; row < end; row += 4 * WARPS) {
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int64_t r = row + part * WARPS;
                if (r < end) {
                    const int64_t offset = r * GEN_WEIGHT_NUMEL + column;
                    acc0[part] += __ldg(partial0 + offset);
                    if constexpr (N_GRADS == 2) acc1[part] += __ldg(partial1 + offset);
                }
            }
        }
    }
    __shared__ float sums[N_GRADS][32 * WARPS];
    sums[0][threadIdx.x] = (acc0[0] + acc0[1]) + (acc0[2] + acc0[3]);
    if constexpr (N_GRADS == 2)
        sums[1][threadIdx.x] = (acc1[0] + acc1[1]) + (acc1[2] + acc1[3]);
    __syncthreads();
    if (warp == 0 && column < GEN_WEIGHT_NUMEL) {
        float value0 = 0.0f;
        float value1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            value0 += sums[0][w * 32 + lane];
            if constexpr (N_GRADS == 2) value1 += sums[1][w * 32 + lane];
        }
        const int64_t offset = int64_t(blockIdx.y) * GEN_WEIGHT_NUMEL + column;
        output0[offset] = value0;
        if constexpr (N_GRADS == 2) output1[offset] = value1;
    }
}

template<int N_GRADS>
__global__ void lunatp_uuu_merge_weight_fp32(
    const float* __restrict__ partial0,
    const float* __restrict__ partial1,
    float* __restrict__ output0,
    float* __restrict__ output1,
    int parts) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= GEN_WEIGHT_NUMEL) return;
    float value0 = 0.0, value1 = 0.0;
    float correction0 = 0.0f, correction1 = 0.0f;
    for (int part = 0; part < parts; ++part) {
        const int64_t offset = int64_t(part) * GEN_WEIGHT_NUMEL + column;
        if constexpr (sizeof(float) == 4) {
            add_compensated(partial0[offset], value0, correction0);
            if constexpr (N_GRADS == 2) add_compensated(partial1[offset], value1, correction1);
        } else {
            value0 += partial0[offset];
            if constexpr (N_GRADS == 2) value1 += partial1[offset];
        }
    }
    output0[column] = value0;
    if constexpr (N_GRADS == 2) output1[column] = value1;
}
"""


def feature_gradient_source(terms, components, expressions, z, value, accumulator):
    if not expressions:
        return []

    # Gather the products that accompany each projected output gradient.
    combinations = {}
    for output, products in expressions.items():
        by_gradient = {}
        for feature, contraction in products:
            for weight, gradient in z[contraction]:
                by_gradient.setdefault(gradient, []).append((feature, weight))
        combinations[output] = by_gradient
    gradients = sorted({gradient for parts in combinations.values() for gradient in parts})
    classes = build_signed_ij_classes(terms, spec_y_offset=0, y_name_base=0)
    projection_cost = len(gradients) * sum(len(cls.members[0].terms) for cls in classes)
    projection_cost += sum(len(cls.members) for cls in classes) * sum(
        len(parts) for parts in combinations.values()
    )
    z_names = sorted({contraction for products in expressions.values() for _, contraction in products})
    direct_cost = len(components[2]) * sum(len(z[name]) for name in z_names)
    for output, products in expressions.items():
        axis = int(output in ("gy", "gry"))
        projection_cost += len(components[1 - axis]) * sum(map(len, combinations[output].values()))
        direct_cost += len(terms) * len(products) + len({(term[axis], abs(term[3])) for term in terms})

    lines = ["    {"]
    if projection_cost < direct_cost:
        for output, parts in combinations.items():
            other_axis = int(output in ("gx", "grx"))
            for gradient, products in parts.items():
                for component in components[other_axis]:
                    expression = " + ".join(
                        f"{value(feature, component)} * {value(weight)}" for feature, weight in products
                    )
                    lines.append(f"        const float fw_{output}_{gradient}_{component} = {expression};")
        for cls in classes:
            lines.append("        {")
            for gradient in gradients:
                _, _, k, coefficient = cls.members[0].terms[0]
                expression = f"{float_literal(coefficient)} * {value(gradient, k)}"
                for _, _, k, coefficient in cls.members[0].terms[1:]:
                    expression = f"fmaf({float_literal(coefficient)}, {value(gradient, k)}, {expression})"
                lines.append(f"            const float projected_{gradient} = {expression};")
            for member in cls.members:
                sign = "" if member.relative_sign == 1 else "-"
                for output, parts in combinations.items():
                    component, other = (
                        (member.i_idx, member.j_name) if output in ("gx", "grx")
                        else (member.j_name, member.i_idx)
                    )
                    dst = accumulator(output, component)
                    for gradient in parts:
                        lines.append(
                            f"            {dst} = fmaf({sign}projected_{gradient}, fw_{output}_{gradient}_{other}, {dst});"
                        )
            lines.append("        }")
    else:
        for name in z_names:
            for k in components[2]:
                expression = " + ".join(f"{value(w)} * {value(g, k)}" for w, g in z[name])
                lines.append(f"        const float {name}_{k} = {expression};")
        for output, products in expressions.items():
            mapped = (
                (j, k, i, c) if output in ("gx", "grx") else (i, k, j, c)
                for i, j, k, c in terms
            )
            lines.extend(cg_product_source(
                mapped, products, lambda c: accumulator(output, c),
                lambda name, c: f"{name}_{c}" if name in z else value(name, c),
                "        ",
            ))
    lines.append("    }")
    return lines


def weight_and_output_source(terms, components, expressions, cg, value, accumulator):
    pending = {q for products in expressions.values() for q, _ in products}
    lines = []
    while pending:
        # Use each Q before constructing the next one, in each sum's product order.
        q = next(q for q in sorted(pending) if all(
            previous not in pending for products in expressions.values()
            for index, (name, _) in enumerate(products) if name == q
            for previous, _ in products[:index]
        ))
        pending.remove(q)
        lines.append("    {")
        for k in components:
            lines.append(f"        float {q}_{k} = 0.0f;")
        lines.extend(cg_product_source(terms, cg[q], lambda k: f"{q}_{k}", value, "        "))
        for output, products in expressions.items():
            for name, role in products:
                if name != q:
                    continue
                for k in components:
                    is_weight = output in ("gw", "grw")
                    dst = accumulator(output, 0 if is_weight else k)
                    operand = value(role, k) if is_weight else value(role)
                    lines.append(f"        {dst} = fmaf({q}_{k}, {operand}, {dst});")
        lines.append("    }")
    return lines


def make_group_source(group, order, reduce_weight, offsets):
    """Generate one owner for the selected derivative slices."""
    names = group["outputs"]
    cg, z, expressions, _, _, roles = contraction_dependencies(order, names)
    channels = group["channels"]
    fused = group["layout"] == "fused"
    weight_names = [name for name in names if name in ("gw", "grw")]
    feature_names = [name for name in names if name not in ("gw", "grw")]
    slices = {
        name: group["output_slices"][name] if fused else ((group["offset"], group["dim"]),)
        for name in feature_names
    }
    input_products = {name: expressions[name] for name in feature_names if name != "gg"}
    weight_tiles = []
    lines = [
        f"float {name}_{offset}_{c} = 0.0f;"
        for name, ranges in slices.items() for offset, dim in ranges for c in range(dim)
    ]

    def load_value(role, offset, component, dim, name):
        pointer = "grad_out" if role == "g" else role
        return f"const float {name} = __ldg({pointer} + item_{role.lstrip('rb')} + {offset} + u * {dim} + {component});"

    if fused:
        lines.extend(
            load_value(role, offset, component, dim, f"{role}v_{offset}_{component}")
            for role, offset, component, dim in sorted(group["cached_values"])
        )
    for spec in group["specs"]:
        lines.append("{")
        components = [sorted({term[axis] for term in spec["terms"]}) for axis in range(3)]
        weighted = spec["has_weight"]

        def value(role, component=None):
            if component is None:
                return f"{role}v"
            if fused:
                return f"{role}v_{input_slice(spec, role)[0]}_{component}"
            return f"{role}v{component}"

        def accumulator(name, component):
            return f"{name}0" if name in weight_names else f"{name}_{output_slice(spec, name)[0]}_{component}"

        for role in INPUTS:
            if role not in roles:
                continue
            if role in ("w", "rw", "bw"):
                if weighted:
                    pointer = "weight" if role == "w" else role
                    operand = f"__ldg({pointer} + item_w + {spec['weight_offset']} + u)"
                else:
                    operand = "1.0f" if role == "w" else "0.0f"
                lines.append(f"    const float {value(role)} = {operand};")
            elif not fused:
                offset, dim, axis = input_slice(spec, role)
                lines.extend(
                    "    " + load_value(role, offset, c, dim, value(role, c))
                    for c in components[axis]
                )

        lines.extend(feature_gradient_source(spec["terms"], components, input_products, z, value, accumulator))
        active_weight = weight_names if weighted else []
        for name in active_weight:
            lines.append(f"    float {accumulator(name, 0)} = 0.0f;")
        weight_and_output = {name: expressions[name] for name in names if name in active_weight or name == "gg"}
        lines.extend(weight_and_output_source(
            spec["terms"], components[2], weight_and_output, cg, value, accumulator,
        ))
        for name in active_weight:
            index = f"item_partial + {spec['weight_offset']} + u"
            if reduce_weight:
                slot = len(weight_tiles)
                weight_tiles.append(
                    f"{name}_out[{index}] = reduce_weight_tile(weight_tile + {slot} * GEN_THREADS, lane);"
                )
                address = f"weight_tile[{slot} * GEN_THREADS + threadIdx.x]"
                lines.append(f"    {address} = n == first_row ? {accumulator(name, 0)} : {address} + {accumulator(name, 0)};")
            else:
                lines.append(f"    {name}_out[{index}] = {accumulator(name, 0)};")
        lines.append("}")
    for name, ranges in slices.items():
        row_base = "item_x" if name in ("gx", "grx") else "item_y" if name in ("gy", "gry") else "item_g"
        for offset, dim in ranges:
            for c in range(dim):
                lines.append(f"{name}_out[{row_base} + {offset} + u * {dim} + {c}] = {name}_{offset}_{c};")

    slots = len(weight_tiles)
    body = "\n".join(lines)
    if reduce_weight:
        body = (
            f"if (u < {channels}) {{\n"
            + "    for (Index n = first_row; n < end; n += GEN_WEIGHT_ROWS) {\n"
            + indent(offsets + "\n" + body, "        ") + "\n    }\n}"
        )
    if slots:
        body = (
            body
            + f"\nif (first_row >= end || u >= {channels}) {{\n    #pragma unroll\n    for (int slot = 0; slot < {slots}; ++slot)"
            + "\n        weight_tile[slot * GEN_THREADS + threadIdx.x] = 0.0f;\n}\n"
            + f"__syncthreads();\nif (row == 0 && u < {channels}) {{\n"
            + indent("\n".join(weight_tiles), "    ") + "\n}"
        )
    elif not reduce_weight:
        body = f"if (u >= {channels}) return;\n" + body
    return body, slots


def make_source(
    meta,
    order,
    *,
    shared_limit,
    register_budget,
    fused_register_budget,
    full_register_budget=0,
    need_grad_weight=True,
    need_grad_rw=True,
    only_x=False,
    needs=None,
):
    """Generate the requested backward order and its current-stream binding."""
    inputs = ("y", "w", "g") if only_x else INPUTS[: (4, 7, 11)[order - 1]]
    outputs = (
        ["gx"]
        if only_x
        else [
            name
            for name in PROGRAMS[order]["outputs"]
            if (name != "gw" or need_grad_weight) and (name != "grw" or need_grad_rw)
            and (needs is None or needs[PROGRAMS[order]["outputs"].index(name)])
        ]
    )
    extra_source = extra_bindings = ""
    if order == 1 and not only_x:
        grad_x = make_source(
            meta, 1, shared_limit=shared_limit, register_budget=register_budget,
            fused_register_budget=fused_register_budget, only_x=True,
        )
        extra_source = "namespace uuu_grad_x {\n" + grad_x + "\n}\n"
        dtype_name = "fp64" if meta.get("dtype") is torch.float64 else "fp32"
        entry = f"""lunatp_uuu_bwd_x_{meta["weight_mode"]}_{dtype_name}"""
        extra_bindings = (
            f'    m.def("{entry}", &uuu_grad_x::{entry}, "UUU grad_x (CUDA)");\n'
        )
    weight_outputs = [name for name in outputs if name in ("gw", "grw")]
    reduce_weight = bool(weight_outputs and meta["weight_mode"] == "shared" and meta["weight_numel"])
    scalar_bytes = 8 if meta.get("dtype") is torch.float64 else 4
    weight_slots = shared_limit // (UUU_THREADS * scalar_bytes)

    def fuse(paths, names, budget=register_budget):
        weight_count = sum(name in weight_outputs for name in names)
        partial_slots = weight_count * sum(spec["has_weight"] for spec in paths) if reduce_weight else 0
        if partial_slots > weight_slots:
            return None
        return prepare_fused_group(
            order, meta.get("dtype"), paths, names, register_budget=budget,
        )

    if only_x:
        groups = build_uuu_groups(meta, outputs)
    else:
        groups = []
        for paths in connected_path_groups(meta["generated_specs"]):
            fused = fuse(paths, outputs, max(register_budget, full_register_budget))
            if fused is not None:
                groups.append(fused)
                continue
            # Split by output family when the full group exceeds the register budget.
            # Weight and output gradients share Q contractions.
            families = [
                [name for name in outputs if name in ("gx", "grx")],
                [name for name in outputs if name in ("gy", "gry")],
                [name for name in outputs if name in ("gw", "grw", "out", "gg")],
            ]
            for family in families:
                if not family:
                    continue
                fused = fuse(paths, family)
                if fused is not None:
                    groups.append(fused)
                    continue
                weight_names = [name for name in family if name in ("gw", "grw")]
                output_names = [name for name in family if name in ("out", "gg")]
                parts = (
                    [weight_names, output_names]
                    if weight_names and output_names
                    else [family]
                )
                for names in parts:
                    fused = fuse(paths, names)
                    if fused is not None:
                        groups.append(fused)
                    else:
                        groups.extend(
                            build_uuu_groups({**meta, "generated_specs": paths}, names)
                        )
    # Pair weight and output gradients to reuse each path's Q contractions.
    if order >= 2 and weight_outputs:
        weight_offsets = {
            spec["weight_offset"]
            for group in groups
            if group["layout"] == "weight"
            for spec in group["specs"]
        }
        paired_offsets = set()
        for group in groups:
            can_share_tile = not reduce_weight or len(group["specs"]) * len(weight_outputs) <= weight_slots
            if group["layout"] == "output" and can_share_tile and all(
                spec["has_weight"] and spec["weight_offset"] in weight_offsets
                for spec in group["specs"]
            ):
                group["outputs"] = group["outputs"] + weight_outputs
                paired_offsets.update(spec["weight_offset"] for spec in group["specs"])
        groups = [
            group
            for group in groups
            if group["layout"] != "weight"
            or group["specs"][0]["weight_offset"] not in paired_offsets
        ]

    specialize = order == 1 and scalar_bytes == 4 and not reduce_weight and not only_x
    channel_widths = {group["channels"] for group in groups}
    wide_rows = specialize and len(channel_widths) == 1 and min(channel_widths) >= 32
    row, offset_type = ("int64_t(n)", "int64_t") if wide_rows else ("n", "Index")
    weight_item = "0" if meta["weight_mode"] == "shared" else f"{row} * GEN_WEIGHT_NUMEL"
    partial_item = "row_tile" if reduce_weight else "n"
    offsets = f"""const {offset_type} item_x = {row} * GEN_IN1_DIM;
    const {offset_type} item_y = {row} * GEN_IN2_DIM;
    const {offset_type} item_g = {row} * GEN_OUT_DIM;
    const {offset_type} item_w = {weight_item};"""
    group_sources, tile_slots = zip(*(make_group_source(group, order, reduce_weight, offsets) for group in groups))
    cache_row_bytes = 0
    if (
        (order == 3 or (order == 1 and scalar_bytes == 8 and not only_x))
        and meta["weight_mode"] == "external"
        and (max if order == 3 else sum)(map(len, group_sources)) >= UUU_GROUP_MAJOR_SOURCE_BYTES
        and len({group["channels"] for group in groups}) == 1
    ):
        # Start with the longest groups to reduce idle SMs at the tail.
        groups, group_sources, tile_slots = zip(*sorted(
            zip(groups, group_sources, tile_slots), key=lambda entry: len(entry[1]), reverse=True,
        ))
        widths = dict(
            x=meta["in1_dim"], y=meta["in2_dim"], w=meta["weight_numel"], g=meta["out_dim"],
        )
        cache_row_bytes = scalar_bytes * sum(widths[name.lstrip("rb")] for name in inputs)
    scratch = f"__shared__ volatile float weight_tile[{max(tile_slots)} * GEN_THREADS];" if reduce_weight else ""

    phase_suffix = ("fwd", "bwd", "double_bwd", "triple_bwd")[order]
    entry = f"""lunatp_uuu_{phase_suffix}{("_x" if only_x else "")}_{meta["weight_mode"]}_fp32"""
    kernel = f"""lunatp_uuu_{phase_suffix}{("_x" if only_x else "")}_fp32"""
    input_names = [
        "weight" if name == "w" else "grad_out" if name == "g" else name
        for name in inputs
    ]
    declarations = [f"at::Tensor {name}" for name in input_names]
    pointers = [f"const float* __restrict__ {name}" for name in input_names]
    pointers.extend(f"float* __restrict__ {name}_out" for name in outputs)
    arguments = [f"{name}.data_ptr<float>()" for name in input_names]
    arguments.extend(
        f"""{name}{("_work" if name in weight_outputs else "")}.data_ptr<float>()"""
        for name in outputs
    )
    # Scopes bound path-local register lifetimes even in long grouped path lists.
    cases = []
    for index, body in enumerate(group_sources):
        cases.append(
            f"case {index}: {{\n"
            + "\n".join("    " + line for line in body.splitlines())
            + "\n    break;\n}"
        )
    weight_groups = {index for index, slots in enumerate(tile_slots) if slots}
    index, grid, constants = make_channel_schedule(
        groups, cases, reduce_weight=reduce_weight, weight_groups=weight_groups,
        cache_row_bytes=cache_row_bytes,
        dense_rows=specialize or (order == 3 and scalar_bytes == 4 and not reduce_weight),
        wave_tail=(4, 5) if order == 3 else (1, 4),
    )
    # A smaller block relaxes register allocation when the occupancy target is high.
    resident_blocks = 2 if (
        (meta.get("dtype") is torch.float64 and order >= 2)
        or any(group.get("registers", 0) > fused_register_budget for group in groups)
    ) else 4
    threads = UUU_THREADS
    if not reduce_weight and resident_blocks > 2 and max(map(len, cases)) >= UUU_GROUP_MAJOR_SOURCE_BYTES:
        threads //= 2
    if specialize:
        index = index.replace("blockDim.x", "BlockThreads")
    anchor = "grad_out" if only_x else "x"
    allocations = []
    for output in outputs:
        if output in ("gw", "grw"):
            allocations.append(f"auto {output} = at::empty_like(weight);")
            allocations.append(
                f"auto {output}_work = "
                + (
                    f"partial_rows == 1 ? {output} : at::empty({{partial_rows, GEN_WEIGHT_NUMEL}}, weight.options());"
                    if reduce_weight
                    else f"{output};"
                )
            )
        else:
            if output in ("gx", "grx"):
                shape = "GEN_IN1_DIM"
            elif output in ("gy", "gry"):
                shape = "GEN_IN2_DIM"
            else:
                shape = "GEN_OUT_DIM"
            tensor_width = (
                meta["in1_dim"]
                if output in ("gx", "grx")
                else meta["in2_dim"]
                if output in ("gy", "gry")
                else meta["out_dim"]
            )
            slices = set()
            for spec in meta["generated_specs"]:
                offset, width = output_slice(spec, output)
                slices.add((offset, spec["channels"] * width))
            initialize = (
                "zeros" if sum(span for _, span in slices) != tensor_width else "empty"
            )
            allocations.append(
                f"auto {output} = at::{initialize}({{num_items, {shape}}}, {anchor}.options());"
            )
    if only_x:
        returned = outputs[0]
        return_type = "at::Tensor"
    else:
        returned = "{" + ", ".join(outputs) + "}"
        return_type = "std::vector<at::Tensor>"

    reduction = ""
    if reduce_weight:
        names = weight_outputs + [None] * (2 - len(weight_outputs))
        args = [
            f"{name}_work.data_ptr<float>()" if name else "nullptr" for name in names
        ]
        args += [f"{name}.data_ptr<float>()" if name else "nullptr" for name in names]
        # Short batches keep one launch. Partition a long batch only when its
        # column grid cannot fill four blocks per SM; the bounded partials
        # retain accurate, deterministic shared-weight sums.
        partial_args = args[:2] + [
            f"{name}_parts.data_ptr<float>()" if name else "nullptr" for name in names
        ]
        merge_args = partial_args[2:] + args[2:]
        partial_allocations = [
            f"auto {name}_parts = at::empty({{parts, GEN_WEIGHT_NUMEL}}, weight.options());"
            for name in names
            if name
        ]
        partial_allocation_source = indent("\n".join(partial_allocations), "        ")
        reduction = r"""
    if (partial_rows > 1) {{
    constexpr int column_blocks = (GEN_WEIGHT_NUMEL + 31) / 32;
    int parts = 1;
    if (partial_rows > 512) {{
        const int target = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        parts = int(std::min(int64_t(32), (partial_rows + 127) / 128));
        parts = std::min(parts, (target + column_blocks - 1) / column_blocks);
        if constexpr (sizeof(float) == 4) {{
            // Keep each FP32 serial sum short without widening the accumulator.
            parts = std::max(parts, int(std::min(int64_t(65535), (partial_rows + 4095) / 4096)));
        }}
    }}
    if (parts > 1) {{
{partial_allocation_source}
        lunatp_uuu_reduce_weight_fp32<{weight_outputs_count}, 4><<<dim3(column_blocks, parts), 128, 0, stream>>>(
                {partial_args}, partial_rows);
        lunatp_uuu_merge_weight_fp32<{weight_outputs_count}><<<(GEN_WEIGHT_NUMEL + 127) / 128, 128, 0, stream>>>(
                {merge_args}, parts);
    }} else {{
        lunatp_uuu_reduce_weight_fp32<{weight_outputs_count}, 8><<<column_blocks, 256, 0, stream>>>({args}, partial_rows);
    }}
    }}""".format(
            partial_allocation_source=partial_allocation_source,
            weight_outputs_count=len(weight_outputs),
            partial_args=", ".join(partial_args),
            merge_args=", ".join(merge_args),
            args=", ".join(args),
        )
    empty = "\n".join(f"        {name}.zero_();" for name in weight_outputs)
    feature_width = 0
    if reduce_weight:
        _, _, _, _, _, roles = contraction_dependencies(order, outputs)
        widths = {"x": meta["in1_dim"], "y": meta["in2_dim"], "g": meta["out_dim"], "w": 0}
        feature_width = sum(widths[role.lstrip("rb")] for role in roles)
        feature_width += sum(widths[name[1:].lstrip("r")] for name in outputs)
    partial_rows = r"""
    const int64_t row_blocks = (num_items + GEN_WEIGHT_ROWS - 1) / GEN_WEIGHT_ROWS;
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const bool resident = num_items <= int64_t(props->l2CacheSize) / (sizeof(float) * {feature_width});
    const int64_t target = (resident ? 16 : 4) * props->multiProcessorCount;
    const int64_t wanted = 1 + row_blocks * GEN_NUM_WARP_TASKS / target;
    const int tile_rows = GEN_WEIGHT_ROWS * std::min(int64_t(4), wanted);
    const int64_t partial_rows = (num_items + tile_rows - 1) / tile_rows;
""".format(feature_width=feature_width) if reduce_weight else ""
    tile_argument = ", tile_rows" if reduce_weight else ""
    tile_parameter = ", int tile_rows" if reduce_weight else ""
    kernel_template = "template<int BlockThreads>\n" if specialize else ""
    block_threads = "BlockThreads" if specialize else "GEN_THREADS"
    launch = make_thread_launch(
        kernel, ", ".join(arguments) + ", num_items" + tile_argument, threads, specialize,
    )

    case_source = indent("\n".join(cases), "        ")
    allocation_source = indent("\n".join(allocations), "    ")
    headers = CUDA_HEADERS if not only_x else "\n" * 6
    source = r"""
{headers}

namespace {{

constexpr int GEN_IN1_DIM = {in1_dim};
constexpr int GEN_IN2_DIM = {in2_dim};
constexpr int GEN_OUT_DIM = {out_dim};
constexpr int GEN_WEIGHT_NUMEL = {weight_numel};
constexpr int GEN_THREADS = {UUU_THREADS};
{constants}
{reduction_source}
{kernel_template}__global__ __launch_bounds__({block_threads}, {resident_blocks})
void {kernel}(
    {pointers},
    int64_t num_items{tile_parameter}) {{
    {index}
    {offsets}
    const Index item_partial = {partial_item} * GEN_WEIGHT_NUMEL;
    {scratch}
    switch (group) {{
{case_source}
        default: break;
    }}
}}

{return_type} {entry}({declarations}) {{
    c10::cuda::CUDAGuard guard({anchor}.device());
    const int64_t num_items = {anchor}.size(0);
    {partial_rows}
{allocation_source}
    if (num_items == 0) {{
{empty}
        return {returned};
    }}
    {grid}
    cudaStream_t stream = at::cuda::getCurrentCUDAStream({anchor}.get_device());
    {launch}
    {reduction}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {returned};
}}

}}  // namespace

""".format(
        headers=headers,
        in1_dim=meta["in1_dim"],
        in2_dim=meta["in2_dim"],
        out_dim=meta["out_dim"],
        weight_numel=meta["weight_numel"],
        UUU_THREADS=threads,
        constants=constants,
        reduction_source=WEIGHT_REDUCTION_SOURCE if reduction else "",
        resident_blocks=resident_blocks,
        kernel=kernel,
        kernel_template=kernel_template,
        block_threads=block_threads,
        launch=launch,
        pointers=", ".join(pointers),
        index=index,
        offsets="" if reduce_weight else offsets,
        partial_item=partial_item,
        partial_rows=partial_rows,
        tile_parameter=tile_parameter,
        tile_argument=tile_argument,
        scratch=scratch,
        case_source=case_source,
        return_type=return_type,
        entry=entry,
        declarations=", ".join(declarations),
        anchor=anchor,
        allocation_source=allocation_source,
        empty=empty,
        returned=returned,
        grid=grid,
        arguments=", ".join(arguments),
        reduction=reduction,
    )
    if not only_x:
        source += extra_source + r"""PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    cudaFuncAttributes attributes;
    const auto status = cudaFuncGetAttributes(&attributes, {kernel_ref});
    TORCH_CHECK(status == cudaSuccess, "UUU first kernel initialization: ", cudaGetErrorString(status));
    m.def("{entry}", &{entry}, "UUU {phase_suffix} {weight_mode} weights (CUDA)");
{extra_bindings}}}
""".format(
            kernel_ref=f"{kernel}<{threads}>" if specialize else kernel,
            entry=entry,
            phase_suffix=phase_suffix,
            weight_mode=meta["weight_mode"],
            extra_bindings=extra_bindings,
        )
    return cuda_source_for_dtype(source, meta.get("dtype", torch.float32))


def run(op, order, *inputs, only_x=False, needs=None):
    if not op.meta["generated_specs"]:
        if only_x:
            return inputs[0].new_zeros((inputs[0].shape[0], op.meta["in1_dim"]))
        return tuple(
            torch.zeros_like(value) if needs is None or needs[index] else None
            for index, value in enumerate(inputs[: (3, 4, 7)[order - 1]])
        )

    native_needs = tuple(needs) if needs is not None else (True,) * (3, 4, 7)[order - 1]
    if not any(native_needs) and not only_x:
        return (None,) * len(native_needs)
    need_grad_weight = native_needs[2]
    need_grad_rw = order == 3 and native_needs[6]
    props = get_device_properties(inputs[0].device)
    arch = f"{props.major}{props.minor}"
    shared_limit = props.shared_memory_per_block
    key = inputs[0].device, order, native_needs
    launch = op.kernels.get(key)
    if launch is None:
        dtype_name = "fp64" if op.compute_dtype is torch.float64 else "fp32"
        phase = ("bwd", "double_bwd", "triple_bwd")[order - 1]
        fused_register_budget = max(0, registers_per_thread(props, UUU_THREADS, 4) - 16)
        register_budget = fused_register_budget
        if op.compute_dtype is torch.float32:
            # Round the estimated live state down to leave room for the launch bookkeeping.
            register_budget = registers_per_thread(props, UUU_THREADS, 3) // 16 * 16
        full_register_budget = register_budget
        if op.compute_dtype is torch.float64 and order <= 2 and op.weight_mode == "external":
            # A complete group can reuse its operands across all gradients.
            blocks = 3 if order == 1 else 2
            full_register_budget = (
                registers_per_thread(props, UUU_THREADS, blocks) - 16 * (4 - blocks)
            )
        extension = load_uuu_extension(
            f"lunatp_uuu_{phase}_{op.weight_mode}_{dtype_name}",
            make_source(
                op.meta,
                order,
                shared_limit=shared_limit,
                register_budget=register_budget,
                fused_register_budget=fused_register_budget,
                full_register_budget=full_register_budget,
                need_grad_weight=need_grad_weight,
                need_grad_rw=need_grad_rw,
                needs=native_needs,
            ),
            op.compute_dtype, arch, op.index_bits,
        )
        if order == 1:
            launch = (
                getattr(extension, f"lunatp_uuu_bwd_{op.weight_mode}_{dtype_name}"),
                getattr(extension, f"lunatp_uuu_bwd_x_{op.weight_mode}_{dtype_name}"),
            )
        else:
            launch = getattr(
                extension, f"lunatp_uuu_{phase}_{op.weight_mode}_{dtype_name}"
            )
        op.kernels[key] = launch
    if order == 1:
        launch = launch[only_x]

    result = launch(*inputs)
    if only_x:
        return result
    values = iter(result)
    return tuple(next(values) if needed else None for needed in native_needs)
