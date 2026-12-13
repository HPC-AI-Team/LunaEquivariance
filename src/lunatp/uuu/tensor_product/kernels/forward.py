"""UUU forward CUDA templates."""

from collections.abc import Mapping
from textwrap import indent
import torch
from .....utils.precision import float_literal, cuda_source_for_dtype
from .....utils.extension import get_device_properties
from ....utils.runtime import registers_per_thread
from .utils import (
    UUU_THREADS,
    CUDA_HEADERS,
    make_channel_schedule,
    connected_path_groups,
    prepare_fused_group,
    build_uuu_groups,
    cg_product_source,
    load_uuu_extension,
    make_thread_launch,
)


def make_group_source(group, group_coefficients):
    cached = group.get("cached_values", ())
    ranges = (
        [(offset, dim, range(dim)) for offset, dim in group["output_slices"]["out"]]
        if group["layout"] == "fused"
        else [(group["offset"], group["dim"], range(group["dim"]))]
    )
    lines = [f'if (u >= {group["channels"]}) return;']
    lines.extend(
        f"float out_{offset}_{c} = 0.0f;"
        for offset, _, selected in ranges for c in selected
    )

    def load(role, offset, component, dim):
        return f"__ldg({role} + item_{role} + {offset} + u * {dim} + {component})"

    def variable(role, offset, component):
        return f"{role}v_{offset}_{component}"

    for role, offset, c, dim in sorted(cached):
        lines.append(f"const float {variable(role, offset, c)} = {load(role, offset, c, dim)};")
    for spec in group["specs"]:
        terms = spec["terms"]
        if not terms:
            continue
        lines.append("{")
        components = [sorted({term[axis] for term in terms}) for axis in range(3)]
        for axis, role in enumerate(("x", "y")):
            offset, dim = spec[f"{role}_offset"], spec[f"d{axis + 1}"]
            for c in components[axis]:
                key = (role, offset, c, dim)
                if key in cached:
                    continue
                lines.append(f"    const float {variable(role, offset, c)} = {load(*key)};")
        weight = f'__ldg(weight + item_w + {spec["weight_offset"]} + u)' if spec["has_weight"] else "1.0f"
        lines.append(f"    const float wv = {weight};")
        lines.extend(f"    float q0_{k} = 0.0f;" for k in components[2])
        if group_coefficients:
            lines.extend(cg_product_source(
                terms, (("x", "y"),), lambda k: f"q0_{k}",
                lambda role, c: variable(role, spec[f"{role}_offset"], c),
                "    ",
            ))
        else:
            for i, j, k, coefficient in terms:
                left = variable("x", spec["x_offset"], i)
                right = variable("y", spec["y_offset"], j)
                lines.append(f"    q0_{k} = fmaf({float_literal(coefficient)}, {left} * {right}, q0_{k});")
        for k in components[2]:
            out = f'out_{spec["out_offset"]}_{k}'
            lines.append(f"    {out} = fmaf(q0_{k}, wv, {out});")
        lines.append("}")
    for offset, dim, selected in ranges:
        for c in selected:
            lines.append(f"out_out[item_g + {offset} + u * {dim} + {c}] = out_{offset}_{c};")
    return "\n".join(lines)


def forward_groups(meta, register_budget):
    dtype = meta.get("dtype", torch.float32)
    for paths in connected_path_groups(meta["generated_specs"]):
        fused = prepare_fused_group(0, dtype, paths, ("out",), register_budget=register_budget)
        if fused is not None:
            yield fused
        else:
            yield from build_uuu_groups({**meta, "generated_specs": paths}, ("out",))


def make_source(
    meta: Mapping[str, object], *, register_budget, group_coefficients=False, specialize=True,
) -> str:
    """Generate forward kernels and their current-stream tensor binding."""
    groups = list(forward_groups(meta, register_budget))
    specialize = specialize and meta.get("dtype") is not torch.float64
    widths = {group["channels"] for group in groups}
    wide_tile = specialize and len(widths) == 1 and min(widths) >= 32
    bodies = [
        make_group_source(
            group, not wide_tile and (group_coefficients or bool(group.get("cached_values"))),
        )
        for group in groups
    ]
    entry = f"""lunatp_uuu_fwd_{meta["weight_mode"]}_fp32"""
    kernel = "lunatp_uuu_fwd_fp32"
    # Scopes bound path-local register lifetimes even in long grouped path lists.
    cases = []
    for index, body in enumerate(bodies):
        cases.append(
            f"case {index}: {{\n"
            + "\n".join("    " + line for line in body.splitlines())
            + "\n    break;\n}"
        )
    # Expensive angular groups benefit from more than one warp per CTA
    # once the work can fill an SM-wide wave.
    heavy_rows = max(sum(len(spec["terms"]) for spec in group["specs"]) for group in groups) >= 4 * UUU_THREADS
    index, grid, constants = make_channel_schedule(groups, cases, heavy_rows=heavy_rows)
    if specialize:
        index = index.replace("blockDim.x", "BlockThreads")
    kernel_template = "template<int BlockThreads>\n" if specialize else ""
    block_threads = "BlockThreads" if specialize else "GEN_THREADS"
    launch = make_thread_launch(
        kernel, "x.data_ptr<float>(), y.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(), num_items",
        UUU_THREADS, specialize,
    )
    slices = {
        (spec["out_offset"], spec["channels"] * spec["d3"])
        for spec in meta["generated_specs"]
    }
    initialize = (
        "zeros" if sum(span for _, span in slices) != meta["out_dim"] else "empty"
    )
    allocation_source = (
        f"auto out = at::{initialize}({{num_items, GEN_OUT_DIM}}, x.options());"
    )
    row, offset_type = ("int64_t(n)", "int64_t") if wide_tile else ("n", "Index")
    weight_item = "0" if meta["weight_mode"] == "shared" else f"{row} * GEN_WEIGHT_NUMEL"
    case_source = indent("\n".join(cases), "        ")
    headers = CUDA_HEADERS
    source = r"""
{headers}

namespace {{

constexpr int GEN_IN1_DIM = {in1_dim};
constexpr int GEN_IN2_DIM = {in2_dim};
constexpr int GEN_OUT_DIM = {out_dim};
constexpr int GEN_WEIGHT_NUMEL = {weight_numel};
constexpr int GEN_THREADS = {UUU_THREADS};
{constants}

{kernel_template}__global__ __launch_bounds__({block_threads}, 4)
void {kernel}(
    const float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ weight, float* __restrict__ out_out,
    int64_t num_items) {{
    {index}
    const {offset_type} item_x = {row} * GEN_IN1_DIM;
    const {offset_type} item_y = {row} * GEN_IN2_DIM;
    const {offset_type} item_g = {row} * GEN_OUT_DIM;
    const {offset_type} item_w = {weight_item};
    switch (group) {{
{case_source}
        default: break;
    }}
}}

at::Tensor {entry}(at::Tensor x, at::Tensor y, at::Tensor weight) {{
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t num_items = x.size(0);
    {allocation_source}
    if (num_items == 0) {{
        return out;
    }}
    {grid}
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
    {launch}

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}}

}}  // namespace

""".format(
        headers=headers,
        in1_dim=meta["in1_dim"],
        in2_dim=meta["in2_dim"],
        out_dim=meta["out_dim"],
        weight_numel=meta["weight_numel"],
        UUU_THREADS=UUU_THREADS,
        constants=constants,
        kernel=kernel,
        kernel_template=kernel_template,
        block_threads=block_threads,
        launch=launch,
        index=index,
        row=row,
        offset_type=offset_type,
        weight_item=weight_item,
        case_source=case_source,
        entry=entry,
        allocation_source=allocation_source,
        grid=grid,
    )
    source += r"""PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    cudaFuncAttributes attributes;
    const auto status = cudaFuncGetAttributes(&attributes, {kernel_ref});
    TORCH_CHECK(status == cudaSuccess, "UUU first kernel initialization: ", cudaGetErrorString(status));
    m.def("{entry}", &{entry}, "UUU fwd {weight_mode} weights (CUDA)");
}}
""".format(
        kernel_ref=f"{kernel}<{UUU_THREADS}>" if specialize else kernel, entry=entry, weight_mode=meta["weight_mode"]
    )
    return cuda_source_for_dtype(source, meta.get("dtype", torch.float32))


def run(op, x, edge_attr, weight):
    if not op.meta["generated_specs"]:
        return x.new_zeros((x.shape[0], op.meta["out_dim"]))
    props = get_device_properties(x.device)
    arch = f"{props.major}{props.minor}"
    work = x.shape[0] * op.meta["max_channels"]
    group_coefficients = work <= 2 * props.multi_processor_count * UUU_THREADS
    # Once a full resident grid is available, the throughput schedule
    # amortizes address calculations and benefits from grouped coefficients.
    specialize = (
        op.compute_dtype is torch.float32
        and work < props.multi_processor_count * props.max_threads_per_multi_processor
    )
    key = x.device, 0, group_coefficients, specialize
    launch = op.kernels.get(key)
    if launch is None:
        dtype_name = "fp64" if op.compute_dtype is torch.float64 else "fp32"
        name = f"lunatp_uuu_fwd_{op.weight_mode}_{dtype_name}"
        # Leave space for pointers and index arithmetic in the four-CTA schedule.
        register_budget = max(0, registers_per_thread(props, UUU_THREADS, 4) - 16)
        source = make_source(
            op.meta, register_budget=register_budget, group_coefficients=group_coefficients,
            specialize=specialize,
        )
        extension = load_uuu_extension(name, source, op.compute_dtype, arch, op.index_bits)
        launch = getattr(extension, name)
        op.kernels[key] = launch
    return launch(x, edge_attr, weight)
