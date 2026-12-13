"""UVU forward CUDA templates."""

from collections.abc import Mapping
from textwrap import indent

import torch

from ....utils.cg import weight_channel_offset
from .....utils.precision import cuda_source_for_dtype, float_literal
from .....utils.extension import load_tp_extension
from .utils import subwarp_channels


def make_uvu_forward_source(meta: Mapping[str, object]) -> str:
    """Give each warp one output channel tile and traverse its CG paths."""
    fp64 = meta.get("dtype") is torch.float64
    vector_width = 2 if fp64 else 4
    lanes = subwarp_channels(meta["max_channels"])
    threads = 256 if lanes == 32 else 64
    groups = {}
    for spec in meta["generated_specs"]:
        key = spec["out_offset"], spec["channels"], spec["d3"]
        groups.setdefault(key, []).append(spec)
    groups = sorted(groups.items())
    cases, task_index, group_index, group_blocks, group_ends = [], [], [], [], []
    tasks = 0
    scratch_width = 0
    for group, ((out_offset, channels, d3), specs) in enumerate(groups):
        count = (channels + lanes - 1) // lanes
        branch = "if" if group == 0 else "else if"
        task_index.append(f"{branch}(task < {tasks + count}) {{ group={group}; u_base=(task-{tasks})*GEN_LANES; }}")
        previous = '0' if group == 0 else f'end{group-1}'
        group_blocks.append(f'(row_groups*{count}+GEN_WARPS-1)/(GEN_WARPS)')
        group_ends.append(f'const uint64_t end{group}={previous}+(uint64_t(row_groups)*{count}+GEN_WARPS-1)/(GEN_WARPS);')
        group_index.append(f'{branch}(block<end{group}) {{ const uint64_t work=(block-{previous})*GEN_WARPS+warp; group={group}; n=(work/{count})*GEN_ROWS+packed_row; u_base=(work%{count})*GEN_LANES; }}')
        tasks += count
        lines = [f"case {group}: {{", f"    if(u >= {channels}) return;"]
        lines.extend(f"    float acc{k}=0.f;" for k in range(d3))
        x_groups = {}
        for spec in specs:
            x_groups.setdefault((spec["x_offset"], spec["d1"]), []).append(spec)
        for (x_offset, d1), x_specs in x_groups.items():
            lines.append("    {")
            for i in range(d1):
                lines.append(f"        const float xv{i}=__ldg(x+item_x+{x_offset}+u*{d1}+{i});")
            y_groups = {}
            for spec in x_specs:
                y_groups.setdefault((spec["y_offset"], spec["d2"]), []).append(spec)
            for (y_offset, d2), y_specs in y_groups.items():
                lines.append("        {")
                for j in range(d2):
                    lines.append(f"            const float yv{j}=__ldg(y+item_y+{y_offset+j});")
                for spec in y_specs:
                    lines.append(f"            {{ const float ww=__ldg(weight+item_w+{spec['weight_offset']}+{weight_channel_offset(spec)});")
                    for i, j, k, coefficient in spec["terms"]:
                        lines.append(f"                acc{k}=fmaf({float_literal(coefficient)}*yv{j},ww*xv{i},acc{k});")
                    lines.append("            }")
                lines.append("        }")
            lines.append("    }")
        # Reorder the warp tile for aligned vector stores.
        if (channels % lanes == 0 and d3 >= (3 if fp64 else 5) and
                meta["out_dim"] % 4 == 0 and out_offset % 4 == 0):
            scratch_width = max(scratch_width, d3)
            for k in range(d3):
                lines.append(f"    out_tile[worker*GEN_LANES*GEN_SCRATCH_WIDTH+lane*{d3}+{k}]=acc{k};")
            lines.append("    __syncwarp(mask);")
            for iteration in range((d3 + vector_width - 1) // vector_width):
                base = iteration * lanes * vector_width
                remaining = lanes*d3-base
                if remaining < lanes*vector_width:
                    lines.append(f"    if(lane < {remaining//vector_width}) {{")
                padding = "        " if remaining < lanes*vector_width else "    "
                lines.append(f"{padding}const int q{iteration}={base}+lane*{vector_width};")
                lines.append(f"{padding}const float{vector_width} packed{iteration}=*reinterpret_cast<const float{vector_width}*>(out_tile+worker*GEN_LANES*GEN_SCRATCH_WIDTH+q{iteration});")
                lines.append(f"{padding}*reinterpret_cast<float{vector_width}*>(out+item_out+{out_offset}+u_base*{d3}+q{iteration})=packed{iteration};")
                if remaining < lanes*vector_width:
                    lines.append("    }")
            lines.append("    __syncwarp(mask);")
        else:
            for k in range(d3):
                lines.append(f"    out[item_out+{out_offset}+u*{d3}+{k}]=acc{k};")
        lines.extend(("    break;", "}"))
        cases.append("\n".join(lines))
    # Use larger blocks when each item supplies enough channel tiles
    # and the live angular state is small.
    if (
        lanes == 32 and meta["weight_mode"] == "external" and tasks >= 2 * threads // 32
        and max(spec["d1"] + spec["d2"] + spec["d3"] for spec in meta["generated_specs"]) <= 9
    ):
        threads *= 2
    source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

namespace {{
constexpr int GEN_IN1_DIM = {in1_dim};
constexpr int GEN_IN2_DIM = {in2_dim};
constexpr int GEN_OUT_DIM = {out_dim};
constexpr int GEN_WEIGHT_NUMEL = {weight_numel};
constexpr int GEN_SCRATCH_WIDTH = {scratch_width};
constexpr int GEN_WARP_TASKS = {tasks};
constexpr int GEN_THREADS = {threads};
constexpr int GEN_LANES = {lanes};
constexpr int GEN_WARPS = GEN_THREADS / 32;
constexpr int GEN_ROWS = 32 / GEN_LANES;
constexpr int GEN_SHARED_BYTES = GEN_THREADS * GEN_SCRATCH_WIDTH * sizeof(float);

__global__ __launch_bounds__(GEN_THREADS) void lunatp_uvu_fwd_fp32(const float *__restrict__ x, const float *__restrict__ y,
                                                                   const float *__restrict__ weight, float *__restrict__ out, int64_t num_items, bool coherent) {{
    extern __shared__ __align__(16) unsigned char storage[];
    float *out_tile = reinterpret_cast<float *>(storage);
    const int worker = threadIdx.x / GEN_LANES, lane = threadIdx.x % GEN_LANES;
    const int warp = threadIdx.x / 32, packed_row = (threadIdx.x % 32) / GEN_LANES;
    const int64_t row_groups = (num_items + GEN_ROWS - 1) / GEN_ROWS;
    const unsigned mask = (0xffffffffu >> (32 - GEN_LANES))
                          << ((threadIdx.x & 31) / GEN_LANES * GEN_LANES);
    const uint64_t block = uint64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    int64_t n = num_items;
    int group = 0, u_base = 0;
    if (coherent) {{
{group_index}
    }} else {{
        const uint64_t work = block * GEN_WARPS + warp;
        n = (work / GEN_WARP_TASKS) * GEN_ROWS + packed_row;
        const int task = work % GEN_WARP_TASKS;
{task_index}
    }}
    if (n >= num_items)
        return;
    const int u = u_base + lane;
    const int64_t item_x = n * GEN_IN1_DIM, item_y = n * GEN_IN2_DIM, item_out = n * GEN_OUT_DIM;
    const int64_t item_w = {weight_item};
    switch (group) {{
{cases}
    }}
}}

bool use_grouped_ctas(int device) {{
    static thread_local std::vector<int> grouping(c10::cuda::device_count(), -1);
    int& group_cta = grouping[device];
    if (group_cta < 0) {{
        const auto* properties = at::cuda::getDeviceProperties(device);
        if (GEN_SHARED_BYTES > properties->sharedMemPerBlock) {{
            C10_CUDA_CHECK(cudaFuncSetAttribute(lunatp_uvu_fwd_fp32,
                cudaFuncAttributeMaxDynamicSharedMemorySize, GEN_SHARED_BYTES));
        }}
        // With fewer than 32 resident warps, keep each CTA in one output group.
        int active_blocks = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, lunatp_uvu_fwd_fp32, GEN_THREADS, GEN_SHARED_BYTES));
        group_cta = active_blocks * GEN_THREADS < 1024;
    }}
    return group_cta;
}}

torch::Tensor run_forward(torch::Tensor x, torch::Tensor y, torch::Tensor weight) {{
    c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::{allocator}({{x.size(0), GEN_OUT_DIM}}, x.options());
    if (x.size(0) == 0)
        return out;
    const int device = x.get_device();
    const bool group_cta = use_grouped_ctas(device);
    const int64_t row_groups = (x.size(0) + GEN_ROWS - 1) / GEN_ROWS;
    const int64_t blocks = group_cta ? {group_blocks} : (row_groups * GEN_WARP_TASKS + GEN_WARPS - 1) / (GEN_WARPS);
    const auto gx = static_cast<unsigned int>(std::min<int64_t>(blocks, 2147483647));
    const dim3 grid(gx, static_cast<unsigned int>((blocks + gx - 1) / gx));
    auto stream = at::cuda::getCurrentCUDAStream(device);
    lunatp_uvu_fwd_fp32<<<grid, GEN_THREADS, GEN_SHARED_BYTES, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(), x.size(0), group_cta);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}}
}}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("lunatp_uvu_fwd_{weight_mode}_fp32", &run_forward);
}}
""".format(
        in1_dim=meta["in1_dim"],in2_dim=meta["in2_dim"],out_dim=meta["out_dim"],
        weight_numel=meta["weight_numel"],scratch_width=scratch_width,tasks=tasks,
        lanes=lanes,threads=threads,
        weight_item="0" if meta["weight_mode"]=="shared" else "n*GEN_WEIGHT_NUMEL",
        group_index=indent("\n".join(group_ends+group_index), "        "),group_blocks="+".join(group_blocks),
        task_index=indent("\n".join(task_index), "        "),cases=indent("\n".join(cases), "        "),weight_mode=meta["weight_mode"],
        allocator="empty" if sum(channels*d3 for (_,channels,d3),_ in groups)==meta["out_dim"] else "zeros",
    )
    return cuda_source_for_dtype(source,meta.get("dtype",torch.float32))


def run(op, x, edge_attr, weight):
    key = (0, True, False)
    launch = op.kernels.get(key)
    if launch is None:
        dtype_name = "fp64" if op.compute_dtype is torch.float64 else "fp32"
        name = f"lunatp_uvu_fwd_{op.weight_mode}_{dtype_name}"
        extension = load_tp_extension(
            name,
            make_uvu_forward_source(op.meta),
            max_channels=op.meta["max_channels"],
            index_bits=op.index_bits,
        )
        launch = op.kernels[key] = getattr(extension, name)
    return launch(x, edge_attr, weight)
