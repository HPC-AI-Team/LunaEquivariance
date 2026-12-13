"""UUU operand slices, path groups and contraction dependencies."""

from __future__ import annotations
from collections import Counter
from math import prod
import torch
from ....utils.cg import build_cg_terms, wigner_3j
from ....utils.layout import TensorProductConfig, UuuMetadata, UuuTensorPathSpec, CUDA_TASK_TABLE_WARP_LIMIT
from ....utils.contractions import PROGRAMS
from .....utils.precision import float_literal
from .....utils.extension import BINDING_CFLAGS
from .....utils.indexing import make_index_variants_source
from .....utils.jit import load_extension

UUU_THREADS = 128
# Traverse large generated bodies in groups to improve instruction-cache reuse.
UUU_GROUP_MAJOR_SOURCE_BYTES = 512 * 1024


def input_slice(spec, operand):
    """Return the actual offset, irrep width and CG axis read by an operand."""
    if operand in ("x", "rx", "bx"):
        return spec["x_offset"], spec["d1"], 0
    if operand in ("y", "ry", "by"):
        return spec["y_offset"], spec["d2"], 1
    if operand in ("g", "bg"):
        return spec["out_offset"], spec["d3"], 2
    raise ValueError(f"Not a feature operand: {operand}")


def output_slice(spec, output):
    """Return the tensor slice written by one requested derivative."""
    if output in ("gx", "grx"):
        return spec["x_offset"], spec["d1"]
    if output in ("gy", "gry"):
        return spec["y_offset"], spec["d2"]
    if output in ("out", "gg"):
        return spec["out_offset"], spec["d3"]
    if output in ("gw", "grw"):
        return spec["weight_offset"], 1
    raise ValueError(f"Unknown UUU output: {output}")


def build_uuu_groups(meta, outputs):
    """Group outputs sharing an actual tensor slice, preserving family order."""
    groups = []
    for layout, family in (
        ("x", ("gx", "grx")),
        ("y", ("gy", "gry")),
        ("weight", ("gw", "grw")),
        ("output", ("out", "gg")),
    ):
        names = [name for name in outputs if name in family]
        if not names:
            continue
        paths = {}
        for spec in meta["generated_specs"]:
            if layout == "weight" and not spec["has_weight"]:
                continue
            offset, width = output_slice(spec, names[0])
            paths.setdefault((offset, width, spec["channels"]), []).append(spec)
        for (offset, width, channels), group_specs in sorted(paths.items()):
            groups.append(
                dict(
                    layout=layout,
                    outputs=names,
                    offset=offset,
                    dim=width,
                    channels=channels,
                    specs=group_specs,
                )
            )
    return groups


def contraction_dependencies(order, outputs):
    """Trace requested products to the contractions and operands they require."""
    cg = PROGRAMS[order]["cg"] if order else {"q0": (("x", "y"),)}
    z = PROGRAMS[order]["z"] if order else {}
    if order:
        program = PROGRAMS[order]
        expressions = {
            **program["x"],
            **program["y"],
            **program["w"],
            "gg": program["forward"],
        }
    else:
        expressions = {"out": (("q0", "w"),)}

    q_names, z_names, roles = set(), set(), set()
    for output in outputs:
        for left, right in expressions[output]:
            if output in ("gx", "grx", "gy", "gry"):
                roles.add(left)
                z_names.add(right)
            else:
                q_names.add(left)
                roles.add(right)
    for q in q_names:
        roles.update(role for pair in cg[q] for role in pair)
    for name in z_names:
        roles.update(role for pair in z[name] for role in pair)
    return cg, z, expressions, q_names, z_names, roles


def cg_product_source(terms, pairs, result, value, indent=""):
    """Share an exact coefficient across same-magnitude terms for one component."""
    groups = {}
    for i, j, k, coefficient in terms:
        groups.setdefault((k, abs(coefficient)), []).append((i, j, coefficient < 0))
    lines = []
    for (k, coefficient), entries in groups.items():
        products = []
        for i, j, negative in entries:
            sign = "-" if negative else ""
            products.extend((sign + value(x, i), value(y, j)) for x, y in pairs)
        left, right = products[0]
        total = f"{left} * {right}"
        for left, right in products[1:]:
            total = f"fmaf({left}, {right}, {total})"
        accumulator = result(k)
        lines.append(f"{indent}{accumulator} = fmaf({float_literal(coefficient)}, {total}, {accumulator});")
    return lines


def find_root(parent, index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def connected_path_groups(specs):
    """Collect paths sharing input or output slices, preserving path order."""
    parent = list(range(len(specs)))
    owners = {}
    for index, spec in enumerate(specs):
        for layout, offset, width in (
            ("x", spec["x_offset"], spec["d1"]),
            ("y", spec["y_offset"], spec["d2"]),
            ("output", spec["out_offset"], spec["d3"]),
        ):
            key = (layout, offset, width, spec["channels"])
            if key in owners:
                parent[find_root(parent, index)] = find_root(parent, owners[key])
            else:
                owners[key] = index
    groups = {}
    for index, spec in enumerate(specs):
        groups.setdefault(find_root(parent, index), []).append(spec)
    return groups.values()


def prepare_fused_group(order, dtype, paths, names, *, register_budget):
    _, _, _, q_names, z_names, roles = contraction_dependencies(order, names)
    output_slices = {
        name: sorted({output_slice(spec, name) for spec in paths})
        for name in names
        if name not in ("gw", "grw")
    }

    cached_values = set()
    for operand in roles:
        if operand in ("w", "rw", "bw"):
            continue
        for spec in paths:
            offset, width, cg_axis = input_slice(spec, operand)
            for term in spec["terms"]:
                cached_values.add((operand, offset, term[cg_axis], width))

    accumulators = sum(
        width for slices in output_slices.values() for _, width in slices
    )
    max_d3 = max(spec["d3"] for spec in paths)
    local_state = max_d3 * (len(q_names) + len(z_names))
    local_state += sum(role.lstrip("rb") == "w" for role in roles) + 3
    registers = len(cached_values) + accumulators + local_state
    if dtype is torch.float64:
        registers *= 2
    if registers > register_budget:
        return None
    return {
        "layout": "fused",
        "outputs": names,
        "channels": paths[0]["channels"],
        "specs": paths,
        "output_slices": output_slices,
        "cached_values": cached_values,
        "registers": registers,
    }


CUDA_HEADERS = r"""#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>"""


def load_uuu_extension(name, source, dtype, arch, index_bits):
    flags = ["-O3", *BINDING_CFLAGS, f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    if index_bits == 64:
        flags.append(f"-gencode=arch=compute_{arch},code=compute_{arch}")
    if dtype is torch.float32 and "reduce_weight_tile" not in source:
        flags.append("--use_fast_math")
    extension = load_extension(
        name,
        cuda_sources=make_index_variants_source(source, name, compact_only=index_bits == 32),
        extra_cflags=["-O3", *BINDING_CFLAGS], extra_cuda_cflags=flags, no_implicit_headers=True,
    )
    return getattr(extension, f"i{index_bits}")


def make_channel_schedule(
    groups, cases, *, reduce_weight=False, weight_groups=(), cache_row_bytes=0,
    dense_rows=False, heavy_rows=False, wave_tail=(1, 4),
):
    """Choose item/channel or warp owners once during kernel compilation."""
    group_major = sum(map(len, cases)) >= UUU_GROUP_MAJOR_SOURCE_BYTES
    channels = {group["channels"] for group in groups}
    if len(channels) == 1 and not reduce_weight:
        count = next(iter(channels))
        row_block = (
            "(Index(blockIdx.z) * gridDim.x + blockIdx.x)" if cache_row_bytes else "Index(blockIdx.x)"
        )
        index = f"""const Index item_channel = {row_block} * blockDim.x + threadIdx.x;
    const Index n = item_channel / {count};
    const int u = item_channel % {count};
    if (n >= num_items) return;
    const int group = blockIdx.y;"""
        grid = f"const dim3 grid(static_cast<unsigned int>(\n        (int64_t(num_items) * {count} + threads - 1) / threads), {len(groups)});"
        work_per_item = count * len(groups)
        if cache_row_bytes:
            # Reuse inputs across output groups while each slice fits in L2.
            channel_bytes = (cache_row_bytes + count - 1) // count
            chunks = "const int64_t chunks = std::min<int64_t>(65535, (item_blocks + tile - 1) / tile);"
            if dense_rows:
                chunks = """const int64_t cache_wave = int64_t(properties->multiProcessorCount);
    const int64_t chunks = tile >= 2 * cache_wave
        ? std::min<int64_t>(65535, (item_blocks + tile - 1) / tile) : 1;"""
            grid = f"""const int64_t item_blocks = (int64_t(num_items) * {count} + threads - 1) / threads;
    const int64_t budget = int64_t(properties->l2CacheSize) * 2 / 3;
    const int64_t tile = std::max<int64_t>(1, budget / (int64_t({channel_bytes}) * threads));
    {chunks}
    const dim3 grid(static_cast<unsigned int>((item_blocks + chunks - 1) / chunks),
                    {len(groups)}, static_cast<unsigned int>(chunks));"""
        if len(groups) > 1 and not group_major:
            # Interleave groups within each item/channel tile to reuse input rows.
            index = r"""const int group = Index(blockIdx.x) % {groups};
    const Index item_channel = (Index(blockIdx.x) / {groups}) * blockDim.x + threadIdx.x;
    const Index n = item_channel / {channels};
    const int u = item_channel % {channels};
    if (n >= num_items) return;""".format(channels=count, groups=len(groups))
            grid = f"const dim3 grid(static_cast<unsigned int>(\n        ((int64_t(num_items) * {count} + threads - 1) / threads) * {len(groups)}));"
        constants = ""
    else:
        # A group and channel tile is owned by a warp, or by a CTA when
        # several rows contribute to one shared weight.
        columns = min(32, 1 << (max(channels) - 1).bit_length())
        separate_rows = reduce_weight and group_major and 0 < len(weight_groups) < len(groups)
        ordered_groups = list(enumerate(groups))
        if separate_rows:
            ordered_groups.sort(key=lambda entry: entry[0] not in weight_groups)
        tasks = [
            (index, base)
            for index, group in ordered_groups
            for base in range(0, group["channels"], columns)
        ]
        constants = f"constexpr Index GEN_NUM_WARP_TASKS = {len(tasks)};\n"
        if reduce_weight:
            constants += (
                f"constexpr int GEN_WARP_COLUMNS = {columns};\n"
                "constexpr int GEN_WEIGHT_ROWS = GEN_THREADS / GEN_WARP_COLUMNS;\n"
            )
            index = r"""const int lane = threadIdx.x & (GEN_WARP_COLUMNS - 1);
    const int row = threadIdx.x / GEN_WARP_COLUMNS;
    const Index row_tile = Index(blockIdx.x) / GEN_NUM_WARP_TASKS;
    const int64_t task = Index(blockIdx.x) % GEN_NUM_WARP_TASKS;
    const Index begin = row_tile * tile_rows;
    const Index first_row = begin + row;
    const Index end = min(int64_t(begin) + tile_rows, num_items);
"""
            grid = r"""const dim3 grid(static_cast<unsigned int>(partial_rows * GEN_NUM_WARP_TASKS));"""
            if separate_rows:
                weight_tasks = sum(group in weight_groups for group, _ in tasks)
                constants += (
                    f"constexpr Index GEN_WEIGHT_TASKS = {weight_tasks};\n"
                    "constexpr Index GEN_FEATURE_TASKS = GEN_NUM_WARP_TASKS - GEN_WEIGHT_TASKS;\n"
                )
                # Independent feature gradients need no row reduction. Use
                # the same CTA layout but give them a single row tile.
                index = r"""const int lane = threadIdx.x & (GEN_WARP_COLUMNS - 1);
    const int row = threadIdx.x / GEN_WARP_COLUMNS;
    const Index weight_tiles = (num_items + tile_rows - 1) / tile_rows;
    const Index feature_tiles = (num_items + GEN_WEIGHT_ROWS - 1) / GEN_WEIGHT_ROWS;
    const Index weight_blocks = weight_tiles * GEN_WEIGHT_TASKS;
    const bool weight_block = Index(blockIdx.x) < weight_blocks;
    const Index block = weight_block ? blockIdx.x : Index(blockIdx.x) - weight_blocks;
    const Index tiles = weight_block ? weight_tiles : feature_tiles;
    const Index row_tile = block % tiles;
    const Index task = block / tiles + (weight_block ? 0 : GEN_WEIGHT_TASKS);
    const int rows_per_tile = weight_block ? tile_rows : GEN_WEIGHT_ROWS;
    const Index begin = row_tile * rows_per_tile;
    const Index first_row = begin + row;
    const Index end = min(int64_t(begin) + rows_per_tile, num_items);
"""
                grid = r"""const dim3 grid(static_cast<unsigned int>(
        partial_rows * GEN_WEIGHT_TASKS + row_blocks * GEN_FEATURE_TASKS));"""
        else:
            constants += f"constexpr int GEN_WARP_COLUMNS = {columns};\n"
            index = r"""const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & (GEN_WARP_COLUMNS - 1);
    const Index item_task = Index(blockIdx.x) * (blockDim.x / 32) + warp;
    const Index n = item_task / GEN_NUM_WARP_TASKS * (32 / GEN_WARP_COLUMNS)
                  + (threadIdx.x & 31) / GEN_WARP_COLUMNS;
    if (n >= num_items) return;
    const Index task = item_task % GEN_NUM_WARP_TASKS;
"""
            grid = r"""const int64_t warps = ((num_items + 32 / GEN_WARP_COLUMNS - 1) / (32 / GEN_WARP_COLUMNS)) * GEN_NUM_WARP_TASKS;
    const dim3 grid(static_cast<unsigned int>((warps + threads / 32 - 1) / (threads / 32)));"""
        work_per_item = len(tasks) * columns
        if len(tasks) <= CUDA_TASK_TABLE_WARP_LIMIT:
            constants += (
                "__device__ __constant__ int GEN_TASK_GROUP[GEN_NUM_WARP_TASKS] = {"
                + ", ".join(str(group) for group, _ in tasks)
                + "};\n"
                "__device__ __constant__ int GEN_TASK_CHANNEL[GEN_NUM_WARP_TASKS] = {"
                + ", ".join(str(base) for _, base in tasks)
                + "};\n"
            )
            index += r"""    const int group = GEN_TASK_GROUP[task];
    const int u = GEN_TASK_CHANNEL[task] + lane;"""
        else:
            index += "    int group;\n    int u;\n"
            start = 0
            for position, (group_index, group) in enumerate(ordered_groups):
                end = start + (group["channels"] + columns - 1) // columns
                branch = (
                    f"if (task < {end})"
                    if not position
                    else "else"
                    if position == len(groups) - 1
                    else f"else if (task < {end})"
                )
                index += f"    {branch} {{ group = {group_index}; u = int(task - {start}) * {columns} + lane; }}\n"
                start = end
    if reduce_weight:
        launch = "const int threads = GEN_THREADS;"
    else:
        properties = "properties" if cache_row_bytes else "at::cuda::getCurrentDeviceProperties()"
        # Full channel rows reuse features across warps with a compact grid.
        dense_rows = dense_rows and len(channels) == 1 and next(iter(channels)) >= 32
        numerator, denominator = wave_tail
        dense_launch = f"""const int64_t sms = wave / 2;
    const int64_t blocks = (work + GEN_THREADS - 1) / GEN_THREADS;
    const int64_t tail = blocks % sms;
    const bool compact = blocks > sms && (!tail || {denominator} * tail >= {numerator} * sms);
    """ if dense_rows else ""
        full_launch = "compact || " if dense_rows else ""
        half_threads = 32 if heavy_rows else 64
        launch = f"""const int64_t wave = {properties}->multiProcessorCount * 2;
    const int64_t work = std::min(num_items, wave * GEN_THREADS) * {work_per_item};
    {dense_launch}const int threads = {full_launch}work >= wave * GEN_THREADS ? GEN_THREADS : work >= wave * {half_threads} ? 64 : 32;"""
    if cache_row_bytes:
        launch = "const auto* properties = at::cuda::getCurrentDeviceProperties();\n    " + launch
    return index, launch + "\n    " + grid, constants


def make_thread_launch(kernel, arguments, max_threads, specialize):
    if not specialize:
        return f"{kernel}<<<grid, threads, 0, stream>>>(\n        {arguments});"
    launches = [
        f"case {threads}: {kernel}<{threads}><<<grid, {threads}, 0, stream>>>({arguments}); break;"
        for threads in (32, 64, 128) if threads <= max_threads
    ]
    return "switch (threads) {\n" + "\n".join(launches) + "\n}"


def build_uuu_metadata(
    official_tp: TensorProductConfig, dtype: torch.dtype = torch.float32
) -> UuuMetadata:
    internal = bool(official_tp.internal_weights)
    shared = bool(official_tp.shared_weights)
    if internal and not shared:
        raise ValueError("Internal UUU weights must be shared across items.")
    weight_mode = "shared" if shared else "external"
    in_slices = official_tp.irreps_in1.slices()
    edge_slices = official_tp.irreps_in2.slices()
    out_slices = official_tp.irreps_out.slices()
    output_uses = Counter(ins.i_out for ins in official_tp.instructions)
    specs: list[UuuTensorPathSpec] = []
    weight_numel = int(official_tp.weight_numel)
    weight_offset = 0
    max_channels = 0

    for ins in official_tp.instructions:
        if ins.connection_mode != "uuu":
            raise ValueError(
                f"Only connection_mode='uuu' is supported, got {ins.connection_mode!r}."
            )
        mul_in, ir_in = official_tp.irreps_in1[ins.i_in1]
        mul_edge, ir_edge = official_tp.irreps_in2[ins.i_in2]
        mul_out, ir_out = official_tp.irreps_out[ins.i_out]
        channels = int(mul_in)
        if channels != int(mul_edge) or channels != int(mul_out):
            raise ValueError(
                "UUU generated kernels require mul_in1 == mul_in2 == mul_out for every path."
            )
        if channels < 0:
            raise ValueError("UUU requires nonnegative channels for every path.")
        if tuple(int(v) for v in ins.path_shape) != (channels,):
            raise ValueError("UUU generated kernels expect uuu path_shape=(channels,).")
        if channels == 0:
            continue
        max_channels = max(max_channels, channels)

        cg = wigner_3j(ir_in.l, ir_edge.l, ir_out.l, dtype=dtype, device="cpu")
        path_weight = float(ins.path_weight)
        terms = (
            []
            if path_weight == 0
            else [
                (i, j, k, coefficient * path_weight)
                for i, j, k, coefficient in build_cg_terms(cg, 1.0)
            ]
        )
        spec: UuuTensorPathSpec = {
            "x_offset": int(in_slices[ins.i_in1].start),
            "y_offset": int(edge_slices[ins.i_in2].start),
            "out_offset": int(out_slices[ins.i_out].start),
            "accumulate_output": output_uses[ins.i_out] > 1,
            "weight_offset": weight_offset,
            "has_weight": bool(ins.has_weight),
            "path_weight": path_weight,
            "channels": channels,
            "d1": int(ir_in.dim),
            "d2": int(ir_edge.dim),
            "d3": int(ir_out.dim),
            "l1": int(ir_in.l),
            "l2": int(ir_edge.l),
            "l3": int(ir_out.l),
            "terms": terms,
        }
        specs.append(spec)
        if ins.has_weight:
            weight_offset += prod(ins.path_shape)

    if weight_offset != weight_numel:
        raise ValueError(
            f"lowered weight_numel={weight_offset}, configuration reports {official_tp.weight_numel}."
        )
    meta = {
        "in1_dim": int(official_tp.irreps_in1.dim),
        "in2_dim": int(official_tp.irreps_in2.dim),
        "out_dim": int(official_tp.irreps_out.dim),
        "weight_numel": weight_numel,
        "max_channels": max_channels,
        "weight_mode": weight_mode,
        "generated_specs": specs,
        # One grouped writer accumulates every path to an output slice.
        # Components outside those slices are explicitly initialized to zero.
        "zero_output": sum(
            channels * dim
            for _, channels, dim in {
                (spec["out_offset"], spec["channels"], spec["d3"]) for spec in specs
            }
        )
        != int(official_tp.irreps_out.dim),
    }
    if dtype is torch.float64:
        meta["dtype"] = dtype
    return meta
