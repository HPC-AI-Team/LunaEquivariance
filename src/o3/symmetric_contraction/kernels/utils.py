"""Contraction layouts, device resources, and CUDA extension builds."""

import fcntl
import json
import os
import re
import sys
import sysconfig
import tempfile
import threading
import time
from collections import defaultdict
from contextlib import nullcontext
from functools import cached_property, lru_cache, partial
from hashlib import sha256
from pathlib import Path
from textwrap import indent

import torch
from e3nn import o3
from torch.utils import cpp_extension

from ..couplings import (
    binary_cg_dag, build_couplings, build_polynomial_couplings, cg_left_spine, factor_scalar_inputs,
    polynomial_dag, reachable_cg_spines, recouple_terminals,
)
from ....utils import jit
from ....utils.extension import BINDING_CFLAGS, get_cuda_arch


BLOCK_SIZE = 128
CACHE_ACCESS_COST = 8
REVERSE_STATIC_WORK_LIMIT = 1 << 20
DEFAULT_BLOCK_SHARED_BYTES = 48 * 1024
SHARED_RESERVE = 1024
PROJECTED_GRID_MIN_SLICES = 16
HOT_PAIR_MIN_SLICES = 40


def shared_memory_budget(meta, resident_blocks=1, *, opt_in=True):
    """Budget user shared memory per block at the requested SM residency."""
    default = meta.get("shared_memory_per_block", DEFAULT_BLOCK_SHARED_BYTES)
    block_limit = meta.get("shared_memory_per_block_optin", default) if opt_in else default
    sm_limit = meta.get("shared_memory_per_multiprocessor", 96 * 1024)
    return max(0, min(block_limit, sm_limit // resident_blocks - SHARED_RESERVE))


CUDA_COMPONENT = """struct Component {
    int offset, stride, channels;
    __device__ __forceinline__ bool contains(int channel) const { return channel < channels; }
    template<typename RowIndex>
    __device__ __forceinline__ RowIndex index(RowIndex node, int row_size, int channel) const {
        return node * row_size + offset + RowIndex(channel) * stride;
    }
};"""


PACK_FEATURES = r"""
__global__ void pack_features(const Element* input, Element* packed, Index elements) {
    constexpr Index row_width = Index(INPUT_COMPONENTS) * CHANNELS;
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += Index(blockDim.x) * gridDim.x) {
        const Index node = i / row_width;
        const int component = (i / CHANNELS) % INPUT_COMPONENTS;
        const int channel = i % CHANNELS;
        const auto spec = INPUT[component];
        packed[i] = spec.contains(channel) ? input[spec.index(node, INPUT_SIZE, channel)] : Element(0);
    }
}
"""


def segmented_workspace_planes(stage, adjoint_width="INPUT_COMPONENTS", *, packed_input=False):
    feature = "    const Plane feature{int(threadIdx.x)};\n"
    if stage == "backward":
        width = "SHARED_INPUT_COMPONENTS" if packed_input else "INPUT_COMPONENTS"
        fields = f"{width} + INPUT_COMPONENTS" if packed_input else "2 * INPUT_COMPONENTS"
        output = f"({fields})" if packed_input else fields
        return feature + f"""    const Plane feature_sum{{int(threadIdx.x) + {width} * THREADS}};
    const Plane output_gradient{{int(threadIdx.x) + {output} * THREADS}};
    const Plane attr_sum{{int(threadIdx.x) + ({fields} + OUTPUT_COMPONENTS) * THREADS}};
"""
    gradient = ("3 * INPUT_COMPONENTS" if adjoint_width == "INPUT_COMPONENTS"
                else f"(2 * INPUT_COMPONENTS + {adjoint_width})")
    output = "INPUT_COMPONENTS" if stage == "forward" else f"({gradient} + OUTPUT_COMPONENTS)"
    return feature + f"""    const Plane direction{{int(threadIdx.x) + INPUT_COMPONENTS * THREADS}};
    const Plane feature_sum{{int(threadIdx.x) + 2 * INPUT_COMPONENTS * THREADS}};
    const Plane output_gradient{{int(threadIdx.x) + {gradient} * THREADS}};
    const Plane output_sum{{int(threadIdx.x) + {output} * THREADS}};
    const Plane attr_sum{{int(threadIdx.x) + ({gradient} + 2 * OUTPUT_COMPONENTS) * THREADS}};
"""


def array(kind, name, values):
    return f"__device__ const {kind} {name}[] = {{\n" + "".join(
        "    {" + ", ".join(map(str, value)) + "},\n" if isinstance(value, tuple)
        else f"    {value},\n" for value in values
    ) + "};"


def cuda_store(pointer, exclusive, *, parameter="", zero="0"):
    return f"""__device__ __forceinline__ void store(Element* {pointer}, Element value{parameter}) {{
    if ({exclusive}) *{pointer} = value;
    else if (value != {zero}) atomicAdd({pointer}, value);
}}"""


def cuda_sm_query(multiprocessors, blocks):
    return f"""    int device = 0, {multiprocessors} = 0, {blocks} = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&{multiprocessors}, cudaDevAttrMultiProcessorCount, device));"""


def cuda_opt_in_shared_memory(kernel, size):
    return (f"    C10_CUDA_CHECK(cudaFuncSetAttribute({kernel}, "
            f"cudaFuncAttributeMaxDynamicSharedMemorySize, {size}));\n")


def opt_in_contract_shared_memory(source):
    """Configure each generated contract before its occupancy query."""
    occupancy = (r"^    C10_CUDA_CHECK\(cudaOccupancyMaxActiveBlocksPerMultiprocessor"
                 r"\(&blocks, (contract(?:<\w+>)?), THREADS, (\w+)\)\);$")
    rendered, count = re.subn(occupancy, lambda match: cuda_opt_in_shared_memory(*match.groups()) + match[0],
                              source, flags=re.MULTILINE)
    assert count, "Missing contraction occupancy initialization"
    return rendered


CUDA_STREAM_EVENT = r"""namespace {
// Each contraction run holds the device guard until its events are destroyed.
class StreamEvent {
public:
    StreamEvent() = default;
    StreamEvent(const StreamEvent&) = delete;
    StreamEvent& operator=(const StreamEvent&) = delete;

    ~StreamEvent() {
        if (event) C10_CUDA_CHECK_WARN(cudaEventDestroy(event));
    }

    void record(cudaStream_t stream) {
        if (!event) C10_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventRecord(event, stream));
    }

    void wait(cudaStream_t stream) const {
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
    }

private:
    cudaEvent_t event = nullptr;
};
}  // namespace

"""


def cuda_stream_events(ready, done, primary, worker, *, condition=None, spaces=8):
    """Emit matching dependencies on either side of work on a second stream."""
    padding = " " * spaces

    def wait(event, producer, consumer):
        body = f"{event}.record({producer});\n{event}.wait({consumer});"
        if condition:
            body = f"if ({condition}) {{\n{indent(body, '    ')}\n}}"
        return indent(body, padding) + "\n"

    declaration = f"{padding}StreamEvent {ready}, {done};\n"
    return declaration + wait(ready, primary, worker), wait(done, worker, primary)


def component_layout(meta, side):
    return zip(meta[f"{side}_offsets"], meta[f"{side}_strides"], meta[f"{side}_channels"], strict=True)


def local_components(name, layout):
    rows = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in layout)
    return f"    constexpr Component {name}_layout[] = {{{rows}}};"


def contiguous_angular_row(layout, first, width):
    offset, _, channels = layout[first]
    return 0 < width <= len(layout) - first and all(
        layout[first + i] == (offset + i, width, channels) for i in range(width)
    )


def angular_spans(layout):
    first = 0
    while first < len(layout):
        offset, stride, channels = layout[first]
        width = stride if contiguous_angular_row(layout, first, stride) else 1
        yield first, offset, stride, channels, width
        first += width


def angular_rows(layout, widths=None):
    """Return complete angular tiles as (first, width, offset, channels)."""
    rows = ([(first, stride) for first, _, stride, _, _ in angular_spans(layout)]
            if widths is None else sorted(widths.items()))
    if sum(width for _, width in rows) != len(layout) or any(
            not contiguous_angular_row(layout, first, width) for first, width in rows):
        return ()
    return [(first, width, layout[first][0], layout[first][2]) for first, width in rows]


def channel_tile_loop(count, body, *, component="i", lane="lane"):
    """Emit the unrolled traversal of a contiguous angular row."""
    return f"""#pragma unroll
for (int {component} = 0; {component} < {count}; ++{component}) {{
    const int item = {component} * CHANNEL_TILE + {lane};
{indent(body, '    ')}
}}"""






def cg_block_rows(index, block, offsets, rows, edges):
    """Intern a CG block in the generated sparse coefficient tables."""
    if index not in offsets:
        offsets[index] = len(rows)
        rows.extend(len(edges) + offset for offset in block["output_offsets"])
        edges.extend((left, right, f"Element({coefficient:.17g})") for left, right, coefficient in zip(
            block["left_components"], block["right_components"], block["coefficients"], strict=True))
    return offsets[index]


def cg_rows(offsets, edges, start, width):
    """Return the coefficient rows for one coupling."""
    return [edges[offsets[row]:offsets[row + 1]] for row in range(start, start + width)]


def cg_path_limits(meta):
    """Return the active channel count of each root in the CG graph."""
    graph = meta["cg_dag"]
    input_channels = [meta["input_channels"][node["input_start"]]
                      for node in graph["nodes"] if node["kind"] == "input"]
    output_channels = meta["output_channels"]
    limits = {}
    for root in graph["roots"]:
        offset = root["output_component_offset"]
        limits[root["selected_basis_id"]] = min(
            output_channels[offset], *(count for count, used in zip(input_channels, root["composition"]) if used)
        )
    return limits


def reduced_prefix_bases(meta, prefix_degree):
    """Visit basis IDs in prefix order, skipping exactly zero prefixes."""
    graph = meta["cg_dag"]
    nodes, blocks = graph["nodes"], graph["local_cg"]
    consumers = defaultdict(list)

    @lru_cache(None)
    def polynomial(index):
        node = nodes[index]
        if node["kind"] == "input":
            return tuple((((node["input_start"] + i,), 1.),) for i in range(node["input_width"]))
        block = blocks[node["cg_id"]]
        left = polynomial(node["left_id"])
        right = nodes[node["right_id"]]["input_start"]
        rows = []
        for first, last in zip(block["output_offsets"][:-1], block["output_offsets"][1:]):
            terms = defaultdict(float)
            for edge in range(first, last):
                raw = right + block["right_components"][edge]
                for indices, coefficient in left[block["left_components"][edge]]:
                    factors = tuple(sorted((*indices, raw)))
                    terms[factors] += coefficient * block["coefficients"][edge]
            rows.append(tuple((indices, value) for indices, value in sorted(terms.items()) if value))
        return tuple(rows)

    for root in graph["roots"]:
        prefix = root["node_id"]
        if root["degree"] > 2:
            prefix = nodes[prefix]["left_id"]
        while nodes[prefix]["degree"] > prefix_degree:
            prefix = nodes[prefix]["left_id"]
        consumers[prefix].append(root["selected_basis_id"])
    bases = tuple(basis for prefix, members in consumers.items() if any(polynomial(prefix)) for basis in members)
    return bases, graph["weight_members"], cg_path_limits(meta)


def build_metadata(irreps_in, irreps_out, correlation, num_elements, dtype, use_reduced_cg=False):
    irreps_in, irreps_out = o3.Irreps(irreps_in), o3.Irreps(irreps_out)
    if not irreps_in or not irreps_out:
        raise ValueError("input and output irreps must be nonempty")
    if any(mul <= 0 for mul, _ in (*irreps_in, *irreps_out)):
        raise ValueError("input and output multiplicities must be positive")
    if correlation < 1 or num_elements < 1:
        raise ValueError("correlation and num_elements must be positive")
    dtype_name = str(dtype).removeprefix("torch.")
    meta = dict(build_couplings(tuple(str(irrep) for _, irrep in irreps_in),
                                tuple(str(irrep) for _, irrep in irreps_out),
                                correlation, dtype_name, use_reduced_cg=use_reduced_cg))
    input_offsets, input_strides, input_channels = [], [], []
    flat_offset = 0
    for channels, irrep in irreps_in:
        input_channels.extend([channels] * irrep.dim)
        input_offsets.extend(range(flat_offset, flat_offset + irrep.dim))
        input_strides.extend([irrep.dim] * irrep.dim)
        flat_offset += channels * irrep.dim

    output_offsets, output_strides, output_channels, output_irreps = [], [], [], []
    path_offsets, path_channels = [], []
    flat_offset = weight_numel = 0
    for block, (channels, irrep) in enumerate(irreps_out):
        output_irreps.append((irrep.dim, flat_offset))
        output_offsets.extend(range(flat_offset, flat_offset + irrep.dim))
        output_strides.extend([irrep.dim] * irrep.dim)
        output_channels.extend([channels] * irrep.dim)
        paths = sum(meta["path_counts"][block * correlation:(block + 1) * correlation])
        for _ in range(paths):
            path_offsets.append(weight_numel)
            path_channels.append(channels)
            weight_numel += channels
        flat_offset += channels * irrep.dim
    meta.update(
        irreps_in=str(irreps_in), irreps_out=str(irreps_out), source_dtype=dtype_name,
        use_reduced_cg=use_reduced_cg,
        channels=max(mul for mul, _ in (*irreps_in, *irreps_out)), num_elements=num_elements,
        input_size=irreps_in.dim,
        input_offsets=tuple(input_offsets), input_strides=tuple(input_strides),
        input_channels=tuple(input_channels), output_dim=irreps_out.dim,
        output_offsets=tuple(output_offsets), output_strides=tuple(output_strides),
        output_channels=tuple(output_channels), output_irreps=tuple(output_irreps),
        path_offsets=tuple(path_offsets), path_channels=tuple(path_channels), weight_numel=weight_numel,
    )
    return meta


class CGPreparation:
    """Prepare the common CG basis before choosing a derivative's CUDA layout."""

    def __init__(self, meta):
        self.meta = meta
        self.recouplings = {}
        self.topologies = {}

    @cached_property
    def segmented_bases(self):
        degree = max(2, (self.meta["correlation"] + 1) // 2)
        return reduced_prefix_bases(self.meta, degree)

    @cached_property
    def graph(self):
        graph = self.meta.get("cg_dag")
        if graph is not None:
            return graph
        return binary_cg_dag(self.meta) if "binary" in self.meta else polynomial_dag(self.meta)

    @cached_property
    def factored(self):
        return factor_scalar_inputs(self.graph)

    def recouple(self, limits, *, minimum_degree=4, work_budget=80):
        key = minimum_degree, tuple(limits.items())
        budget, result = self.recouplings.get(key, (None, None))
        if budget is None or (result is None and not work_budget <= budget):
            graph, factors = self.factored
            result = recouple_terminals(
                graph, factors, limits, self.meta["input_dim"], minimum_degree=minimum_degree, work_budget=work_budget)
            self.recouplings[key] = work_budget, result
        if result is not None:
            before, after = result.edge_counts
            if not 100 * after >= before * work_budget:
                return result
        return None

    def cubic_projection_saves_work(self, limits, *, weight_passes):
        recoupled = self.recouple(limits, minimum_degree=3, work_budget=85)
        if recoupled is None:
            return False
        before, after = recoupled.edge_counts
        mixing = sum(len(members) * recoupled.limits[basis]
                     for basis, members in enumerate(recoupled.weights))
        # Each weight-row pass is shared by all atoms using that row.
        return before - after > weight_passes * mixing

    def segmented(self, stage, **layout):
        from .segmented import make_segmented_source

        return make_segmented_source(self, stage=stage, **layout)


class ContractionKernels:
    def __init__(self, meta, dtype, arch, device):
        self.meta = meta
        self.dtype = dtype
        self.arch = arch
        self.device = device

    def compile(self, stage, generate):
        source = None
        if not self.meta["use_reduced_cg"]:
            from .cg import make_original_weight_source

            order = ("forward", "backward", "double_backward", "triple_backward").index(stage)
            source = make_original_weight_source(self.cg_preparation, order)
        if source is None:
            source = generate(self.meta, self.dtype)
        arch = self.arch
        return load_extension(
            f"symmetric_contraction_{stage}", cuda_sources=source,
            extra_cflags=["-O3", *BINDING_CFLAGS],
            extra_cuda_cflags=["-O3", *BINDING_CFLAGS,
                              f"-gencode=arch=compute_{arch},code=sm_{arch}",
                              f"-gencode=arch=compute_{arch},code=compute_{arch}"],
            device=self.device,
        )

    @cached_property
    def cg_preparation(self):
        return CGPreparation(self.meta)

    @cached_property
    def forward(self):
        from .forward import make_forward_source
        return self.compile("forward", partial(make_forward_source, preparation=self.cg_preparation))

    @cached_property
    def backward(self):
        from .backward import make_backward_source
        return self.compile("backward", partial(make_backward_source, preparation=self.cg_preparation))

    @cached_property
    def double_backward(self):
        from .double_backward import make_double_backward_source
        return self.compile("double_backward", partial(make_double_backward_source, preparation=self.cg_preparation))

    @cached_property
    def triple_backward(self):
        from .triple_backward import make_triple_backward_source
        return self.compile("triple_backward", partial(make_triple_backward_source, preparation=self.cg_preparation))


def load_kernels(meta, dtype, device):
    arch = get_cuda_arch(device)
    properties = torch.cuda.get_device_properties(device)
    default_shared = getattr(properties, "shared_memory_per_block", DEFAULT_BLOCK_SHARED_BYTES)
    compile_meta = dict(meta,
                        element_size=8 if dtype == torch.float64 else 4,
                        shared_memory_per_block=default_shared,
                        shared_memory_per_block_optin=getattr(properties, "shared_memory_per_block_optin", default_shared),
                        shared_memory_per_multiprocessor=properties.shared_memory_per_multiprocessor,
                        regs_per_multiprocessor=getattr(properties, "regs_per_multiprocessor", 64 * 1024),
                        max_threads_per_multiprocessor=getattr(properties, "max_threads_per_multi_processor", 2048),
                        warp_size=getattr(properties, "warp_size", 32),
                        l2_cache_bytes=getattr(properties, "L2_cache_size", 0),
                        multiprocessor_count=properties.multi_processor_count)
    if dtype == torch.float64 and meta["source_dtype"] == "float32":
        compile_meta.pop("binary", None)
        compile_meta.pop("polynomials", None)
        if not meta.get("use_reduced_cg", False) and "cg_dag" in meta:
            exact = build_polynomial_couplings(
                tuple(str(irrep) for _, irrep in o3.Irreps(meta["irreps_in"])),
                tuple(str(irrep) for _, irrep in o3.Irreps(meta["irreps_out"])),
                meta["correlation"], "float32",
            )
            if exact["num_paths"] != meta["num_paths"]:
                raise ValueError("original polynomial paths do not match the weight layout")
            compile_meta["cg_dag"] = polynomial_dag(exact)
    return ContractionKernels(compile_meta, dtype, arch, device)


def load_extension(name, *, cuda_sources, extra_cflags, extra_cuda_cflags, device=None):
    """Build the contraction's CUDA units and initialize them on the input device."""
    cuda_flags = list(extra_cuda_cflags)
    cuda_flags.extend(cpp_extension._get_cuda_arch_flags(cuda_flags))
    if cpp_extension.CUDA_HOME is None:
        raise RuntimeError("CUDA toolkit not found; set CUDA_HOME to compile LunaEquivariance kernels")
    search_path = os.environ.get("PATH", "")
    nvcc = os.environ.get("PYTORCH_NVCC", str(Path(cpp_extension.CUDA_HOME) / "bin/nvcc"))
    toolchain = [jit.compiler_identity(command, search_path)
                 for command in (cpp_extension.get_cxx_compiler(), nvcc)]
    if os.environ.get("CC"):
        toolchain.append(jit.compiler_identity(os.environ["CC"], search_path))

    # Use the same cache key as the validated contraction builds.
    cflags = list(extra_cflags)
    build = (
        name, "", cuda_sources, cflags, cuda_flags, [],
        torch.__version__, torch.version.cuda, torch.__file__,
        torch._C._GLIBCXX_USE_CXX11_ABI, sys.version, sys.prefix,
        sysconfig.get_config_var("SOABI"), cpp_extension.CUDA_HOME, toolchain,
        tuple((key, os.environ.get(key, "")) for key in (
            "CC", "NVCC_CCBIN", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
            "CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH",
        )),
    )
    device = torch.device(device) if device is not None else None
    if device is not None and device.index:
        build += (device.index,)
    digest = sha256(json.dumps(build).encode()).hexdigest()[:24]
    cache_dir = os.environ.get("LUNAEQ_CACHE_DIR")
    if not cache_dir:
        torch_cache = os.environ.get("TORCH_EXTENSIONS_DIR") or cpp_extension.get_default_build_root()
        cache_dir = str(Path(torch_cache) / "lunaeq")
    root = Path(cache_dir).expanduser().resolve() / digest
    key = str(root), name
    cached = jit.MODULES.get(key)
    if cached is not None:
        return cached

    with jit.CACHE_LOCK:
        thread_lock = jit.BUILD_LOCKS.setdefault(key, threading.Lock())
    timeout = float(os.environ.get("LUNAEQ_BUILD_TIMEOUT", jit.BUILD_TIMEOUT))
    deadline = time.monotonic() + timeout
    if not thread_lock.acquire(timeout=max(0, timeout)):
        raise TimeoutError(f"Timed out waiting for LunaEquivariance build {name}")
    try:
        cached = jit.MODULES.get(key)
        if cached is not None:
            return cached

        with jit.CACHE_LOCK:
            version = cpp_extension.JIT_EXTENSION_VERSIONER.bump_version_if_changed(
                name, source_files=(), build_arguments=((digest,),),
                build_directory=str(root), with_cuda=True,
                with_sycl=False, is_python_module=True, is_standalone=False,
            )
        if version > 0:
            name = f"{name}_v{version}"
        root.mkdir(parents=True, exist_ok=True)
        library = root / f"{name}{cpp_extension.LIB_EXT}"
        lock_path = root / f"{name}.lock"

        def import_library():
            with torch.cuda.device(device) if device is not None else nullcontext():
                return cpp_extension._import_module_from_library(name, str(root), True)

        # Retain the lock inode so concurrent ranks cannot acquire different locks.
        with lock_path.open("a") as lock_file:
            while True:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for LunaEquivariance build lock {lock_path}")
                    time.sleep(0.05)

            if library.is_file():
                try:
                    cached = import_library()
                except (ImportError, OSError):
                    library.unlink()
                else:
                    jit.MODULES[key] = cached
                    return cached

            cuda_files = (("cuda.cu", cuda_sources),) if isinstance(cuda_sources, str) else tuple(
                (f"cuda_{index}.cu", unit) for index, unit in enumerate(cuda_sources))
            with tempfile.TemporaryDirectory(prefix=f".{name}.", dir=root) as directory:
                paths = []
                for filename, unit in (("main.cpp", ""), *cuda_files):
                    path = Path(directory) / filename
                    path.write_text(unit)
                    paths.append(str(path))
                with jit.compilation_jobs():
                    cpp_extension._write_ninja_file_and_build_library(
                        name=name, sources=paths, extra_cflags=cflags, extra_cuda_cflags=cuda_flags,
                        extra_sycl_cflags=[], extra_ldflags=[], extra_include_paths=[],
                        build_directory=directory, verbose=False, with_cuda=True, with_sycl=False,
                        is_standalone=False,
                    )
                os.replace(Path(directory) / library.name, library)
            try:
                cached = import_library()
            except (ImportError, OSError):
                library.unlink()
                raise
            jit.MODULES[key] = cached
            return cached
    finally:
        thread_lock.release()
