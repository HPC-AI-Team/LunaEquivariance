"""Emit shared CG arithmetic, register windows, and weight handling."""

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate, groupby
from math import fsum
from string import Template
from textwrap import indent

from .utils import SHARED_RESERVE, angular_rows, array, cg_rows, channel_tile_loop, cuda_stream_events, segmented_workspace_planes


def fused_products(terms, initial=None):
    terms = list(terms)
    if initial is None:
        left, right = terms.pop()
        initial = f"{left} * {right}"
    for left, right in reversed(terms):
        initial = f"fma({left}, {right}, {initial})"
    return initial


def multiply(fields, left, right, mask, *, initial=None, raw=False):
    pairs = (index for index in range(len(fields)) if index & mask == index
             and (not raw or (index != 3 and mask ^ index != 3)))
    order = sorted(pairs, key=lambda index: (-index.bit_count(), index))
    return fused_products(((left(fields[index]), right(fields[mask ^ index])) for index in order), initial)


def transpose(fields, seed, operand, mask, initial=None, *, raw=False):
    indices = (index for index in range(mask, len(fields)) if index & mask == mask
               and (not raw or index ^ mask != 3))
    return fused_products(((seed(fields[index]), operand(fields[mask ^ index])) for index in indices), initial)


def coefficients_by_magnitude(edges):
    coefficients = defaultdict(list)
    for left, right, coefficient in edges:
        literal = coefficient.removeprefix("Element(").removesuffix(")")
        coefficients[literal.removeprefix("-")].append((left, right, literal.startswith("-")))
    return coefficients


def factor_common_operand(edges):
    """Pick the shorter expansion while preserving coefficient and edge order."""
    by_left, by_right = defaultdict(list), defaultdict(list)
    for left, right, coefficient in edges:
        by_left[left].append((right, coefficient))
        by_right[right].append((left, coefficient))
    return (by_left, False) if len(by_left) <= len(by_right) else (by_right, True)


def product_seeds(rows, left=0, right=0):
    """Group the ordered coefficient and output pairs for each bilinear product."""
    products = defaultdict(list)
    left_step, right_step = (-1 if left < 0 else 1), (-1 if right < 0 else 1)
    for output, terms in rows:
        for a, b, coefficient in terms:
            products[left + left_step * a, right + right_step * b].append((output, coefficient))
    return products


def product_adjoint(left, right):
    """Return destination, operand, and seed multiplicity for a bilinear product."""
    if left == right:
        return ((left, right, 2),)
    return ((left, right, 1), (right, left, 1))


def device_jet_products(*, fuse_walk):
    fields = ("value", "r", "b", "rb")
    left, right = ("a.{}".format, "b.{}".format)
    seed, operand = ("seed.{}".format, "x.{}".format)
    expressions = {"add_product": "sum + product(a, b)"}
    if fuse_walk:
        products = (multiply(fields, left, right, mask, initial=f"sum.{field}")
                    for mask, field in enumerate(fields))
        expressions["add_product"] = "{" + ", ".join(products) + "}"
    for count in (1, 2, 4):
        names = fields[:count]
        for mask in range(count):
            expressions[f"product_{count}_{mask}"] = multiply(names, left, right, mask)
            expressions[f"adjoint_{count}_{mask}"] = transpose(names, seed, operand, mask)
            expressions[f"raw_product_{count}_{mask}"] = multiply(
                names, left, right, mask, initial=f"sum.{names[mask]}", raw=True
            )
            if mask < 2:
                initial = "old.x" if mask == 0 else "old.y"
                expressions[f"accum_{count}_{mask}"] = transpose(names, seed, operand, mask, initial)
                expressions[f"raw_accum_{count}_{mask}"] = transpose(names, seed, operand, mask, initial, raw=True)
    return expressions


ENTER, ROOT, LEAVE = range(3)


def depth_first_lifetimes(heads, children, roots=None):
    for node in heads:
        yield ENTER, node, ()
        if roots is not None and (consumers := roots(node)):
            yield ROOT, node, consumers
        yield from depth_first_lifetimes(children(node), children, roots)
        yield LEAVE, node, ()


def topological_lifetimes(nodes, roots):
    """Retain a forward value through its final left-operand use."""
    last_use = {node[0]: i for i, node in enumerate(nodes)}
    for i, (_, lhs, _, _, _) in enumerate(nodes):
        if lhs in last_use:
            last_use[lhs] = i
    releases = defaultdict(list)
    for node in nodes:
        releases[last_use[node[0]]].append(node)
    for i, node in enumerate(nodes):
        yield ENTER, node, ()
        consumers = roots.get(node[0])
        if consumers:
            yield ROOT, node, consumers
        for released in releases[i]:
            yield LEAVE, released, ()


PROJECT_WEIGHTS = Template(r"""
constexpr Index BASIS_WEIGHT_SIZE = Index(NUM_ELEMENTS) * BASIS_PATHS * $channel_stride;$original_grid

__global__ void project_weights($arguments) {$initialize_input
    for (Index index = Index(blockIdx.x) * blockDim.x + threadIdx.x; index < BASIS_WEIGHT_SIZE;
         index += Index(gridDim.x) * blockDim.x) {
        const int channel = index % $channel_stride;
        const int basis = (index / $channel_stride) % BASIS_PATHS;
$body    }
$initialize_output}
""")
VALUE_BODY = r"""        const Index element = index / (Index(BASIS_PATHS) * CHANNELS);
        const auto* input = weights + element * ORIGINAL_WEIGHT_SIZE + channel;
        Element value = 0;
        if (UNIFORM_CHANNELS || channel < BASIS_CHANNELS[basis]) {
            #pragma unroll 4
            for (int i = BASIS_OFFSETS[basis]; i < BASIS_OFFSETS[basis + 1]; ++i) {
                if (UNIFORM_CHANNELS || channel < PROJECT_CHANNELS[i]) {
                    const Element coefficient = PROJECT_COEFFICIENTS[i];
                    value = fma(coefficient, input[PROJECT_ADDRESSES[i]], value);
                }
            }
        }
        output[index] = value;
"""
DERIVATIVE_BODY = Template(r"""        const Index base = (index / (Index(BASIS_PATHS) * $channel_stride)) * ORIGINAL_WEIGHT_SIZE + channel;
        Element value = 0, direction = 0, second = 0;
        $basis_guard{
            for (int item = BASIS_OFFSETS[basis]; item < BASIS_OFFSETS[basis + 1]; ++item) {
$member_address                const Element coefficient = BASIS_COEFFICIENTS[item];
                value = fma(coefficient, weights[address], value);
                if (rw) direction = fma(coefficient, rw[address], direction);
                if (bw) second = fma(coefficient, bw[address], second);
            }
        }
$projected_store        for (int shard = 0; shard < gradient_shards; ++shard) {
            const Index address = shard * BASIS_WEIGHT_SIZE + index;
            if (basis_tw) basis_tw[address] = 0;
            if (basis_trw) basis_trw[address] = 0;
        }
""")
UNPROJECT_GRADIENTS = Template(r"""
__global__ void unproject_gradients(
    const Element* basis_tw, const Element* basis_trw, Element* tw, Element* trw, int gradient_shards
) {
    for (Index index = Index(blockIdx.x) * blockDim.x + threadIdx.x; index < ORIGINAL_GRID_SIZE;
         index += Index(gridDim.x) * blockDim.x) {
        const int channel = index % $channel_stride;
        const int path = (index / $channel_stride) % ORIGINAL_PATHS;
$original_guard        const Index element = index / (Index(ORIGINAL_PATHS) * $channel_stride);
        const Index base = element * BASIS_PATHS * $channel_stride + channel;
        Element value = 0, direction = 0;
        for (int item = TRANSPOSE_OFFSETS[path]; item < TRANSPOSE_OFFSETS[path + 1]; ++item) {
            const Index address = base + Index(TRANSPOSE_MEMBERS[item]) * $channel_stride;
            const Element coefficient = TRANSPOSE_COEFFICIENTS[item];
            Element sum = 0, sum_direction = 0;
            for (int shard = 0; shard < gradient_shards; ++shard) {
                const Index offset = address + shard * BASIS_WEIGHT_SIZE;
                if (tw) sum += basis_tw[offset];
                if (trw) sum_direction += basis_trw[offset];
            }
            value = fma(coefficient, sum, value);
            direction = fma(coefficient, sum_direction, direction);
        }
        const Index address = $original_address;
        if (tw) tw[address] = value;
        if (trw) trw[address] = direction;
    }
}
""")


PREPARE_VALUES = """
        const auto projected = at::empty({BASIS_WEIGHT_SIZE}, weights.options());
        auto* destination = projected.data_ptr<Element>();
        const int blocks = std::min<Index>((BASIS_WEIGHT_SIZE + 255) / 256, 65535);
        project_weights<<<blocks, 256, 0, stream>>>(weights.data_ptr<Element>(), destination);
        contraction_weights = destination;
"""


def projection_rows(rows):
    offsets, members, coefficients = [0], [], []
    for row in rows:
        for member, value in row:
            members.append(member)
            coefficients.append(f"Element({value:.17g})")
        offsets.append(len(members))
    return offsets, members, coefficients


def projection_constant_bytes(meta, weight_paths):
    """Bound the constant storage for the projection and its transpose."""
    element_size = meta.get("element_size", 4)
    members = max(1, sum(map(len, weight_paths)))
    offsets = 4 * (len(weight_paths) + meta["num_paths"] + 2)
    # Each map has int member IDs and an Element coefficient array.
    # An FP64 coefficient array may need four bytes of alignment padding.
    return offsets + 2 * (members * (4 + element_size) + element_size - 4)


def bind_scope_loads(source, loads, references):
    """Place each generated input load before its first enclosing statement."""
    pending = dict(loads)
    declarations = defaultdict(list)
    lines = source.splitlines()
    statement = 0
    for index, line in enumerate(lines):
        if line.startswith("    ") and line[4:5] not in ("", " ") and line.strip() != "}":
            statement = index
        for name in references.findall(line):
            if name in pending:
                declarations[statement].append(f"    const Element {name} = {pending.pop(name)};")
    assert not pending
    return "\n".join(line for index, text in enumerate(lines) for line in (*declarations[index], text))


def value_projection_kernel(meta, weight_paths, limits, *, initialize_output=False):
    rows, paths, coefficients = projection_rows(weight_paths)
    source_offsets = [meta["path_offsets"][path] for path in paths]
    source_limits = [meta["path_channels"][path] for path in paths]
    path_limits = [limits[i] for i in range(len(weight_paths))]
    uniform = all(width == meta["channels"] for width in (*path_limits, *source_limits))
    arguments = "const Element* __restrict__ weights, Element* __restrict__ output"
    clear = ""
    if initialize_output:
        arguments += ",\n                                Element* __restrict__ zero, Index count"
        clear = """    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += Index(gridDim.x) * blockDim.x)
        zero[i] = Element(0);
"""
    return "\n".join((
        f"constexpr bool UNIFORM_CHANNELS = {str(uniform).lower()};",
        f"constexpr int BASIS_PATHS = {len(weight_paths)};",
        f"constexpr Index ORIGINAL_WEIGHT_SIZE = {meta['weight_numel']};",
        array("int", "BASIS_CHANNELS", path_limits),
        array("int", "BASIS_OFFSETS", rows),
        array("int", "PROJECT_ADDRESSES", source_offsets),
        array("int", "PROJECT_CHANNELS", source_limits),
        array("Element", "PROJECT_COEFFICIENTS", coefficients),
        PROJECT_WEIGHTS.substitute(
            arguments=arguments, body=VALUE_BODY, channel_stride="CHANNELS",
            original_grid="", initialize_input="", initialize_output=clear,
        ),
    ))


def weight_projection_kernel(meta, weight_paths, limits, *, channel_stride="CHANNELS", initialize_input=False,
                             compact=False):
    storage = "__constant__" if compact else "__device__"

    def compact_array(kind, name, values):
        return f"{storage} const {kind} {name}[] = {{" + ", ".join(map(str, values or (0,))) + "};"

    def sparse_rows(name, rows):
        offsets, members, coefficients = projection_rows(rows)
        member_table = f"{name}_MEMBERS"
        if compact and name == "BASIS":
            member_table = "BASIS_RAW_OFFSETS"
            members = [meta["path_offsets"][path] for path in members]
        return (compact_array("int", f"{name}_OFFSETS", offsets), compact_array("int", member_table, members),
                compact_array("Element", f"{name}_COEFFICIENTS", coefficients))

    basis_guard = "if (channel < BASIS_CHANNELS[basis]) "
    original_guard = "        if (channel >= ORIGINAL_CHANNELS[path]) continue;\n"
    original_address = "element * ORIGINAL_WEIGHT_SIZE + ORIGINAL_OFFSETS[path] + channel"
    member_address = """                const int path = BASIS_MEMBERS[item];
                if (channel >= ORIGINAL_CHANNELS[path]) continue;
                const Index address = base + ORIGINAL_OFFSETS[path];
"""
    projected_store = """        projected[index] = value;
        if (rw) projected[BASIS_WEIGHT_SIZE + index] = direction;
        if (bw) projected[2 * BASIS_WEIGHT_SIZE + index] = second;
"""
    if compact:
        channels = meta["channels"]
        assert all(width == channels for width in (*limits.values(), *meta["path_channels"]))
        assert all(offset == path * channels for path, offset in enumerate(meta["path_offsets"]))
        basis_guard = original_guard = ""
        member_address = "                const Index address = base + BASIS_RAW_OFFSETS[item];\n"
        original_address = "index"
        projected_store = "        reinterpret_cast<float2*>(projected)[index] = {value, direction};\n"

    transpose = [[] for _ in range(meta["num_paths"])]
    for basis, members in enumerate(weight_paths):
        for path, value in members:
            transpose[path].append((basis, value))
    arguments = """
    const Element* weights, const Element* rw, const Element* bw, Element* projected,
    Element* basis_tw, Element* basis_trw, int gradient_shards"""
    clear = ""
    if initialize_input:
        arguments += ",\n    Element* input_gradient, Index gradient_count"
        clear = """
    for (Index index = Index(blockIdx.x) * blockDim.x + threadIdx.x; index < gradient_count;
         index += Index(gridDim.x) * blockDim.x)
        input_gradient[index] = 0;
"""
    original_grid = f"\nconstexpr Index ORIGINAL_GRID_SIZE = Index(NUM_ELEMENTS) * ORIGINAL_PATHS * {channel_stride};"
    return "\n".join((
        f"constexpr int ORIGINAL_PATHS = {meta['num_paths']};",
        f"constexpr Index ORIGINAL_WEIGHT_SIZE = {meta['weight_numel']};",
        compact_array("int", "ORIGINAL_OFFSETS", meta["path_offsets"]),
        compact_array("int", "ORIGINAL_CHANNELS", meta["path_channels"]),
        compact_array("int", "BASIS_CHANNELS", [limits[basis] for basis in range(len(weight_paths))]),
        *sparse_rows("BASIS", weight_paths), *sparse_rows("TRANSPOSE", transpose),
        f"constexpr int BASIS_PATHS = {len(weight_paths)};",
        PROJECT_WEIGHTS.substitute(
            arguments=arguments + "\n", body=DERIVATIVE_BODY.substitute(
                channel_stride=channel_stride, basis_guard=basis_guard, member_address=member_address,
                projected_store=projected_store),
            channel_stride=channel_stride, original_grid=original_grid, initialize_input=clear, initialize_output="",
        ) + UNPROJECT_GRADIENTS.substitute(channel_stride=channel_stride, original_guard=original_guard,
                                         original_address=original_address),
    ))


WRAPPERS = r"""
__device__ __noinline__ float2 mix_without_attribute_direction(
    const Element* weights, const Element* rw, const Element* attrs, Index node, int address, unsigned active
) {
    return mix_weights(weights, rw, attrs, nullptr, node, address, active);
}

__device__ __noinline__ void gradient_without_attributes(
    const Element* weights, const Element* rw, const Element* attrs, Element* sw,
    Plane attr_sum, Index node, int address, bool valid, Element product, Element tangent
) {
    path_gradients(weights, rw, attrs, nullptr, sw, attr_sum, false, node, address,
                   valid, product, tangent);
}

"""


UNROLLED_WEIGHT_MIX = Template(r"""
    if constexpr (NUM_ELEMENTS <= 8) {
        if ($unroll_mask) {
            float2 mix{};
            const auto* row = attrs + node * NUM_ELEMENTS;
            #pragma unroll
            for (int element = 0; element < NUM_ELEMENTS; ++element) {
                if ($include_element) {
                    const Index index = Index(element) * WEIGHT_SIZE + address;
                    mix.x = fma(row[element], weights[index], mix.x);
                    if (rw) mix.y = fma(row[element], rw[index], mix.y);
                }
            }
            return mix;
        }
    }
""")


SHARDED_WEIGHT_ALLOCATION = r"""
        // Keep short CG walks in one launch to limit launch overhead.
        const bool long_windows = work_windows >= 2 * 32 * INPUT_COMPONENTS;
        const Index shards = need_weights && slices == 1 && long_windows
            ? std::clamp<Index>(tasks / (3 * Index(available_ctas)), 1, 4) : 1;
        auto basis_grad = need_weights ? at::empty({shards * BASIS_WEIGHT_SIZE}, weights.options()) : at::Tensor();
        if (shards > 1) basis_grad.narrow(0, BASIS_WEIGHT_SIZE, (shards - 1) * BASIS_WEIGHT_SIZE).zero_();
"""


SHARD_READY, SHARD_DONE = cuda_stream_events("ready", "done", "stream", "worker", condition="overlap")
SHARDED_BACKWARD_LAUNCH = r"""
        const bool overlap = shards > 1;
        const auto worker = overlap ? c10::cuda::getStreamFromPool(false, stream.device_index()) : stream;
""" + SHARD_READY + r"""        const auto kernel = with_attributes ? contract<true> : contract<false>;
        const Index half_wave = std::max<Index>(1, available_ctas / (2 * CHANNEL_TILES));
        const Index launches = overlap
            ? std::clamp<Index>((tiles + half_wave - 1) / half_wave, shards, 8 * shards) : shards;
        for (Index part = 0; part < launches; ++part) {
            const Index shard = part % shards;
            const Index first = tiles * part / launches, last = tiles * (part + 1) / launches;
            const Index atom = first * NODE_TILE;
            const Index count = std::min(nodes, last * NODE_TILE) - atom;
            const auto shifted = [atom](auto* pointer, Index stride) {
                return pointer ? pointer + atom * stride : nullptr;
            };
            const auto execution = overlap && (part & 1) ? worker : stream;
            kernel<<<dim3(last - first, CHANNEL_TILES, slices), THREADS, SHARED_BYTES, execution>>>(
                shifted(x.data_ptr<Element>(), INPUT_SIZE), contraction_weights,
                shifted(attrs.data_ptr<Element>(), NUM_ELEMENTS), shifted(grad_out.data_ptr<Element>(), OUTPUT_SIZE),
                shifted(rx_ptr, INPUT_SIZE), contraction_rw, shifted(ra_ptr, NUM_ELEMENTS),
                shifted(need_x ? sx.data_ptr<Element>() : nullptr, INPUT_SIZE),
                contraction_sw ? contraction_sw + shard * BASIS_WEIGHT_SIZE : nullptr,
                shifted(need_attrs ? sa.data_ptr<Element>() : nullptr, NUM_ELEMENTS),
                shifted(need_grad_out ? sg.data_ptr<Element>() : nullptr, OUTPUT_SIZE), count);
        }
""" + SHARD_DONE


SHARDED_WEIGHT_FOLD = r"""
            auto combined = shards > 1
                ? basis_grad.view({shards, BASIS_WEIGHT_SIZE}).sum(at::IntArrayRef{0}) : basis_grad;
            unproject_gradients<<<std::min<Index>((ORIGINAL_GRID_SIZE + 127) / 128, 65535), 128, 0, stream>>>(
                combined.data_ptr<Element>(), nullptr, sw.data_ptr<Element>(), nullptr, 1);
"""

def specialize_launch(launch, guard, *, shared_entry=False):
    start = launch.index("contract<<<")
    end = launch.index("nodes);", start) + len("nodes);")
    prefix = launch[:start].replace("resident_ctas", "available_ctas")
    kernel = launch[start:end]
    if not shared_entry:
        kernel = ("const auto kernel = with_attributes ? contract<true> : contract<false>;\n        "
                  + kernel.replace("contract<<<", "kernel<<<", 1))
    return (f"\n    const bool with_attributes = {guard};\n"
            "    const int available_ctas = with_attributes ? resident_ctas_attrs : resident_ctas;\n"
            + prefix + kernel + launch[end:])


def specialize_initialization(code, processors, *, shared_entry=False):
    kernel = "contract"
    attribute_preference = ""
    if not shared_entry:
        code = code.replace("cudaFuncSetAttribute(contract,", "cudaFuncSetAttribute(contract<false>,", 1)
        code = code.replace("(&blocks, contract, THREADS", "(&blocks, contract<false>, THREADS", 1)
        kernel = "contract<true>"
        attribute_preference = """    C10_CUDA_CHECK(cudaFuncSetAttribute(contract<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared));
"""
    old = f"    resident_ctas = std::max(1, blocks) * {processors};"
    new = f"""{old}
{attribute_preference}    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, {kernel}, THREADS, SHARED_BYTES));
    resident_ctas_attrs = std::max(1, blocks) * {processors};"""
    assert code.count(old) == 1
    return code.replace(old, new, 1)


def specialize_attribute_output(text, definitions, calls, *, stage, host_binding, projected_shards=False,
                                aligned_scopes=False, wide_attributes=False):
    if stage == "backward" and not host_binding:
        # Keep the split CG arithmetic in one entry and outline the attribute reductions.
        for name in ("float2 mix_weights", "void path_gradients"):
            text = text.replace(f"__device__ __forceinline__ {name}", f"__device__ __noinline__ {name}", 1)
        text = text.replace("Element contribution = weights[index] * tangent;",
                            "Element contribution = read_mix_value<true>(weights + index) * tangent;", 1)
        text = text.replace("return mix_weights(weights, rw, attrs, ra, node, address, active);",
                            "return mix_weights<true>(weights, rw, attrs, ra, node, address, active);", 1)
        return text, definitions, calls

    for name in ("float2 mix_weights", "void path_gradients"):
        text = text.replace(f"__device__ __noinline__ {name}", f"__device__ __forceinline__ {name}", 1)
    wrappers = WRAPPERS
    if stage == "backward" and not wide_attributes:
        # Projected shards already unroll masked rows. Other plans use the
        # unrolled loop for dense rows and keep sparse traversal for the rest.
        gather = "    return mix_weights(weights, rw, attrs, nullptr, node, address, active);"
        unrolled = UNROLLED_WEIGHT_MIX.substitute(
            unroll_mask="true" if projected_shards else "active == (1u << NUM_ELEMENTS) - 1",
            include_element="active & (1u << element)" if projected_shards else "true",
        )
        wrappers = wrappers.replace(gather, unrolled[1:] + gather, 1)
    if stage == "backward" and aligned_scopes:
        # An entire warp owns one channel tile, so no peers need to reduce invalid lanes.
        scatter = """    path_gradients(weights, rw, attrs, nullptr, sw, attr_sum, false, node, address,
                   valid, product, tangent);"""
        wrappers = wrappers.replace(scatter, "    if (!sw || (CHANNEL_TILE == 32 && !valid)) return;\n"
                                    + scatter.replace("valid,", "CHANNEL_TILE == 32 || valid,"), 1)
    text = text.replace("struct SparseAttributes {", wrappers + "struct SparseAttributes {", 1)
    for function in ("float2 jet_weights", "void jet_weight_gradient"):
        text = text.replace("__device__ __forceinline__ " + function,
                            "template<bool WithAttributes>\n__device__ __forceinline__ " + function, 1)

    text = text.replace("""    if (!a.enabled)
        return mix_weights(weights, rw, attrs, ra, node, address, active);""",
                        """    if constexpr (WithAttributes)
        return mix_weights<SECOND_BACKWARD>(weights, rw, attrs, ra, node, address, active);
    if (!a.enabled)
        return mix_without_attribute_direction(weights, rw, attrs, node, address, active);""", 1)
    old = """    if (!a.enabled) {
        path_gradients(weights, rw, attrs, ra, sw, attr_sum, need_attrs, node, address,
                       valid, product, tangent);
        return;
    }"""
    new = """    if constexpr (WithAttributes) {
        path_gradients(weights, rw, attrs, ra, sw, attr_sum, need_attrs, node, address,
                       valid, product, tangent);
        return;
    }
    if (!a.enabled) {
        gradient_without_attributes(weights, rw, attrs, sw, attr_sum, node, address,
                                    valid, product, tangent);
        return;
    }"""
    assert text.count(old) == 1
    text = text.replace(old, new, 1)

    definitions = definitions.replace("__device__ __noinline__ void group_",
                                      "template<bool WithAttributes>\n__device__ __noinline__ void group_")
    definitions = definitions.replace("const Element* attrs, const Element* ra,",
                                      "const Element* attrs, const Element* ra_arg,")
    definitions = definitions.replace("bool need_attrs, Index node", "bool need_attrs_arg, Index node")
    definitions = definitions.replace("    constexpr bool WriteX = true,",
                                      """    const auto* ra = WithAttributes ? ra_arg : nullptr;
    const bool need_attrs = WithAttributes && need_attrs_arg;
    constexpr bool WriteX = true,""")
    for name in ("jet_weights", "jet_weight_gradient"):
        definitions = definitions.replace(name + "(", name + "<WithAttributes>(")
    calls = re.sub(r"(group_\d+)\(", r"\1<WithAttributes>(", calls)
    text = text.replace("__global__ ${launch_bounds}void contract(",
                        "template<bool WithAttributes>\n__global__ ${launch_bounds}void contract(", 1)
    text = text.replace("int resident_ctas = 0;", "int resident_ctas = 0;\nint resident_ctas_attrs = 0;", 1)

    if host_binding:
        anchor = "        const int work_windows = " if stage == "backward" else "        const Index wave_slices = "
        start = text.index(anchor)
        end = text.index("            nodes);", start) + len("            nodes);")
        body = text[start:end]
        # Use the C++ optional arguments, which are available before the pointer setup.
        text = text[:start] + specialize_launch(body, "need_attrs || bool(ra)") + text[end:]
        text = specialize_initialization(text, "multiprocessors")
    return text, definitions, calls


def share_reverse_attribute_state(text, definitions, calls, *, second=False):
    """Classify an atom's active elements once for all windows in a CTA."""
    argument = "unsigned active, bool valid"
    definitions = definitions.replace(argument, argument + ", SparseAttributes attributes")
    direction = "ra" if second else "nullptr"
    before = (
        "    if (!__any_sync(0xffffffffu, valid && (active || need_attrs))) return;\n"
        f"    const auto attributes = sparse_attributes(attrs, {direction}, sw, need_attrs, node, active, valid);\n"
    )
    definitions = definitions.replace(before, "")
    calls = calls.replace("channel, active, valid", "channel, active, valid, attributes")
    old = "    if (__any_sync(0xffffffffu, active != 0 || sa)) {\n"
    operands = ("WithAttributes ? ra : nullptr, sw,\n                                                  " if second
                else "nullptr, sw, ")
    classify = (
        "    if (__any_sync(0xffffffffu, valid && (active || (WithAttributes && sa)))) {\n"
        f"        const auto attributes = sparse_attributes(attrs, {operands}WithAttributes && sa, node, active, valid);\n"
    )
    return text.replace(old, classify, 1), definitions, calls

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
            mixed = _specialize_forward_unit(unit)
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


def _specialize_forward_calls(unit, dense_selector, groups=None):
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
    return _specialize_forward_calls(unit, "dense")


def _specialize_forward_unit(unit):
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

    return _specialize_forward_calls(unit, "dense_attributes", groups)


def shard_projected_backward(source):
    """Reuse the native CTA body while separating weight-gradient atom ranges."""
    include = "#include <c10/cuda/CUDAGuard.h>"
    source = source.replace(include, include + "\n#include <c10/cuda/CUDAEvent.h>", 1)
    allocation = "        auto basis_grad = need_weights ? at::empty({BASIS_WEIGHT_SIZE}, weights.options()) : at::Tensor();"
    source = source.replace(allocation, SHARDED_WEIGHT_ALLOCATION[1:].rstrip("\n"), 1)
    begin = source.index("        const auto kernel = with_attributes ?", source.index("pybind11::tuple run("))
    end = source.index("        if (need_weights) {", begin)
    source = source[:begin] + SHARDED_BACKWARD_LAUNCH[1:] + source[end:]
    begin = source.index("            unproject_gradients<<<", begin)
    end = source.index("        }", begin)
    return source[:begin] + SHARDED_WEIGHT_FOLD[1:] + source[end:]


def projected_atom_rows(row_bytes, attribute_bytes, shared_limit, shared_per_sm, register_file, paired_bytes=0):
    """Choose a row count that preserves or increases resident warps."""
    register_warps = register_file // (256 * 32)

    def resident_warps(rows, size):
        shared_blocks = shared_per_sm // (rows * size + 1024)
        return rows * min(shared_blocks, register_warps // rows)

    # The ordinary launch releases the unused attribute adjoint planes.
    ordinary_bytes = row_bytes - attribute_bytes
    single_row = resident_warps(1, ordinary_bytes)
    if row_bytes <= shared_limit and single_row > resident_warps(2, ordinary_bytes):
        rows = 1
    else:
        max_rows = min(1024 // 32, shared_limit // row_bytes)
        base_warps = resident_warps(2, row_bytes)
        rows = max((n for n in range(3, max_rows + 1) if resident_warps(n, row_bytes) == base_warps), default=2)

    # Two warps serving one atom share the input planes and keep separate output adjoints.
    if paired_bytes > 0:
        paired_warps = resident_warps(2, paired_bytes // 2 - attribute_bytes)
        if paired_warps >= resident_warps(rows, ordinary_bytes):
            return 2, 0, True
    return rows, single_row if rows == 1 else 0, False



def shard_direct_weight_grid(source, l2_cache_bytes):
    """Interleave channel tiles and assign resident gradient writers to disjoint banks."""
    signature = "const __grid_constant__ CohortLaunch launch, const PackedJet* pair_values, PackedJet* pair_partial\n) {"
    if signature not in source:
        return source
    source = source.replace(signature, signature.removesuffix("\n) {")
                            + ", int gradient_shards\n) {\n"
                            "    const int channel_tiles = COHORT_COUNT == 1 ? COHORTS[0].channel_tiles : launch.channel_tiles;\n"
                            "    const int atom_tile = blockIdx.x / channel_tiles;\n"
                            "    if (gradient_shards > 1 && params.dw)\n"
                            "        params.dw += Index(atom_tile % gradient_shards) * "
                            "(HAS_PROJECTION ? BASIS_WEIGHT_SIZE : NUM_ELEMENTS * ORIGINAL_WEIGHT_SIZE);", 1)
    start = source.index("    const bool joint_weights = need_w && need_rw;")
    residency = ("std::max(resident_ctas[0][group], resident_ctas[1][group])"
                 if "int resident_ctas[2][" in source else "resident_ctas[group]")
    plan = f"""    constexpr Index weight_size = HAS_PROJECTION ? BASIS_WEIGHT_SIZE : NUM_ELEMENTS * ORIGINAL_WEIGHT_SIZE;
    constexpr Index cache_budget = {l2_cache_bytes // 4};
    const Index budget = std::max<Index>(1, cache_budget / (weight_size * sizeof(Element)));
    Index wave_rows = 0;
    for (int group = 0; group < COHORT_COUNT; ++group) {{
        const Index tiles = COHORTS[group].channel_tiles;
        const Index blocks = ({residency} + tiles - 1) / tiles;
        wave_rows = std::max(wave_rows, blocks * (THREADS / CHANNEL_TILE));
    }}
    const Index resident_rows = std::min(n, wave_rows);
    constexpr Index writers_per_shard = 2 * NUM_ELEMENTS * CHANNEL_TILE;
    const int gradient_shards = need_w
        ? std::clamp<Index>((resident_rows + writers_per_shard - 1) / writers_per_shard, 1, budget) : 1;
"""
    source = source[:start] + plan + source[start:]
    old = "gradient(need_w, w, joint_weights)"
    assert source.count(old) == 1
    source = source.replace(old, "gradient(need_w, w, joint_weights || (n && (HAS_PROJECTION || gradient_shards > 1)))", 1)
    old = "        Element* used_dw = out(dw);"
    source = source.replace(old, old + """
        at::Tensor direct_shards;
        if (!HAS_PROJECTION && need_w && gradient_shards > 1) {
            direct_shards = at::zeros({gradient_shards, NUM_ELEMENTS, ORIGINAL_WEIGHT_SIZE}, w.options());
            used_dw = out(direct_shards);
        }""", 1)
    source = (source.replace("    const int channel_begin = blockIdx.y * CHANNEL_TILE;\n    for (int i = group.begin;",
                       "    const int channel_begin = channel / CHANNEL_TILE * CHANNEL_TILE;\n    for (int i = group.begin;", 1)
              .replace("    const int channel_begin = blockIdx.y * CHANNEL_TILE;\n    const int lane",
                       "    const int channel_begin = (blockIdx.x % channel_tiles) * CHANNEL_TILE;\n    const int lane", 1)
              .replace("const auto atom = BatchIndex(blockIdx.x) * (THREADS / CHANNEL_TILE)",
                       "const auto atom = BatchIndex(atom_tile) * (THREADS / CHANNEL_TILE)", 1)
              .replace("contract<<<dim3(tiles, launch.channel_tiles, launch.slices)",
                       "contract<<<dim3(tiles * launch.channel_tiles, 1, launch.slices)", 1))
    return (source.replace("projected_dw = at::empty({BASIS_WEIGHT_SIZE}",
                           "projected_dw = at::empty({gradient_shards * BASIS_WEIGHT_SIZE}", 1)
            .replace("buffer, used_dw, used_drw, 1);", "buffer, used_dw, used_drw, gradient_shards);", 1)
            .replace("params, count, launch, pair_values, pair_partial);",
                     "params, count, launch, pair_values, pair_partial, gradient_shards);", 1)
            .replace("used_dw, used_drw, out(dw), out(drw), 1);",
                     "used_dw, used_drw, out(dw), out(drw), gradient_shards);\n"
                     "        if (direct_shards.defined()) dw = direct_shards.sum(0);", 1))


def fold_split_input_adjoints(source):
    """Write independent static-slice adjoints and fold them with the projected weights."""
    if not all(marker in source for marker in (
        "const bool split_register_work = 2 * resident_work <=", "constexpr int HAS_PROJECTION = 1;",
        "constexpr int COMPLETE_INPUT = 1;", "constexpr int STREAM_GRADIENTS = 0;",
    )):
        return source
    insertion = source.index("    const int atom_tile = ", source.index("void contract("))
    source = (source[:insertion]
              + "    if (dx && gridDim.z > 1) dx += Index(blockIdx.z) * atoms * INPUT_SIZE;\n"
              + source[insertion:])
    assert source.count("if (dx) store(dx + j, grad.x);") == 1
    source = source.replace("if (dx) store(dx + j, grad.x);", "if (dx) dx[j] = grad.x;", 1)
    fold = source.index("__global__ void unproject_gradients(")
    signature = source.index("\n) {", fold)
    source = (source[:signature] + ",\n    Element* dx, const Element* input_tiles, Index input_count"
              + source[signature:])
    body = source.index("{", signature) + 1
    source = source[:body] + """
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < input_count;
         i += Index(gridDim.x) * blockDim.x) dx[i] = input_tiles[i] + input_tiles[i + input_count];
    if (!tw && !trw) return;
""" + source[body:]
    point = source.index("        const auto offset = [](auto ptr, Index start)")
    source = source[:point] + """        const Index input_count = split_register_work && need_x ? n * Index(INPUT_SIZE) : 0;
        auto input_tiles = input_count ? at::empty({2 * input_count}, x.options()) : at::Tensor();
""" + source[point:]
    source = (source.replace("COMPLETE_INPUT && !split_register_work", "COMPLETE_INPUT", 1)
              .replace("offset(out(dx), raw_inputs)", "offset(out(input_tiles.defined() ? input_tiles : dx), raw_inputs)", 1)
              .replace("if (need_w || need_rw)\n                unproject_gradients<<<",
                       "if (need_w || need_rw || input_count)\n                unproject_gradients<<<", 1)
              .replace("used_dw, used_drw, out(dw), out(drw), gradient_shards);",
                       "used_dw, used_drw, out(dw), out(drw), gradient_shards,\n"
                       "                    out(dx), out(input_tiles), input_count);", 1))
    return source.replace("(ORIGINAL_GRID_SIZE + 127) / 128",
                          "(std::max<Index>(need_w ? ORIGINAL_GRID_SIZE : 0, input_count) + 127) / 128", 1)


SEGMENTED_GROUP = re.compile(r"(?=__device__ __noinline__ void group_\d+\()")
SEGMENTED_OPERAND = re.compile(r"\b(feature|direction)\[(\d+)\]")
SEGMENTED_FEATURE = re.compile(r"\b(feature)\[(\d+)\]")


def segmented_input_order(definitions, inputs, *, scalar=False):
    operands = SEGMENTED_FEATURE if scalar else SEGMENTED_OPERAND
    uses = Counter(int(component) for _, component in operands.findall(definitions))
    return sorted(range(inputs), key=lambda i: (-uses[i], i))


def rewrite_retained_operands(definitions, slots, load, *, scalar=False):
    """Map retained operands to shared slots and render the group's cold loads."""
    operands = SEGMENTED_FEATURE if scalar else SEGMENTED_OPERAND
    names = "cold_{1}" if scalar else "cold_{0}_{1}"

    def rewrite_group(group):
        uses = Counter((field, int(i)) for field, i in operands.findall(group) if int(i) not in slots)
        cached = ({key for key, count in uses.most_common(12) if count >= 3} if scalar else uses)
        declarations = "".join(f"    const Element {names.format(*key)} = {load(*key)};\n"
                               for key in sorted(cached))

        def operand(match):
            field, component = match[1], int(match[2])
            if component in slots:
                return f"{field}[{slots[component]}]"
            key = field, component
            return names.format(*key) if key in cached else f"({load(*key)})"

        return operands.sub(operand, group).replace("    const Plane feature{",
                                                    declarations + "    const Plane feature{", 1)

    return ("\n\n" if scalar else "").join(map(rewrite_group, SEGMENTED_GROUP.split(definitions)))


def emit_channel_windows(tables, limits, channels, tile, input_strides, *, direct_groups=False, input_channels=(), paired=False):
    data = {name: values for _, name, values in tables}
    groups, steps, nodes, roots = (data[name] for name in ("CG_GROUPS", "CG_STEPS", "CG_NODES", "CG_ROOTS"))
    rows, factors = data["CG_ROWS"], data["CG_SCALAR_FACTORS"]

    def work_and_inputs(group, channel):
        work = inputs = 0
        begin, end, _, _ = groups[group]
        for marker, node, target, _ in steps[begin:end]:
            op, limit = marker & 7, marker >> 3
            if op in (0, 2) or (op == 3 and limit > channel):
                _, left, right, width, row = nodes[node]
                row = row if row >= 0 else ~row
                work += rows[row + width] - rows[row]
                if left < 0:
                    left = ~left
                    inputs |= ((1 << input_strides[left]) - 1) << left
                inputs |= ((1 << input_strides[right]) - 1) << right
            if op in (1, 3):
                raw, _, width, _, outputs, first, last, _ = roots[node if op == 1 else target]
                if width > channel:
                    work += outputs + 9
                    if raw < 0:
                        inputs |= ((1 << outputs) - 1) << ~raw
                    for component in factors[first:last] if first >= 0 else (~first,):
                        inputs |= 1 << component
        return work, inputs

    bands = [
        [(i, *work_and_inputs(i, channel)) for i, limit in enumerate(limits) if limit > channel]
        for channel in range(0, channels, tile)
    ]
    for band in bands:
        band.sort(key=lambda group: (-group[1], group[0]))
    costs = [sum(work for _, work, _ in band) for band in bands]
    largest = max(costs)
    # Bound schedule metadata while allowing more cuts for a small atom grid.
    levels = 1 if paired else min(16, len(bands[costs.index(largest)]))
    cuts, offsets, order = [], [0], []
    issued = []
    def assign_groups(band, parts):
        bundles = [[] for _ in range(parts)]
        work = [0] * parts
        for group in band:
            owner = work.index(min(work))
            bundles[owner].append(group)
            work[owner] += group[1]
        return bundles, work

    def add_band(records, channel, parts, bundle):
        begin, inputs = len(order), 0
        for group, _, mask in sorted(bundle):
            order.append(group)
            inputs |= mask
        records.append((channel, begin, len(order), parts, inputs))

    for level in range(1, levels + 1):
        for channel, (band, cost) in enumerate(zip(bands, costs, strict=True)):
            if not band:
                continue
            parts = min(len(band), max(1, (level * cost + largest // 2) // largest))
            bundles, work = assign_groups(band, parts)
            for bundle, work_done in zip(bundles, work, strict=True):
                issued.append(work_done)
                add_band(cuts, channel, parts, bundle)
        offsets.append(len(cuts))

    paired_cuts = []
    if paired:
        for channel, band in enumerate(bands):
            if band:
                bundles, _ = assign_groups(band, 2)
                for bundle in bundles:
                    add_band(paired_cuts, channel, 1, bundle)

    input_words = (len(input_strides) + 63) // 64
    group_words = (len(groups) + 63) // 64
    wide = max(input_words, group_words) > 1

    def mask_literal(mask, word_count):
        if not wide:
            return f"{mask}ull"
        words = ((mask >> (64 * i)) & ((1 << 64) - 1) for i in range(word_count))
        return "{" + ", ".join(f"{word}ull" for word in words) + "}"

    def render_record(record):
        tile, begin, end, parts, inputs = record
        if not direct_groups:
            return tile, begin, end, parts, f"{inputs}u"
        group_mask = sum(1 << group for group in order[begin:end])
        return tile, begin, end, parts, mask_literal(inputs, input_words), mask_literal(group_mask, group_words)

    direct_tables = ()
    shared_full_band = False
    if direct_groups:
        band_layout = "struct BandSlice { int tile, begin, end, parts; uint64_t inputs; uint64_t groups; };"
        if wide:
            band_layout = f'''struct BandSlice {{
    int tile, begin, end, parts;
    uint64_t inputs[{input_words}], groups[{group_words}];
    __device__ __forceinline__ bool reads(int i) const {{ return inputs[i >> 6] & (1ull << (i & 63)); }}
    __device__ __forceinline__ bool visits(int i) const {{ return groups[i >> 6] & (1ull << (i & 63)); }}
}};'''
        first_level = {record[0]: record for record in cuts[:offsets[1]]}
        whole = [first_level.get(i, (i, 0, 0, 1, 0)) for i in range(len(bands))]
        cover = bool(input_channels and len(first_level) == len(bands)) and all(
            record[4] == sum(1 << i for i, width in enumerate(input_channels) if width > tile * band)
            for band, record in enumerate(whole)
        )
        first_groups = order[whole[0][1]:whole[0][2]]
        shared_masks = all(row[4] == whole[0][4] and order[row[1]:row[2]] == first_groups for row in whole)
        whole_tables = (array("BandSlice", "FULL_BAND", map(render_record, whole[:1]))
                        .replace("__device__ const ", "__device__ constexpr ", 1)
                        + f"\nconstexpr bool FULL_BAND_COVERAGE = {str(cover).lower()};"
                        + f"\nconstexpr bool SHARED_BAND_MASKS = {str(shared_masks).lower()};")
        shared_full_band = cover and shared_masks
        direct_tables = (band_layout, whole_tables)
    source = "\n".join((
        *(direct_tables or ("struct BandSlice { int tile, begin, end, parts; unsigned inputs; };",)),
        array("BandSlice", "BAND_CUTS", map(render_record, cuts)),
        "__device__ const int BAND_GROUPS[] = {" + ", ".join(map(str, order)) + "};",
        "constexpr int BAND_OFFSETS[] = {" + ", ".join(map(str, offsets)) + "};",
        f"constexpr int BAND_LEVELS = {levels};\n",
    ))
    if paired:
        source += array("BandSlice", "PAIRED_BANDS", map(render_record, paired_cuts))
    elif tile < 32:
        source += ("constexpr Index BAND_ISSUED[] = {" + ", ".join(map(str, issued)) + "};\n"
                   + BAND_WAVE_WORK)
    return source, shared_full_band


BAND_WAVE_WORK = """
Index band_wave_work(Index jobs, int resident, int slices) {
    Index work = 0, peak = 0, filled = 0;
    for (int band = BAND_OFFSETS[slices - 1]; band < BAND_OFFSETS[slices]; ++band) {
        const Index issued = BAND_ISSUED[band];
        const Index available = resident - filled;
        peak = std::max(peak, issued);
        if (jobs < available) {
            filled += jobs;
            continue;
        }
        const Index rest = jobs - available;
        work += peak + (rest / resident) * issued;
        filled = rest % resident;
        peak = filled ? issued : 0;
    }
    return work + peak;
}
"""

CHOOSE_NARROW_BANDS = """
                if constexpr (!FULL_BAND_COVERAGE) {
                    const int active = need_a || need_ra ? resident : ordinary_resident_ctas[i];
                    const Index original = band_wave_work(tiles, active, slices);
                    Index best = original;
                    for (int level = 1; level <= std::min(3, BAND_LEVELS); ++level) {
                        const Index work = band_wave_work(tiles, active, level);
                        if (8 * work <= 7 * original && work < best) {
                            best = work;
                            slices = level;
                        }
                    }
                }
"""


def shared_tile_owners(raw_bytes, output_bytes, attr_bytes_per_lane, tile,
                       block_limit, shared_per_sm, register_file, threads_per_sm, groups):
    """Fill more warp slots while sharing one input tile and fitting dense adjoints."""
    register_warps = register_file // (tile * 256)
    thread_warps = threads_per_sm // tile
    limit = max(2, min(groups, register_warps // 2, thread_warps // 2))
    best, active, dense, direct_owners = 2, -1, 0, 2
    for owners in range(2, limit + 1):
        ordinary = raw_bytes + owners * output_bytes
        minimum = ordinary + owners * attr_bytes_per_lane
        if minimum > block_limit:
            continue
        lane_bytes = (tile - 1) * attr_bytes_per_lane
        direct = min(2, (block_limit - minimum) // lane_bytes) if lane_bytes else 2
        packed = minimum + direct * lane_bytes
        resident = min(shared_per_sm // (ordinary + SHARED_RESERVE), register_warps // owners, thread_warps // owners)
        if owners * resident > active:
            best, active, dense, direct_owners = owners, owners * resident, packed, direct
    return best, dense, direct_owners


OWNER_ATTRIBUTE_PLANES = """constexpr int DIRECT_ATTRIBUTE_LANES = DIRECT_OWNERS * CHANNEL_TILE;
constexpr int ATTRIBUTE_LANES = DIRECT_ATTRIBUTE_LANES + THREADS / CHANNEL_TILE - DIRECT_OWNERS;

struct OwnerAttributePlane {
    int offset;
    Element* local;

    __device__ __forceinline__ bool compact() const { return threadIdx.x >= DIRECT_ATTRIBUTE_LANES; }
    __device__ __forceinline__ bool writer() const { return !compact() || threadIdx.x % CHANNEL_TILE == 0; }

    __device__ __forceinline__ Element& operator[](int element) const {
        const int lane = compact() ? DIRECT_ATTRIBUTE_LANES + threadIdx.x / CHANNEL_TILE - DIRECT_OWNERS : threadIdx.x;
        return storage[offset + element * ATTRIBUTE_LANES + lane];
    }

    __device__ __forceinline__ static Element reduce(Element value) {
        #pragma unroll
        for (int offset = CHANNEL_TILE / 2; offset; offset /= 2)
            value += __shfl_down_sync(0xffffffffu, value, offset, CHANNEL_TILE);
        return value;
    }

    __device__ __forceinline__ void add(int element, Element value) const {
        if (compact()) value = reduce(value);
        if (writer()) (*this)[element] += value;
    }
};

"""


def compact_owner_attributes(source, direct_owners):
    planes = OWNER_ATTRIBUTE_PLANES.replace("DIRECT_OWNERS", str(direct_owners))
    source = source.replace("struct Workspace {", planes + "struct Workspace {", 1)
    source = source.replace("Plane g, bg, dg, da, dra;", "Plane g, bg, dg;\n    OwnerAttributePlane da, dra;", 1)
    source = source.replace("Plane da, Plane dra, Parameters", "OwnerAttributePlane da, OwnerAttributePlane dra, Parameters", 1)
    source = source.replace("da.offset + REVERSE * NUM_ELEMENTS * THREADS", "da.offset + REVERSE * NUM_ELEMENTS * ATTRIBUTE_LANES", 1)
    source = source.replace("dra.offset + (DERIVATIVE_ORDER == 3) * NUM_ELEMENTS * THREADS",
                            "dra.offset + (DERIVATIVE_ORDER == 3) * NUM_ELEMENTS * ATTRIBUTE_LANES", 1)
    source = source.replace("2 * NUM_ELEMENTS * THREADS * sizeof(Element)",
                            "2 * NUM_ELEMENTS * ATTRIBUTE_LANES * sizeof(Element)")
    for plane, order, field in (("da", "REVERSE", "value"), ("dra", "DERIVATIVE_ORDER == 3", "r")):
        source = source.replace(f"{plane}[e] += grad_attr.{field};", f"{plane}.add(e, grad_attr.{field});")
        init = f"if constexpr ({order})"
        source = source.replace(f"{init} ws.{plane}[i] = 0;",
                                f"{init} if (ws.{plane}.writer()) ws.{plane}[i] = 0;", 1)
    attributes = source.index("    if (REVERSE && (params.da || (DERIVATIVE_ORDER == 3 && params.dra))) {")
    begin = source.index("            #pragma unroll\n            for (int offset = CHANNEL_TILE / 2;", attributes)
    end = source.index("            if (atom < atoms && lane == 0)", begin)
    return source[:begin] + """            if (!ws.da.compact()) {
                a = OwnerAttributePlane::reduce(a);
                ra = OwnerAttributePlane::reduce(ra);
            }
""" + source[end:]


def sum_warp_adjoints(*, packed_atoms, owners):
    """Combine warp adjoints in the input tile after its last use."""
    width, lane = ("32", "physical_lane") if packed_atoms else ("CHANNEL_TILE", "lane")
    declare_lane = "        const int physical_lane = threadIdx.x % 32;\n" if packed_atoms else ""
    if owners > 2:
        primary, secondary = "owner == 0", "owner == partition"
        partial, first, second = "partial", "first", "next"
    else:
        primary = "threadIdx.x < 32" if packed_atoms else "threadIdx.x == lane"
        secondary = "threadIdx.x >= 32" if packed_atoms else "threadIdx.x != lane"
        partial, first, second = "partial_adjoint", "value", "other"
    merge = f"""        if ({secondary}) {{
            #pragma unroll
            for (int i = 0; i < INPUT_COMPONENTS; ++i)
                {partial}[i * {width} + {lane}] = ws.dx.read(i);
        }}
        __syncthreads();
        if ({primary}) {{
            #pragma unroll
            for (int i = 0; i < INPUT_COMPONENTS; ++i) {{
                const auto {first} = ws.dx.read(i);
                const auto {second} = {partial}[i * {width} + {lane}];
                ws.dx.write(i, {first}.x + {second}.x, {first}.y + {second}.y);
            }}
        }}
"""
    if owners > 2:
        merge = ("        const int owner = threadIdx.x / CHANNEL_TILE;\n"
                 "        for (int partition = 1; partition < THREADS / CHANNEL_TILE; ++partition) {\n"
                 + indent(merge, "    ") + "            __syncthreads();\n        }\n")
    return ("    if (dx || drx || dg) __syncthreads();\n    if (dx || drx) {\n"
            + declare_lane + f"        auto* {partial} = reinterpret_cast<TwoFields*>(storage);\n"
            + merge + "    }\n")


def pair_warp_owners(source, layout, widths, *, packed_atoms, owners=2, attribute_owners=2):
    """Share inputs across warp partitions and reduce their adjoints."""
    tile = "32" if packed_atoms else "CHANNEL_TILE"
    count = "(COMPACT_INPUT ? count : INPUT_COMPONENTS)" if packed_atoms else str(len(layout))
    lanes = f"threadIdx.x % {tile}"
    direction = f"storage[bx.offset + i * {tile} + {lanes}]"
    source = source.replace("const int lane = i * THREADS + threadIdx.x;",
                            f"const int lane = i * {tile} + {lanes};", 2)
    source = source.replace(f"return {count} * THREADS;", f"return INPUT_COMPONENTS * {tile};", 1)
    source = source.replace("DERIVATIVE_ORDER == 3 ? bx[i] : Element(0)",
                            f"DERIVATIVE_ORDER == 3 ? {direction} : Element(0)", 1)
    finish = sum_warp_adjoints(packed_atoms=packed_atoms, owners=owners)
    if packed_atoms:
        source = stage_packed_warp_inputs(source, direction, lanes, finish)
        primary, other = "threadIdx.x < 32", "threadIdx.x + 32"
    else:
        source = stage_warp_input_rows(source, layout, widths, finish)
        primary, other = "threadIdx.x == lane", "lane + CHANNEL_TILE"
    source = source.replace("    if (WRITE_OUTPUT && valid && dg)",
                            f"    if (WRITE_OUTPUT && valid && dg && {primary})", 1)
    if owners > 2:
        store = "                store(dg + c.index(atom, OUTPUT_SIZE, channel), ws.dg[i], slice.parts == 1);"
        reduction = """            {
                Element sum = ws.dg[i];
                #pragma unroll
                for (int owner = 1; owner < THREADS / CHANNEL_TILE; ++owner)
                    sum += storage[ws.dg.offset + i * THREADS + owner * CHANNEL_TILE + lane];
                store(dg + c.index(atom, OUTPUT_SIZE, channel), sum, true);
            }"""
        assert store in source
        source = source.replace(store, reduction, 1)
    else:
        source = source.replace("ws.dg[i], slice.parts == 1);",
                                f"ws.dg[i] + storage[ws.dg.offset + i * THREADS + {other}], true);", 1)
    return compact_owner_attributes(source, attribute_owners) if attribute_owners < owners else source


def stage_packed_warp_inputs(source, direction, lanes, finish):
    source = source.replace("if constexpr (DERIVATIVE_ORDER == 3) bx[i] =",
                            f"if constexpr (DERIVATIVE_ORDER == 3) {direction} =", 1)
    old = "const BandSlice slice = Whole && SHARED_BAND_MASKS ? FULL_BAND[0] : BAND_CUTS[launch.cuts[0] + blockIdx.y];"
    source = source.replace(old, "const BandSlice band = BAND_CUTS[blockIdx.y];\n"
                                 "    const BandSlice slice = PAIRED_BANDS[2 * blockIdx.y + threadIdx.x / 32];", 1)
    source = source.replace(" * (THREADS / CHANNEL_TILE) + int(threadIdx.x) / CHANNEL_TILE;",
                            f" * (32 / CHANNEL_TILE) + ({lanes}) / CHANNEL_TILE;", 1)
    old = """    #pragma unroll
    for (int i = 0; i < INPUT_COMPONENTS; ++i)
        if (slice.reads(i)) ws.load_input(i, INPUT[i], raw);"""
    if old not in source:
        old = old.replace("slice.reads(i)", "slice.inputs & (1ull << i)")
    load = """    #pragma unroll
    for (int i = 0; i < INPUT_COMPONENTS; ++i) {
        if (threadIdx.x < 32 && band.reads(i)) ws.load_input(i, INPUT[i], raw);
        else ws.dx.write(i, 0, 0);
    }
    __syncthreads();"""
    if "bool reads(int i)" not in source:
        load = load.replace("band.reads(i)", "(band.inputs & (1ull << i))")
    assert old in source
    source = source.replace(old, load, 1)
    guard = "    if ((dx || drx)) __syncthreads();\n"
    begin = source.index(guard)
    source = source[:begin] + finish + source[begin + len(guard):]
    begin += len(finish)
    end = source.index("    if (WRITE_OUTPUT && valid && dg)", begin)
    stores = source[begin:end].replace("if (atom < atoms &&", "if (threadIdx.x < 32 && atom < atoms &&", 1)
    stores = stores.replace("slice.reads", "band.reads").replace("slice.inputs", "band.inputs")
    source = source[:begin] + stores + source[end:]
    return source.replace("THREADS / CHANNEL_TILE", "32 / CHANNEL_TILE")


SHARED_INPUT_PHASE = "    // Shared input phase"
_REGISTER_GROUP = re.compile(r"(void register_group_(\d+)\([^\n]*\n)(.*?\n})", re.S)
_INPUT_READ = re.compile(r"ws\.input\((\d+)\)")


def _load_angular_row(first, width, offset, *, active=None):
    owner = "raw." if active is None else ""
    direction_base = "bx_base" if active is None else "ws.bx.offset"
    present = f"{active} && " if active else ""
    value = f"{owner}x[address]"
    if active:
        value = f"{active} ? {value} : Element(0)"
    return channel_tile_loop(width, f"""const auto address = {owner}atom * INPUT_SIZE + {offset} + channel_begin * {width} + item;
const int destination = ({first} + item % {width}) * THREADS + row + item / {width};
reinterpret_cast<TwoFields*>(storage)[destination] = {{
    {value}, {present}{owner}rx ? {owner}rx[address] : Element(0)}};
storage[{direction_base} + destination] = {present}{owner}bx ? {owner}bx[address] : Element(0);""")


STAGE_INPUT_ROW = """template<int Width, int Offset>
__device__ __forceinline__ void stage_input_row(RawFeatures raw, int first, int bx_base) {
    const int lane = threadIdx.x % CHANNEL_TILE;
    const int row = threadIdx.x - lane;
    const int channel_begin = raw.channel - lane;
""" + indent(_load_angular_row("first", "Width", "Offset"), "    ") + "\n}\n\n"


def shared_input_capacity(components, active_bytes, threads, element_size, shared_per_sm, registers_per_sm):
    """Return input tile sizes for the register limit and one additional resident block."""
    target = registers_per_sm // (256 * threads)
    resident = shared_per_sm // (active_bytes + 1024)
    if target <= resident:
        return 0, 0
    row_bytes = 3 * threads * element_size
    persistent_bytes = active_bytes - components * row_bytes

    def capacity(blocks):
        available = shared_per_sm // blocks - 1024 - persistent_bytes
        return max(0, available // row_bytes)

    return capacity(target), capacity(resident + 1)


def place_shared_inputs(source, layout, widths, scalars, capacity, capacity_limit, *, split_work=False):
    """Keep reused angular rows between steps and refill rows as their slots change."""
    marker = SHARED_INPUT_PHASE + "\n"
    unchanged = source.replace(marker, ""), 0, (), None
    rows = angular_rows(layout, widths)
    if not rows:
        return unchanged
    offsets = {first: offset for first, _, offset, _ in rows}
    owners = {first + c: first for first, width, _, _ in rows for c in range(width)}
    pinned_end = max((owners[c] + widths[owners[c]] for c in scalars), default=0)
    # Implicit scalar factors retain their original offsets in every window.
    pinned = {first for first, _, _, _ in rows if first < pinned_end}
    phases, reads, work = {}, Counter(), {}
    for match in _REGISTER_GROUP.finditer(source):
        group = int(match[2])
        head, *body = match[3].split(marker)
        if split_work:
            work[group] = match[3].count("\n")
        if _INPUT_READ.search(head):
            return unchanged
        for phase, section in enumerate(body):
            used = [owners[int(m[1])] for m in _INPUT_READ.finditer(section)]
            phases[group, phase] = set(used) | pinned
            reads.update(used)
    if not phases:
        return unchanged

    def size(bands):
        return sum(widths[first] for first in bands)

    capacity = max(capacity, max(max(widths.values()), max(map(size, phases.values()))))
    if capacity > capacity_limit:
        return unchanged
    priority = sorted(widths, key=lambda first: (first not in pinned, first if first in pinned else -reads[first], first))
    placements, fills, previous = {}, {}, {}
    group_phases, cold_starts = defaultdict(list), {}
    for key in sorted(phases):
        group_phases[key[0]].append(key)

    def place(live, window):
        nonlocal previous
        positions = {first: slot for first, slot in previous.items() if first in live}
        positions.update((first, first) for first in pinned)
        occupied = 0

        def mask(first, slot):
            return ((1 << widths[first]) - 1) << slot

        for first, slot in positions.items():
            occupied |= mask(first, slot)
        for first in sorted(live - positions.keys(), key=lambda row: (-widths[row], row)):
            slot = next((i for i in range(capacity - widths[first] + 1) if not occupied & mask(first, i)), -1)
            if slot < 0:
                # Repack only when the surviving row positions block a new contiguous row.
                positions, occupied, slot = {}, 0, 0
                for row in priority:
                    if row in live:
                        positions[row] = slot
                        occupied |= mask(row, slot)
                        slot += widths[row]
                break
            positions[first] = slot
            occupied |= mask(first, slot)
        slots = {first + c: slot + c for first, slot in positions.items() for c in range(widths[first])}
        def stage_row(first, slot):
            return f"    stage_input_row<{widths[first]}, {offsets[first]}>(raw, {slot}, ws.bx.offset);\n"

        changed = {first for first, slot in positions.items() if previous.get(first) != slot}
        loads = [stage_row(first, slot) for first, slot in positions.items() if first in changed]
        if loads:
            fills[window[0]] = (("    __syncwarp();\n" if previous else "")
                                + "".join(loads) + "    __syncwarp();\n")
        placements.update((phase, slots) for phase in window)
        for first, slot in previous.items():
            if first not in positions and not occupied & mask(first, slot):
                positions[first] = slot
        if split_work:
            for i, (group, phase) in enumerate(window):
                if phase == 0:
                    cold_starts[group] = "".join(stage_row(first, slot) for first, slot in positions.items()
                                                 if i or first not in changed)
        previous = positions

    def refill_cost(group):
        active, refill = live, 0
        for phase in group_phases[group]:
            needed = phases[phase]
            refill += size(needed - active)
            active = active | needed
            if size(active) > capacity:
                active = needed
        return refill, -size(active), group

    live, window, order = set(), [], []
    pending = set(group_phases)
    while pending:
        group = min(pending, key=refill_cost)
        pending.remove(group)
        order.append(group)
        for phase in group_phases[group]:
            needed = phases[phase]
            if window and size(live | needed) > capacity:
                place(live, window)
                live, window = set(), []
            live.update(needed)
            window.append(phase)
    place(live, window)
    partition = None
    if split_work and len(order) > 1:
        prefix = list(accumulate((work[group] for group in order), initial=0))
        end = len(order)
        cuts = [(0, end)]
        def longest(bounds):
            return max(prefix[b] - prefix[a] for a, b in zip(bounds, bounds[1:]))
        split = min(range(1, end), key=lambda i: longest((0, i, end)))
        cuts.append((0, split, end))
        if end > 2:
            cuts.append(min(((0, a, b, end) for a in range(1, end - 1) for b in range(a + 1, end)),
                            key=longest))
        partition = cuts, tuple(map(longest, cuts)), {i: cold_starts[order[i]]
                                                     for plan in cuts for i in plan[1:-1]}

    def load_group(match):
        group = int(match[2])
        head, *body = match[3].split(marker)
        sections = [head]
        for phase, section in enumerate(body):
            key = group, phase
            slots = placements[key]
            sections.append(fills.get(key, ""))
            sections.append(_INPUT_READ.sub(lambda m: f"ws.input({slots[int(m[1])]})", section))
        signature = match[1].replace("Element* output_seeds = nullptr)",
                                     "Element* output_seeds = nullptr, RawFeatures raw = {})")
        return signature + "".join(sections)

    return _REGISTER_GROUP.sub(load_group, source), capacity, order, partition


def shared_group_adjoints(source, capacity):
    """Rank adjoints by reusable updates and the number of groups they span."""
    savings, groups = Counter(), defaultdict(list)
    for match in _REGISTER_GROUP.finditer(source):
        counts = Counter(map(int, re.findall(r"ws\.add_input(?:_product(?:<true>)?)?\((\d+),", match[3])))
        for component, count in counts.items():
            savings[component] += count - 1
            groups[component].append(int(match[2]))
    hot = (i for i in savings if savings[i] and len(groups[i]) > 1)
    return tuple(sorted(hot, key=lambda i: (-savings[i], min(groups[i]) - max(groups[i]), -len(groups[i]), i))[:capacity])


def _whole_adjoint_exchange(source, rows, pitch, *, retired=False, channel_tile=32):
    """Transpose one angular row of completed adjoints through shared memory."""
    # Input planes interleave warps, so all readers must finish before the transpose.
    stores = ["    if (Whole && (dx || drx)) __syncthreads();",
              "    if (Whole && atom < atoms && (dx || drx)) {"]
    tile, count = ("exchange", "channels") if retired else ("tile", "CHANNEL_TILE")
    warp_row = f"(threadIdx.x / CHANNEL_TILE) * CHANNEL_TILE * {pitch};"
    if retired:
        stores.extend((
            "        const auto* completed = reinterpret_cast<const TwoFields*>(storage);",
            "        auto* exchange = reinterpret_cast<TwoFields*>(storage + 2 * INPUT_COMPONENTS * THREADS) +\n"
            f"            {warp_row}",
        ))
    else:
        stores.append(f"        auto* tile = reinterpret_cast<TwoFields*>(storage) + {warp_row}")
    sync = "__syncwarp();" if channel_tile >= 32 else (
        f"__syncwarp({(1 << channel_tile) - 1}u << ((threadIdx.x & 31) - lane));")
    for first, width, offset, channels in rows:
        value = (f"completed[({first} + c) * THREADS + threadIdx.x]" if retired else f"ws.dx.read({first} + c)")
        stage = f"""#pragma unroll
for (int c = 0; c < {width}; ++c)
    {tile}[lane * {width} + c] = {value};"""
        stage = f"""            const int channels = min(CHANNEL_TILE, {channels} - channel_begin);
            if (lane < channels) {{
{indent(stage, '                ')}
            }}""" if retired else indent(stage, "            ")
        store = _coalesced_row_store(width, offset, f"{tile}[item]", count=count)
        stores.append(f"""        {{
{stage}
            {sync}
{store}
            {sync}
        }}""")
    start = source.index("    if (Whole && (dx || drx)) __syncthreads();")
    end = source.index("    if (REVERSE && !Whole &&", start)
    return source[:start] + "\n".join((*stores, "    }", "")) + source[end:]


def stream_window_adjoints(source, layout, widths):
    return _whole_adjoint_exchange(source, angular_rows(layout, widths), max(widths.values()))


def _coalesced_row_store(width, offset, tile, *, count="channels", index="index", scalar=False, exclusive=None):
    address = f"const auto {index} = atom * INPUT_SIZE + {offset} + channel_begin * {width} + item;"
    writes = (f"if (dx) dx[{index}] = value.x;\nif (drx) drx[{index}] = value.y;"
              if exclusive is None else
              f"if (dx) store(dx + {index}, value.x, {exclusive});\n"
              f"if (drx) store(drx + {index}, value.y, {exclusive});")
    body = f"{address}\ndx[{index}] = {tile};" if scalar else f"const auto value = {tile};\n{address}\n{writes}"
    guarded = f"if (item < {count} * {width}) {{\n{indent(body, '    ')}\n}}"
    return indent(channel_tile_loop(width, guarded, component="c"), "            ")


def _coalesced_adjoint_writes(rows, *, streamed=False, scalar=False, exclusive=None):
    stores = []
    count, index = ("count", "j") if scalar else ("active", "address") if streamed else ("channels", "index")
    tile = "gradient_tile" if scalar else "tile"
    for first, width, offset, channels in rows:
        guard = "" if streamed or scalar else f"if constexpr ({first + width} <= input_count) "
        row = _coalesced_row_store(width, offset, f"{tile}[{first} * CHANNEL_TILE + item]",
                                   count=count, index=index, scalar=scalar, exclusive=exclusive)
        stores.append(f"""        {guard}{{
            const int {count} = min(CHANNEL_TILE, {channels} - channel_begin);
{row}
        }}""")
    return "\n".join(stores)


def coalesced_adjoint_stores(layout, widths, *, split=False):
    rows = angular_rows(layout, widths)
    if not rows:
        return ""
    # The input planes have reached their last use. Reuse them to transpose
    # register adjoints into contiguous stores for each irrep.
    stage = []
    for first, width, _, _ in rows:
        stage.append(f"""        if constexpr ({first + width} <= input_count) {{
            #pragma unroll
            for (int c = 0; c < {width}; ++c)
                tile[{first} * CHANNEL_TILE + lane * {width} + c] =
                    (slice.inputs & (1ull << ({first} + c))) ? ws.dx.read({first} + c) : TwoFields{{}};
        }}""")
    whole = "" if split else "Whole && "
    fused_stores = (f"    if ({whole}(dx || drx)) __syncthreads();\n"
                    f"    if ({whole}atom < atoms && (dx || drx)) {{\n"
                    "        auto* tile = reinterpret_cast<TwoFields*>(storage) +\n"
                    "            (threadIdx.x / CHANNEL_TILE) * input_count * CHANNEL_TILE;\n"
                    + "\n".join(stage) + "\n        __syncwarp();\n"
                    + _coalesced_adjoint_writes(rows, exclusive="slice.parts == 1" if split else None)
                    + "\n    }\n")
    return fused_stores


def coalesced_adjoint_loads(layout, widths):
    rows = angular_rows(layout, widths)
    if not rows:
        return ""
    loads = []
    for first, width, offset, channels in rows:
        active = "valid"
        if channels % 32:
            active = f"atom < atoms && item < min(CHANNEL_TILE, {channels} - channel_begin) * {width}"
        loads.append("\n" + indent(_load_angular_row(first, width, offset, active=active), "        ") + "\n")
    return "".join(loads)


def window_calls(calls, lifetimes, partition, *, work=()):
    if lifetimes:
        return retire_input_walk(calls, lifetimes)
    if not partition:
        return "    if (valid) {\n" + "\n".join(calls) + "\n    }\n"
    cuts, _, refills = partition
    starts = sorted({point for plan in cuts for point in plan})
    blocks = [] if work else ["    if (valid) {"]
    # Keep the atom warps on the same stretch of generated instructions.
    target = 4 * sum(work) // max(1, len(work))
    for start, end in zip(starts, starts[1:]):
        active = ["gridDim.z == 1"]
        reload = []
        for count, plan in enumerate(cuts[1:], 2):
            part = bisect_right(plan, start) - 1
            active.append(f"(gridDim.z == {count} && blockIdx.z == {part})")
            if part and start == plan[part]:
                reload.append(f"gridDim.z == {count}")
        blocks.append("        if (" + " || ".join(active) + ") {")
        if reload and refills.get(start):
            check = "valid && (" + " || ".join(reload) + ")" if work else " || ".join(reload)
            blocks.extend(("        if (" + check + ") {",
                           refills[start].rstrip(), "        __syncwarp();", "        }"))
        if work:
            blocks.append("        if (valid) {")
            issued = 0
            for group in range(start, end):
                blocks.append(calls[group])
                issued += work[group]
                if issued >= target and group + 1 < end:
                    blocks.extend(("        }", "        __syncthreads();", "        if (valid) {"))
                    issued = 0
            blocks.extend(("        }", "        __syncthreads();"))
        else:
            blocks.extend(calls[start:end])
        blocks.append("        }")
    if not work:
        blocks.append("    }")
    return "\n".join((*blocks, ""))


def paired_owner_walk(calls, cuts):
    if len(cuts) == 3:
        cut = cuts[1]
        return "\n".join(("    if (valid) {",
                          "        if (lane == threadIdx.x) {", *calls[:cut], "        } else {",
                          *calls[cut:], "        }", "    }", ""))
    code = ["    if (valid) {", "        switch (threadIdx.x / CHANNEL_TILE) {"]
    for owner, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        code.extend((f"        case {owner}:", *calls[begin:end], "            break;"))
    return "\n".join((*code, "        }", "    }", ""))


def stage_warp_input_rows(source, layout, widths, finish):
    source = source.replace("(first + item % Width) * THREADS + row + item / Width",
                            "(first + item % Width) * CHANNEL_TILE + item / Width", 1)
    source = source.replace(" * (THREADS / CHANNEL_TILE) + int(threadIdx.x) / CHANNEL_TILE;", ";", 1)
    stage = ["    if (threadIdx.x == lane && valid) {"]
    for first, width, offset, _ in angular_rows(layout, widths):
        stage.append(f"        stage_input_row<{width}, {offset}>(raw, {first}, ws.bx.offset);")
    stage.extend(("    }", "    __syncthreads();", ""))
    init = "    for (int i = 0; i < INPUT_COMPONENTS; ++i) ws.dx.write(i, 0, 0);\n"
    source = source.replace(init, init + "\n".join(stage), 1)

    store = "    if (Whole && atom < atoms && (dx || drx)) {"
    source = source.replace(store, finish + store.replace("Whole &&", "Whole && threadIdx.x == lane &&"), 1)
    source = source.replace("(n + THREADS / CHANNEL_TILE - 1) / (THREADS / CHANNEL_TILE)", "n", 1)
    return source.replace("(count + THREADS / CHANNEL_TILE - 1) / (THREADS / CHANNEL_TILE)", "count", 1)


def schedule_window_partitions(source, partition):
    """Split one common grid when filling another wave repays partial writes."""
    begin = source.index("    const bool overwrite_band = FULL_BAND_COVERAGE")
    choice = """    const Index jobs = whole_tiles * (BAND_OFFSETS[1] - BAND_OFFSETS[0]);
    const int resident = need_a || need_ra ? resident_ctas[0] : ordinary_resident_ctas;
    const Index whole_waves = (jobs + resident - 1) / resident;
    constexpr Index work[] = {WORK_ESTIMATE};
    const Index whole = whole_waves * work[0];
    Index best = whole;
    int parts = 1;
    // A split must cover the additional gradient writes and shared input refill.
    for (int n = 2; n <= sizeof(work) / sizeof(work[0]); ++n) {
        const Index waves = (n * jobs + resident - 1) / resident;
        const Index cost = waves * work[n - 1];
        if (8 * cost <= 7 * whole && cost < best) {
            best = cost;
            parts = n;
        }
    }
    const bool split_windows = parts > 1;
"""
    choice = choice.replace("WORK_ESTIMATE", ", ".join(map(str, partition[1])))
    source = source[:begin] + choice + source[begin:]
    source = source.replace("overwrite_band = FULL_BAND_COVERAGE", "overwrite_band = !split_windows && FULL_BAND_COVERAGE", 1)
    source = source.replace(
        "contract<<<grid, THREADS, active_shared, execution>>>",
        "contract<<<dim3(grid.x, grid.y, parts), THREADS, active_shared, execution>>>",
        1,
    )
    start = source.index(" void contract(")
    stop = source.index("\n}\n", start)
    cohort = ("    int window = 0;\n"
              "    if constexpr (!STATIC_SCOPE)\n"
              "        while (blockIdx.z >= launch.ends[window]) ++window;")
    body = source[start:stop].replace(cohort, "    constexpr int window = 0;", 1)
    body = body.replace("slice.parts == 1", "gridDim.z == 1")
    body = body.replace("dx[index] = value.x;", "store(dx + index, value.x, gridDim.z == 1);")
    body = body.replace("drx[index] = value.y;", "store(drx + index, value.y, gridDim.z == 1);")
    return source[:start] + body + source[stop:]


def outline_dense_parameter_gradients(source):
    """Keep rare dense parameter gradients out of the one-hot instruction stream."""
    start = source.index("template<bool UnitAttribute = false>\n__device__ __forceinline__ void parameter_gradients(")
    loop = source.index("    #pragma unroll", start)
    end = source.index("\n}\n", loop) + 3
    dense_signature = """__device__ __noinline__ void dense_parameter_gradients(
    Plane da, Plane dra, Parameters params, Index atom, Index weight, Jet weight_adjoint, bool enabled
) {
"""
    dense = source[loop:end].replace("ws.da[", "da[").replace("ws.dra[", "dra[")
    call = "    dense_parameter_gradients(ws.da, ws.dra, params, atom, weight, weight_adjoint, enabled);\n}\n"
    return source[:start] + dense_signature + dense + "\n" + source[start:loop] + call + source[end:]


def outline_dense_weight_mix(source):
    """Keep the general attribute loop outside the hot per-root traversal."""
    begin = source.index("template<bool UnitAttribute = false>\n__device__ __forceinline__ Jet mix_weights")
    body = source.index("    Jet mixed{};\n", begin)
    end = source.index("\nstruct RootMix", body)
    dense_mix = "__device__ __noinline__ Jet mix_dense_weights(Parameters params, Index atom, Index weight) {\n"
    return (source[:begin] + dense_mix + source[body:end].rstrip() + "\n\n"
            + source[begin:body] + "    return mix_dense_weights(params, atom, weight);\n}\n" + source[end:])


GROUP_WEIGHT_MIX = r"""
struct RootWeight { Index offset; int width; };
template<int Count> struct RootWeights { RootWeight rows[Count]; };
template<int Count> struct RootWeightGroup { Jet values[Count]; };

template<int Count>
__device__ __forceinline__ RootWeightGroup<Count> mix_dense_group(
    Parameters params, Index atom, int channel, RootWeights<Count> roots
) {
    RootWeightGroup<Count> result{};

    #pragma unroll 1
    for (int e = 0; e < NUM_ELEMENTS; ++e) {
        const auto attr = read_parameter(params.a, params.ra, params.ba, atom * NUM_ELEMENTS + e);
        if (attr.value != 0 || attr.r != 0 || attr.b != 0) {
            #pragma unroll
            for (int root = 0; root < Count; ++root) {
                const auto row = roots.rows[root];
                if (channel < row.width) {
                    const Index index = e * Index(WEIGHT_SIZE) + row.offset + channel;
                    const auto weight = read_parameter(params.w, params.rw, params.bw, index);
                    result.values[root] = result.values[root] + product(weight, attr);
                }
            }
        }
    }
    return result;
}

template<bool UnitAttribute>
__device__ __forceinline__ Jet mix_active_weight(Parameters params, Index weight) {
    const Index index = params.active_element * Index(WEIGHT_SIZE) + weight;
    const auto value = read_parameter(params.w, params.rw, params.bw, index);
    if constexpr (UnitAttribute) return value;
    return scale(value, params.active_value);
}

"""


def emit_group_weight_mix(source):
    """Share one attribute row across all roots in each emitted group."""
    begin = source.index("template<bool UnitAttribute = false>\n__device__ __forceinline__ Jet mix_weights")
    body = source.index("    if (UnitAttribute || params.active_element", begin)
    end = source.index("\nstruct RootMix", body)
    dispatch = """    if (UnitAttribute || params.active_element >= 0)
        return mix_active_weight<UnitAttribute>(params, weight);
    return mix_dense_weights(params, atom, weight);
}
"""
    return source[:begin] + GROUP_WEIGHT_MIX + source[begin:body] + dispatch + source[end:]


def stage_group_inputs(source, input_words, wide_masks, l2_bytes, *, coalesce_complete=False):
    """Coalesce complete input windows."""
    if l2_bytes and "constexpr bool FULL_BAND_COVERAGE = true;" in source:
        load_guard = r"    if (?:constexpr )?\(Whole\) \{\n(?=        const int row = threadIdx.x - lane;)"
        full = "slice.inputs == FULL_BAND[0].inputs"
        if wide_masks:
            full = " && ".join(f"slice.inputs[{word}] == FULL_BAND[0].inputs[{word}]"
                               for word in range(input_words))
        sizing = ""
        guard = full
        if not coalesce_complete:
            sizing = (f"    constexpr Index l2_bytes = {l2_bytes};\n"
                      "    const int input_fields = 1 + int(rx != nullptr) + int(bx != nullptr);\n"
                      "    const Index input_bytes = Index(atoms) * INPUT_SIZE * sizeof(Element) * input_fields;\n")
            guard = f"input_bytes > l2_bytes && {full}"
        prelude = (
            sizing + f"    const bool coalesced = Whole || ({guard});\n"
            "    if (coalesced) {\n"
        )
        source = re.sub(load_guard, prelude, source, count=1)

    return source



def order_projected_windows(source, cache_bytes):
    """Schedule adjacent windows within a bounded atom slab on the same grid."""
    source = source.replace("    bool channel_first;", "    bool channel_first;\n    int atom_slab;", 1)
    slice_line = ("    const BandSlice slice = Whole && SHARED_BAND_MASKS ? FULL_BAND[0]"
                  " : BAND_CUTS[launch.cuts[0] + tile];\n")
    source = source.replace(slice_line, "", 1)
    select = """    constexpr int atom_rows = THREADS / CHANNEL_TILE;
    int tile = channel_first ? blockIdx.x % channel_tiles : blockIdx.y;
    BatchIndex atom_tile = channel_first ? blockIdx.x / channel_tiles : blockIdx.x;
    if (launch.atom_slab) {
        const Index slab_size = Index(launch.atom_slab) * launch.channel_tiles;
        const Index linear = Index(blockIdx.y) * gridDim.x + blockIdx.x;
        const Index first = linear / slab_size * launch.atom_slab;
        const Index within = linear % slab_size;
        const int extent = min(Index(launch.atom_slab), (atoms + atom_rows - 1) / atom_rows - first);
        tile = within / extent;
        atom_tile = first + within % extent;
    }
"""
    point = "    const int tile = channel_first ? blockIdx.x % channel_tiles : blockIdx.y;\n"
    source = source.replace(point, select + slice_line, 1)
    source = source.replace(
        "BatchIndex(channel_first ? blockIdx.x / channel_tiles : blockIdx.x) * (THREADS / CHANNEL_TILE)",
        "atom_tile * atom_rows", 1,
    )
    sizing = f"""            // Leave L2 room for projected weights and other live tensors.
            constexpr Index cache_budget = {cache_bytes // 2};
            const int fields = 1 + int(r_x != nullptr) + int(b_x != nullptr) +
                int(dxp != nullptr) + int(drxp != nullptr);
            const Index tile_bytes = Index(INPUT_SIZE) * (THREADS / CHANNEL_TILE) * sizeof(Element) * fields;
            const Index slab_tiles = cache_budget / tile_bytes;
"""
    point = "            std::array<CohortLaunch, COHORT_COUNT> launches{};"
    source = source.replace(point, sizing + point, 1)
    point = "                batch.channel_first = slices == 1 && jobs >= resident;"
    return source.replace(point, point + """
                batch.atom_slab = slices > 1 && slab_tiles >= (resident + 7) / 8 &&
                    tiles - slab_tiles >= (slab_tiles + 1) / 2 ? slab_tiles : 0;""", 1)


def pack_projected_weights(source, element_size):
    """Store projected values and directions in one aligned vector per weight."""
    source = source.replace(
        "        projected[index] = value;\n"
        "        if (rw) projected[BASIS_WEIGHT_SIZE + index] = direction;\n"
        "        if (bw) projected[2 * BASIS_WEIGHT_SIZE + index] = second;",
        "        reinterpret_cast<FourFields*>(projected)[index] = {value, direction, second, 0};")
    source = source.replace("at::empty({3 * BASIS_WEIGHT_SIZE}, x.options())",
                            "at::empty({4 * BASIS_WEIGHT_SIZE}, x.options())")
    source = source.replace("(3 + need_w + need_rw) * bytes_per_weight",
                            "(4 + need_w + need_rw) * bytes_per_weight")
    source = source.replace(
        "            if (used_rw) used_rw = buffer + BASIS_WEIGHT_SIZE;\n"
        "            if (used_bw) used_bw = buffer + 2 * BASIS_WEIGHT_SIZE;\n", "")
    source = source.replace("read_parameter(params.w, params.rw, params.bw, ",
                            "read_projected_weight(params.w, ")
    loader = """__device__ __forceinline__ Jet read_projected_weight(const Element* weights, Index index) {
    const auto value = $load(reinterpret_cast<const FourFields*>(weights) + index);
    return {value.x, value.y, value.z, 0};
}

"""
    loader = Template(loader).substitute(load="__ldg" if element_size == 4 else "load_packed")
    return source.replace("__device__ __forceinline__ void weight_reduction(",
                          loader + "__device__ __forceinline__ void weight_reduction(", 1)


def pack_direct_weight_rows(source, element_size):
    """Pack regular weight rows and write their gradients to the original storage."""
    source = pack_projected_weights(source, element_size)
    begin = source.index("__global__ void project_weights(")
    end = source.index("__global__ void unproject_gradients(", begin)
    source = source[:begin] + """__global__ void project_weights(
    const Element* weights, const Element* rw, const Element* bw, Element* projected, Element* dw, Element* drw
) {
    for (Index index = Index(blockIdx.x) * blockDim.x + threadIdx.x; index < BASIS_WEIGHT_SIZE;
         index += Index(gridDim.x) * blockDim.x) {
        reinterpret_cast<FourFields*>(projected)[index] = {
            weights[index], rw ? rw[index] : Element(0), bw ? bw[index] : Element(0), 0};
        if (dw) dw[index] = 0;
        if (drw) drw[index] = 0;
    }
}

""" + source[end:]
    source = source.replace("at::Tensor projected, projected_dw, projected_drw;", "at::Tensor projected;", 1)
    source = source.replace("        if constexpr (HAS_PROJECTION) {", "        {", 1)
    source = source.replace("at::Tensor() : dx, dw, da,", "at::Tensor() : dx, n ? at::Tensor() : dw, da,", 1)
    source = source.replace("                     drw, dra},", "                     n ? at::Tensor() : drw, dra},", 1)
    source = source.replace("            if (need_w) projected_dw = at::empty({BASIS_WEIGHT_SIZE}, x.options());\n", "", 1)
    source = source.replace("            if (need_rw) projected_drw = at::empty({BASIS_WEIGHT_SIZE}, x.options());\n", "", 1)
    source = source.replace("            used_dw = out(projected_dw);\n            used_drw = out(projected_drw);\n", "", 1)
    source = source.replace("used_w, used_rw, used_bw, buffer, used_dw, used_drw, 1);",
                            "used_w, used_rw, used_bw, buffer, used_dw, used_drw);", 1)
    return source


def use_contiguous_weight_rows(source, *, one_shard=True):
    """Broadcast a contiguous basis projection across channel lanes."""
    for prefix in ("BASIS", "TRANSPOSE"):
        for kind, suffix in (("int", "OFFSETS"), ("int", "MEMBERS"), ("Element", "COEFFICIENTS")):
            declaration = f"{kind} {prefix}_{suffix}[]"
            source = source.replace(f"__device__ const {declaration}", f"__constant__ {declaration}", 1)
    source = source.replace("if (channel < BASIS_CHANNELS[basis]) {", "{", 1)
    source = source.replace("                if (channel >= ORIGINAL_CHANNELS[path]) continue;\n", "", 1)
    source = source.replace("        if (channel >= ORIGINAL_CHANNELS[path]) continue;\n", "", 1)
    source = source.replace("ORIGINAL_OFFSETS[path]", "Index(path) * CHANNELS")
    return source.replace("shard < gradient_shards", "shard < 1") if one_shard else source


def use_regular_weight_projection(source, *, first_reverse=False):
    """Use contiguous projection rows and broadcast their immutable coefficients."""
    end = source.index("struct Cohort {", source.index("__global__ void project_weights("))
    projection = use_contiguous_weight_rows(source[:end], one_shard=not first_reverse)
    launch = source[end:]
    blocks = 1024
    if first_reverse:
        # Only the primal weights and their adjoints exist at first order.
        project = projection.index("{", projection.index("__global__ void project_weights(")) + 1
        projection = projection[:project] + "\n    rw = bw = nullptr;\n    basis_trw = nullptr;" + projection[project:]
        fold = projection.index("{", projection.index("__global__ void unproject_gradients(")) + 1
        projection = projection[:fold] + "\n    basis_trw = nullptr;\n    trw = nullptr;" + projection[fold:]
        launch = launch.replace("at::empty({3 * BASIS_WEIGHT_SIZE}", "at::empty({BASIS_WEIGHT_SIZE}", 1)
        blocks = 65535
    else:
        projection = projection.replace("int gradient_shards", "int")
    source = projection + launch
    for count in ("BASIS_WEIGHT_SIZE", "ORIGINAL_GRID_SIZE"):
        source = source.replace(f"(1024, ({count} + 255) / 256), 256, 0, stream>>>",
                                f"({blocks}, ({count} + 127) / 128), 128, 0, stream>>>", 1)
    return source


def overwrite_projected_weight_gradients(source):
    "Remove zeroing when transpose projection covers the original weight rows."
    return (source
            .replace("    const bool joint_weights = need_w && need_rw;",
                     "    const bool overwrite_weights = HAS_PROJECTION && n && COHORT_COUNT;\n"
                     "    const bool joint_weights = need_w && need_rw;", 1)
            .replace("gradient(need_w, w, joint_weights)", "gradient(need_w, w, joint_weights || overwrite_weights)", 1)
            .replace("gradient(need_rw, w, joint_weights)", "gradient(need_rw, w, joint_weights || overwrite_weights)", 1)
            .replace("if (joint_weights) at::_foreach_zero_", "if (joint_weights && !overwrite_weights) at::_foreach_zero_", 1))


def coalesce_band_inputs(source, layout, widths):
    """Move strided angular input loads into the existing shared tile."""
    loads = coalesced_adjoint_loads(layout, widths)
    if loads:
        load = """    #pragma unroll
    for (int i = 0; i < INPUT_COMPONENTS; ++i)
        if (slice.inputs & (1ull << i)) ws.load_input(i, INPUT[i], raw);"""
        source = source.replace(load, "    if (Whole) {\n        const int row = threadIdx.x - lane;\n"
                                + loads + """
        #pragma unroll
        for (int i = 0; i < INPUT_COMPONENTS; ++i) ws.dx.write(i, 0, 0);
        __syncwarp();
    } else {
""" + indent(load, "    ") + "\n    }", 1)
    return source


def stage_uniform_projected_bands(source, layout, widths):
    """Coalesce the projected windows and order full grids by channel tile."""
    source = coalesce_band_inputs(source, layout, widths)
    # Avoid a second partial grid once whole windows expose a useful fraction of the resident slots.
    source = source.replace("int count, slices, channel_tiles, shared, resident;",
                            "int count, slices, channel_tiles, shared, resident;\n    bool channel_first;", 1)
    selection = "const BandSlice slice = Whole && SHARED_BAND_MASKS ? FULL_BAND[0]"
    geometry = """const bool channel_first = Whole && launch.channel_first;
    constexpr int channel_tiles = (CHANNELS + CHANNEL_TILE - 1) / CHANNEL_TILE;
    const int tile = channel_first ? blockIdx.x % channel_tiles : blockIdx.y;
    """
    source = source.replace(selection, geometry + selection, 1)
    source = source.replace("BAND_CUTS[launch.cuts[0] + blockIdx.y]", "BAND_CUTS[launch.cuts[0] + tile]", 1)
    source = source.replace("Whole && SHARED_BAND_MASKS ? int(blockIdx.y) : slice.tile",
                            "Whole && SHARED_BAND_MASKS ? tile : slice.tile", 1)
    source = source.replace("BatchIndex(blockIdx.x) * (THREADS / CHANNEL_TILE)",
                            "BatchIndex(channel_first ? blockIdx.x / channel_tiles : blockIdx.x) * (THREADS / CHANNEL_TILE)", 1)
    source = source.replace("batch.cuts[position] = BAND_OFFSETS[slices - 1];",
                            "batch.cuts[position] = BAND_OFFSETS[slices - 1];\n"
                            "                batch.channel_first = slices == 1 && jobs >= resident;", 1)
    return outline_dense_weight_mix(source)


def input_adjoint_lifetimes(groups, layout, widths):
    """Find a fixed group order and the first and last input use in that order."""
    rows = angular_rows(layout, widths)
    if not groups or not rows or 2 * max(row[1] for row in rows) > len(layout):
        return None
    uses = Counter(component for group in groups.values() for component in group)
    if set(uses) != set(range(len(layout))):
        return None

    def schedule(start):
        pending, remaining, live = set(groups), uses.copy(), set()
        peak = area = 0
        order = []
        while pending:
            def rank(group):
                incoming = live | groups[group]
                done = {component for component in groups[group] if remaining[component] == 1}
                return max(peak, len(incoming)), len(incoming - done), len(incoming), group
            group = start if not order else min(pending, key=rank)
            incoming = live | groups[group]
            peak = max(peak, len(incoming))
            area += len(incoming)
            remaining.subtract(groups[group])
            live = {component for component in incoming if remaining[component]}
            pending.remove(group)
            order.append(group)
        return peak, area, order

    _, _, order = min(schedule(start) for start in groups)
    first, last = {}, {}
    for group in order:
        for component in groups[group]:
            first.setdefault(component, group)
            last[component] = group
    start, finish = defaultdict(list), defaultdict(list)
    for component in sorted(first):
        start[first[component]].append(component)
        finish[last[component]].append(component)
    return order, start, finish


def retire_input_walk(calls, lifetimes):
    """Return completed adjoints to the corresponding input plane."""
    order, start, finish = lifetimes
    code = ["    if (valid) {"]
    for group in order:
        code.extend(f"        if ((slice.inputs & (1ull << {c}))) ws.dx.write({c}, 0, 0);"
                    for c in start[group])
        code.append(calls[group])
        code.extend(f"        if ((slice.inputs & (1ull << {c})))"
                    f" reinterpret_cast<TwoFields*>(storage)[{c} * THREADS + threadIdx.x] = ws.dx.read({c});"
                    for c in finish[group])
    return "\n".join((*code, "    }", ""))


def shared_adjoint_slots(groups, lifetimes, threads, element_size, total, limit, shared_per_sm, register_file):
    """Place frequently reused long-lived adjoints in unused resident shared capacity."""
    resident = min(shared_per_sm // (total + 1024), register_file // (256 * threads))
    if not resident:
        return ()
    plane_bytes = 2 * element_size * threads
    capacity = (min(limit, shared_per_sm // resident - 1024) - total) // plane_bytes
    order, first, last = lifetimes
    positions = {group: i for i, group in enumerate(order)}
    starts = {component: positions[group] for group, values in first.items() for component in values}
    ends = {component: positions[group] for group, values in last.items() for component in values}
    uses = Counter(component for group in groups.values() for component in group)
    return tuple(sorted(uses, key=lambda i: (-uses[i], starts[i] - ends[i], i))[:max(0, capacity)])


def stage_shared_input_adjoints(source, selected, components, base, *, primal=False):
    """Use shared storage for selected Jet planes and keep attribute planes at the end."""
    slots = {component: slot for slot, component in enumerate(selected)}
    mapping = ", ".join(str(slots.get(i, -1)) for i in range(components))
    state = "PRIMAL" if primal else "ADJOINT"
    flag = "SharedPrimal" if primal else "SharedAdjoints"
    point = "template<int Fields>\nstruct InputPlane {"
    begin = source.index(point)
    end = source.index("\nstruct Jet {", begin)
    plane = source[begin:end].replace("template<int Fields>", f"template<int Fields, bool {flag} = false>")
    access = f"""        if constexpr ({flag}) {{
            const int slot = SHARED_{state}_SLOT[i];
            if (slot >= 0) {{
                auto* values = reinterpret_cast<TwoFields*>(storage + SHARED_{state}_BASE);
                const int destination = slot * THREADS + threadIdx.x;
                $op
            }}
        }}
"""
    read = "    __device__ __forceinline__ TwoFields read(int i) const {\n"
    write = "    __device__ __forceinline__ void write(int i, Element value, Element direction) const {\n"
    plane = plane.replace(read, read + access.replace("$op", "return values[destination];"), 1)
    plane = plane.replace(write, write + access.replace("$op", "values[destination] = {value, direction};\n                return;"), 1)
    declaration = (f"__device__ constexpr int SHARED_{state}_SLOT[] = {{{mapping}}};\n"
                   f"constexpr int SHARED_{state}_BASE = {base};\n"
                   f"constexpr int SHARED_{state}_ELEMENTS = {len(selected)} * 2 * THREADS;\n\n")
    source = source[:begin] + declaration + plane + source[end:]
    if primal:
        source = source.replace("InputPlane<RAW_INPUT_FIELDS> x;", "InputPlane<RAW_INPUT_FIELDS, true> x;", 1)
        return source.replace("da{0, nullptr}", "da{SHARED_PRIMAL_ELEMENTS, nullptr}", 1)
    source = source.replace("    InputPlane<RAW_ADJOINT_FIELDS> dx;", "    InputPlane<RAW_ADJOINT_FIELDS, true> dx;", 1)
    return source.replace("da{dg.offset + WRITE_OUTPUT * OUTPUT_COMPONENTS * THREADS, local}",
                          "da{dg.offset + WRITE_OUTPUT * OUTPUT_COMPONENTS * THREADS + SHARED_ADJOINT_ELEMENTS, local}", 1)


def stage_private_primals(source, components, capacity):
    """Move long-lived, infrequently read primal Jets into spare shared slots."""
    register_walk = _REGISTER_GROUP.search(source)[3]
    reads = {i: [] for i in range(components)}
    for position, match in enumerate(_INPUT_READ.finditer(register_walk)):
        reads[int(match[1])].append(position)
    used = [i for i, positions in reads.items() if positions]
    slots = sorted(used, key=lambda i: (len(reads[i]), reads[i][0] - reads[i][-1]))[:capacity]
    if not slots:
        return source, False
    source = stage_shared_input_adjoints(source, slots, components, 0, primal=True)
    shared = f"{2 * len(slots)} * THREADS * sizeof(Element)"
    source = re.sub(r"(constexpr int SHARED_BYTES = \d+);", rf"\1 + {shared};", source, count=1)
    start = source.index("static constexpr Cohort COHORTS[]")
    end = source.index("};", start)
    cohort = re.sub(r"(\{0, \d+, \d+, \d+, )\d+(, \d+, \d+\},)",
                    r"\g<1>SHARED_BYTES\2", source[start:end], count=1)
    return source[:start] + cohort + source[end:], True


def write_retired_input_adjoints(source, layout, widths, channel_tile):
    """Transpose one completed angular row at a time through expired direction slots."""
    rows = angular_rows(layout, widths)
    pitch = max(row[1] for row in rows)
    source = _whole_adjoint_exchange(source, rows, pitch, retired=True, channel_tile=channel_tile)
    first = source.index("    if (Whole && (dx || drx)) __syncthreads();")
    end = source.index("    if (WRITE_OUTPUT && valid && dg)", first)
    source = source[:first] + source[first:end].replace(
        "const auto grad = ws.dx.read(i);",
        "const auto grad = reinterpret_cast<TwoFields*>(storage)[i * THREADS + threadIdx.x];"
    ) + source[end:]
    source = source.replace("        if constexpr (REVERSE) dx.write(i, 0, 0);\n", "", 1)
    source = source.replace("        #pragma unroll\n        for (int i = 0; i < INPUT_COMPONENTS; ++i) ws.dx.write(i, 0, 0);\n",
                            "", 1)
    return source


def _coalescing_reduces_sectors(rows):
    elements = sum(width * channels for _, width, _, channels in rows)
    strided = sum(width * channels * min(width, 8) for _, width, _, channels in rows)
    return bool(rows) and strided >= 4 * elements


def coalesced_streaming_fits(layout, widths):
    return _coalescing_reduces_sectors(angular_rows(layout, widths))


_FINISH_INPUT_CALL = re.compile(r"ws\.finish_input\((\d+), Component\{[^}]+\}, raw\);")


def _replace_finish_input(source, implementation, rows, *, complete=False, arguments=""):
    positions = {first + i: (first, i) for first, width, _, _ in rows for i in range(width)}
    if complete and (not positions or {int(m[1]) for m in _FINISH_INPUT_CALL.finditer(source)} != positions.keys()):
        return None
    begin = source.index("    __device__ __forceinline__ void finish_input(")
    end = source.index("\n    __device__", begin + 1)
    method = source[begin:end]
    source = source[:begin] + implementation + method[len(method.rstrip()):] + source[end:]

    def stage_store(match):
        first, component = positions[int(match[1])]
        return f"{match[0][:-2]}, {arguments}{first}, {component});"

    return _FINISH_INPUT_CALL.sub(stage_store, source)


def stage_streamed_adjoint_writeback(source, layout, widths, bounds, minimum_blocks):
    """Save completed adjoints in shared memory, then write each irrep contiguously."""
    rows = angular_rows(layout, widths)
    staged = _replace_finish_input(source, """    __device__ __forceinline__ void finish_input(int i, Component c, RawFeatures raw,
                                                   int first, int component) const {
        if ((raw.dx || raw.drx) && raw.channel < c.channels) {
            const int lane = threadIdx.x % CHANNEL_TILE;
            auto* tile = reinterpret_cast<TwoFields*>(storage)
                + (threadIdx.x / CHANNEL_TILE) * INPUT_COMPONENTS * CHANNEL_TILE;
            tile[first * CHANNEL_TILE + lane * c.stride + component] = dx.read(i);
        }
    }""", rows, complete=True)
    if staged is None:
        return source
    source = staged
    if minimum_blocks:
        source = source.replace(f"__global__ {bounds} void contract(",
                                f"__global__ __launch_bounds__(THREADS, {minimum_blocks}) void contract(", 1)
    source = source.replace("constexpr int SHARED_BYTES = 0;",
                            "constexpr int SHARED_BYTES = 2 * THREADS * INPUT_COMPONENTS * sizeof(Element);", 1)
    begin = source.index("static constexpr Cohort COHORTS[]")
    end = source.index("};", begin)
    cohort = re.sub(r"(\{0, \d+, \d+, \d+, )0(, 0, \d+\},)", r"\g<1>SHARED_BYTES\2",
                    source[begin:end], count=1)
    source = source[:begin] + cohort + source[end:]
    flush = """    if (atom < atoms && (dx || drx)) {
        __syncwarp();
        const auto* tile = reinterpret_cast<const TwoFields*>(storage)
            + (threadIdx.x / CHANNEL_TILE) * INPUT_COMPONENTS * CHANNEL_TILE;
"""
    flush += _coalesced_adjoint_writes(rows, streamed=True) + "\n    }\n"
    guard = "    if (REVERSE && !STREAM_GRADIENTS && valid && (dx"
    return source.replace(guard, flush + guard, 1)


def stage_short_adjoint_writeback(source, bounds, minimum_blocks, layout, widths):
    rows = angular_rows(layout, widths)
    if not _coalescing_reduces_sectors(rows):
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
    source = _replace_finish_input(source, """    __device__ __forceinline__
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
    stores = _coalesced_adjoint_writes(rows, scalar=True)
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


def specialize_band_schedule(source, bounds, layout, widths, minimum_ctas,
                             *, projected=False, regular_weights=False, always_clear=False, whole_bands=False,
                             specialize_whole=False, channel_tile=32):
    """Use the shared contraction body for whole bands and for subdivided grids."""
    start = source.index(f"__global__ {bounds} void contract(")
    begin = source.index(") {\n", start) + 4
    if specialize_whole:
        # Complete bands visit every group. Let the compiler eliminate the
        # traversal masks and the partial-tile epilogue from that instantiation.
        source = source[:start] + "template<bool Whole>\n" + source[start:]
    else:
        whole = "constexpr bool Whole = true;" if whole_bands else "const bool Whole = launch.cuts[0] == BAND_OFFSETS[0];"
        source = source[:begin] + f"    {whole}\n" + source[begin:]
    source = source.replace("const BandSlice slice = BAND_CUTS[launch.cuts[0] + blockIdx.y];",
                            "const BandSlice slice = Whole && SHARED_BAND_MASKS ? FULL_BAND[0]"
                            " : BAND_CUTS[launch.cuts[0] + blockIdx.y];", 1)
    source = source.replace("const int channel_begin = slice.tile * CHANNEL_TILE;",
                            "const int channel_begin = (Whole && SHARED_BAND_MASKS ? int(blockIdx.y)"
                            " : slice.tile) * CHANNEL_TILE;", 1)
    source = source.replace("const int input_count = STATIC_SCOPE ? INPUT_COMPONENTS : launch.input_sizes[window];",
                            "constexpr int input_count = INPUT_COMPONENTS;", 1)

    begin = source.index("                contract<<<dim3(tiles, launch.channel_tiles, launch.slices)")
    end = source.index(");", begin) + 2
    dispatch = source[begin:end].replace("launch.shared", "active_shared")
    geometry = ""
    if specialize_whole:
        geometry = ("                const auto kernel = launch.cuts[0] == BAND_OFFSETS[0] "
                    "? contract<true> : contract<false>;\n")
        dispatch = dispatch.replace("contract<<<", "kernel<<<", 1)
    elif projected:
        geometry = """                const dim3 grid = launch.channel_first
                    ? dim3(launch.channel_tiles * tiles, 1, launch.slices)
                    : dim3(tiles, launch.channel_tiles, launch.slices);
"""
        dispatch = dispatch.replace("dim3(tiles, launch.channel_tiles, launch.slices)", "grid", 1)
    launch_code = f"""                const int active_shared = launch.shared - (!need_a && !need_ra
                    ? 2 * NUM_ELEMENTS * THREADS * sizeof(Element) : 0);
{geometry}{dispatch}"""
    source = source[:begin] + launch_code + source[end:]
    if specialize_whole:
        source = re.sub(
            r"(?m)^( +C10_CUDA_CHECK\(cudaFuncSetAttribute\()contract(,[^\n]+)$",
            r"\1contract<true>\2\n\1contract<false>\2", source)
        source = source.replace("&ctas, contract, THREADS, COHORTS", "&ctas, contract<false>, THREADS, COHORTS")
    split_stores = channel_tile < 32
    stores = coalesced_adjoint_stores(layout, widths, split=split_stores)
    if stores:
        if split_stores:
            stores = stores.replace("__syncwarp();",
                                    "__syncwarp((0xffffffffu >> (32 - CHANNEL_TILE)) << (threadIdx.x % 32 - lane));")
        guard = "    if (REVERSE && !STREAM_GRADIENTS && valid && (dx"
        if split_stores:
            begin = source.index(guard)
            end = source.index("    if (WRITE_OUTPUT && valid && dg)", begin)
            source = source[:begin] + stores + source[end:]
        else:
            source = source.replace(guard, stores + guard.replace("REVERSE &&", "REVERSE && !Whole &&"), 1)
    overwrite_weights = ""
    weight_gradients = "dw", "drw"
    if regular_weights:
        # The projection transpose overwrites every original weight slot.
        overwrite_weights = "    const bool overwrite_weights = HAS_PROJECTION && n && COHORT_COUNT;\n"
        weight_gradients = tuple(f"overwrite_weights ? at::Tensor() : {gradient}" for gradient in weight_gradients)
    dw, drw = weight_gradients
    band_clear = "    const bool overwrite_band = false;\n"
    if not always_clear:
        threshold = minimum_ctas.replace("resident", "resident_ctas[0]")
        band_clear = f"""    const Index whole_tiles = (n + THREADS / CHANNEL_TILE - 1) / (THREADS / CHANNEL_TILE);
    const bool overwrite_band = FULL_BAND_COVERAGE && n &&
        whole_tiles * (BAND_OFFSETS[1] - BAND_OFFSETS[0]) >= {threshold};
"""
    clear = f"""{band_clear}{overwrite_weights}    clear_gradients({{overwrite_band ? at::Tensor() : dx, {dw}, da,
                     overwrite_band ? at::Tensor() : dg, overwrite_band ? at::Tensor() : drx,
                     {drw}, dra}}, at::cuda::getCurrentCUDAStream());"""
    source = source.replace("    clear_gradients({dx, dw, da, dg, drx, drw, dra}, at::cuda::getCurrentCUDAStream());",
                            clear, 1)
    if projected:
        source = stage_uniform_projected_bands(source, layout, widths)
    return use_regular_weight_projection(source) if regular_weights else source


WALK = """    for (int item = slice.begin; item < slice.end; ++item) {
        const int group = BAND_GROUPS[item];
        apply_group(group, params, atom, channel, valid && channel < LIMITS[group], jets, input_count,
                    pair_values, pair_partial);
    }
"""

LOAD_INPUTS = """    for (unsigned inputs = slice.inputs; inputs; inputs &= inputs - 1) {
        const int i = __ffs(inputs) - 1;
        ws.load_input(i, INPUT[i], raw);
    }"""

DIRECT_REGISTER_DISPATCH = """    run_register_group(index, params, atom, channel, valid, jets, input_count, pairs, pair_partial);
"""

REGISTER_DISPATCH = """    if (params.active_element >= 0 && params.active_value == Element(1))
        run_register_group<true>(index, params, atom, channel, valid, jets, input_count, pairs, pair_partial);
    else
        run_register_group(index, params, atom, channel, valid, jets, input_count, pairs, pair_partial);
"""


SELECT_CUTS = """                int slices = 1;
                while (slices < BAND_LEVELS &&
                       tiles * (BAND_OFFSETS[slices] - BAND_OFFSETS[slices - 1]) < $minimum_ctas)
                    ++slices;
"""

COHORT_CUTS = """                batch.cuts[position] = BAND_OFFSETS[slices - 1];
                batch.channel_tiles = BAND_OFFSETS[slices] - BAND_OFFSETS[slices - 1];
                batch.slices = 1;
"""

_CLEAR_GRADIENTS = Template(r"""
struct ZeroRange { Element* ptr; Index count; int blocks; };
struct ZeroRanges { ZeroRange values[7]; };

__global__ void clear_gradients(const __grid_constant__ ZeroRanges ranges) {
    int block = blockIdx.x, index = 0;
$clear_input    while (block >= ranges.values[index].blocks) block -= ranges.values[index++].blocks;
    const ZeroRange range = ranges.values[index];
    const Index i = 4 * (Index(block) * blockDim.x + threadIdx.x);
    if (i + 4 <= range.count) reinterpret_cast<float4*>(range.ptr)[i / 4] = make_float4(0, 0, 0, 0);
    else for (Index j = i; j < range.count; ++j) range.ptr[j] = 0;
}

void clear_gradients(const std::array<at::Tensor, 7>& tensors, cudaStream_t stream) {
    ZeroRanges ranges{};
    int total = 0;
    for (int i = 0; i < 7; ++i) {
        const auto& tensor = tensors[i];
        if (!tensor.defined() || !tensor.numel()) continue;
        const int blocks = $input_blocks;
        ranges.values[i] = {tensor.data_ptr<Element>(), tensor.numel(), blocks};
        total += blocks;
    }
    if (total) clear_gradients<<<total, 128, 0, stream>>>(ranges);
}
""")


_VECTOR_BLOCKS = "(tensor.numel() + 511) / 512"
CLEAR_GRADIENTS = _CLEAR_GRADIENTS.substitute(clear_input="", input_blocks=_VECTOR_BLOCKS)


def clear_omitted_input(meta, widths, full_inputs, retained_inputs):
    """Clear the packed input interval not written by the contraction."""
    ranges = []
    for base in full_inputs:
        if base in retained_inputs:
            continue
        offset = meta["input_offsets"][base]
        channels = meta["input_channels"][base]
        width = widths[base]
        if any(meta["input_offsets"][i] != offset + i - base
               or meta["input_channels"][i] != channels or meta["input_strides"][i] != width
               for i in range(base, base + width)):
            return CLEAR_GRADIENTS
        ranges.append((offset, offset + width * channels))
    if not ranges or any(stop != start for (_, stop), (start, _) in zip(ranges, ranges[1:])):
        return CLEAR_GRADIENTS
    start, stop = ranges[0][0], ranges[-1][1]
    # A row has at least one full vector block and each row starts aligned.
    if stop - start < 512 or start % 4 or stop % 4 or meta["input_size"] % 4:
        return CLEAR_GRADIENTS
    clear_input = f"""    if (block < ranges.values[0].blocks) {{
        Element* row = ranges.values[0].ptr + Index(block) * INPUT_SIZE;
        for (int i = {start} + 4 * threadIdx.x; i < {stop}; i += 4 * blockDim.x)
            *reinterpret_cast<float4*>(row + i) = make_float4(0, 0, 0, 0);
        return;
    }}
"""
    return _CLEAR_GRADIENTS.substitute(
        clear_input=clear_input, input_blocks=f"i == 0 ? tensor.size(0) : {_VECTOR_BLOCKS}",
    )


# Keep weight atomics distributed when a compact gradient has many atom tiles.
REPLICA_OFFSET = r"""    if (params.dw)
        params.dw += (blockIdx.x % WEIGHT_REPLICAS) * params.replica_stride;
"""

REDUCE_REPLICAS = r"""__global__ void reduce_weight_replicas(const Element* partial, Element* gradient) {
    constexpr Index entries = NUM_ELEMENTS * Index(WEIGHT_SIZE);
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    Element sum = 0;
    #pragma unroll
    for (int row = 0; row < WEIGHT_REPLICAS; ++row)
        sum += partial[row * entries + i];
    gradient[i] = sum;
}

"""

ALLOCATE_REPLICAS = r"""    const bool replicated_weights = n >= TILE_THRESHOLD && need_w;
    auto replica_dw = replicated_weights ? at::empty({WEIGHT_REPLICAS, dw.numel()}, dw.options()) : dw;
"""

FINALIZE_REPLICAS = r"""        if (replicated_weights)
            reduce_weight_replicas<<<(NUM_ELEMENTS * Index(WEIGHT_SIZE) + 255) / 256, 256, 0, stream>>>(
                used_dw, out(dw));
"""


ATTRIBUTE_SPAN = """struct AttributeSpan {
    int first = -1;
    int last = -1;
    Element value = 0;
};
"""

SCAN_ATTRIBUTE_SPAN = """    AttributeSpan active;
    constexpr unsigned row_mask = 0xffffffffu >> (32 - CHANNEL_TILE);
    const int row_lane = (threadIdx.x % 32) - channel_lane;
    for (int base = 0; base < NUM_ELEMENTS; base += CHANNEL_TILE) {
        const int element = base + channel_lane;
        const Element attr = node < nodes && element < NUM_ELEMENTS
            ? attrs[node * NUM_ELEMENTS + element] : Element(0);
        const unsigned mask = (__ballot_sync(0xffffffffu, attr != Element(0)) >> row_lane) & row_mask;
        if (mask) {
            const int first = __ffs(mask) - 1;
            if (active.first < 0) {
                active.first = base + first;
                active.value = __shfl_sync(row_mask << row_lane, attr, first, CHANNEL_TILE);
            }
            active.last = base + 31 - __clz(mask);
        }
    }
"""


GROUP_SETUP = Template("""
__device__ __noinline__ void group_$index(
    const Element* weights, const Element* rw, const Element* attrs, const Element* ra,
    Element* sw, bool need_attrs, Index node, int channel, unsigned active, bool valid$input_parameter
) {
    constexpr bool WriteX = true, FullOutputs = true, HasAttrs = true, sg = true;
$input_row$workspace""")


def group_kernels(tables, stage, *, pairs=None, forward_throughput=True, share_parameter_roots=False,
                  launched_limits=None, packed_input=False, **forward_options):
    if stage not in ("forward", "backward", "double_backward"):
        raise ValueError(f"Unsupported CG stage {stage!r}")
    forward = stage == "forward"
    emit = _forward_body if forward else _reverse_derivative_tree
    options = (dict(forward_options, prefetch_weights=forward_throughput) if forward else
               dict(second=stage == "double_backward", share_parameter_roots=share_parameter_roots))
    input_parameter = input_row = input_argument = ""
    if packed_input:
        input_parameter, input_argument = ", const Element* input", ", x"
        input_row = ("    const Element* raw_input = valid ? "
                     "input + node * (INPUT_COMPONENTS * Index(CHANNELS)) + channel : input;\n")
        options["packed_input"] = True
    data = {name: values for _, name, values in tables}
    groups, nodes, roots = (data[k] for k in ("CG_GROUPS", "CG_NODES", "CG_ROOTS"))
    rows, edges = data["CG_ROWS"], data["CG_EDGES"]
    adjoints = data.get("CG_ADJOINTS")
    workspace = segmented_workspace_planes(stage, "ADJOINT_FIELDS" if adjoints is not None else "INPUT_COMPONENTS",
                                            packed_input=packed_input)
    definitions, dispatch = [], []
    for index, (n0, n1, p0, p1) in enumerate(groups):
        code = [GROUP_SETUP.substitute(index=index, workspace=workspace,
                                       input_parameter=input_parameter, input_row=input_row)]
        if forward:
            options["launched_limit"] = 0 if launched_limits is None else launched_limits[index]
        elif adjoints is not None:
            options["input_adjoint"] = lambda component, mapping=adjoints[index]: _input_adjoint(mapping[component])
        code.extend(emit(nodes[n0:n1], roots[p0:p1], rows, edges, data.get("CG_FACTORS"), pairs, **options))
        code.append("}")
        definitions.append("\n".join(code))
        dispatch.append(f"case {index}: group_{index}(weights, rw, attrs, ra, sw, sa != nullptr, "
                        f"node, channel, active, valid{input_argument}); break;")
    return "\n\n".join(definitions), "\n".join(dispatch)


def _symmetric_edges(edges):
    products = defaultdict(list)
    for a, b, coefficient in edges:
        products[min(a, b), max(a, b)].append(float(coefficient[8:-1]))
    for (a, b), coefficients in products.items():
        coefficient = fsum(coefficients)
        if coefficient:
            yield a, b, f"Element({coefficient:.17g})"


def _factored_row(output, edges, lhs, rhs, value, operand=None, *, same_input=False, direction=None,
                  factor_operands=False, balance_values=False):
    """Lower one CG row for its value and optional input direction."""
    if same_input:
        edges = _symmetric_edges(edges)
    operand = operand or (lambda index: f"feature[{index}]")
    terms = coefficients_by_magnitude(
        (lhs - left if lhs < 0 else lhs + left, rhs + right, coefficient)
        for left, right, coefficient in edges
    )
    if factor_operands:
        groups, flipped = factor_common_operand(
            (j, k, f"Element({'-' if negative else ''}{coefficient})")
            for coefficient, products in terms.items() for j, k, negative in products
        )
        directional = direction is not None
        # Compare the issued product count, including the directional product rule.
        group_cost = 3 * len(groups) if directional else len(groups)
        term_cost = sum(len(products) + 2 for products in terms.values()) if directional else len(terms)
        if group_cost < term_cost:
            factor, other = (operand, value) if flipped else (value, operand)
            if directional:
                tangent_output, tangent, operand_direction = direction
                dfactor, dother = (operand_direction, tangent) if flipped else (tangent, operand_direction)
            lines = []
            for index, (key, items) in enumerate(groups.items()):
                part = fused_products((scale, other(slot)) for slot, scale in items)
                if directional:
                    name = f"factor_{output}_{index}"
                    lines.append(f"    const Element {name} = {part};")
                    part = name
                lines.append(f"    {output} = fma({factor(key)}, {part}, {output});")
                if directional:
                    derivative = fused_products((scale, dother(slot)) for slot, scale in items)
                    lines.append(f"    {tangent_output} = fma({dfactor(key)}, {part}, "
                                 f"fma({factor(key)}, {derivative}, {tangent_output}));")
            return lines
    lines = []
    if direction is not None:
        tangent_output, tangent, operand_direction = direction
    for index, (coef, products) in enumerate(terms.items()):
        if len(products) == 1:
            j, k, negate = products[0]
            scale = f"Element({'-' if negate else ''}{coef})"
            lines.append(f"    {output} = fma({scale} * {value(j)}, {operand(k)}, {output});")
            if direction is not None:
                product = fused_products(((value(j), operand_direction(k)), (tangent(j), operand(k))))
                lines.append(f"    {tangent_output} = fma({scale}, {product}, {tangent_output});")
            continue
        acc = f"row_{output}_{index}"
        slots = f"{acc} = 0"
        if direction is not None:
            tangent_acc = f"row_{tangent_output}_{index}"
            slots += f", {tangent_acc} = 0"
        lines.append(f"    Element {slots};")
        alternate = f"{acc}_other" if balance_values and len(products) >= 8 else acc
        if alternate != acc:
            lines.append(f"    Element {alternate} = 0;")
        for i, (j, k, negate) in enumerate(products):
            left = f"-{value(j)}" if negate else value(j)
            slot = alternate if i % 2 else acc
            lines.append(f"    {slot} = fma({left}, {operand(k)}, {slot});")
            if direction is not None:
                left_direction = f"-{tangent(j)}" if negate else tangent(j)
                lines.append(f"    {tangent_acc} = fma({left}, {operand_direction(k)}, "
                             f"fma({left_direction}, {operand(k)}, {tangent_acc}));")
        total = f"({acc} + {alternate})" if alternate != acc else acc
        lines.append(f"    {output} = fma(Element({coef}), {total}, {output});")
        if direction is not None:
            lines.append(f"    {tangent_output} = fma(Element({coef}), {tangent_acc}, {tangent_output});")
    return lines


def _root_weight_mix(limits, channels, attribute, register_attributes, scale_output, wide_attributes, *,
                     preloaded=False, attribute_tile=0, complete_attributes=0, warp_attributes=False,
                     cache_weights=False):
    mixes = {offset: f"mixed_{i}" for i, offset in enumerate(limits)}

    def load_weight(row, offset):
        return f"__ldg({row} + {offset})" if cache_weights else f"{row}[{offset}]"

    def first_values(row, scale, declaration):
        values = []
        for offset, slot in mixes.items():
            load = f"{scale}{load_weight(row, offset)}"
            if limits[offset] < channels:
                load = f"channel < {limits[offset]} ? {load} : Element(0)"
            values.append(f"    {declaration}{slot} = {load};")
        return values

    def accumulate_row(spaces):
        lines = []
        for offset, slot in mixes.items():
            guard = f"if (channel < {limits[offset]}) " if limits[offset] < channels else ""
            lines.append(f"{spaces}{guard}{slot} = fma(a, {load_weight('row', offset)}, {slot});")
        return lines

    def first_row(first, value, declaration=""):
        rows = [] if preloaded else [
            f"    {'output_scale' if scale_output else 'const Element first_attr'} = {value};",
            f"    const auto first_row = weights + Index({first}) * WEIGHT_SIZE + channel;",
        ]
        return rows + first_values("first_row", "" if scale_output else "first_attr * ", declaration)

    def add_rows(loop, skip):
        code = [*loop, f"        const Element a = {attribute('e')};", *skip,
                "        const auto row = weights + Index(e) * WEIGHT_SIZE + channel;"]
        return [*code, *accumulate_row("        "), "    }"]

    def project_complete_row(elements, initial, element_value):
        lines = []
        for offset, slot in mixes.items():
            value = initial(offset, slot)
            for element in elements:
                value = f"fma({element_value(element)}, row{element}[{offset}], {value})"
            guard = f"if (channel < {limits[offset]}) " if limits[offset] < channels else ""
            lines.append(f"        {guard}{slot} = {value};")
        return lines

    if attribute_tile:
        code = first_values("attribute.first", "", "Element ")
        remaining = "    if (attribute.remaining) {"
        if attribute_tile > 1:
            code.append("    if (attribute.remaining == ((1u << NUM_ELEMENTS) - 2u)) {")
            elements = range(1, attribute_tile)
            code.extend(f"        const auto row{element} = weights + Index({element}) * WEIGHT_SIZE + channel;"
                        for element in elements)
            code.extend(project_complete_row(elements, lambda _, slot: f"attribute.scale * {slot}",
                                             lambda element: f"attribute.values[{element}]"))
            remaining = "    } else if (attribute.remaining) {"
        code.append(remaining)
        code.extend(f"        {slot} *= attribute.scale;" for slot in mixes.values())
        for element in range(attribute_tile):
            code.extend((
                f"        if (attribute.remaining & {1 << element}u) {{",
                f"            const Element a = attribute.values[{element}];",
                f"            const auto row = weights + Index({element}) * WEIGHT_SIZE + channel;",
            ))
            code.extend((*accumulate_row("            "), "        }"))
        return mixes, [*code, "    }"]

    first = "active.first" if wide_attributes else "__ffs(active) - 1"
    active_first = f"    const int first = {first};"
    first_attr = "active.value" if wide_attributes else attribute("first")
    if not register_attributes:
        declaration = "" if complete_attributes else "Element "
        code = [active_first, *first_row("first", first_attr, declaration)]
        if wide_attributes:
            extra = add_rows(("    for (int e = first + 1; e <= active.last; ++e) {",),
                             ("        if (a == Element(0)) continue;",))
        else:
            extra = add_rows((
                "    for (unsigned mask = active & (active - 1); mask; mask &= mask - 1) {",
                "        const int e = __ffs(mask) - 1;",
            ), ())
        code.extend(extra)
        if complete_attributes:
            full_row = [f"    Element {slot};" for slot in mixes.values()]
            full_row.append("    if (active == ((1u << NUM_ELEMENTS) - 1u)) {")
            for element in range(complete_attributes):
                full_row.extend((f"        const Element a{element} = {attribute(element)};",
                                 f"        const auto* row{element} = weights + Index({element}) * WEIGHT_SIZE + channel;"))
            full_row.extend(project_complete_row(range(1, complete_attributes),
                                                 lambda offset, _: f"a0 * row0[{offset}]",
                                                 lambda element: f"a{element}"))
            code = [*full_row, "    } else {", indent("\n".join(code), " " * 4), "    }"]
        return mixes, code

    code = [f"    Element {slot};" for slot in mixes.values()]
    if scale_output and not preloaded:
        code.append("    Element output_scale = Element(1);")
    sparse = ([] if preloaded else [active_first]) + first_row("first", first_attr)
    # One set of mixed weights feeds the contraction for every attribute pattern.
    elements = range(register_attributes)
    dense = [] if preloaded else [f"    const Element a{e} = {attribute(e)};" for e in elements]
    dense.append("    auto mix_at = [&](int offset) {")
    for e in elements:
        row = f"weights + channel + offset + {e} * WEIGHT_SIZE"
        dense.extend((f"        const Element loaded{e} = __ldg({row});",
                      f"        const Element w{e} = a{e} != 0 ? loaded{e} : Element(0);"))
    total = "a0 * w0"
    for e in range(1, register_attributes):
        total = f"fma(a{e}, w{e}, {total})"
    dense.extend((f"        return {total};", "    };"))
    by_support = defaultdict(list)
    for offset, slot in mixes.items():
        # The warp attribute path uses one atom and one attribute mask per warp.
        key = limits[offset], None if warp_attributes else offset
        by_support[key].append((slot, f"mix_at({offset})"))
    for (support, _), values in by_support.items():
        if support < channels and len(values) > 1:
            dense.extend(f"    {slot} = Element(0);" for slot, _ in values)
            dense.append(f"    if (channel < {support}) {{")
            dense.extend(f"        {slot} = {load};" for slot, load in values)
            dense.append("    }")
        else:
            for slot, load in values:
                load = f"(channel < {support} ? {load} : Element(0))" if support < channels else load
                dense.append(f"    {slot} = {load};")
    code.extend(("    if (!(active & (active - 1))) {", indent("\n".join(sparse), " " * 4),
                 "    } else {", indent("\n".join(dense), " " * 4), "    }"))
    return mixes, code


def prefix_keys(nodes):
    keys = {}
    for value, left, right, size, row in nodes:
        parent = ~left if left < 0 else keys[left]
        keys[value] = parent, right, size, row
    return keys


def cached_scope(nodes, roots, cached):
    """Keep a window's roots and stop walking any materialized prefix."""
    keys = prefix_keys(nodes)
    parents = {start: left for start, left, _, _, _ in nodes}
    pending = [slot for slot, *_ in roots if slot >= 0]
    retained = set()
    while pending:
        slot = pending.pop()
        if slot in retained:
            continue
        retained.add(slot)
        left = parents[slot]
        if left >= 0 and keys[slot] not in cached:
            pending.append(left)
    return [node for node in nodes if node[0] in retained], keys


def _signed_cg_rows(left, right, left_width, right_width, rows):
    """Factor equal-magnitude coefficients within a pair of angular components."""
    result = []
    for edges in rows:
        groups = defaultdict(lambda: defaultdict(list))
        for a, b, literal in edges:
            angular = abs(a - left_width // 2), abs(b - right_width // 2)
            if left == right:
                angular = tuple(sorted(angular))
            product = tuple(sorted((left + a, right + b)))
            groups[angular][product].append(float(literal[8:-1]))
        row = []
        for products in groups.values():
            magnitudes = defaultdict(list)
            for (a, b), values in sorted(products.items()):
                coefficient = fsum(values)
                if coefficient:
                    magnitudes[abs(coefficient)].append((a, b, coefficient))
            for terms in magnitudes.values():
                scale = terms[0][2]
                key = tuple((a, b, coefficient == scale) for a, b, coefficient in terms)
                row.append((key, scale))
        result.append(row)
    return result


def raw_product_resources(left, right, left_width, right_width, rows):
    """Price each reusable signed product and its nonshared linear applications."""
    expressions = _signed_cg_rows(left, right, left_width, right_width, rows)
    return sum(map(len, expressions)), {key: len(key) for row in expressions for key, _ in row}


def _raw_product_families(nodes, rows, edges, widths, excluded, operand, group_rows):
    """Reuse the products in each angular row before opening the next row."""
    parents = {left for _, left, *_ in nodes if left >= 0}
    families = defaultdict(list)
    for start, lhs, rhs, width, row in nodes:
        if lhs < 0 and start in parents and start not in excluded:
            families[~lhs, rhs].append((start, width, row))

    schedule, fma_delta, benefit = {}, 0, 0
    for (left, right), family in families.items():
        if len(family) < 2:
            continue
        original, family_rows = [], []
        owners = defaultdict(set)
        for start, width, row in family:
            block = cg_rows(rows, edges, row, width)
            signed = _signed_cg_rows(left, right, widths[left], widths[right], block)
            family_rows.extend((abs(i - width // 2), start + i, start, entry)
                               for i, entry in enumerate(signed))
            for entry in signed:
                for key, _ in entry:
                    owners[key].add(start)
            for terms in block:
                original.extend(_factored_row("p", terms, ~left, right, str, str,
                                              same_input=left == right, factor_operands=True))

        before = sum(line.count("fma(") + line.count(" * ") for line in original)
        after = sum(map(len, owners)) + sum(len(row) for _, _, _, row in family_rows)
        if before <= after:
            continue
        benefit += before - after - sum(len(uses) > 1 for uses in owners.values())

        values = {}
        first = family[0][0]
        schedule.update((start, []) for start, _, _ in family)
        fma_delta += sum(line.count("fma(") for line in original)
        ordered = sorted(family_rows) if group_rows else family_rows
        for _, out, start, row in ordered:
            emitted = []
            magnitudes = defaultdict(list)
            for key, coefficient in row:
                if key not in values:
                    name = f"raw_product_{first}_{len(values)}"
                    product = fused_products((("" if positive else "-") + operand(a), operand(b))
                                             for a, b, positive in key)
                    emitted.append(f"    const Element {name} = {product};")
                    values[key] = name
                name = values[key]
                magnitudes[abs(coefficient)].append(name if coefficient > 0 else f"-{name}")
            terms = [(f"Element({scale:.17g})", f"({' + '.join(names)})" if len(names) > 1 else names[0])
                     for scale, names in magnitudes.items()]
            expression = fused_products(terms) if terms else "Element(0)"
            emitted.append(f"    const Element p{out} = {expression};")
            schedule[first if group_rows else start].extend(emitted)
            fma_delta -= sum(line.count("fma(") for line in emitted)
    # Keep the whole window when savings cover its additional live values.
    return (schedule, fma_delta) if group_rows or benefit > 0 else ({}, 0)


def private_cg_work(nodes, roots, rows, edges, widths, group_rows):
    """Price the same factored CG operations used by the private forward emitter."""
    consumers = defaultdict(list)
    for root in roots:
        consumers[root[0]].append(root)
    consumers = {slot: _group_root_weights(items) for slot, items in consumers.items()}
    merged = _merge_leaf_roots(nodes, consumers, rows, edges, str, str)
    products, _ = _raw_product_families(nodes, rows, edges, widths, merged.keys(), str, group_rows)
    work = 0

    def operations(lines):
        return sum(line.count("fma(") + line.count(" * ") + line.count(" + ")
                   for item in lines for line in (item.body if isinstance(item, _ForwardMix) else (item,)))

    for start, lhs, rhs, width, row in nodes:
        if start in merged:
            work += operations(merged[start])
        elif start in products:
            work += operations(products[start])
        else:
            work += sum(operations(_factored_row("p", terms, lhs, rhs, str, str,
                                                same_input=lhs < 0 and ~lhs == rhs, factor_operands=True))
                        for terms in cg_rows(rows, edges, row, width))
    work += sum(len(items) - 1 + width for slot, targets in consumers.items() if slot not in merged
                for _, items, _, _, width in targets)
    return work


def _forward_body(nodes, roots, rows, edges, factors=None, pairs=None, *, prefetch_weights=True, prefix_slots=8,
                  prefix_intervals=False, hot_pairs=None, cached_prefixes=None, inline_weights=False,
                  warp_attributes=False, wide_attributes=False, register_attributes=0, feature_prefix=0,
                  balance_values=False, preloaded_rows=False, attribute_tile=0,
                  complete_attributes=0, projected_limits=None, weight_batch=1, defer_single_scale=False,
                  launched_limit=0, raw_widths=(), group_raw_products=True, inline_projection=None,
                  cache_weights=False):
    cached_values = {}
    if cached_prefixes:
        nodes, keys = cached_scope(nodes, roots, cached_prefixes)
        cached_values = {start: cached_prefixes[keys[start]] for start, *_ in nodes
                         if keys[start] in cached_prefixes}
    live_nodes = [(start, -1 if start in cached_values else left, right, size, row)
                  for start, left, right, size, row in nodes] if cached_values else nodes
    if prefix_intervals:
        slots = _allocate_live_prefixes(live_nodes, rows, edges, prefix_slots)
    else:
        slots = _live_prefix_slots(live_nodes, prefix_slots)
    pair_components = {start + i for start, pair in (pairs or {}).items()
                       for i in range(len(pair.block["output_offsets"]) - 1)}
    emitted_pairs = set()

    def operand(index):
        return f"pair_p{index}" if index in pair_components else f"feature[{index}]"

    def value(i):
        if i in slots:
            return f"shared_prefix[{slots[i]} * THREADS]"
        return f"p{i}" if i >= 0 else operand(~i)

    def emit_pair(index):
        if pairs and index in pairs and index not in emitted_pairs:
            if hot_pairs and index in hot_pairs:
                start = hot_pairs[index]
                width = pairs[index].block["shape"][0]
                code.extend(f"    const Element pair_p{index+i} = valid ? "
                            f"__ldcg(cached_pairs + {start+i} * HOT_STRIDE) : Element(0);" for i in range(width))
            else:
                code.extend(_pair_rows(index, pairs[index]))
            emitted_pairs.add(index)

    if launched_limit:
        code = []
    elif inline_weights:
        inactive = "!attribute.first" if attribute_tile else ("active.first < 0" if wide_attributes else "!active")
        code = [f"    if (!valid || {inactive}) return;"]
    else:
        code = ["    if (!__any_sync(0xffffffffu, valid && (active || need_attrs))) return;"]
    first_load = len(code)
    if slots:
        code.append("    volatile Element* shared_prefix = workspace + threadIdx.x + (INPUT_COMPONENTS + OUTPUT_COMPONENTS) * THREADS;")
    scales, factor_code = _factor_code(roots, factors) if factors else ({}, [])
    if not feature_prefix:
        code.extend(factor_code)
    mixed = None
    if inline_weights:
        limits = {}
        for _, offset, limit, _, _ in roots:
            limits[offset] = max(limits.get(offset, 0), limit)
        source_limits = limits
        if inline_projection is not None:
            projection, input_limits = inline_projection
            source_limits = {source: input_limits[source] for offset in limits for source, _ in projection[offset]}
        attribute = (lambda e: f"__shfl_sync(0xffffffffu, lane_attribute, {e})") if warp_attributes else (
            lambda e: f"attrs[node * NUM_ELEMENTS + {e}]"
        )
        mixed, mix_code = _root_weight_mix(source_limits, inline_weights, attribute, register_attributes,
                                           bool(feature_prefix or preloaded_rows), wide_attributes, preloaded=preloaded_rows,
                                           attribute_tile=attribute_tile, complete_attributes=complete_attributes,
                                           warp_attributes=warp_attributes, cache_weights=cache_weights)
        code.extend(mix_code)
        if inline_projection is not None:
            coefficients = mixed
            mixed = {}
            for offset in limits:
                members = projection[offset]
                source, scale = members[0]
                if len(members) == 1 and scale == 1.:
                    mixed[offset] = coefficients[source]
                else:
                    name = f"mixed_basis_{offset}"
                    terms = ((f"Element({factor:.17g})", coefficients[i]) for i, factor in members)
                    code.append(f"    const Element {name} = {fused_products(terms)};")
                    mixed[offset] = name
    if feature_prefix:
        code.extend(("    /* load remaining features */", *factor_code))
    consumers = defaultdict(list)
    for root in roots:
        consumers[root[0]].append(root)
    consumers = {
        node: (_group_root_weights(node_roots) if prefetch_weights else
               [(slot, [weight], limit, out, size) for slot, weight, limit, out, size in node_roots])
        for node, node_roots in consumers.items()
    }
    for slot in sorted(i for i in consumers if i < 0):
        emit_pair(~slot)
        code.extend(_forward_roots(consumers[slot], value))
    unmaterialized = {node: roots for node, roots in consumers.items() if node not in cached_values}
    merged = _merge_leaf_roots(live_nodes, unmaterialized, rows, edges, value, operand)
    prefetch = _weight_prefetch(nodes, roots, rows) if prefetch_weights and not inline_weights else {}
    first_row = "weights + Index(__ffs(active) - 1) * WEIGHT_SIZE + channel"
    if not launched_limit:
        first_row = f"valid && active ? {first_row} : nullptr"
    first_weight_row = f"    const Element* first_weight_row = {first_row};"
    if prefetch:
        code.append(first_weight_row)
        first_load = len(code)
    # Keep independent terminal contractions within their output-channel extent.
    guarded_leaves = {}
    if inline_weights and all(lhs < 0 for _, lhs, *_ in nodes):
        guarded_leaves = {
            node: width for node, targets in consumers.items()
            if node >= 0 and node not in merged and node not in cached_values
            and (width := max(root[2] for root in targets)) < inline_weights
        }
    products, fma_delta = {}, 0
    if raw_widths and inline_weights and not (pairs or slots):
        products, fma_delta = _raw_product_families(
            nodes, rows, edges, raw_widths, merged.keys() | cached_values.keys(), operand, group_raw_products)
    position = 0
    for phase, (start, lhs, rhs, size, row), node_roots in topological_lifetimes(nodes, consumers):
        if phase == LEAVE:
            if start in guarded_leaves:
                code.append("    }")
            continue
        if phase == ROOT:
            if start not in merged or start in cached_values:
                code.extend(_forward_roots(node_roots, value))
            continue
        if projected_limits is None:
            code.extend(prefetch.get(position, ()))
        position += 1
        if start in cached_values:
            offset = cached_values[start]
            for i in range(size):
                out = start + i
                code.append(f"    const Element p{out} = valid ? __ldcg(cached_pairs + {offset+i} * HOT_STRIDE) : Element(0);")
                if out in slots:
                    code.append(f"    {value(out)} = p{out};")
            continue
        if lhs < 0:
            emit_pair(~lhs)
        emit_pair(rhs)
        if start in merged:
            code.extend(merged[start])
            continue
        if start in products:
            code.extend(products[start])
            continue
        if start in guarded_leaves:
            code.append(f"    if (channel < {guarded_leaves[start]}) {{")
        row_edges = cg_rows(rows, edges, row, size)
        operands = value
        if lhs in slots or (prefix_intervals and lhs >= 0 and slots):
            loaded = {}
            for offset in sorted({lhs + left for terms in row_edges for left, _, _ in terms}):
                if offset in slots:
                    loaded[offset] = f"loaded_{start}_{offset}"
                    code.append(f"    const Element {loaded[offset]} = {value(offset)};")
            operands = lambda i: loaded[i] if i in loaded else value(i)
        for out, terms in enumerate(row_edges, start):
            code.append(f"    Element p{out} = 0;")
            code.extend(_factored_row(f"p{out}", terms, lhs, rhs, operands, operand,
                                      same_input=lhs < 0 and ~lhs == rhs, factor_operands=inline_weights,
                                      balance_values=balance_values))
            if out in slots:
                code.append(f"    {value(out)} = p{out};")
    if fma_delta:
        code.append(f"    // Forward plan FMA adjustment: {fma_delta}")
    if feature_prefix:
        code.extend(("    if (output_scale != Element(1)) {", "        #pragma unroll",
                     "        for (int i = 0; i < OUTPUT_COMPONENTS; ++i) output_sum[i] *= output_scale;",
                     "    }"))
    loads, loaded = _forward_weight_loads(code, first_load, projected_limits, weight_batch,
                                          defer_single_scale, launched_limit)
    if loaded and not prefetch:
        loads[first_load].insert(0, first_weight_row)
    result = []
    for i, operation in enumerate(code):
        result.extend(loads.get(i, ()))
        result.append(operation.render(scales, mixed, loaded, launched_limit)
                      if isinstance(operation, _ForwardMix) else operation)
    if attribute_tile:
        guard = f"if (valid && channel < {inline_weights}) {{"
        result = [line.replace(guard, "{") for line in result]
    return result


def _weight_prefetch(nodes, roots, rows):
    positions = {start: i for i, (start, _, _, _, _) in enumerate(nodes)}
    work = [rows[row + width] - rows[row] for _, _, _, width, row in nodes]
    prefetch = defaultdict(list)
    for root, weight, limit, _, _ in roots:
        position = positions.get(root, 0)
        for i in range(position - 1, max(-1, position - 9), -1):
            if sum(work[i:position]) < 96 or len(prefetch[i]) >= 2:
                continue
            prefetch[i].append(
                f"    if (first_weight_row && channel < {limit}) "
                f'asm volatile("prefetch.global.L1 [%0];" :: "l"(first_weight_row + {weight}));')
            break
    return {i: lines for i, lines in prefetch.items() if lines}


def _forward_weight_loads(code, start, limits, batch, defer_single_scale, launched_limit):
    """Keep at most eight weights live through their final actual root use."""
    loads, loaded = defaultdict(list), {}
    if limits is None:
        return loads, loaded
    uses = defaultdict(list)
    for position, step in enumerate(code):
        if isinstance(step, _ForwardMix):
            for weight in step.weights:
                uses[weight].append(position)

    live = []
    for limit, same_support in groupby(uses, key=limits.__getitem__):
        weights = tuple(same_support)
        for first in range(0, len(weights), batch):
            group = weights[first:first + batch]
            needed = len(live) + len(group) - 8
            earliest = max(start, sorted(live)[needed - 1] + 1) if needed > 0 else start
            if earliest > uses[group[0]][0]:
                continue
            start = earliest
            live = [end for end in live if end >= start]
            live.extend(uses[weight][-1] for weight in group)
            if batch > 1:
                loads[start].extend(_blend_forward_weights(group, limit, defer_single_scale, launched_limit))
                loaded.update((weight, f"mixed_{weight}") for weight in group)
            else:
                weight, = group
                loads[start].append(
                    f"    const Element pipeline_weight_{weight} = load_forward_leading_weight("
                    f"first_weight_row, {weight}, channel < {limit});")
                loaded[weight] = (
                    f"forward_weight<DenseAttributes, true>(weights, {weight} + channel, state, pipeline_weight_{weight})")
    return loads, loaded


def _blend_forward_weights(weights, support, defer_single_scale, launched_limit):
    code = [*(f"    Element mixed_{weight} = 0;" for weight in weights),
            _forward_scope(support, launched_limit, "first_weight_row")]
    code.extend(f'        asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(mixed_{weight}) '
                f': "l"(first_weight_row + {weight}));' for weight in weights)
    blend = [f"        mixed_{weight} *= state.first_value;" for weight in weights]
    blend.extend(("        for (unsigned active = state.remaining; active; active &= active - 1) {",
                  "            const int e = __ffs(active) - 1;",
                  "            const Element a = state.row[e];",
                  "            const Element* row = weights + Index(e) * WEIGHT_SIZE + channel;"))
    blend.extend(f"            mixed_{weight} = fma(a, row[{weight}], mixed_{weight});" for weight in weights)
    blend.append("        }")
    if defer_single_scale:
        blend = ["        if (state.remaining) {", indent("\n".join(blend), "    "), "        }"]
    return [*code, *blend, "    }"]


def _pair_edges(pair):
    block = pair.block
    edges = tuple((left, right, f"Element({c:.17g})") for left, right, c in zip(
        block["left_components"], block["right_components"], block["coefficients"], strict=True))
    offsets = block["output_offsets"]
    for begin, end in zip(offsets[:-1], offsets[1:], strict=True):
        yield _physical_row(edges[begin:end], ~pair.left, pair.right)


def _pair_rows(start, pair):
    code = []
    for out, edges in enumerate(_pair_edges(pair), start):
        name = f"pair_p{out}"
        code.append(f"    Element {name} = 0;")
        code.extend(_factored_row(name, edges, ~pair.left, pair.right, lambda j: f"feature[{~j}]"))
    return code


def _group_root_weights(roots):
    weights_by_output = defaultdict(list)
    for slot, weight, limit, out, size in roots:
        weights_by_output[slot, limit, out, size].append(weight)
    return [
        (slot, weights, limit, out, size)
        for (slot, limit, out, size), weights in weights_by_output.items()
    ]


@dataclass
class _ForwardMix:
    weights: list[int]
    limit: int
    result: str
    body: list[str]

    def render(self, scales, mixed, loaded, launched_limit):
        value = " + ".join(_forward_weight(weight, scales, mixed, loaded) for weight in self.weights)
        return "\n".join((_forward_scope(self.limit, launched_limit, "valid"),
                          f"        const Element {self.result} = {value};", *self.body, "    }"))


def _forward_scope(support, launched_limit, valid):
    if launched_limit:
        return f"    if (channel < {support}) {{" if support < launched_limit else "    {"
    return f"    if ({valid} && channel < {support}) {{"


def _forward_roots(roots, value):
    code = []
    for slot, weights, limit, out, size in roots:
        body = []
        for i in range(size):
            k = slot - i if slot < 0 else slot + i
            body.append(f"        output_sum[{out + i}] = fma(mix, {value(k)}, output_sum[{out + i}]);")
        code.append(_ForwardMix(weights, limit, "mix", body))
    return code


def _merge_leaf_roots(nodes, consumers, rows, edges, value, operand):
    """Combine either input of the terminal CG when the other input is shared."""
    families = _terminal_families(nodes, consumers, right_first=True)

    def value_cost(row_edges):
        return sum(len(row) + len({c for _, _, c in row}) + 1 for row in row_edges)

    updates, live = {}, [0] * len(nodes)
    proposals = _rank_terminal_families(families, rows, edges, value_cost, 1, orient=False)
    for group, proposal in enumerate(proposals):
        _, (fixed_right, fixed, _, _, limit, output), allowed, row_edges, columns, work = proposal
        leaves = [item for item in allowed if item[0] not in updates]
        width = len(columns)
        if len(leaves) < 2 or (len(leaves) - 1) * work <= len(leaves) * width:
            continue
        if not _reserve_terminal_registers(live, leaves, width, 32):
            continue

        def combined(column):
            return f"merged_{group}_{column}"

        for position, (index, varying, weight, _) in enumerate(leaves):
            lines = []
            if position == 0:
                lines.extend(f"    Element {combined(column)} = 0;" for column in columns)
            body = []
            for column in columns:
                if fixed_right:
                    j = varying - column if varying < 0 else varying + column
                    source = value(j)
                else:
                    source = operand(~varying + column)
                target = combined(column)
                body.append(f"        {target} = fma(w, {source}, {target});")
            if position + 1 == len(leaves):
                for component, es in enumerate(row_edges):
                    total = f"merged_output_{group}_{component}"
                    body.append(f"        Element {total} = 0;")
                    terms = (_factored_row(total, es, 0, ~fixed, combined, operand) if fixed_right else
                             _factored_row(total, es, fixed, 0, value, combined))
                    body.extend("    " + line for line in terms)
                    body.append(f"        output_sum[{output + component}] += {total};")
            updates[index] = [*lines, _ForwardMix(weight, limit, "w", body)]
    return updates


def _live_prefix_slots(nodes, budget):
    """Reserve shared slots for prefixes used late by several descendants."""
    use = defaultdict(list)
    for i, (_, parent, _, _, _) in enumerate(nodes):
        use[parent].append(i)
    choices = []
    for i, (start, _, _, width, _) in enumerate(nodes):
        positions = use[start]
        if len(positions) >= 4 and positions[-1] - i >= 12:
            choices.append((positions[-1] - i, start, width))
    slots = {}
    for _, start, width in sorted(choices, reverse=True):
        if len(slots) + width <= budget:
            offset = len(slots)
            slots.update((start + i, offset + i) for i in range(width))
    return slots


def _allocate_live_prefixes(nodes, rows, edges, budget):
    """Allocate shared memory to angular values with the longest live intervals."""
    produced, consumers = {}, defaultdict(set)
    for i, (start, parent, _, width, row) in enumerate(nodes):
        produced.update((start + j, i) for j in range(width))
        if parent >= 0:
            for left in {left for left, _, _ in edges[rows[row]:rows[row + width]]}:
                consumers[parent + left].add(i)
    proposals = []
    for component, uses in consumers.items():
        first, last = produced[component], max(uses)
        span = last - first
        if span >= 8:
            proposals.append((span / (1 + len(uses)), component, first, last))
    intervals = [[] for _ in range(budget)]
    slots = {}
    for _, component, first, last in sorted(proposals, reverse=True):
        for slot, existing in enumerate(intervals):
            if all(last < lo or hi < first for lo, hi in existing):
                existing.append((first, last))
                slots[component] = slot
                break
    return slots


def _factor_code(roots, factors):
    products, scales, code = {}, {}, []
    for _, weight, *_ in roots:
        raw, coefficient = factors[weight]
        raw = tuple(sorted(raw))
        terms = []
        if raw:
            if raw not in products:
                name = f"scalar_factor_{len(products)}"
                products[raw] = name
                product = " * ".join(f"feature[{i}]" for i in raw)
                code.append(f"    const Element {name} = {product};")
            terms.append(products[raw])
        if coefficient != 1:
            terms.append(f"Element({coefficient:.17g})")
        scales[weight] = "".join(f" * {term}" for term in terms)
    return scales, code


def _forward_weight(weight, scales, mixed, loaded):
    if weight in loaded:
        mix = loaded[weight]
    else:
        mix = (mixed[weight] if mixed is not None else
               f"mix_weights(weights, nullptr, attrs, nullptr, node, {weight} + channel, active).x")
    return mix + (scales.get(weight, "") if scales else "")


def _physical_row(edges, left, right):
    if left < 0 and ~left == right:
        return tuple(_symmetric_edges(edges))
    return edges


def _shared_first_roots(roots, value, factors):
    """Form one feature adjoint per CG output and retain every parameter adjoint."""
    groups = _group_root_weights(roots)
    if all(len(weights) == 1 for _, weights, *_ in groups):
        return _reverse_roots(roots, value, factors)

    code = []
    for slot, weights, limit, out, size in groups:
        if len(weights) == 1:
            code.extend(_reverse_roots([(slot, weights[0], limit, out, size)], value, factors))
            continue
        components = [(slot - i if slot < 0 else slot + i, out + i) for i in range(size)]
        code.extend((
            "    {",
            f"        const bool enabled = valid && channel < {limit};",
            "        Element root_value = 0, summed_weight = 0;",
            "        if (enabled) {",
        ))
        for k, target in components:
            code.append(f"            root_value = fma(output_gradient[{target}], {value(k)}, root_value);")
        code.append("        }")
        for weight in weights:
            factor = factors.get(weight)
            code.extend((
                "        {",
                f"            const int address = {weight} + channel;",
                "            Element product = root_value;",
                "            if (enabled) {",
                "                const Element weight_value = jet_weights(weights, nullptr, attrs, nullptr, "
                "attributes, node, address, active).x;",
            ))
            if factor:
                code.append(f"                summed_weight = fma(weight_value, {factor[0]}, summed_weight);")
                code.extend(_factor_gradients(factor, "weight_value"))
            else:
                code.append("                summed_weight += weight_value;")
            code.extend((
                "            }",
                "            jet_weight_gradient(weights, nullptr, attrs, nullptr, sw, attr_sum, need_attrs,",
                "                                attributes, node, address, enabled, product, product);",
                "        }",
            ))
        code.append("        if (enabled) {")
        for k, target in components:
            a = f"a{k}" if k >= 0 else f"feature_sum[{~k}]"
            code.append(f"            {a} = fma(output_gradient[{target}], summed_weight, {a});")
        code.extend(("        }", "    }"))
    return code


def _transpose_products(products, seeds, write):
    """Reuse output seeds across physical pairs in either transpose."""
    single = defaultdict(list)
    lines = []
    variables = ", ".join(f"{name} = 0" for name in seeds)
    for product, terms in products.items():
        if len(terms) == 1:
            single[terms[0]].append(product)
            continue
        lines.extend(("        {", f"            Element {variables};"))
        for out, coefficient in terms:
            lines.extend(f"            {name} = fma({coefficient}, {read(out)}, {name});"
                         for name, read in seeds.items())
        lines.extend(write(*product))
        lines.append("        }")
    for (out, coefficient), pairs in single.items():
        lines.append("        {")
        lines.extend(f"            const Element {name} = {coefficient} * {read(out)};"
                     for name, read in seeds.items())
        for product in pairs:
            lines.extend(write(*product))
        lines.append("        }")
    return lines


def _transpose_adjoint_products(products, seed, value, targets, *, direction_seed=None, direction=None):
    if direction_seed is None:
        seeds = {"seed": seed}
        operands = {"seed": value}
    else:
        seeds = {"g": seed, "t": direction_seed}
        operands = {"g": value, "t": direction}
    fields = tuple(seeds)

    def write(left, right):
        destinations = product_adjoint(left, right)
        scale = destinations[0][2]

        def scaled_seed(name):
            return f"Element({scale}) * {name}" if scale != 1 else name

        code = []
        for mask in range(len(fields)):
            for out, src, _ in destinations:
                target = targets(out)[mask]
                if target:
                    result = transpose(fields, scaled_seed, lambda field: operands[field](src), mask, target)
                    code.append(f"            {target} = {result};")
        return code

    return _transpose_products(products, seeds, write)


def _order_pair_forest(heads, children, operands, widths):
    """Visit the branches that release the most live operands first."""
    work = {}

    def collect(node):
        uses = Counter(operands[node[0]])
        for child in children.get(node[0], ()):
            uses.update(collect(child))
        work[node[0]] = uses
        return uses

    remaining = Counter()
    for head in heads:
        remaining.update(collect(head))
    seen = set()

    def reorder(siblings):
        pending, ordered = list(siblings), []
        while pending:
            def cost(node):
                uses = work[node[0]]
                open_after = sum(widths[i] * ((remaining[i] > n and i not in seen)
                                             - (remaining[i] == n and i in seen))
                                 for i, n in uses.items())
                fresh = sum(widths[i] for i in uses if i not in seen)
                shared = sum(widths[i] for i in uses if i in seen)
                return (open_after, fresh, -shared)
            next_node = min(pending, key=cost)
            pending.remove(next_node)
            ordered.append(next_node)
            key = next_node[0]
            seen.update(operands[key])
            remaining.subtract(operands[key])
            if key in children:
                children[key] = reorder(children[key])
        return ordered

    return reorder(heads)


def _pair_forest_pressure(heads, children, operands, widths):
    """Estimate pair and ancestor components live together in a DFS."""
    events = tuple(depth_first_lifetimes(heads, lambda node: children.get(node[0], ())))
    remaining = Counter(i for phase, node, _ in events if phase == ENTER for i in operands[node[0]])
    seen = set()
    slots = depth = peak = total = 0
    for phase, (start, _, _, size, _), _ in events:
        if phase == ENTER:
            depth += size
            for i in operands[start]:
                if i not in seen:
                    seen.add(i)
                    slots += widths[i]
            live = slots + depth
            peak = max(peak, live)
            total += live
        else:
            depth -= size
            for i in operands[start]:
                remaining[i] -= 1
                if remaining[i] == 0:
                    slots -= widths[i]
    assert slots == depth == 0
    return peak, total


def _schedule_pair_forest(heads, children, pairs):
    """Order the forest by live pair and ancestor components and return its peak."""
    widths = {key: pair.block["shape"][0] for key, pair in (pairs or {}).items()}
    operands = {}
    for node in (*heads, *(node for branch in children.values() for node in branch)):
        start, lhs, rhs, _, _ = node
        sources = dict.fromkeys((~lhs, rhs)) if lhs < 0 else (rhs,)
        operands[start] = tuple(index for index in sources if index in widths)
    original = _pair_forest_pressure(heads, children, operands, widths)
    if not widths:
        return original[0]
    ordered_children = dict(children)
    ordered_heads = _order_pair_forest(heads, ordered_children, operands, widths)
    candidate = _pair_forest_pressure(ordered_heads, ordered_children, operands, widths)
    if candidate < original:
        heads[:] = ordered_heads
        children.update(ordered_children)
    return min(original, candidate)[0]


def _pair_lifetimes(events, pairs):
    """A packed pair lives from its first operand read to its final adjoint update."""
    order, uses, last_update = [], defaultdict(list), {}

    for phase, node, _ in events:
        if phase == ROOT:
            continue
        start, lhs, rhs, _, _ = node
        operands = dict.fromkeys((~lhs, rhs)) if lhs < 0 else (rhs,)
        cached = [raw for raw in operands if pairs and raw in pairs]
        if phase == ENTER:
            for raw in cached:
                uses[raw].append((len(order), start))
            order.append(node)
        else:
            for raw in cached:
                last_update[raw] = start
    return order, uses, last_update


def _derivative_forest(nodes, roots):
    children = defaultdict(list)
    heads = []
    for node in nodes:
        _, lhs, _, _, _ = node
        if lhs < 0:
            heads.append(node)
        else:
            children[lhs].append(node)
    consumers = defaultdict(list)
    for root in roots:
        consumers[root[0]].append(root)
    return heads, children, consumers


def _emit_reverse_tree(events, consumers, rows, edges, prepare, finish, merged,
                       emit_row, emit_roots, transpose):
    """Emit each branch and close its adjoint before visiting a sibling."""
    code = []

    live = []
    for slot in sorted(index for index in consumers if index < 0):
        code.extend(emit_roots(consumers[slot]))
    for phase, node, node_roots in events:
        start, lhs, rhs, size, row = node
        if phase == ROOT:
            if start not in merged:
                code.extend(emit_roots(node_roots))
        elif phase == ENTER:
            code.extend(prepare.get(start, ()))
            if start in merged:
                code.extend(merged[start])
                continue
            code.append("    {")
            output_rows = [(out, _physical_row(terms, lhs, rhs))
                           for out, terms in enumerate(cg_rows(rows, edges, row, size), start)]
            for out, terms in output_rows:
                code.extend(emit_row(out, lhs, rhs, terms))
            live.append(product_seeds(output_rows, lhs, ~rhs))
        else:
            if start not in merged:
                code.extend(transpose(live.pop()))
                code.append("    }")
            code.extend(finish.get(start, ()))
    return code


def _input_adjoint(component):
    return f"feature_sum[{component}]"


def _reverse_derivative_tree(nodes, roots, rows, edges, factors, pairs=None, *, second=False,
                             share_parameter_roots=False, input_adjoint=_input_adjoint, packed_input=False):
    """Lower the shared CG tree with the derivative's live fields."""
    from ..couplings import scalar_terms

    heads, children, consumers = _derivative_forest(nodes, roots)
    terminal_capacity = 48
    if second:
        live_components = _schedule_pair_forest(heads, children, pairs)
        # Leave half the register file per lane for each window's short-lived operands.
        terminal_capacity = max(terminal_capacity, 128 - 4 * live_components)
    events = tuple(depth_first_lifetimes(heads, lambda node: children[node[0]],
                                         lambda node: consumers.get(node[0])))
    order, used, last_update = _pair_lifetimes(events, pairs)
    pair_fields, prepare, finish, paired, slots = _pair_adjoint_code(
        pairs, used, last_update, second=second, input_adjoint=input_adjoint, packed_input=packed_input)
    factor_code, factor_values = scalar_terms(roots, factors, tangents=second) if factors else ([], {})

    def value(index):
        return f"p{index}" if index >= 0 else right_value(~index)

    def right_value(index):
        return f"pair_p{index}" if index in paired else f"feature[{index}]"

    def tangent(index):
        return f"r{index}" if index >= 0 else right_direction(~index)

    def right_direction(index):
        return f"pair_r{index}" if index in paired else f"direction[{index}]"

    def adjoint(index):
        if index >= 0:
            return f"a{index}"
        component = ~index
        if component in slots:
            return f"pair_workspace[{slots[component]} * THREADS]"
        return f"pair_a{component}" if component in paired else input_adjoint(component)

    def targets(index):
        if index >= 0:
            return adjoint(index), f"ar{index}"
        direction = f"pair_ar{~index}" if ~index in paired else None
        return adjoint(index), direction

    def emit_row(out, lhs, rhs, terms):
        fields = [f"    Element p{out} = 0, a{out} = 0;"]
        direction = None
        if second:
            fields.append(f"    Element r{out} = 0, ar{out} = 0;")
            direction = f"r{out}", tangent, right_direction
        return fields + _factored_row(f"p{out}", terms, lhs, rhs, value, right_value, direction=direction)

    def emit_roots(group):
        if not second and share_parameter_roots:
            return _shared_first_roots(group, value, factor_values)
        return _reverse_roots(group, value, factor_values, tangent=tangent if second else None,
                              input_adjoint=input_adjoint)

    def transpose(products):
        if second:
            return _transpose_adjoint_products(
                products, lambda i: f"a{i}", value, targets,
                direction_seed=lambda i: f"ar{i}", direction=tangent,
            )
        return _transpose_adjoint_products(products, adjoint, value, lambda i: (adjoint(i),))

    terminal_fields, merged = _merge_terminals(
        order, consumers, rows, edges, factor_values, value,
        targets if second else lambda i: (adjoint(i), None), tangent if second else None, terminal_capacity,
        input_adjoint=input_adjoint,
    )
    declarations = pair_fields + terminal_fields if second else terminal_fields + pair_fields
    direction = "ra" if second else "nullptr"
    code = ["    if (!__any_sync(0xffffffffu, valid && (active || need_attrs))) return;",
            f"    const auto attributes = sparse_attributes(attrs, {direction}, sw, need_attrs, node, active, valid);",
            *factor_code, *declarations]
    return code + _emit_reverse_tree(
        events, consumers, rows, edges, prepare, finish, merged, emit_row, emit_roots, transpose)


_ROOT_WEIGHT_GRADIENT = (
    ("        jet_weight_gradient(weights, nullptr, attrs, nullptr, sw, attr_sum, need_attrs, attributes, node, address,",
     "                            enabled, product, product);"),
    ("        jet_weight_gradient(weights, rw, attrs, ra, sw, attr_sum, need_attrs, attributes, node,",
     "                            address, enabled, product, derivative);"),
)


def _open_root_adjoint(code, limit, weight, factor, *, second, terminal=False):
    fields = "product = 0" if terminal and not second else "product = 0, derivative = 0"
    code.extend((
        "    {",
        f"        const bool enabled = valid && channel < {limit};",
        f"        const int address = {weight} + channel;",
        f"        Element {fields};",
        "        if (enabled) {",
    ))
    if second:
        code.append("            const auto mix = jet_weights(weights, rw, attrs, ra, attributes, node, address, active);")
        if not factor:
            return "mix.x", "mix.y", "mix.x"
        scalar, direction, _ = factor
        code.extend((f"            const Element weight = mix.x * {scalar};",
                     f"            const Element weight_direction = fma(mix.y, {scalar}, mix.x * {direction});"))
        return "weight", "weight_direction", "mix.x"
    load = "jet_weights(weights, nullptr, attrs, nullptr, attributes, node, address, active).x"
    if terminal:
        code.append(f"            const Element mix = {load};")
        effective = f"mix * {factor[0]}" if factor else "mix"
        code.append(f"            const Element w = {effective};")
        return "w", None, "mix"
    code.append(f"            const float2 mix{{{load}, 0}};")
    if factor:
        code.append(f"            const Element effective_weight = mix.x * {factor[0]};")
    return "effective_weight" if factor else "mix.x", None, "mix.x"


def _close_root_adjoint(code, factor, base, input_adjoint, *, second):
    if factor:
        code.extend(_factor_second_adjoints(factor, input_adjoint) if second else _factor_gradients(factor, base))
    code.extend(("        }", *_ROOT_WEIGHT_GRADIENT[second], "    }"))


def _reverse_roots(roots, value, factors, *, tangent=None, input_adjoint=_input_adjoint):
    """Emit root adjoints and weight gradients for either reverse pass."""
    second = tangent is not None
    code = []
    for slot, weight, limit, out, size in roots:
        factor = factors.get(weight)
        original, perturbed, base = _open_root_adjoint(code, limit, weight, factor, second=second)
        adjoint = perturbed or original
        for i in range(size):
            k, target = slot - i if slot < 0 else slot + i, out + i
            a = f"a{k}" if k >= 0 else input_adjoint(~k)
            code.extend((
                "            {",
                f"                const Element g = output_gradient[{target}];",
                f"                product = fma(g, {value(k)}, product);",
                f"                {a} = fma(g, {adjoint}, {a});",
            ))
            if second:
                code.extend((
                    f"                derivative = fma(g, {tangent(k)}, derivative);",
                    f"                output_sum[{target}] += fma({perturbed}, {value(k)}, {original} * {tangent(k)});",
                ))
                if k >= 0:
                    code.append(f"                ar{k} = fma(g, {original}, ar{k});")
            code.append("            }")
        _close_root_adjoint(code, factor, base, input_adjoint, second=second)
    return code


def _terminal_families(order, consumers, *, right_first=False):
    parents = {lhs for _, lhs, _, _, _ in order}
    families = defaultdict(list)
    sides = (True, False) if right_first else (False, True)
    for position, (index, lhs, rhs, size, row) in enumerate(order):
        roots = consumers.get(index, ())
        if index not in parents and len(roots) == 1:
            _, weight, limit, output, _ = roots[0]
            for flipped in sides:
                fixed, moving = (~rhs, lhs) if flipped else (lhs, ~rhs)
                families[flipped, fixed, size, row, limit, output].append((index, moving, weight, position))
    return families


def _rank_terminal_families(families, rows, edges, coupling_cost, operand_cost, *, orient=True):
    proposals = []
    for key, leaves in families.items():
        if len(leaves) < 2:
            continue
        terms, columns = _terminal_rows(key, rows, edges, orient=orient)
        work = coupling_cost(terms)
        saving = (len(leaves) - 1) * work - operand_cost * len(leaves) * len(columns)
        if saving > 0:
            proposals.append((saving * key[4], key, leaves, terms, columns, work))
    return sorted(proposals, key=lambda item: -item[0])


def _terminal_rows(key, rows, edges, *, orient=True):
    flipped, _, size, row, _, _ = key
    terms = cg_rows(rows, edges, row, size)
    if flipped and orient:
        terms = [[(right, left, coefficient) for left, right, coefficient in row] for row in terms]
    moving_side = 0 if flipped and not orient else 1
    return terms, sorted({edge[moving_side] for row in terms for edge in row})


def _reserve_terminal_registers(active, leaves, words, capacity):
    lifetime = range(leaves[0][-1], leaves[-1][-1] + 1)
    if any(active[i] + words > capacity for i in lifetime):
        return False
    for i in lifetime:
        active[i] += words
    return True


def _first_terminal_plans(families, rows, edges, updates, count):
    for flipped in (True, False):
        occupied = [0] * count
        eligible = [(key, [leaf for leaf in leaves if leaf[0] not in updates and (not flipped or leaf[1] >= 0)])
                    for key, leaves in families.items() if key[0] == flipped]
        eligible = sorted(((key, leaves) for key, leaves in eligible if leaves), key=lambda item: item[1][0][-1])
        for family, (key, leaves) in enumerate(eligible):
            if len(leaves) < 2:
                continue
            terms, columns = _terminal_rows(key, rows, edges)
            if (len(leaves) - 1) * 4 * sum(map(len, terms)) <= 3 * len(leaves) * len(columns):
                continue
            if not flipped and not _reserve_terminal_registers(occupied, leaves, 2 * len(columns), 32):
                continue
            yield family, key, leaves, terms, columns


def _second_terminal_plans(families, rows, edges, updates, count, capacity):
    proposals = _rank_terminal_families(families, rows, edges, lambda terms: 10 * sum(map(len, terms)), 5)
    occupied = [0] * count
    for family, (_, key, leaves, terms, columns, _) in enumerate(proposals):
        if any(index in updates for index, *_ in leaves):
            continue
        if _reserve_terminal_registers(occupied, leaves, 4 * len(columns), capacity):
            yield family, key, leaves, terms, columns


def _merge_terminals(order, consumers, rows, edges, factors, value, targets, tangent, terminal_capacity, *, input_adjoint):
    """Share the fixed operand's adjoint over all roots in a terminal family."""
    second = tangent is not None
    declarations, updates = [], {}
    families = _terminal_families(order, consumers)
    plans = (_second_terminal_plans(families, rows, edges, updates, len(order), terminal_capacity) if second
             else _first_terminal_plans(families, rows, edges, updates, len(order)))

    def component(base, offset):
        return base - offset if base < 0 else base + offset

    for family, (flipped, anchor, _, _, limit, output), leaves, row_edges, columns in plans:
        if second:
            fields = ("seed", "seed_dx", "sum", "sum_dx")
        else:
            prefix = "" if flipped else "right_"
            fields = (prefix + "seed", None, prefix + "weighted", None)
        work = {j: tuple(f"{name}_{family}_{j}" if name else None for name in fields) for j in columns}
        declarations.extend(f"    Element {', '.join(filter(None, planes))};" for planes in work.values())
        # Each edge keeps the same evaluation order as the emitted CG rows.
        terms = [(output + o, component(anchor, left), right, c)
                 for o, terms in enumerate(row_edges) for left, right, c in terms]
        for position, (index, operand, weight, _) in enumerate(leaves):
            lines = []
            if position == 0:
                for planes in work.values():
                    lines.extend(f"    {plane} = 0;" for plane in planes if plane)
                for out, fixed, column, coeff in terms:
                    seed, seed_dx, _, _ = work[column]
                    g = f"{coeff} * output_gradient[{out}]"
                    lines.append(f"    {seed} = fma({g}, {value(fixed)}, {seed});")
                    if second:
                        lines.append(f"    {seed_dx} = fma({g}, {tangent(fixed)}, {seed_dx});")
            factor = factors.get(weight)
            w, dw, base = _open_root_adjoint(lines, limit, weight, factor, second=second, terminal=True)

            for col, (seed, seed_dx, total, total_dx) in work.items():
                moving = component(operand, col)
                p = value(moving)
                grad, grad_dx = targets(moving)
                lines.append(f"            product = fma({seed}, {p}, product);")
                if second:
                    r = tangent(moving)
                    lines.extend((
                        f"            derivative = fma({seed}, {r}, fma({seed_dx}, {p}, derivative));",
                        f"            {grad} = fma({dw}, {seed}, fma({w}, {seed_dx}, {grad}));",
                        f"            {total} = fma({w}, {p}, {total});",
                        f"            {total_dx} = fma({dw}, {p}, fma({w}, {r}, {total_dx}));",
                    ))
                    if grad_dx:
                        lines.append(f"            {grad_dx} = fma({w}, {seed}, {grad_dx});")
                else:
                    lines.extend((f"            {grad} = fma(w, {seed}, {grad});",
                                  f"            {total} = fma(w, {p}, {total});"))
            if position + 1 == len(leaves):
                for out, fixed, column, coeff in terms:
                    grad, grad_dx = targets(fixed)
                    _, _, total, total_dx = work[column]
                    g = f"{coeff} * output_gradient[{out}]"
                    if second:
                        lines.append(f"            output_sum[{out}] = fma({coeff}, "
                                     f"fma({value(fixed)}, {total_dx}, {tangent(fixed)} * {total}), output_sum[{out}]);")
                    total_gradient = total_dx if second else total
                    lines.append(f"            {grad} = fma({g}, {total_gradient}, {grad});")
                    if grad_dx:
                        lines.append(f"            {grad_dx} = fma({g}, {total}, {grad_dx});")
            _close_root_adjoint(lines, factor, base, input_adjoint, second=second)
            updates[index] = lines
    return declarations, updates


FIRST_PAIR_ADJOINT_SLOTS = 8


def _pair_adjoint_code(pairs, uses, last_update, *, second, input_adjoint, packed_input=False):
    slots = {}
    if not second:
        for start in sorted(uses, key=lambda i: (uses[i][0][0] - uses[i][-1][0], i)):
            reads = uses[start]
            width = len(pairs[start].block["output_offsets"]) - 1
            if (len(reads) >= 3 and reads[-1][0] - reads[0][0] >= 6
                    and len(slots) + width <= FIRST_PAIR_ADJOINT_SLOTS):
                first = len(slots)
                slots.update((start + i, first + i) for i in range(width))

    declared, prepare, finish, paired = [], defaultdict(list), defaultdict(list), set()
    if slots:
        fields = "SHARED_INPUT_COMPONENTS + INPUT_COMPONENTS" if packed_input else "2 * INPUT_COMPONENTS"
        declared.append("    volatile Element* pair_workspace = workspace + threadIdx.x + "
                        f"({fields} + OUTPUT_COMPONENTS + NUM_ELEMENTS) * THREADS;")

    def feature(i):
        return f"feature[{i}]"

    for start, reads in uses.items():
        pair = pairs[start]
        begin, end = prepare[reads[0][1]], finish[last_update[start]]
        output_rows = tuple(enumerate(_pair_edges(pair), start))
        seeds = {}
        for out, edges in output_rows:
            paired.add(out)
            direction = None
            if second:
                declared.append(f"    Element pair_p{out}, pair_r{out}, pair_a{out}, pair_ar{out};")
                begin.extend((f"    pair_p{out} = 0; pair_r{out} = 0;",
                              f"    pair_a{out} = 0; pair_ar{out} = 0;"))
                direction = f"pair_r{out}", lambda j: f"direction[{~j}]", lambda j: f"direction[{j}]"
            else:
                name = f"pair_workspace[{slots[out]} * THREADS]" if out in slots else f"pair_a{out}"
                seeds[out] = name
                declared.append(f"    Element pair_p{out};")
                if out not in slots:
                    declared.append(f"    Element {name};")
                begin.extend((f"    pair_p{out} = 0;", f"    {name} = 0;"))
            begin.extend(_factored_row(f"pair_p{out}", edges, ~pair.left, pair.right, lambda j: feature(~j),
                                       direction=direction, factor_operands=second))
        products = product_seeds(output_rows, pair.left, pair.right)
        if second:
            end.extend(_transpose_adjoint_products(
                products, lambda i: f"pair_a{i}", feature, lambda i: (input_adjoint(i), None),
                direction_seed=lambda i: f"pair_ar{i}", direction=lambda i: f"direction[{i}]",
            ))
        else:
            end.extend(_transpose_adjoint_products(products, seeds.__getitem__, feature, lambda i: (input_adjoint(i),)))
    return declared, prepare, finish, paired, slots


def _factor_gradients(factor, weight):
    value, derivatives = factor
    code = [f"            feature_sum[{i}] = fma({weight} * product, {derivative}, feature_sum[{i}]);"
            for i, derivative in derivatives]
    code.append(f"            product *= {value};")
    return code


def _factor_second_adjoints(factor, input_adjoint):
    value, direction, adjoints = factor
    code = []
    if adjoints:
        code.extend((
            "            const Element scalar_seed = fma(mix.y, product, mix.x * derivative);",
            "            const Element scalar_direction_seed = mix.x * product;",
        ))
        for i, raw, mixed in adjoints:
            target = input_adjoint(i)
            code.append(f"            {target} = fma(scalar_seed, {raw}, "
                        f"fma(scalar_direction_seed, {mixed}, {target}));")
    code.extend((
        f"            derivative = fma({value}, derivative, {direction} * product);",
        f"            product *= {value};",
    ))
    return code
