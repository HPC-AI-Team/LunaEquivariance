from copy import deepcopy
import os
import subprocess
import sys

import pytest
import torch
from e3nn.o3 import TensorProduct
from torch.fx.experimental.proxy_tensor import make_fx

from LunaEquivariance import TensorProductConv, make_graph, tensor_product_conv
from LunaEquivariance.lunatp.interface import cached_tensor_product
from tests.testing_utils import assert_compiled, assert_reference_close, fp64


@pytest.fixture(params=("uvu", "uvw"))
def mode(request):
    return request.param


@pytest.mark.cuda
def test_projection_with_existing_linear(mode):
    instructions = [
        (0, 0, 0, mode, True),
        (1, 1, 0, mode, True),
        (0, 1, 1, mode, True),
        (1, 0, 1, mode, True),
    ]
    tp = TensorProduct(
        "4x0e + 4x1o",
        "1x0e + 1x1o",
        "4x0e + 4x1o",
        instructions,
        internal_weights=False,
        shared_weights=False,
    )
    conv = TensorProductConv(tp)
    linear = torch.nn.Linear(16, tp.weight_numel, device="cuda")
    x = torch.randn(7, tp.irreps_in1.dim, device="cuda") * 0.3
    edge = torch.randn(17, tp.irreps_in2.dim, device="cuda") * 0.3
    phi = torch.randn(17, 16, device="cuda") * 0.3
    src = (torch.arange(17, device="cuda") * 3 + 1) % 7
    dst = (torch.arange(17, device="cuda") % 7).sort().values
    graph = make_graph(src, dst, 7)
    inputs = dict(
        graph=graph,
        radial_features=phi,
        projection_weight=linear.weight,
        projection_bias=linear.bias,
    )
    actual = tensor_product_conv(x, edge, config=conv.op, **inputs)
    weights = deepcopy(linear).double()(phi.double())
    messages = deepcopy(tp).double().cuda()(x.double()[src], edge.double(), weights)
    expected = messages.new_zeros(7, tp.irreps_out.dim).index_add(0, dst, messages)
    assert_reference_close(actual, expected)
    torch.testing.assert_close(conv(x, edge, **inputs), actual)
    torch.testing.assert_close(
        tensor_product_conv(
            x, edge, **inputs,
            irreps_in1=tp.irreps_in1,
            irreps_in2=tp.irreps_in2,
            irreps_out=tp.irreps_out,
            instructions=instructions,
        ),
        actual,
    )


def mixed_gradients(output, inputs, g, r, s):
    first = torch.autograd.grad(output, inputs, g, create_graph=True)
    second = torch.autograd.grad(first, (*inputs, g), r, create_graph=True)
    third = torch.autograd.grad(second, (*inputs, g, *r), s)
    return (output, *first, *second, *third)


@pytest.mark.cuda
def test_projected_convolution_through_third_order(mode):
    torch.manual_seed(19)
    tp = TensorProduct(
        "5x0e + 5x1o + 3x1o",
        "2x0e + 1x1o",
        "5x0e + 3x1o + 1x2e",
        [(0, 0, 0, mode, True), (1, 1, 0, mode, True), (2, 0, 1, mode, True)],
        internal_weights=False,
        shared_weights=False,
    )
    op = TensorProductConv(tp).op
    src = torch.tensor([0, 2, 1, 1, 3, 0, 3, 4], device="cuda")
    dst = torch.tensor([0, 0, 1, 1, 1, 3, 3, 4], device="cuda")
    graph = make_graph(src, dst, 6)
    radial_dim = 7
    inputs = tuple(
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (6, tp.irreps_in1.dim),
            (src.numel(), tp.irreps_in2.dim),
            (src.numel(), radial_dim),
            (tp.weight_numel, radial_dim),
        )
    )
    g = torch.randn(6, tp.irreps_out.dim, device="cuda", requires_grad=True)
    r = tuple(torch.randn_like(x, requires_grad=True) for x in inputs)
    s = tuple(torch.randn_like(x) for x in (*inputs, g))
    def convolution(x, edge, phi, projection):
        return tensor_product_conv(
            x, edge, graph=graph, config=op, radial_features=phi, projection_weight=projection,
        )

    actual = mixed_gradients(convolution(*inputs), inputs, g, r, s)

    x_ref, y_ref, phi_ref, projection_ref = (x.detach().double().requires_grad_() for x in inputs)
    g_ref = g.detach().double().requires_grad_()
    r_ref = tuple(v.detach().double().requires_grad_() for v in r)
    tp_ref = deepcopy(tp).double().cuda()
    messages = tp_ref(x_ref[src], y_ref, torch.nn.functional.linear(phi_ref, projection_ref))
    reference = messages.new_zeros(g.shape).index_add(0, dst, messages)
    expected = mixed_gradients(
        reference,
        (x_ref, y_ref, phi_ref, projection_ref),
        g_ref,
        r_ref,
        tuple(v.double() for v in s),
    )
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

    x, *frozen = inputs
    frozen_output = convolution(x, *(v.detach() for v in frozen))
    (dx,) = torch.autograd.grad(frozen_output, x, g)
    torch.testing.assert_close(dx, actual[1])

    for flags in ((True, True, True, False), (True, False, True, True), (False, True, True, True)):
        values = tuple(value.detach().requires_grad_(flag) for value, flag in zip(inputs, flags))
        selected = tuple(value for value, flag in zip(values, flags) if flag)
        first_directions = tuple(torch.randn_like(value, requires_grad=True) for value in selected)
        second_directions = tuple(torch.randn_like(value) for value in (*selected, g))
        result = mixed_gradients(
            convolution(*values), selected, g, first_directions, second_directions
        )

        reference_values = tuple(
            value.detach().double().requires_grad_(flag) for value, flag in zip(values, flags)
        )
        reference_selected = tuple(value for value, flag in zip(reference_values, flags) if flag)
        xr, yr, phir, pr = reference_values
        messages = tp_ref(xr[src], yr, torch.nn.functional.linear(phir, pr))
        output = messages.new_zeros(g.shape).index_add(0, dst, messages)
        expected = mixed_gradients(
            output,
            reference_selected,
            g_ref,
            tuple(value.double() for value in first_directions),
            tuple(value.double() for value in second_directions),
        )
        for got, want in zip(result, expected):
            torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)


def compilation_case(mode, channels):
    irreps = f"{channels}x0e + {channels}x1o"
    instructions = [
        (0, 0, 0, mode, True),
        (1, 1, 0, mode, True),
        (0, 1, 1, mode, True),
        (1, 0, 1, mode, True),
    ]
    module = TensorProductConv(
        irreps, "1x0e + 1x1o", irreps, instructions,
        internal_weights=False, shared_weights=False, dtype=torch.float32,
    )
    projection = (torch.randn(module.weight_numel, 16, device="cuda") * 0.3).requires_grad_()
    samples = []
    for rows, edges in ((7, 17), (19, 41)):
        values = tuple(
            (torch.randn(shape, device="cuda") * 0.3).requires_grad_()
            for shape in (
                (rows, module.irreps_in1.dim),
                (edges, module.irreps_in2.dim),
                (edges, 16),
            )
        )
        src = (torch.arange(edges, device="cuda") * 3 + 1) % rows
        dst = (torch.arange(edges, device="cuda") % rows).sort().values
        x, edge, phi = values
        samples.append(((x, edge), {
            "graph": make_graph(src, dst, rows),
            "radial_features": phi,
            "projection_weight": projection,
        }))
    return module, samples


@pytest.mark.cuda
@pytest.mark.parametrize("channels", (4, 8))
def test_compile(mode, channels):
    module, samples = compilation_case(mode, channels)
    assert_compiled(module, samples)
    compiled = torch.compile(
        module, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False},
    )
    with torch.no_grad():
        for values, kwargs in samples:
            torch.testing.assert_close(compiled(*values, **kwargs), module(*values, **kwargs))


@pytest.mark.cuda
def test_projection_validation_and_wide_offsets(mode):
    module, samples = compilation_case(mode, 4)
    values, kwargs = samples[0]
    graph = kwargs["graph"]
    cpu_graph = make_graph(graph.src.cpu(), graph.dst.cpu(), graph.num_nodes)
    with pytest.raises(ValueError, match="same CUDA device"):
        module(*values, **{**kwargs, "graph": cpu_graph})
    with pytest.raises(ValueError, match="FP32"):
        module(values[0], values[1].double(), **kwargs)

    module.op.prepare_indexing()
    operator = module.op.index64_operator

    def run(x, edge, phi, projection, topology):
        return tensor_product_conv(
            x, edge, graph=topology, config=operator, radial_features=phi, projection_weight=projection,
        )

    inputs = (*values, kwargs["radial_features"], kwargs["projection_weight"], graph)
    with torch.no_grad():
        expected = module(*values, **kwargs)
        torch.testing.assert_close(run(*inputs), expected)
        compiled = torch.compile(run, fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(*inputs), expected)


@pytest.mark.cuda
def test_compiled_function_and_force(mode):
    module, samples = compilation_case(mode, 4)
    values, kwargs = samples[0]
    graph = kwargs["graph"]
    instructions = [
        (i.i_in1, i.i_in2, i.i_out, i.connection_mode, i.has_weight) for i in module.instructions
    ]

    irreps_in1, irreps_in2, irreps_out = map(
        str, (module.irreps_in1, module.irreps_in2, module.irreps_out)
    )

    def energy(x, edge, phi, projection):
        return tensor_product_conv(
            x, edge, graph=graph, radial_features=phi, projection_weight=projection,
            irreps_in1=irreps_in1,
            irreps_in2=irreps_in2,
            irreps_out=irreps_out,
            instructions=instructions,
        )

    def predictions(x, edge, phi, projection):
        output = energy(x, edge, phi, projection)
        force = -torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
        return output, force

    args = (*values, kwargs["radial_features"], kwargs["projection_weight"])
    torch._dynamo.reset()
    cached_tensor_product.cache_clear()
    compiled_forward = torch.compile(energy, fullgraph=True, options={"triton.cudagraphs": False})
    with torch.no_grad():
        actual_forward = compiled_forward(*args)
    expected = predictions(*args)
    torch.testing.assert_close(actual_forward, expected[0])
    with torch.no_grad():
        torch.testing.assert_close(actual_forward, module(*values, **kwargs))
    traced = make_fx(predictions, tracing_mode="fake", _allow_non_fake_inputs=True)(*args)
    traced.graph.eliminate_dead_code()
    traced.recompile()
    compiled = torch.compile(traced, fullgraph=True, options={"triton.cudagraphs": False})
    with torch.no_grad():
        actual = compiled(*args)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)


@pytest.mark.cuda
def test_cold_function_make_fx(mode):
    """Keep static initialization out of the first ProxyTensor trace."""
    script = """
import sys

import torch
from e3nn.o3 import TensorProduct
from torch.fx.experimental.proxy_tensor import make_fx

from LunaEquivariance import make_graph, tensor_product_conv
from LunaEquivariance.lunatp.interface import cached_tensor_product
from tests.testing_utils import assert_reference_close, fp64


torch.manual_seed(731)
mode = sys.argv[1]
instructions = [(0, 0, 0, mode, True), (1, 1, 0, mode, True),
                (0, 1, 1, mode, True), (1, 0, 1, mode, True)]
reference = TensorProduct(
    "4x0e + 4x1o", "1x0e + 1x1o", "4x0e + 4x1o", instructions,
    internal_weights=False, shared_weights=False,
)
values = tuple((torch.randn(shape, device="cuda") * 0.3).requires_grad_()
               for shape in ((7, 16), (17, 4), (17, 16), (reference.weight_numel, 16)))
src = (torch.arange(17, device="cuda") * 3 + 1) % 7
dst = (torch.arange(17, device="cuda") % 7).sort().values
graph = make_graph(src, dst, 7)
cached_tensor_product.cache_clear()
assert cached_tensor_product.cache_info().currsize == 0


def predictions(x, edge, phi, projection):
    output = tensor_product_conv(
        x, edge, graph=graph, radial_features=phi, projection_weight=projection,
        irreps_in1="4x0e + 4x1o", irreps_in2="1x0e + 1x1o",
        irreps_out="4x0e + 4x1o", instructions=instructions,
    )
    first = torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
    return output, first


traced = make_fx(predictions, tracing_mode="fake", _allow_non_fake_inputs=True)(*values)
print("cold_function_make_fx: PASS", flush=True)
traced.graph.eliminate_dead_code()
traced.recompile()
compiled = torch.compile(traced, fullgraph=True, options={"triton.cudagraphs": False})
with torch.no_grad():
    actual = compiled(*values)

reference = reference.double().cuda()
x, edge, phi, projection = fp64(values)
messages = reference(x[src], edge, torch.nn.functional.linear(phi, projection))
output = messages.new_zeros(actual[0].shape).index_add(0, dst, messages)
first = torch.autograd.grad(output.square().sum(), x)[0]
for value, expected in zip(actual, (output, first)):
    assert_reference_close(value, expected)
print("cold_function_make_fx_compiled_forward_and_first: PASS", flush=True)
"""
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment["PYTHONPATH"] = os.pathsep.join(map(str, sys.path))
    result = subprocess.run(
        [sys.executable, "-c", script, mode],
        env=environment,
        text=True,
        capture_output=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("frozen_projection", (False, True))
def test_compiled_mixed_derivative_training(mode, frozen_projection):
    """Train on energy, feature/radial response and second response together."""
    module, samples = compilation_case(mode, 4)
    values, kwargs = samples[0]
    graph = kwargs["graph"]
    projection = kwargs["projection_weight"].requires_grad_(not frozen_projection)

    def predictions(x, edge, phi, projection):
        output = tensor_product_conv(
            x, edge, graph=graph, config=module.op, radial_features=phi, projection_weight=projection,
        )
        first_x, first_phi = torch.autograd.grad(
            output.square().sum(), (x, phi), create_graph=True,
        )
        second = torch.autograd.grad(first_x.sum(), x, create_graph=True)[0]
        return output, first_x, first_phi, second

    args = (*values, kwargs["radial_features"], projection)
    predictions(*args)
    traced = make_fx(predictions, tracing_mode="fake", _allow_non_fake_inputs=True)(*args)
    traced.graph.eliminate_dead_code()
    traced.recompile()
    calls = [node for node in traced.graph.nodes if node.op == "call_function"]
    if mode == "uvu":
        backward_nodes = [node for node in calls if str(node.target) == "lunatp.uvuconv_weight_backward.default"]
        assert backward_nodes
        assert all(node.args[-2][3] is (not frozen_projection) for node in backward_nodes)
    else:
        backward_nodes = [node for node in calls
                          if str(node.target) == "lunatp.uvwconv_weight_affine.default" and node.args[-3] == 1]
        assert backward_nodes
        assert all((3 in node.args[-2]) is (not frozen_projection) for node in backward_nodes)
    compiled = torch.compile(traced, fullgraph=True, options={"triton.cudagraphs": False})
    actual = compiled(*args)

    ref_x, ref_edge, ref_phi, ref_projection = fp64(args)
    instructions = [
        (i.i_in1, i.i_in2, i.i_out, i.connection_mode, i.has_weight) for i in module.instructions
    ]
    reference = (
        TensorProduct(
            str(module.irreps_in1),
            str(module.irreps_in2),
            str(module.irreps_out),
            instructions,
            internal_weights=False,
            shared_weights=False,
        )
        .double()
        .cuda()
    )
    messages = reference(ref_x[graph.src.long()], ref_edge, torch.nn.functional.linear(ref_phi, ref_projection))
    output = messages.new_zeros(actual[0].shape).index_add(0, graph.dst.long(), messages)
    first_x, first_phi = torch.autograd.grad(
        output.square().sum(), (ref_x, ref_phi), create_graph=True,
    )
    second = torch.autograd.grad(first_x.sum(), ref_x, create_graph=True)[0]
    expected = (output, first_x, first_phi, second)
    # Frozen projection still permits training the features.
    target = values[0] if frozen_projection else projection
    ref_target = ref_x if frozen_projection else ref_projection
    gradient = torch.autograd.grad(sum(value.square().mean() for value in actual), target)[0]
    ref_gradient = torch.autograd.grad(
        sum(value.square().mean() for value in expected), ref_target
    )[0]
    for value, wanted in zip((*actual, gradient), (*expected, ref_gradient)):
        assert_reference_close(value, wanted)
    assert projection.grad is None


@pytest.mark.cuda
def test_aoti(mode, tmp_path):
    """Use the public graph argument and load both configurations in a fresh process."""
    fixtures = []
    torch._dynamo.reset()
    for index, channels in enumerate((4, 8)):
        module, samples = compilation_case(mode, channels)
        values, kwargs = samples[0]
        graph = kwargs["graph"]
        records = []
        for topology in (
            graph,
            make_graph(
                (graph.src + 1) % graph.num_nodes,
                ((graph.dst + 2) % graph.num_nodes).sort().values,
                graph.num_nodes,
            ),
        ):
            with torch.no_grad():
                expected = module(*values, **{**kwargs, "graph": topology})
            records.append(
                {
                    "values": tuple(value.detach().cpu() for value in values),
                    "radial_features": kwargs["radial_features"].detach().cpu(),
                    "projection_weight": kwargs["projection_weight"].detach().cpu(),
                    "src": topology.src.cpu(),
                    "dst": topology.dst.cpu(),
                    "expected": expected.cpu(),
                }
            )
        with torch.no_grad():
            exported = torch.export.export(module, values, kwargs, strict=True)
        op_name = "uvuconv_weight_forward" if mode == "uvu" else "uvwconv_weight_affine"
        assert any(
            node.op == "call_function"
            and str(node.target) == f"lunatp.{op_name}.default"
            for node in exported.graph.nodes
        )
        package = tmp_path / f"operator_{index}.pt2"
        torch._inductor.aoti_compile_and_package(exported, package_path=str(package))
        fixtures.append((str(package), records))
    fixture_path = tmp_path / "inputs.pt"
    torch.save(fixtures, fixture_path)
    script = """
import sys
import torch
import torch._inductor.codecache
import LunaEquivariance as luna

registry = {name for name in torch._C._dispatch_get_all_op_names()
            if name.startswith(('lunaeq::', 'lunaeq_graph::', 'lunatp::'))}
fixtures = torch.load(sys.argv[1], weights_only=True)
models = [torch._inductor.aoti_load_package(path) for path, _ in fixtures]
for index in (*range(len(models)), *reversed(range(len(models)))):
    for record in fixtures[index][1]:
        values = tuple(value.cuda() for value in record['values'])
        graph = luna.make_graph(record['src'].cuda(), record['dst'].cuda(), values[0].shape[0])
        with torch.no_grad():
            actual = models[index](
                *values, graph=graph,
                radial_features=record["radial_features"].cuda(),
                projection_weight=record["projection_weight"].cuda(),
            )
        torch.testing.assert_close(actual.cpu(), record['expected'], atol=3e-5, rtol=3e-4)
assert registry == {name for name in torch._C._dispatch_get_all_op_names()
                    if name.startswith(('lunaeq::', 'lunaeq_graph::', 'lunatp::'))}
"""
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment["PYTHONPATH"] = os.pathsep.join(map(str, sys.path))
    result = subprocess.run(
        [sys.executable, "-c", script, str(fixture_path)],
        env=environment,
        text=True,
        capture_output=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
