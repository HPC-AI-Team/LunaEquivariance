import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from LunaEquivariance import TensorProductConv, make_graph, tensor_product_conv
from LunaEquivariance.utils.testing import check_compatibility


def test_radial_projection_requires_both_inputs():
    x = torch.empty(0)
    with pytest.raises(ValueError, match="both radial_features and projection_weight"):
        tensor_product_conv(x, x, graph=None, radial_features=x)
    with pytest.raises(ValueError, match="either weight"):
        tensor_product_conv(x, x, x, graph=None, radial_features=x, projection_weight=x)


@pytest.mark.cuda
@pytest.mark.parametrize("mode,bias", [("uvu", False), ("uvu", True), ("uvw", False), ("uvw", True)])
def test_radial_projection_matches_explicit_weight(mode, bias):
    torch.manual_seed(731)
    out_irreps = "4x0e" if mode == "uvu" else "6x0e"
    instructions = [(0, 0, 0, mode, True)]
    conv = TensorProductConv(
        "4x0e", "1x0e", out_irreps, instructions,
        internal_weights=False, shared_weights=False,
    ).cuda()
    last = torch.nn.Linear(7, conv.weight_numel, bias=bias, device="cuda")
    src = torch.tensor([1, 2, 0, 2, 1], device="cuda")
    dst = torch.tensor([0, 0, 1, 1, 2], device="cuda")
    graph = make_graph(src, dst, 3)
    x = torch.randn(3, 4, device="cuda", requires_grad=True)
    edge = torch.randn(5, 1, device="cuda", requires_grad=True)
    h = torch.randn(5, 7, device="cuda", requires_grad=True)
    operands = (x, edge, h, *last.parameters())

    def functional(x, edge, h, weight, bias=None):
        return tensor_product_conv(
            x, edge, graph=graph, radial_features=h, projection_weight=weight, projection_bias=bias,
            irreps_in1="4x0e", irreps_in2="1x0e", irreps_out=out_irreps,
            instructions=instructions,
        )

    inputs = (x, edge, h, last.weight, last.bias)
    traced = make_fx(functional, tracing_mode="fake", _allow_non_fake_inputs=True)(*inputs)
    suffix = "affine" if bias or mode == "uvw" else "forward"
    ops = [str(node.target) for node in traced.graph.nodes if node.op == "call_function"]
    assert f"lunatp.{mode}conv_weight_{suffix}.default" in ops

    with pytest.raises(ValueError, match="projection_weight"):
        conv(x, edge, graph=graph, radial_features=h, projection_weight=last.weight.T)

    expected = conv(x, edge, last(h), graph=graph)
    actual = conv(
        x, edge, graph=graph, radial_features=h,
        projection_weight=last.weight, projection_bias=last.bias,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(traced(*inputs), expected)
    compiled = torch.compile(functional, fullgraph=True)
    torch.testing.assert_close(compiled(*inputs), expected)
    grads = torch.autograd.grad(actual.square().sum(), operands)
    expected_grads = torch.autograd.grad(expected.square().sum(), operands)
    for grad, reference in zip(grads, expected_grads):
        torch.testing.assert_close(grad, reference, atol=3e-5, rtol=3e-4)

    report = check_compatibility(
        conv, (x, edge),
        kwargs=dict(
            graph=graph, radial_features=h,
            projection_weight=last.weight, projection_bias=last.bias,
        ),
        warmup=0, repeats=1, atol=3e-5, rtol=3e-4, verbose=False,
    )
    assert report["passed"], report["errors"]
