"""UVW graph convolution and autograd bindings."""

from types import SimpleNamespace

import torch

from ....utils import is_compiling
from ...graph import LunaTPGraph, get_graph_with_int64_offsets
from ...utils.layout import select_indexing, compiled_config, compiled_operator
from ...utils.runtime import prepare_gradient
from .kernels.forward import run as run_forward
from .kernels.backward import run as run_backward
from .kernels.double_backward import run as run_double_backward
from .kernels.triple_backward import run as run_triple_backward, run_envelope_backward
from .kernels_projection.affine import run_affine
from .kernels_projection.forward import run as run_projection_forward
from .kernels_projection.backward import run as run_projection_backward
from .kernels_projection.double_backward import run as run_projection_double_backward
from .kernels_projection.triple_backward import run as run_projection_triple_backward
from .kernels.utils import get_backward_node_limit, get_uvw_conv_tr_grid_tasks


__all__ = ["lunatp_uvw_conv_func"]


@torch.library.custom_op("lunatp::uvw_conv_forward", mutates_args=(),
    schema="(Tensor x, Tensor y, Tensor w, Tensor? env, Tensor?[] tables, SymInt num_nodes, str config) -> Tensor")
def conv_forward(x, y, w, env, tables, num_nodes, config: str):
    op = compiled_operator(config)
    graph = SimpleNamespace(
        src=tables[0], dst=tables[1], dst_rowptr=tables[2],
        src_rowptr=tables[3], edge_ids_by_src=tables[4],
        edge_ids_by_dst=tables[5], num_nodes=num_nodes,
    )
    return run_forward(op, x, y, w, graph=graph, env=env)


@conv_forward.register_fake
def conv_forward_fake(x, y, w, env, tables, num_nodes, config: str):
    return x.new_empty((num_nodes, compiled_config(config)["out_dim"]))


@torch.library.custom_op("lunatp::uvw_conv_backward", mutates_args=(),
    schema="(Tensor x, Tensor y, Tensor w, Tensor? env, Tensor g, Tensor?[] tables, SymInt num_nodes, bool[] needs, str config) -> (Tensor?, Tensor?, Tensor?, Tensor?)")
def conv_backward(x, y, w, env, g, tables, num_nodes, needs, config: str):
    op = compiled_operator(config)
    graph = SimpleNamespace(
        src=tables[0], dst=tables[1], dst_rowptr=tables[2],
        src_rowptr=tables[3], edge_ids_by_src=tables[4],
        edge_ids_by_dst=tables[5], num_nodes=num_nodes,
    )
    if env is None:
        dx, dy, dw = run_backward(op, x, y, w, g, graph=graph, needs=needs[:3])
        de = None
    else:
        dx, dy, dw, de = run_envelope_backward(
            op, 1, (x, y, w, g, env), graph, needs=needs
        )
    return (
        pad_node_gradient(dx, x) if needs[0] else None,
        dy if needs[1] else None,
        dw if needs[2] else None,
        de if needs[3] else None,
    )


@conv_backward.register_fake
def conv_backward_fake(x, y, w, env, g, tables, num_nodes, needs, config: str):
    return tuple(torch.empty_like(value, memory_format=torch.contiguous_format) if need and value is not None else None
                 for value, need in zip((x, y, w, env), needs))


@torch.library.custom_op("lunatp::uvw_conv_double_backward", mutates_args=(),
    schema="(Tensor x, Tensor y, Tensor w, Tensor? env, Tensor g, Tensor? rx, Tensor? ry, Tensor? rw, Tensor? re, Tensor?[] tables, SymInt num_nodes, bool[] needs, str config) -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)")
def conv_double_backward(x, y, w, env, g, rx, ry, rw, re, tables, num_nodes, needs, config: str):
    op = compiled_operator(config)
    graph = SimpleNamespace(
        src=tables[0], dst=tables[1], dst_rowptr=tables[2],
        src_rowptr=tables[3], edge_ids_by_src=tables[4],
        edge_ids_by_dst=tables[5], num_nodes=num_nodes,
    )
    if env is None:
        hx, hy, hw, hg = run_double_backward(
            op, x, y, w, g, rx, ry, rw, graph=graph,
            needs=(*needs[:3], needs[4]),
        )
        he = None
    else:
        hx, hy, hw, hg, he = run_envelope_backward(
            op, 2, (x, y, w, g, env, rx, ry, rw, re), graph,
            needs=(*needs[:3], needs[4], needs[3]),
        )
    return (
        pad_node_gradient(hx, x) if needs[0] else None,
        hy if needs[1] else None,
        hw if needs[2] else None,
        he if needs[3] else None,
        hg if needs[4] else None,
    )


@conv_double_backward.register_fake
def conv_double_backward_fake(x, y, w, env, g, rx, ry, rw, re, tables, num_nodes, needs, config: str):
    return tuple(torch.empty_like(value, memory_format=torch.contiguous_format) if need and value is not None else None
                 for value, need in zip((x, y, w, env, g), needs))


@torch.library.custom_op("lunatp::uvw_conv_triple_backward", mutates_args=(),
    schema="(Tensor x, Tensor y, Tensor w, Tensor? env, Tensor g, Tensor? rx, Tensor? ry, Tensor? rw, Tensor? re, Tensor? sx, Tensor? sy, Tensor? sw, Tensor? sg, Tensor? se, Tensor?[] tables, SymInt num_nodes, bool[] needs, str config) -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)")
def conv_triple_backward(x, y, w, env, g, rx, ry, rw, re, sx, sy, sw, sg, se, tables, num_nodes, needs, config: str):
    op = compiled_operator(config)
    graph = SimpleNamespace(
        src=tables[0], dst=tables[1], dst_rowptr=tables[2],
        src_rowptr=tables[3], edge_ids_by_src=tables[4],
        edge_ids_by_dst=tables[5], num_nodes=num_nodes,
    )
    if env is None:
        dx, dy, dw, dg, drx, dry, drw = run_triple_backward(
            op, x, y, w, g, rx, ry, rw, sx, sy, sw, sg,
            graph=graph, needs=(*needs[:3], needs[4], *needs[5:8]),
        )
        de = dre = None
    else:
        dx, dy, dw, dg, de, drx, dry, drw, dre = run_envelope_backward(
            op, 3, (x, y, w, g, env, rx, ry, rw, re, sx, sy, sw, sg, se), graph,
            needs=(*needs[:3], needs[4], needs[3], *needs[5:9]),
        )
    return (
        pad_node_gradient(dx, x) if needs[0] else None,
        dy if needs[1] else None,
        dw if needs[2] else None,
        de if needs[3] else None,
        dg if needs[4] else None,
        pad_node_gradient(drx, rx) if needs[5] else None,
        dry if needs[6] else None,
        drw if needs[7] else None,
        dre if needs[8] else None,
    )


@conv_triple_backward.register_fake
def conv_triple_backward_fake(x, y, w, env, g, rx, ry, rw, re, sx, sy, sw, sg, se, tables, num_nodes, needs, config: str):
    return tuple(torch.empty_like(value, memory_format=torch.contiguous_format) if need and value is not None else None
                 for value, need in zip((x, y, w, env, g, rx, ry, rw, re), needs))


def setup_forward(ctx, inputs, output):
    x, y, w, env, tables, ctx.num_nodes, ctx.config = inputs
    ctx.save_for_backward(x, y, w, env, *tables)
    ctx.table_grad = None if any(table is None for table in tables) else [None] * len(tables)
    ctx.set_materialize_grads(False)


def setup_backward(ctx, inputs, output):
    ctx.config, ctx.num_nodes = inputs[-1], inputs[-3]
    tables = inputs[-4]
    ctx.save_for_backward(*inputs[:-4], *tables)
    ctx.table_grad = None if any(table is None for table in tables) else [None] * len(tables)
    ctx.set_materialize_grads(False)


def forward_backward(ctx, g):
    x, y, w, env, *tables = ctx.saved_tensors
    g = x.new_zeros((ctx.num_nodes, compiled_config(ctx.config)["out_dim"])) if g is None else g.contiguous()
    result = conv_backward(x, y, w, env, g, tables, ctx.num_nodes,
                           list(ctx.needs_input_grad[:4]), ctx.config)
    return *result, ctx.table_grad, None, None


def backward_backward(ctx, rx, ry, rw, re):
    x, y, w, env, g, *tables = ctx.saved_tensors
    shared_weights = compiled_config(ctx.config)["weight_mode"] == "shared"
    rx, ry, rw = (prepare_gradient(value, template)
                  if value is not None or shared_weights else None
                  for value, template in zip((rx, ry, rw), (x, y, w)))
    re = (prepare_gradient(re, env)
          if env is not None and (re is not None or shared_weights) else None)
    result = conv_double_backward(x, y, w, env, g, rx, ry, rw, re,
                                  tables, ctx.num_nodes, list(ctx.needs_input_grad[:5]), ctx.config)
    return *result, ctx.table_grad, None, None, None


def double_backward_backward(ctx, sx, sy, sw, se, sg):
    x, y, w, env, g, rx, ry, rw, re, *tables = ctx.saved_tensors
    shared_weights = compiled_config(ctx.config)["weight_mode"] == "shared"
    sx, sy, sw, sg = (prepare_gradient(value, template)
                      if value is not None or shared_weights else None
                      for value, template in zip((sx, sy, sw, sg), (x, y, w, g)))
    se = (prepare_gradient(se, env)
          if env is not None and (se is not None or shared_weights) else None)
    result = conv_triple_backward(x, y, w, env, g, rx, ry, rw, re,
                                  sx, sy, sw, sg, se, tables, ctx.num_nodes,
                                  list(ctx.needs_input_grad[:9]), ctx.config)
    return *result, ctx.table_grad, None, None, None


conv_forward.register_autograd(forward_backward, setup_context=setup_forward)

conv_backward.register_autograd(backward_backward, setup_context=setup_backward)

conv_double_backward.register_autograd(double_backward_backward, setup_context=setup_backward)


def pad_node_gradient(gradient, template):
    if gradient is not None and gradient.shape[0] != template.shape[0]:
        return torch.nn.functional.pad(
            gradient, (0, 0, 0, template.shape[0] - gradient.shape[0])
        )
    return gradient


@torch.compiler.assume_constant_result
def compiled_backward_node_limit(config, device):
    return get_backward_node_limit(compiled_operator(config), device)


def needs_wide_node_index(op, x, *, compiling=False):
    nodes = x.shape[0]
    if not compiling and nodes <= op.index_node_limit:
        return False
    if torch.compiler.is_compiling():
        backward_limit = compiled_backward_node_limit(op._torch_config, x.device)
    else:
        backward_limit = get_backward_node_limit(op, x.device)
    # Use one shape guard so an exported graph can span the conservative bound.
    return nodes > min(op.forward_node_limit, backward_limit)


def lunatp_uvw_conv_func(
    op,
    x,
    edge_attr,
    weight=None,
    *,
    graph: LunaTPGraph,
    env=None,
):
    """Aggregate UVW edge messages with derivatives through third order.

    Args:
        op: Initialized UVW convolution operator.
        x: Node features [input_nodes, in1_dim].
        edge_attr: Edge attributes [num_edges, in2_dim].
        weight: External weights [num_edges, weight_numel] or shared weights
            [weight_numel]. Shared weights are supplied explicitly.
        graph: Shared topology prepared with make_graph.
            x must contain all graph nodes. Edge inputs follow its ordering convention.
        env: Optional edge scalars [num_edges] or [num_edges, 1] multiplying edge messages.

    Returns:
        Aggregated node output of shape [num_nodes, out_dim].

    Features, weights and env share one CUDA device and the operator's
    FP32/FP64 dtype. Shared and external weights support all mixed derivatives,
    including env.
    """
    compiling = is_compiling()
    if (graph.src_rowptr.dtype == torch.int64 or needs_wide_node_index(op, x, compiling=compiling)
            or edge_attr.shape[0] > op.index_edge_limit):
        op = select_indexing(op, x.shape[0], edge_attr.shape[0])
    if op.index_bits == 64:
        graph = get_graph_with_int64_offsets(graph, cache=not compiling)
    x = x.contiguous()
    edge_attr = edge_attr.contiguous()
    weight = weight.contiguous()
    if env is not None:
        if env.ndim == 1:
            env = env.unsqueeze(-1)
        env = env.contiguous()
    if compiling:
        tables = [
            graph.src, graph.dst, graph.dst_rowptr, graph.src_rowptr,
            graph.edge_ids_by_src, graph.edge_ids_by_dst,
        ]
        return torch.ops.lunatp.uvw_conv_forward.default(
            x, edge_attr, weight, env, tables, graph.num_nodes, op._torch_config,
        )
    return UVWConvForward.apply(op, x, edge_attr, weight, graph, env)


class UVWConvForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, x, edge_attr, weight, graph, env):
        ctx.op, ctx.graph = op, graph
        ctx.save_for_backward(x, edge_attr, weight, env)
        if env is not None:
            ctx.set_materialize_grads(False)
        return run_forward(op, x, edge_attr, weight, graph=graph, env=env)

    @staticmethod
    def backward(ctx, grad_out):
        op, graph = ctx.op, ctx.graph
        x, edge_attr, weight, env = ctx.saved_tensors
        grad_out = (x.new_zeros((graph.num_nodes, op.meta["out_dim"]))
                    if grad_out is None else grad_out.contiguous())
        needs = ctx.needs_input_grad
        if torch.is_grad_enabled():
            result = UVWConvBackward.apply(op, x, edge_attr, weight, grad_out, graph, env)
        elif env is not None:
            result = run_envelope_backward(
                op, 1, (x, edge_attr, weight, grad_out, env), graph,
                needs=(*needs[1:4], needs[5]),
            )
        else:
            result = run_backward(
                op, x, edge_attr, weight, grad_out, graph=graph, needs=needs[1:4],
            )
        dx, dy, dw = result[:3]
        de = result[3] if env is not None else None
        return (
            None,
            pad_node_gradient(dx, x) if needs[1] else None,
            dy if needs[2] else None,
            dw if needs[3] else None,
            None,
            de if needs[5] else None,
        )


class UVWConvBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, x, edge_attr, weight, grad_out, graph, env):
        ctx.op, ctx.graph = op, graph
        ctx.save_for_backward(x, edge_attr, weight, grad_out, env)
        if env is not None or op.weight_mode != "shared":
            ctx.set_materialize_grads(False)
        if env is not None:
            result = run_envelope_backward(
                op, 1, (x, edge_attr, weight, grad_out, env), graph,
                needs=(*ctx.needs_input_grad[1:4], ctx.needs_input_grad[6]),
            )
        else:
            result = run_backward(
                op, x, edge_attr, weight, grad_out, graph=graph,
                needs=ctx.needs_input_grad[1:4],
            )
        return pad_node_gradient(result[0], x), *result[1:]

    @staticmethod
    def backward(ctx, rx, ry, rw, re=None):
        op, graph = ctx.op, ctx.graph
        x, edge_attr, weight, grad_out, env = ctx.saved_tensors
        rx, ry, rw = (
            prepare_gradient(value, template)
            if value is not None or op.weight_mode == "shared" else None
            for value, template in zip((rx, ry, rw), (x, edge_attr, weight))
        )
        if env is not None:
            re = prepare_gradient(re, env) if re is not None or op.weight_mode == "shared" else None
        needs = ctx.needs_input_grad
        if torch.is_grad_enabled():
            result = UVWConvDoubleBackward.apply(
                op, x, edge_attr, weight, grad_out, rx, ry, rw, graph, env, re
            )
        elif env is not None:
            result = run_envelope_backward(
                op, 2, (x, edge_attr, weight, grad_out, env, rx, ry, rw, re), graph,
                needs=(*needs[1:5], needs[6]),
            )
        else:
            result = run_double_backward(
                op, x, edge_attr, weight, grad_out, rx, ry, rw,
                graph=graph, needs=needs[1:5],
            )
        gx, gy, gw, gg = result[:4]
        ge = result[4] if env is not None else None
        return (
            None,
            pad_node_gradient(gx, x) if needs[1] else None,
            gy if needs[2] else None,
            gw if needs[3] else None,
            gg if needs[4] else None,
            None,
            ge if needs[6] else None,
        )


class UVWConvDoubleBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, x, edge_attr, weight, grad_out, rx, ry, rw, graph, env, re):
        ctx.op, ctx.graph = op, graph
        ctx.save_for_backward(x, edge_attr, weight, grad_out, rx, ry, rw, env, re)
        if env is not None or op.weight_mode != "shared":
            ctx.set_materialize_grads(False)
        if env is not None:
            result = run_envelope_backward(
                op, 2, (x, edge_attr, weight, grad_out, env, rx, ry, rw, re), graph,
                needs=(*ctx.needs_input_grad[1:5], ctx.needs_input_grad[9]),
            )
        else:
            result = run_double_backward(
                op, x, edge_attr, weight, grad_out, rx, ry, rw, graph=graph,
                needs=ctx.needs_input_grad[1:5],
            )
        return pad_node_gradient(result[0], x), *result[1:]

    @staticmethod
    def backward(ctx, bx, by, bw, bg, be=None):
        op, graph = ctx.op, ctx.graph
        x, edge_attr, weight, grad_out, rx, ry, rw, env, re = ctx.saved_tensors
        bx, by, bw, bg = (
            prepare_gradient(value, template)
            if value is not None or op.weight_mode == "shared" else None
            for value, template in zip((bx, by, bw, bg), (x, edge_attr, weight, grad_out))
        )
        needs = ctx.needs_input_grad
        if env is not None:
            be = prepare_gradient(be, env) if be is not None or op.weight_mode == "shared" else None
            gx, gy, gw, gg, ge, grx, gry, grw, gre = run_envelope_backward(
                op, 3, (x, edge_attr, weight, grad_out, env, rx, ry, rw, re, bx, by, bw, bg, be),
                graph, needs=(*needs[1:5], needs[9], *needs[5:8], needs[10]),
            )
        else:
            gx, gy, gw, gg, grx, gry, grw = run_triple_backward(
                op, x, edge_attr, weight, grad_out, rx, ry, rw, bx, by, bw, bg,
                graph=graph, needs=needs[1:8],
            )
            ge = gre = None
        return (
            None,
            pad_node_gradient(gx, x) if needs[1] else None,
            gy if needs[2] else None,
            gw if needs[3] else None,
            gg if needs[4] else None,
            pad_node_gradient(grx, rx) if needs[5] else None,
            gry if needs[6] else None,
            grw if needs[7] else None,
            None,
            ge if needs[9] else None,
            gre if needs[10] else None,
        )


# Fused weight projection.

@torch.compiler.assume_constant_result
def fused_edge_index_limit(meta):
    specs = meta["generated_specs"]
    limit = (1 << 31) - 1024
    edge_stride = max(1, meta["in2_dim"])
    # Double backward flattens edge tiles and pairs of weight tiles into grid.x.
    tiles = sum((spec["path_channels"] * spec["out_channels"] + 31) // 32 for spec in specs)
    graph_limit = 32 * (limit // max(1, (tiles + 1) // 2))
    if tiles > 65535:
        # Retain the conservative dispatch for grids with large path tables.
        edge_stride *= sum((spec["in_channels"] + 31) // 32 for spec in specs)
    grid_span = get_uvw_conv_tr_grid_tasks(meta) if specs else 1
    return min(limit // max(edge_stride, grid_span), graph_limit)


def _projected_conv(
    x: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_features: torch.Tensor,
    projection: torch.Tensor,
    *,
    graph: LunaTPGraph,
    config,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    compiling = is_compiling()
    if (graph.src_rowptr.dtype == torch.int64 or needs_wide_node_index(config, x, compiling=compiling)
            or (edge_attr.shape[0] > config.index_edge_limit
                and edge_attr.shape[0] > fused_edge_index_limit(config.meta))
            or edge_features.numel() > 2**31 - 1 or projection.numel() > 2**31 - 1):
        config = select_indexing(config, x.shape[0], edge_attr.shape[0])
    if config.index_bits == 64:
        graph = get_graph_with_int64_offsets(graph, cache=not compiling)
    x, edge_attr, edge_features, projection = (
        value.contiguous() for value in (x, edge_attr, edge_features, projection)
    )
    if compiling or bias is not None:
        bias = bias.contiguous() if bias is not None else None
        return run_affine(config, graph, x, edge_attr, edge_features, projection, bias)
    return _ProjectedConvForward.apply(config, graph, x, edge_attr, edge_features, projection)


class _ProjectedConvForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, graph, x, y, phi, projection):
        ctx.op, ctx.graph = op, graph
        ctx.save_for_backward(x, y, phi, projection)
        ctx.set_materialize_grads(False)
        return run_projection_forward(op, x, y, phi, projection, graph)

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * 6
        inputs = ctx.saved_tensors
        needs = ctx.needs_input_grad[2:]
        g = g.contiguous()
        if torch.is_grad_enabled():
            result = _ProjectedConvBackward.apply(ctx.op, ctx.graph, *inputs, g, needs)
        else:
            result = run_projection_backward(ctx.op, *inputs, g, ctx.graph, needs=needs)
        return None, None, *result


class _ProjectedConvBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, graph, x, y, phi, projection, g, needs):
        ctx.op, ctx.graph = op, graph
        ctx.save_for_backward(x, y, phi, projection, g)
        ctx.set_materialize_grads(False)
        return run_projection_backward(op, x, y, phi, projection, g, graph, needs=needs)

    @staticmethod
    def backward(ctx, rx, ry, rphi, rprojection):
        inputs = ctx.saved_tensors
        directions = tuple(
            value.contiguous() if value is not None else None
            for value in (rx, ry, rphi, rprojection)
        )
        needs = ctx.needs_input_grad[2:7]
        if torch.is_grad_enabled():
            result = _ProjectedConvDoubleBackward.apply(ctx.op, ctx.graph, *inputs, *directions, needs)
        else:
            result = run_projection_double_backward(ctx.op, *inputs, *directions, ctx.graph, needs=needs)
        return None, None, *result, None


class _ProjectedConvDoubleBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, graph, x, y, phi, projection, g, rx, ry, rphi, rprojection, needs):
        ctx.op, ctx.graph = op, graph
        ctx.save_for_backward(x, y, phi, projection, g, rx, ry, rphi, rprojection)
        ctx.set_materialize_grads(False)
        return run_projection_double_backward(
            op, x, y, phi, projection, g, rx, ry, rphi, rprojection, graph, needs=needs,
        )

    @staticmethod
    def backward(ctx, sx, sy, sphi, sprojection, sg):
        directions = tuple(
            value.contiguous() if value is not None else None
            for value in (sx, sy, sphi, sprojection, sg)
        )
        result = run_projection_triple_backward(
            ctx.op, *ctx.saved_tensors, *directions, ctx.graph,
            needs=ctx.needs_input_grad[2:11],
        )
        return None, None, *result, None
