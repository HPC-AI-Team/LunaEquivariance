---
name: lunaeq
description: Use LunaEquivariance operators in PyTorch and integrate them into models. Identify and verify compatible replacements on the model's actual execution path.
---

# LunaEquivariance

## First call

Use the project's CUDA-enabled PyTorch environment. Install LunaEquivariance there with `python -m pip install LunaEquivariance` if needed. For import or API issues, check `sys.executable`, the imported modules' `__file__`, and the installed version. See the [installation guide](https://hpc-ai-team.github.io/LunaEquivariance/installation.html) for CUDA and compiler requirements.

```python
import torch
from LunaEquivariance import nn, o3

model = torch.nn.Sequential(
    o3.Linear("8x0e + 4x1o", "16x0e + 4x1o"),
    nn.Activation("16x0e + 4x1o", [torch.tanh, None]),
).to(device="cuda", dtype=torch.float32)
x = torch.randn(4, 20, device="cuda", dtype=torch.float32, requires_grad=True)
y = model(x)
assert y.shape == (4, 28)
y.square().mean().backward()
print(model[0].last_execution_backend, model[1].last_execution_backend)
```

## Choose and compose operators

Check the model's irreps, layout, dtype and required derivatives against the [operator docs](https://hpc-ai-team.github.io/LunaEquivariance/operators.html). `Irreps(spec).dim` gives the flattened width. Within each irrep block, `mul_ir` is copy-first and `ir_mul` is component-first. Convert blocks separately and reuse a common layout across adjacent calls where possible.

| Model operation | LunaEq API |
| --- | --- |
| Equivariant linear | `o3.Linear` |
| Spherical harmonics | `o3.SphericalHarmonics`, `o3.spherical_harmonics` |
| Tensor product | `TensorProduct` |
| Edge tensor product summed at the receiver | `TensorProductConv` |
| Radial projection followed by TP convolution | `TensorProductConv` with `radial_features` and `projection_weight` |
| Symmetric contraction | `o3.SymmetricContraction` |
| Activations and gates | `nn.Activation`, `nn.Gate`, `nn.NormActivation` |
| Norm and normalization | `o3.Norm`, `nn.EquivariantNorm` |
| Dropout | `nn.Dropout` |
| Grouped softmax and attention | `nn.GraphSoftmax`, `nn.VarlenAttention`, `nn.VarlenAttentionConv` |

- Import `o3`, `nn`, `TensorProduct` and `TensorProductConv` from `LunaEquivariance`. Import retained e3nn operators from `e3nn`. For external weights, see the [functional APIs](https://hpc-ai-team.github.io/LunaEquivariance/quickstart.html#functions) such as `linear`.
- For an existing e3nn tensor product, use `TensorProduct(original_tp)` for explicit products or `TensorProductConv(original_tp)` for edge products summed at the receiver. Preserve the connection mode, weight sharing, irreps, CG basis and any intermediates the model uses.
- For FP32 UVU or UVW convolution with per-edge weights from `linear(h)`, pass `radial_features=h`, `projection_weight=linear.weight` and `projection_bias=linear.bias` in place of `weight` to fuse the final radial projection.
- For grouped softmax and attention, preserve grouping, sequence order, scale and masking. Keep rows, masks, biases and envelopes aligned with the CSR.

## Replace calls in a model

Initialize the reference once from source and configuration. Copy its parameters and buffers in memory for comparison. Download or load pretrained weights only at the user's request. Use the model's loader and check parity before relying on a rebuilt reference.

Before conversion, run each requested path on representative inputs. Trace `forward` and its helpers, including functional calls and operations inside custom modules. For each equivariant operation, record where it runs, how often it runs and which LunaEq API could replace it. Use the table above to identify fusion opportunities.

Test each compatible replacement. Match custom and composite operations by formula and parameters, including activations, gates and normalization. For [EquivariantNorm](https://hpc-ai-team.github.io/LunaEquivariance/operators/equivariant_norm.html), check grouping, centering, block weights, epsilon and affine parameters.

The [constructors](https://hpc-ai-team.github.io/LunaEquivariance/public_modules.html) for `o3.Linear`, `o3.Norm`, `o3.SphericalHarmonics`, `nn.Activation`, `nn.Gate`, `nn.NormActivation` and `nn.Dropout` accept matching e3nn modules directly, for example `o3.Linear(model.linear)` or `nn.Gate(model.gate)`. For `o3.SymmetricContraction`, match the irreps, correlation, element count and CG basis, then map the original weights to the expected layout.

Move the model to CUDA before creating wrappers that need it. Give the TP inside `TensorProductConv(tp)` one registered owner. Build the optimizer after conversion and map changed state keys if the user requests checkpoint compatibility. With multiple backends, keep LunaEq-specific arguments and preparation in its branch.

Pass the prepared graph or its index tables with each batch. Reuse them across layers that share the same ordered edge list. Rebuild them when connectivity, edge order or node count changes, even if the edge tensor shapes stay the same.

## Examples and notes

```python
import torch
from LunaEquivariance import TensorProductConv, make_graph

conv = TensorProductConv(
    "4x0e", "1x0e", "4x0e", [(0, 0, 0, "uvu", True)],
    internal_weights=False, shared_weights=False, dtype=torch.float32,
).cuda()
src = torch.tensor([2, 0, 2, 1], device="cuda")
dst = torch.tensor([0, 1, 1, 2], device="cuda")
graph = make_graph(src, dst, num_nodes=3)
x = torch.randn(3, 4, device="cuda", dtype=torch.float32, requires_grad=True)
edge_attr = torch.randn(4, 1, device="cuda", dtype=torch.float32)
weight = torch.randn(4, conv.weight_numel, device="cuda", dtype=torch.float32)
y = conv(x, edge_attr, weight, graph=graph)
assert y.shape == (3, 4)
y.square().mean().backward()
```

- `src` identifies the sender of each edge, and `dst` identifies the receiver.
- TP convolution requires `dst` to be sorted in ascending order, with `src` and all per-edge data aligned to the same edge order. First, check whether the existing code meets this requirement. If batch preparation already guarantees the required order and alignment, use the inputs directly in subsequent TP calls without repeated checks or sorting. If sorting is needed, we strongly recommend stably sorting by `dst` once during batch preparation and applying the same permutation to `src` and all per-edge data. Neighbor lists built with ASE, pymatgen, and PyG usually meet this ordering requirement. [See convolution inputs](../../docs/operators/tensor_product_conv.md)
- For performance and compatibility with `torch.compile` and AOTInductor, we strongly recommend calling `make_graph` once per distinct ordered edge list during batch preparation. For compiled or exported models that handle changing graphs, pass the graph tables as runtime inputs.
- For segmented softmax, build `csr` from sorted `dst` with `build_graph_softmax_row_ptr(dst, num_nodes)`, then call `nn.GraphSoftmax(eps=0)(scores, csr)`.

## Check the result

1. **Operator coverage.** Trace the converted model on the same inputs. Check every original call site against the trace, accounting for fused calls. Report the backend and outcome for each.
   - **Replaced** — LunaEq ran and the outputs and required gradients matched the reference.
   - **Unsupported** — Specify the API limitation or mathematical incompatibility that prevents replacement.
   - **Retained** — Report both timings from a like-for-like benchmark that favors the original implementation.
2. **Graph preparation.** Run the same converted model on two independently prepared batches with identical tensor shapes but different edges or edge order. Compare each result with the original model. Verify that `forward` performs no edge-order checks, sorts or `make_graph` calls on prepared batches. Check that batch preparation skips sorting ordered inputs, stably sorts unordered inputs once and builds at most one graph per distinct ordered topology or one CSR per grouping. Check that layers share these tables and reuse existing edge geometry and cutoff masks where applicable. Report where these operations run and how often.
3. **Accuracy and speed.** Compare outputs and required gradients at the same entry point with matching inputs, state, mode and dtype. Use the model's tolerances. For force training, compare parameter gradients from the same force loss. Small inputs suffice for smoke tests. For performance, time both paths after warm-up on the same device using a representative model and workload. Report the model configuration, batch size, graph sizes, timings and speedup.
4. **Compilation and export.** Test the requested execution mode on representative batches and compare with eager. For compiled training, run the actual loss, backward, and an optimizer step. For AOTInductor, load the exported package and check its outputs. If the package supports changing graphs, test another batch with the same tensor shapes but different edges. If it supports dynamic shapes, test another batch size. Report any fixed-shape or fixed-topology constraints.

Resolve every entry before reporting completion. If blocked, list the unresolved calls and report the integration as incomplete. Mark unrun checks as unverified.

## Report

Summarize the integration results:

- Operators replaced and the LunaEq APIs used.
- Operators left unchanged, the reasons for each, and any unresolved issues.
- Numerical accuracy and performance compared with the original model.
- Verification coverage and any untested execution modes.
