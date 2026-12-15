# Luna<wbr>Equivariance

High-performance SO(3)- and SO(2)-equivariant operators for graph neural networks.

- **Performance:** order-of-magnitude speedups across a range of operators.
- **Operator coverage:** equivariant layers, fused graph convolutions, local-frame SO(2) operators and attention.
- **Differentiation and precision:** derivatives up to third order, with FP32/FP64 support.
- **PyTorch integration:** easy integration into PyTorch models, with `torch.compile` support.

## Installation

Install CUDA-enabled PyTorch first, then install LunaEquivariance:

```bash
pip install LunaEquivariance
```

See the [installation guide](installation.md) for requirements and setup.

## Inference performance

On a single NVIDIA H100 (80 GB), LunaEq achieves inference speedups of **13.0–22.7×** over e3nn
and **2.0–3.7×** over OpenEq. With [fused radial projection](operators/tensor_product_conv.md#fused-radial-projection),
LunaEq scales to systems with **15.4–41.4×** and **3.5–8.2×** as many atoms as e3nn and OpenEq, respectively.

<div class="inference-legend">
  <span><b style="color: #555b60">●</b> e3nn</span>
  <span><b style="color: #388453">▲</b> cuEq</span>
  <span><b style="color: #ca590f">◆</b> OpenEq</span>
  <span><b style="color: #7968b2">★</b> LunaEq</span>
  <span><b style="color: #006cc5">★</b> LunaEq (fused projection)</span>
  <span>╌× OOM</span>
</div>

````{container} inference-curves

```{image} assets/performance/mace_scaling.svg
:alt: MACE-MP-0 medium inference time versus silicon atom count on H100
:width: 100%
```

```{image} assets/performance/nequip_scaling.svg
:alt: NequIP-OAM-XL inference time versus silicon atom count on H100
:width: 100%
```

```{image} assets/performance/sevennet_scaling.svg
:alt: SevenNet-Omni-i12 inference time versus silicon atom count on H100
:width: 100%
```

```{image} assets/performance/prophet_scaling.svg
:alt: Prophet-OAME-MBD inference time versus silicon atom count on H100
:width: 100%
```

````

## Documentation

- [Supported operations](operators.rst): available operators and supported configurations.
- [Public API](api.md): formulas, parameters and tensor shapes.
- [Usage](usage.md): examples and model integration.

```{toctree}
:hidden:
:maxdepth: 1

installation
operators
api
usage
```

## Citation

If you use LunaEquivariance in your research, please cite:

```bibtex
@misc{zhou2026lunatpenablingefficientscalable,
    title={LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs},
    author={Yuanchang Zhou and Mingzhen Li and Chen Wang and Xiangyu Zhang and Guangming Tan and Weile Jia},
    year={2026},
    eprint={2610.18393},
    archivePrefix={arXiv},
    url={https://arxiv.org/abs/2610.18393},
}

@misc{wang2026trimso2,
    title={{TrimSO(2)}: Fast and Memory-Efficient Training of Equivariant Interatomic Potentials},
    author={Chen Wang and Yuanchang Zhou and Guangming Tan and Mingzhen Li and Weile Jia},
    year={2026},
    eprint={2610.20029},
    archivePrefix={arXiv},
    primaryClass={cs.DC},
    url={https://arxiv.org/abs/2610.20029},
}
```
