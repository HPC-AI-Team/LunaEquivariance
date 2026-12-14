"""Tensor products and graph convolutions in UUU, UVU and UVW modes."""

from ..modules.tensorproduct import TensorProduct, TensorProductConv
from .interface import tensor_product, tensor_product_conv, prepare_tensor_product
from ..o3.irreps import Irrep, Irreps
from .utils.layout import TensorProductConfig
from .graph import LunaTPGraph, make_graph

__all__ = [
    "tensor_product", "tensor_product_conv", "prepare_tensor_product",
    "TensorProduct", "TensorProductConv",
    "Irrep", "Irreps", "TensorProductConfig", "LunaTPGraph", "make_graph",
]


def _register_legacy_imports():
    """Keep the old tensor-product and convolution imports available."""
    from importlib import import_module
    from importlib.machinery import ModuleSpec
    from importlib.util import module_from_spec
    from sys import modules

    from .interface import create_uuu_conv_operator, create_uvu_conv_operator

    def register(old_path, new_path=None):
        name = f"{__name__}.{old_path}"
        if new_path is None:
            # The legacy package can only see modules registered here.
            module = module_from_spec(ModuleSpec(name, loader=None, is_package=True))
        else:
            module = import_module(f".{new_path}", __name__)
        modules[name] = module
        parent, child = name.rsplit(".", 1)
        setattr(modules[parent], child, module)

    higher_orders = ("double_backward", "triple_backward")
    for old, new, extra_kernels in (
        ("uuu", "uuu.tensor_product", ()),
        ("uvu", "uvu.tensor_product", higher_orders),
        ("uvw", "uvw.tensor_product", ()),
        ("uuu_conv", "uuu.convolution", (*higher_orders, "traversal")),
        ("uvu_conv", "uvu.convolution", higher_orders),
        ("uvw_conv", "uvw.convolution", higher_orders),
    ):
        if old.endswith("_conv"):
            register(old)
        register(f"{old}.interface", f"{new}.ops")
        register(f"{old}.kernels")
        for kernel in ("forward", "backward", "utils", *extra_kernels):
            register(f"{old}.kernels.{kernel}", f"{new}.kernels.{kernel}")
    register("uvu_conv.graph", "uvu.convolution.graph")

    uuu_conv = modules[f"{__name__}.uuu_conv"]
    uuu_conv.create_uuu_conv_operator = create_uuu_conv_operator
    uuu_conv.__all__ = ["create_uuu_conv_operator"]

    uvu_conv = modules[f"{__name__}.uvu_conv"]
    uvu_conv.create_uvu_conv_operator = create_uvu_conv_operator
    uvu_conv.__all__ = ["create_uvu_conv_operator"]


_register_legacy_imports()
