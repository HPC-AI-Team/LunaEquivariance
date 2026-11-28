"""Equivariant operators and representation types."""

from importlib import import_module

try:
    from e3nn.o3 import Irrep, Irreps
except ModuleNotFoundError as error:
    if error.name not in (None, "e3nn"):
        raise
    from .irreps import Irrep, Irreps

_ACCELERATED = {
    'Linear': ('..modules.linear', 'LunaEqLinear'),
    'Norm': ('..modules.norm', 'LunaEqNorm'),
    'SphericalHarmonics': ('..modules.spherical_harmonics', 'LunaEqSphericalHarmonics'),
    'spherical_harmonics': ('.spherical_harmonics.interface', 'spherical_harmonics'),
    'SymmetricContraction': ('..modules.symmetric_contraction', 'LunaEqSymmetricContraction'),
    'symmetric_contraction': ('.symmetric_contraction.interface', 'symmetric_contraction'),
}


def __getattr__(name):
    if name in _ACCELERATED:
        module_name, symbol = _ACCELERATED[name]
        value = getattr(import_module(module_name, __name__), symbol)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _ACCELERATED.keys())


__all__ = sorted(_ACCELERATED.keys() | {"Irrep", "Irreps"})
