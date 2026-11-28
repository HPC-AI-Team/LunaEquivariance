"""Neural network layers for equivariant models."""

from importlib import import_module

_ACCELERATED = {
    'Activation': ('..modules.activation', 'LunaEqActivation'),
    'Gate': ('..modules.gate', 'LunaEqGate'),
    'NormActivation': ('..modules.norm_activation', 'LunaEqNormActivation'),
    'Dropout': ('..modules.dropout', 'LunaEqDropout'),
    'EquivariantNorm': ('..modules.equ_norm', 'LunaEqEquivariantNorm'),
    'GraphSoftmax': ('..modules.graph_softmax', 'GraphSoftmax'),
    'VarlenAttention': ('..modules.varlen_attention', 'VarlenAttention'),
    'VarlenAttentionConv': ('..modules.varlen_attention', 'VarlenAttentionConv'),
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


__all__ = sorted(_ACCELERATED)
