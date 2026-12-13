"""Generate third derivatives of symmetric contractions."""

from .cg import make_cg_source
from .utils import CGPreparation


def make_triple_backward_source(meta, dtype="float32", *, preparation=None):
    """Emit the third derivative over tiled polynomial windows."""
    if preparation is None:
        preparation = CGPreparation(meta)

    return make_cg_source(meta, 3, preparation)
