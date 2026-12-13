"""Generate third derivatives of symmetric contractions."""

import re

from . import cg_emit
from .cg import make_cg_source
from .utils import CGPreparation, angular_rows


def make_triple_backward_source(meta, dtype="float32", *, preparation=None):
    """Emit the third derivative over tiled polynomial windows."""
    if preparation is None:
        preparation = CGPreparation(meta)

    return make_cg_source(meta, 3, preparation)


def plan_register_windows(meta, preparation, graph, factors, limits, recoupled):
    """Try to keep the third derivative's intermediate values in register windows."""
    from .cg import emit_cg_layout, retain_reassociated_pairs

    if not meta["use_reduced_cg"]:
        return None
    plan = ((graph, factors, limits, None, ()) if recoupled is not None
            else retain_reassociated_pairs(meta, preparation, limits))
    if plan is None:
        return None
    return emit_cg_layout(meta, *plan, order=3, require_register_windows=True)


def stage_streamed_adjoint_writeback(source, layout, widths, bounds, minimum_blocks):
    """Save completed adjoints in shared memory, then write each irrep contiguously."""
    rows = angular_rows(layout, widths)
    staged = cg_emit.replace_finish_input(source, """    __device__ __forceinline__ void finish_input(int i, Component c, RawFeatures raw,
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
    flush += cg_emit.coalesced_adjoint_writes(rows, streamed=True) + "\n    }\n"
    guard = "    if (REVERSE && !STREAM_GRADIENTS && valid && (dx"
    return source.replace(guard, flush + guard, 1)
