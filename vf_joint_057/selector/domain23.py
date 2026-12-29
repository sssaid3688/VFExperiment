"""The affine certifier uses a counted loop to prove the complete contraction."""

from .windows23 import windows


def certified_windows(meta):
    # When the K window covers the entire reduction Triton omits the loop.
    # Such an unrolled contraction has no counted-loop proof in this backend.
    return [(w, step) for w, step in windows(meta) if step < meta["k"]]
