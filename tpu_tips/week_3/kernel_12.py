import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def batched_kernel(x_ref, w_ref, o_ref):
    # x_ref: (bm, K) — bm STACKED rows, ≥128 so every MXU row has a passenger.
    # w_ref: (K, bn) — same W tile for every grid row; fetched once, reused bm times.
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32).astype(o_ref.dtype)

def batched_matmul(xs, w, bm=128, bn=512):
    # xs: list of B inputs, each (1, K) — e.g. one per decode request / head / expert slot.
    x = jnp.concatenate(xs, axis=0)                     # (B, K): the ENTIRE optimization is this line
    B, K = x.shape; _, N = w.shape
    x = jnp.pad(x, ((0, (-B) % bm), (0, 0)))             # pad B up to a multiple of bm (Tip #11: fill the tile)
    Bp = x.shape[0]
    out = pl.pallas_call(
        batched_kernel,
        out_shape=jax.ShapeDtypeStruct((Bp, N), x.dtype),
        grid=(Bp // bm, N // bn),
        in_specs=[pl.BlockSpec((bm, K), lambda i, j: (i, 0)),   # X: changes with i → streamed (it's small)
                  pl.BlockSpec((K, bn), lambda i, j: (0, j))],  # W: ignores i → read once per column panel (Tip #9)
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
    )(x, w)
    return out[:B]                                       # drop the pad rows
    # Intensity went from ~1 FLOP/byte (B separate matvecs) to ~bm FLOP/byte. Same W bytes, bm× the FLOPs.
