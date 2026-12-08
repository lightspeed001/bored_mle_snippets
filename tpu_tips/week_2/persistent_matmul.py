import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def persistent_kernel(x_ref, w_ref, o_ref):
    # w_ref's block index is the same for every grid step, so Pallas DMA'd it
    # into VMEM exactly once. From here on it's a free, resident operand.
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...],
                         preferred_element_type=jnp.float32).astype(o_ref.dtype)

def persistent_matmul(x, w, bm=256):
    B, K = x.shape; _, N = w.shape
    return pl.pallas_call(
        persistent_kernel,
        out_shape=jax.ShapeDtypeStruct((B, N), x.dtype),
        grid=(B // bm,),                                           # iterate over the BATCH only
        in_specs=[pl.BlockSpec((bm, K), lambda i: (i, 0)),         # x: index changes every step → streamed
                  pl.BlockSpec((K, N),  lambda i: (0, 0))],        # w: index is ALWAYS (0,0) → fetched once, stays in VMEM
        out_specs=pl.BlockSpec((bm, N), lambda i: (i, 0)),
    )(x, w)
    # Rule of thumb: the operand whose index_map ignores the loop axis is the one that persists.
    # Put the big static thing there; let the small changing thing do the commuting.
