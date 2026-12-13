import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def splitk_kernel(a_ref, b_ref, o_ref):
    # a_ref: (bm, K/S) — this program's K-slice of A.   b_ref: (K/S, bn) — matching slice of B.
    # o_ref: (1, bm, bn) f32 — slot s of the partials array. Each split writes its OWN slot,
    # so there's no cross-program accumulation and no atomics. The sum happens outside.
    o_ref[0] = jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

def splitk_matmul(a, b, splits=4, bm=128, bn=128):
    M, K = a.shape; _, N = b.shape
    assert K % splits == 0
    ks = K // splits                                      # K per split — keep this ≥ a few thousand
    partials = pl.pallas_call(
        splitk_kernel,
        out_shape=jax.ShapeDtypeStruct((splits, M, N), jnp.float32),   # leading S axis: one partial per split
        grid=(M // bm, N // bn, splits),                  # 3rd axis = K splits → #programs × S
        in_specs=[pl.BlockSpec((bm, ks), lambda i, j, s: (i, s)),      # A: column block s of the K axis
                  pl.BlockSpec((ks, bn), lambda i, j, s: (s, j))],     # B: row block s of the K axis
        out_specs=pl.BlockSpec((1, bm, bn), lambda i, j, s: (s, i, j)),  # partial s, tile (i, j)
        compiler_params=dict(mosaic=dict(dimension_semantics=("parallel", "parallel", "parallel"))),
        # ^ all three axes independent → runtime may shard the S splits across cores. Without this,
        #   the K axis would be treated as a sequential loop and you'd get the left panel back.
    )(a, b)
    return partials.sum(axis=0).astype(a.dtype)           # the reduce: S·M·N adds — XLA fuses it into the consumer
