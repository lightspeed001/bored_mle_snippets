import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def quantize_weights(w):
    # OFFLINE, ONCE. Per-output-column symmetric int8: one scale per column j, 127 = max|W[:, j]|.
    s = jnp.max(jnp.abs(w), axis=0, keepdims=True) / 127.0          # (1, N) f32 scales
    wq = jnp.round(w / s).clip(-127, 127).astype(jnp.int8)           # (K, N) int8 — 1 byte/elem
    return wq, s

def int8_kernel(x_ref, wq_ref, s_ref, o_ref):
    x = x_ref[...].astype(jnp.float32)                               # (bm, K) activations tile
    # Per-tile activation quant on the VPU: one scale per ROW (per token). Cheap: a max and a round.
    sx = jnp.max(jnp.abs(x), axis=1, keepdims=True) / 127.0          # (bm, 1)
    xq = jnp.round(x / sx).astype(jnp.int8)                          # (bm, K) int8
    # The MXU's int8 path: int8 × int8 → int32. 2× the bf16 rate. int32 acc can't overflow for K < ~130k.
    acc = jnp.dot(xq, wq_ref[...], preferred_element_type=jnp.int32) # (bm, bn) int32
    # Rescale ON THE WAY OUT, fused into the epilogue: acc · sx[i] · s[j]. Outer-product of the two scale vectors.
    o_ref[...] = (acc.astype(jnp.float32) * sx * s_ref[...]).astype(o_ref.dtype)

def int8_matmul(x, wq, s, bm=256, bn=512):
    M, K = x.shape; _, N = wq.shape
    return pl.pallas_call(
        int8_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
        grid=(M // bm, N // bn),
        in_specs=[pl.BlockSpec((bm, K), lambda i, j: (i, 0)),      # x: bf16 rows, streamed
                  pl.BlockSpec((K, bn), lambda i, j: (0, j)),      # Wq: int8 — HALF the HBM bytes of the bf16 version
                  pl.BlockSpec((1, bn), lambda i, j: (0, j))],     # s: 1/128 of a tile; rides along for free
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
    )(x, wq, s)
