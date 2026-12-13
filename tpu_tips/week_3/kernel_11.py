import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

MXU = 128

def pad_to(x, axis, mult=MXU):
    # Pad ONE axis up to the next multiple of `mult`. Do this once for weights (at load),
    # not inside the hot loop — the pad itself is an HBM write you don't want to repeat.
    n = x.shape[axis]
    extra = (-n) % mult                                    # 0 if already aligned
    if extra == 0:
        return x
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, extra)
    return jnp.pad(x, pad)                                 # zeros contribute 0 to the dot — free, numerically exact

def aligned_matmul(a, w, bm=256, bn=256):
    # a: (M, K) with K possibly ugly (e.g. 100). w: (K, N) with K, N possibly ugly.
    a_p = pad_to(a, 1)                                     # K → ⌈K/128⌉·128  (zeros on the right)
    w_p = pad_to(pad_to(w, 0), 1)                          # K and N → multiples of 128
    M, Kp = a_p.shape; _, Np = w_p.shape
    assert Kp % MXU == 0 and Np % MXU == 0 and bm % 8 == 0 and bn % MXU == 0   # make misalignment a loud error

    def kernel(a_ref, w_ref, o_ref):
        # Full 128-aligned tiles → every MXU pass is a real 128×128 pass, no masked remainder.
        o_ref[...] = jnp.dot(a_ref[...], w_ref[...], preferred_element_type=jnp.float32).astype(o_ref.dtype)

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((M, Np), a.dtype),
        grid=(M // bm, Np // bn),
        in_specs=[pl.BlockSpec((bm, Kp), lambda i, j: (i, 0)),
                  pl.BlockSpec((Kp, bn), lambda i, j: (0, j))],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
    )(a_p, w_p)
    return out[:, : w.shape[1]]                            # slice the pad columns back off; XLA fuses this into the consumer
