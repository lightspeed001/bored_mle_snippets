import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def bf16_kernel(a_ref, b_ref, o_ref, acc_ref, *, nk):
    # a_ref, b_ref: bf16 tiles — 32 KB each per 128×128, half of fp32. acc_ref: f32 VMEM scratch.
    k = pl.program_id(2)
    @pl.when(k == 0)
    def _(): acc_ref[...] = jnp.zeros_like(acc_ref)      # f32 zeros: the accumulator never touches bf16
    # bf16 × bf16 → f32: the MXU's native mode. Products are exact in f32; sums carry 24 bits of mantissa.
    # Without preferred_element_type you'd get a bf16 dot with bf16 accumulation — don't.
    acc_ref[...] += jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)
    @pl.when(k == nk - 1)
    def _(): o_ref[...] = acc_ref[...].astype(o_ref.dtype)  # ONE downcast, at the very end, after all K sums

def bf16_matmul(a, b, bm=512, bn=512, bk=512):
    a = a.astype(jnp.bfloat16); b = b.astype(jnp.bfloat16)   # do this ONCE for weights, at load — not per step
    M, K = a.shape; _, N = b.shape; nk = K // bk
    return pl.pallas_call(
        lambda *r: bf16_kernel(*r, nk=nk),
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),  # bf16 out: half the write-back bytes too
        grid=(M // bm, N // bn, nk),
        in_specs=[pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                  pl.BlockSpec((bk, bn), lambda i, j, k: (k, j))],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        scratch_shapes=[pl.pltpu.VMEM((bm, bn), jnp.float32)],  # f32 scratch: 4 bytes/elem here is the right trade
    )(a, b)
