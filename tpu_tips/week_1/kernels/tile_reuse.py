import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def matmul_kernel(a_ref, b_ref, c_ref, *, block_k):
    # a_ref (128 x K) and b_ref (K x 128) are ALREADY in VMEM (Tip #1).
    # The point of this kernel: each loaded element is reused many times
    # before we ever go back to HBM. That reuse IS the optimization.
    acc = jnp.zeros(c_ref.shape, dtype=jnp.float32)
    for k in range(a_ref.shape[1] // block_k):
        a = a_ref[:, k*block_k:(k+1)*block_k]   # (128 x block_k) — loaded ONCE
        b = b_ref[k*block_k:(k+1)*block_k, :]   # (block_k x 128) — loaded ONCE
        # This dot reuses every element of `a` 128 times (once per output
        # column) and every element of `b` 128 times. One HBM load, 128 uses.
        # Reload `a` inside a per-column loop instead and you'd pay 128 HBM
        # trips for the exact same arithmetic. That's the bug this avoids.
        acc += jnp.dot(a, b, preferred_element_type=jnp.float32)
    c_ref[...] = acc.astype(c_ref.dtype)
