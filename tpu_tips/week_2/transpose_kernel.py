import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def matmul_kernel(a_ref, b_ref, c_ref, *, block_k):
    # Compute C = A @ B^T. b_ref is a (block_n x K) tile of B in VMEM.
    # We need B^T for the dot, but we do NOT materialize a transposed copy
    # in HBM. We transpose the tile on-chip and feed it straight to the MXU.
    acc = jnp.zeros(c_ref.shape, dtype=jnp.float32)
    for k in range(a_ref.shape[1] // block_k):
        a = a_ref[:, k*block_k:(k+1)*block_k]        # (block_m x block_k)
        b = b_ref[:, k*block_k:(k+1)*block_k]        # (block_n x block_k)
        bt = jnp.transpose(b)                         # (block_k x block_n), on-chip
        # The transpose happens in VMEM/registers. No B^T is ever written to
        # or re-read from HBM — that's the write + read (2x traffic) we skip.
        acc += jnp.dot(a, bt, preferred_element_type=jnp.float32)
    c_ref[...] = acc.astype(c_ref.dtype)
