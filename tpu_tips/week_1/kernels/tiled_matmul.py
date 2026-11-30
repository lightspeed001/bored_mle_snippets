"""Tiled matmul in Pallas — the kernel behind Tips #1 and #2

Run on a TPU:  python kernels/tiled_matmul.py
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def matmul_kernel(a_ref, b_ref, c_ref, *, block_k: int):
    """One (block_m x block_n) output tile.

    - a_ref: (block_m, K) tile of A, already in VMEM (Tip #1)
    - b_ref: (K, block_n) tile of B, already in VMEM
    - c_ref: (block_m, block_n) output tile
    Accumulate in fp32, store in the input dtype (Tip #14: bf16 in, fp32 acc).
    """
    acc = jnp.zeros(c_ref.shape, dtype=jnp.float32)
    for k in range(a_ref.shape[1] // block_k):
        a = a_ref[:, k * block_k : (k + 1) * block_k]
        b = b_ref[k * block_k : (k + 1) * block_k, :]
        acc += jnp.dot(a, b, preferred_element_type=jnp.float32)
    c_ref[...] = acc.astype(c_ref.dtype)


def matmul(a, b, block_m=128, block_n=128, block_k=64):
    """C = A @ B with A:(M,K), B:(K,N).

    Dims must be multiples of the blocks (Tip #11: align to the 128x128 MXU tile).
    """
    m, k = a.shape
    k2, n = b.shape
    assert k == k2
    assert m % block_m == 0 and n % block_n == 0 and k % block_k == 0

    return pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), a.dtype),
        grid=(m // block_m, n // block_n),
        in_specs=[
            pl.BlockSpec((block_m, k), lambda i, j: (i, 0)),
            pl.BlockSpec((k, block_n), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((block_m, block_n), lambda i, j: (i, j)),
        block_k=block_k,
    )(a, b)


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    a = jax.random.normal(k1, (512, 512), dtype=jnp.bfloat16)
    b = jax.random.normal(k2, (512, 512), dtype=jnp.bfloat16)
    c = matmul(a, b)
    ref = a.astype(jnp.float32) @ b.astype(jnp.float32)
    print("max abs err:", float(jnp.max(jnp.abs(c.astype(jnp.float32) - ref))))
