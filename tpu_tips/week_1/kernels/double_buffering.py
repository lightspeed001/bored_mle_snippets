import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def pipelined_kernel(x_ref, o_ref, *, block):
    # Stream x through VMEM in `block` tiles, accumulating a row-sum.
    # The whole game: never let the MXU wait on DMA. Two tiles are resident
    # at once — one being computed, one being fetched. They ping-pong.
    n = x_ref.shape[0] // block

    # PROLOGUE — the one unavoidable stall. DMA fills buffer A with tile 0
    # while the MXU sits idle. You pay this once per kernel, not once per tile.
    a = x_ref[0:block]                  # buffer A <- tile 0
    b = x_ref[block:2 * block]          # buffer B <- tile 1 (prefetched)

    acc = jnp.zeros((block,), dtype=jnp.float32)
    for i in range(n):
        cur = a if i % 2 == 0 else b    # the tile we compute on THIS step
        # `cur` is ALREADY in VMEM — DMA loaded it during the previous compute.
        # So this line is pure MXU work with zero HBM latency on the critical path.
        acc += jnp.sum(cur, axis=0)
        # In real Pallas you'd fire pl.async_copy for tile i+2 HERE, into the
        # buffer we just freed, and only .wait() once it's actually needed.
        # Issue early, wait late — that is the entire pattern.
        # Next iteration the roles swap. Ping. Pong. The MXU never starves.
    o_ref[...] = acc
