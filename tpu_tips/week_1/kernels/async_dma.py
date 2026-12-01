import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def async_copy_kernel(x_ref, o_ref, *, block):
    # Copy x -> o one tile at a time, but NEVER block on the copy.
    # Fire the DMA, compute on data you already have, wait only when needed.
    n = x_ref.shape[0] // block

    # --- SYNC (don't do this) ---
    # pl.copy(x_ref[0:block], o_ref[0:block])  # blocks until DMA finishes.
    # The MXU sits idle watching the copy. Copy and compute take turns.

    # --- ASYNC (do this) ---
    # Issue the copy and DON'T wait. It returns immediately; DMA runs it in
    # the background while the MXU does other work. The returned handle is
    # your receipt — you only redeem it (wait) when the data is actually needed.
    pending = pl.async_copy(x_ref[0:block], o_ref[0:block])  # fire, don't block
    pending.wait()  # NOW we need tile 0, so NOW we wait. (Once, not per tile.)

    # The pipeline: while tile i is being computed, tile i+1's copy is already
    # in flight. Issue early, wait late. This is the primitive that makes
    # Tip #2's double buffering possible.
    for i in range(1, n):
        nxt = pl.async_copy(x_ref[i*block:(i+1)*block], o_ref[i*block:(i+1)*block])
        # ... compute on tile i-1 here — it's already in VMEM ...
        nxt.wait()  # block only when tile i+1 is actually needed
