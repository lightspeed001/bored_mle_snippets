import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

def prefetch_kernel(a_hbm, b_ref, o_ref, a_buf, sem, *, bk, nk):
    # a_hbm lives in HBM (memory_space=ANY); we DMA K-tiles of it ourselves.
    # a_buf is (2, bm, bk) VMEM scratch — two slots. sem is a (2,) DMA semaphore array.
    def start(k, slot):   # kick off DMA for tile k into `slot`; returns immediately
        pltpu.make_async_copy(a_hbm.at[:, pl.ds(k * bk, bk)], a_buf.at[slot], sem.at[slot]).start()
    def wait(k, slot):    # block until tile k has landed in `slot`
        pltpu.make_async_copy(a_hbm.at[:, pl.ds(k * bk, bk)], a_buf.at[slot], sem.at[slot]).wait()

    start(0, 0)                                               # prologue: prime slot 0
    def body(k, acc):
        slot = k % 2
        @pl.when(k + 1 < nk)                                  # don't prefetch past the end
        def _(): start(k + 1, 1 - slot)                       # (1) tile k+1 → other slot, in the background
        wait(k, slot)                                         # (2) tile k is ready (usually already landed)
        a = a_buf[slot]                                       # (3) compute from this slot while k+1 streams in
        return acc + jnp.dot(a, b_ref[:, pl.ds(k * bk, bk)].T, preferred_element_type=jnp.float32)
    acc = jax.lax.fori_loop(0, nk, body, jnp.zeros(o_ref.shape, jnp.float32))
    o_ref[...] = acc.astype(o_ref.dtype)
    # Rule of thumb: start(k+1) BEFORE wait(k). Swap those two lines and you're back to serial.
