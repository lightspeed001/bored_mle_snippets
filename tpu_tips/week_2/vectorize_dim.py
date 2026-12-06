import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def scale_kernel(x_ref, o_ref):
    # Elementwise scale over a whole tile, written as ONE vector op.
    # The TPU vector unit is 128 lanes wide, so the compiler emits 128-wide
    # instructions: one instruction processes 128 bf16 (256 bytes) at a time.
    # This is the fast path — every lane busy, every instruction full.
    x = x_ref[...]
    o_ref[...] = x * 2.0

# The trap is in the SHAPE, not the op. If your tile's last (contiguous)
# dimension is small — or you loop element-by-element — each op only fills a
# few lanes. 128 lanes, 1 used = 127 wasted. Same FLOPs, 128x the instructions.
# Keep the last dim a multiple of 128 and let the vector unit do its thing.
