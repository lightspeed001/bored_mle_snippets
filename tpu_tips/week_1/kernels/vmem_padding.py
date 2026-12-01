import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def strided_read_kernel(x_ref, o_ref, *, rows, cols, pad):
    # Read one column out of a 2D tile sitting in VMEM.
    # The tile is (rows, cols + pad); reading column 0 touches one element
    # per row, `cols + pad` elements apart. THAT strided pattern is what
    # bank-conflicts — and the fix is entirely in the layout, not the kernel.
    stride = cols + pad
    buf = jnp.zeros((rows, stride), dtype=x_ref.dtype)  # VMEM buffer, padded stride
    buf = buf.at[:, :cols].set(x_ref[...])              # copy the real data in
    col = buf[:, 0]                                     # strided read — the conflict-prone line
    o_ref[...] = jnp.sum(col)

# pad = 0  -> stride = cols. If cols % 128 == 0, every row starts on bank 0,
#           so the column read serializes 128 ways. Slow.
# pad = 8  -> stride = cols + 8. Each row starts 8 banks later, so the column
#           read fans out across banks. Fast. Same kernel, same data.
