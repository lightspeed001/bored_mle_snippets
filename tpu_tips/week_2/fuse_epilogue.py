import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def fused_matmul_kernel(a_ref, b_ref, bias_ref, res_ref, c_ref):
    # One output tile. Everything below happens while it's still in VMEM.
    acc = jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)  # MXU: (bm x bn) f32
    acc = acc + bias_ref[...]            # VPU: bias is (1 x bn), broadcast down rows — no HBM trip
    acc = jnp.maximum(acc, 0.0)          # VPU: relu, elementwise on the 128-lane vregs
    acc = acc + res_ref[...]             # VPU: residual tile already pipelined in by in_specs
    c_ref[...] = acc.astype(c_ref.dtype) # ONE write. Unfused XLA would have done 4 writes + 3 reads.

def fused_matmul(a, b, bias, res, bm=512, bn=512):
    M, K = a.shape; _, N = b.shape
    return pl.pallas_call(
        fused_matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), a.dtype),
        grid=(M // bm, N // bn),
        in_specs=[pl.BlockSpec((bm, K), lambda i, j: (i, 0)),    # A row-panel
                  pl.BlockSpec((K, bn), lambda i, j: (0, j)),    # B col-panel
                  pl.BlockSpec((1, bn), lambda i, j: (0, j)),    # bias slice — tiny, rides along for free
                  pl.BlockSpec((bm, bn), lambda i, j: (i, j))],  # residual tile — same index map as output
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
    )(a, b, bias.reshape(1, N), res)
