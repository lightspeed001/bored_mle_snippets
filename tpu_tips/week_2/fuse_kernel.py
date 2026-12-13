"""Fused matmul + epilogue (bias + ReLU + residual) in Pallas — Tip #8 deep dive.

The point of this file is the HBM pass count. For an (M, N) bf16 output:

    UNFUSED (what XLA often emits without fusion, or what you get with 4 pallas_calls):
        matmul      : write C0                      -> 1 pass
        + bias      : read C0, write C1             -> 2 passes
        relu        : read C1, write C2             -> 2 passes
        + residual  : read C2, read R, write C3     -> 2 passes (+ R)
        ------------------------------------------------------
        total       : 7 passes over the output (+ 1 read of R)

    FUSED (this kernel):
        matmul + bias + relu + residual, all on the VMEM accumulator
        write C once                                -> 1 pass (+ 1 read of R)

    => ~3x less HBM traffic attributable to the epilogue.  The MXU FLOPs are
       identical; the VPU work (3 elementwise ops per element) hides under the
       matmul.  This is the cheapest speedup there is.

Also folded in from Week 2:
    #6  the epilogue is elementwise along the lane (N) axis   -> fully vectorized VPU ops
    #7  B is passed as (N, K) and transposed on-chip           -> no B^T copy in HBM
    #9  the bias block index is constant along the row axis    -> fetched once per column panel
    #10 BlockSpec pipelining prefetches the next (A, B, R) tiles while this one computes
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def fused_epilogue_kernel(a_ref, bt_ref, bias_ref, res_ref, c_ref, acc_ref, *, nk):
    """One (bm, bn) output tile.  Runs once per (i, j, k) grid point; k is the reduction axis.

    a_ref    : (bm, bk)  tile of A                               -- VMEM
    bt_ref   : (bn, bk)  tile of B^T (B stored as (N, K))        -- VMEM, see Tip #7
    bias_ref : (1,  bn)  slice of bias                           -- VMEM, constant along i (Tip #9)
    res_ref  : (bm, bn)  tile of the residual R                  -- VMEM, same index map as the output
    c_ref    : (bm, bn)  output tile                             -- VMEM, written back once at the end
    acc_ref  : (bm, bn)  f32 accumulator scratch                 -- VMEM, persists across k
    """
    k = pl.program_id(2)

    # --- k == 0: zero the accumulator for this output tile -------------------------
    @pl.when(k == 0)
    def _init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    # --- every k: one MXU tile-matmul, accumulated in f32 --------------------------
    # bt_ref is (bn, bk); .T gives (bk, bn) *on-chip*.  No transposed copy of B is ever
    # written to HBM -- that's the write+read we skipped in Tip #7.
    acc_ref[...] += jnp.dot(a_ref[...], bt_ref[...].T, preferred_element_type=jnp.float32)

    # --- k == last: the fused epilogue, while the tile is still in VMEM -------------
    @pl.when(k == nk - 1)
    def _epilogue():
        acc = acc_ref[...]                 # (bm, bn) f32, already resident -- zero HBM bytes
        acc = acc + bias_ref[...]          # VPU: (1, bn) broadcasts down the rows; lane-contiguous (Tip #6)
        acc = jnp.maximum(acc, 0.0)        # VPU: ReLU, elementwise on 128-lane vregs
        acc = acc + res_ref[...]           # VPU: residual tile was prefetched alongside A/B (Tip #10)
        c_ref[...] = acc.astype(c_ref.dtype)   # THE one and only write of this output tile.
        # Unfused, the three lines above would each have been a full read+write of C through HBM.


@functools.partial(jax.jit, static_argnames=("bm", "bn", "bk"))
def fused_matmul_epilogue(a, b_t, bias, res, *, bm=512, bn=512, bk=512):
    """C = relu(A @ B + bias) + R, with B supplied as B^T of shape (N, K).

    a    : (M, K) bf16
    b_t  : (N, K) bf16   -- B transposed; we never materialize B itself
    bias : (N,)   f32/bf16
    res  : (M, N) bf16
    """
    M, K = a.shape
    N, _ = b_t.shape
    assert M % bm == 0 and N % bn == 0 and K % bk == 0
    nk = K // bk

    return pl.pallas_call(
        functools.partial(fused_epilogue_kernel, nk=nk),
        out_shape=jax.ShapeDtypeStruct((M, N), a.dtype),
        # Grid: (row tiles, col tiles, K tiles).  k is innermost so the accumulator for one
        # output tile is finished before we move to the next tile.
        grid=(M // bm, N // bn, nk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),   # A: walks right along K
            pl.BlockSpec((bn, bk), lambda i, j, k: (j, k)),   # B^T: walks right along K (row = output col)
            pl.BlockSpec((1, bn),  lambda i, j, k: (0, j)),   # bias: ignores i and k -> re-fetched only when j changes (Tip #9)
            pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),   # R: same block as the output; ignores k -> fetched once per tile
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),  # C: written back when (i, j) changes, i.e. once
        scratch_shapes=[pl.pltpu.VMEM((bm, bn), jnp.float32)],      # f32 accumulator (Tip #5: lives on-chip across k)
    )(a, b_t, bias.reshape(1, N), res)


def unfused_reference(a, b_t, bias, res):
    """What you're paying for when you don't fuse.  Each line is (at least) one pass over (M, N)."""
    c0 = jnp.dot(a, b_t.T, preferred_element_type=jnp.float32)   # write C0
    c1 = c0 + bias                                                # read C0, write C1
    c2 = jnp.maximum(c1, 0.0)                                     # read C1, write C2
    c3 = c2 + res                                                 # read C2, read R, write C3
    return c3.astype(a.dtype)


def hbm_passes(M, N, dtype_bytes=2):
    """Back-of-envelope HBM bytes for the epilogue, fused vs. unfused."""
    tile = M * N * dtype_bytes
    unfused = 7 * tile + tile          # 7 output passes + 1 read of R
    fused = 1 * tile + tile            # 1 output write + 1 read of R
    return unfused, fused, unfused / fused


if __name__ == "__main__":
    M = N = K = 2048
    key = jax.random.PRNGKey(0)
    ka, kb, kr = jax.random.split(key, 3)
    a = jax.random.normal(ka, (M, K), jnp.bfloat16)
    b_t = jax.random.normal(kb, (N, K), jnp.bfloat16)
    bias = jnp.linspace(-1, 1, N, dtype=jnp.float32)
    res = jax.random.normal(kr, (M, N), jnp.bfloat16)

    out = fused_matmul_epilogue(a, b_t, bias, res)
    ref = unfused_reference(a, b_t, bias, res)
    print("max |fused - unfused| =", float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref.astype(jnp.float32)))))

    u, f, ratio = hbm_passes(8192, 8192)
    print(f"8192x8192 bf16 epilogue traffic: unfused {u/1e9:.2f} GB, fused {f/1e9:.2f} GB, ratio {ratio:.1f}x")
