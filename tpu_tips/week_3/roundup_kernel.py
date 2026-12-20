"""Roofline walkthrough for Week 3 — where does your matmul sit, and what moves it?

The roofline model says attainable throughput is

    P(I) = min( P_peak,  BW * I )          I = arithmetic intensity, FLOP / byte moved

and the "ridge" I* = P_peak / BW is where the two lines cross.  Below I* you are
memory-bound; above it you are compute-bound and only better dtypes / tiling help.

TPU v5p (per chip, dense):
    bf16  : ~918 TFLOPS,  HBM 2.8 TB/s   ->  ridge ~ 328 FLOP/byte
    int8  : ~1836 TOPS,   HBM 2.8 TB/s   ->  ridge ~ 656 FLOP/byte   (the roof moves UP, and so does the ridge)

For C = A @ B with A:(M,K) B:(K,N):
    FLOPs  = 2 M N K
    bytes  = b_in (M K + K N) + b_out (M N)
    I      = FLOPs / bytes

Every Week 3 tip is a different lever on this one equation:
    #11 align      -> the MXU only delivers P_peak on full 128x128 tiles; odd dims cut P_peak by ceil-waste
    #12 batch      -> raise M: FLOPs grow with M, weight bytes (K N) don't  -> I rises ~linearly in M
    #13 split-K    -> doesn't move I; it moves how many cores see the work (P_peak per chip vs per core)
    #14 bf16       -> b_in 4 -> 2: halves bytes (I doubles) AND restores native MXU rate
    #15 int8       -> b_in 2 -> 1: halves bytes again AND doubles P_peak
"""
from dataclasses import dataclass
import math

HBM_BW = 2.8e12  # bytes / s, v5p

PEAK = {            # FLOP/s (dense), v5p
    "fp32": 918e12 / 4,   # emulated via multi-pass bf16; roughly 1/4 (conservative)
    "bf16": 918e12,
    "int8": 1836e12,
}
BYTES = {"fp32": 4, "bf16": 2, "int8": 1}
MXU = 128


@dataclass
class Shape:
    M: int
    N: int
    K: int
    dtype_in: str = "bf16"
    dtype_out: str = "bf16"

    # --- the five levers -------------------------------------------------------------
    def flops(self):
        return 2 * self.M * self.N * self.K

    def bytes(self):
        bi, bo = BYTES[self.dtype_in], BYTES[self.dtype_out]
        return bi * (self.M * self.K + self.K * self.N) + bo * (self.M * self.N)

    def intensity(self):
        return self.flops() / self.bytes()

    def tile_efficiency(self):
        """#11: fraction of MXU cycles doing useful work. ceil() is the whole story."""
        # N and K are the stationary 128x128 tile dims; M streams through in 8-row sublane groups.
        eff = self.M / (math.ceil(self.M / 8) * 8)
        for d in (self.N, self.K):
            eff *= d / (math.ceil(d / MXU) * MXU)
        return eff

    def peak(self):
        """Attainable P_peak after tile waste."""
        return PEAK[self.dtype_in] * self.tile_efficiency()

    def ridge(self):
        return self.peak() / HBM_BW

    def attainable(self):
        """Roofline: min(compute roof, bandwidth roof)."""
        return min(self.peak(), HBM_BW * self.intensity())

    def bound(self):
        return "memory" if self.intensity() < self.ridge() else "compute"

    def time_us(self):
        return self.flops() / self.attainable() * 1e6


def row(label, s: Shape):
    return (f"{label:<34} I={s.intensity():8.1f} FLOP/B  ridge={s.ridge():6.0f}  "
            f"eff={s.tile_efficiency()*100:5.1f}%  {s.bound():>7}-bound  "
            f"{s.attainable()/1e12:7.1f} TFLOPS  {s.time_us():9.1f} us")


if __name__ == "__main__":
    K = N = 8192
    print(f"v5p roofline, K=N={K}\n")

    # --- #12 batch: slide up the memory-bound slope by raising M -----------------------
    print("Tip #12 — batching raises intensity (bf16):")
    for M in (1, 8, 16, 64, 128, 256, 1024):
        print(row(f"  M={M:<5}", Shape(M, N, K)))

    # --- #11 align: odd dims cut the roof --------------------------------------------
    print("\nTip #11 — alignment (M=1024, bf16):")
    for n in (8192, 8100, 8320):   # aligned / 100-ish / 130-ish (130*64)
        print(row(f"  N={n:<5}", Shape(1024, n, K)))

    # --- #14 / #15 dtype: halve bytes, raise the roof ---------------------------------
    print("\nTips #14/#15 — dtype (M=1024):")
    for dt in ("fp32", "bf16", "int8"):
        print(row(f"  {dt}", Shape(1024, N, K, dtype_in=dt, dtype_out="bf16")))

    # --- decode: M=1 across dtypes, the case that matters -------------------------------
    print("\nDecode (M=1) across dtypes — int8 halves the bytes you're bound by:")
    for dt in ("fp32", "bf16", "int8"):
        print(row(f"  M=1 {dt}", Shape(1, N, K, dtype_in=dt, dtype_out="bf16")))

    # --- #13 split-K: intensity unchanged; it's about program count --------------------
    s = Shape(128, 128, 65536)
    print(f"\nTip #13 — split-K (M=N=128, K=65536): I={s.intensity():.0f} FLOP/B, "
          f"programs without split = {math.ceil(s.M/128)*math.ceil(s.N/128)}; "
          f"with S=4 splits = {4*math.ceil(s.M/128)*math.ceil(s.N/128)}")
