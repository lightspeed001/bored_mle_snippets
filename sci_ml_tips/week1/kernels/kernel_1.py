# Schematic only: fixed (l1,l2,L,m); production strides/addresses omitted.
# One CTA owns an edge × output-channel tile; acc stays on chip.
e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
acc = tl.full((BLOCK_E, BLOCK_O), 0.0, tl.float32)

# PATHS holds only admissible (c1,c2,m1,m2,CG) terms.
for q in tl.static_range(NUM_PATHS):
    c1, c2, m1, m2, cg = PATHS[q]
    a = tl.load(A_ptr + ..., mask=e < E, other=0.0)  # one input component
    b = tl.load(B_ptr + ..., mask=e < E, other=0.0)
    w = tl.load(W_ptr + ..., mask=o < O, other=0.0)  # channel mixing weight
    # Broadcast across the tile; don't write a global pair-product tensor P.
    acc += (a[:, None] * b[:, None]) * (cg * w[None, :])

# One masked store of the completed output tile; no global P/Q scratch.
tl.store(Y_ptr + ..., acc, mask=(e[:, None] < E) & (o[None, :] < O))
