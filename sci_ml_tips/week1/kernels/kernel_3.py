# Schematic only: fixed (l1,l2,L,m,c1,c2); strides / pointer math omitted.
# PATHS contains exact nonzero (m1,m2,CG) entries for this output block.
edge = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
acc = tl.full((BLOCK_E,), 0.0, tl.float32)  # one partial output per edge

# Short specialized list shown; long lists need packed offsets, not huge unrolling.
for q in tl.static_range(NUM_PATHS):
    m1, m2, cg = PATHS[q]
    a = tl.load(A_ptr + ..., mask=edge < E, other=0.0)  # only this path's input
    b = tl.load(B_ptr + ..., mask=edge < E, other=0.0)
    acc += cg * a * b  # no multiply for an exact-zero CG path

# Store the finished edge tile; the production layout may fuse channel mixing too.
tl.store(T_ptr + ..., acc, mask=edge < E)
