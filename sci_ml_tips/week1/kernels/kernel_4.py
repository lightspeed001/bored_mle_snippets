# Schematic Triton-style pseudocode; strides, channel tiling, and backward omitted.
# One CTA owns a destination node × output-feature tile.
i = tl.program_id(0)
out_feat = tl.program_id(1) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
start = tl.load(rowptr_ptr + i)       # CSR range for neighbors of destination i
stop = tl.load(rowptr_ptr + i + 1)
acc = tl.full((BLOCK_OUT,), 0.0, tl.float32)  # local aggregate; no global M buffer

# Variable-length loop shown for clarity; bucket / chunk degrees in a real kernel.
for e in range(start, stop):
    j = tl.load(col_idx_ptr + e)      # source node for this directed edge
    h_j = tl.load(H_ptr + ..., mask=out_feat < F, other=0.0)  # source irreps
    edge = tl.load(edge_ptr + ...)    # radial / angular data for edge (j -> i)
    msg = fused_radial_cg_message(h_j, edge)  # per-edge message, kept in registers
    acc += msg                        # aggregate immediately at its destination

# One final store per owned node/output tile after the neighbor reduction.
tl.store(H_next_ptr + ..., acc, mask=out_feat < F)
