# Schematic only: recurrence, strides, and pointer arithmetic are omitted.
# One CTA handles a tile of edge directions for the current geometry.
r = tl.load(edge_vec_ptr + ...)
theta, phi = angles_from_unit_vector(r)
sin_phi, cos_phi = tl.sin(phi), tl.cos(phi)  # compute phase inputs once

# Recurrence builds all required modes through LMAX, reusing lower orders.
Y_tile = real_sh_recurrence(theta, sin_phi, cos_phi, LMAX)

# If the same CTA runs the layers, use Y_tile directly and skip global store/load.
# For separate launches, store one compact per-edge cache (this adds HBM traffic).
tl.store(Y_cache_ptr + ..., Y_tile, mask=...)  # separate-kernel variant only

# A later launch gathers the cache; a fused CTA would keep using its local Y_tile.
Y = tl.load(Y_cache_ptr + ..., mask=...)
msg = message_fn(src, dst, Y)
