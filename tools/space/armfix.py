# The painted arm taken out of the painting of room 2: it is drawn over it, also while it lies on its rail.
import numpy as np, cv2, struct, sys
sys.path.insert(0, '/home/claude/work/space')
import armcut
P, A = armcut.P, armcut.A
mask = cv2.dilate((A > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
for d_ in range(2, 9, 2):     # the lit upper rim of the tubes reaches further than the cut
    mask |= cv2.warpAffine((A > 128).astype(np.uint8), np.float32([[1, 0, .55 * d_], [0, 1, -.84 * d_]]), (A.shape[1], A.shape[0]), flags=cv2.INTER_NEAREST)
soft = cv2.inpaint(P, mask * 255, 6, cv2.INPAINT_TELEA)
# Behind the arm: below the edge of the rail its white ledge, above it what lies to the right in the same line,
# mirrored - the sky, and further down the wing with its stripes, which run level.
F = P.copy()
edge = lambda x: 486 + (x - 1020) * (775 - 486) / (1480 - 1020)
lum = P.astype(float).mean(2)
yy, xx = np.indices(mask.shape)
beside = (mask == 0) & (yy > edge(xx)) & (yy < edge(xx) + 45) & (xx > 1040) & (xx < 1460) & (lum > 165)
ledge = np.median(P[beside], axis=0)
for y in range(P.shape[0]):
    xs_ = np.nonzero(mask[y])[0]
    for x in xs_:
        if x < 1050:
            F[y, x] = soft[y, x]
            continue
        if y > edge(x):
            # what hangs down over rail and wall is filled with what is there further along the rail
            for d_ in (48, -48, 72, -72, 96, -96, 130, -130):
                u, w_ = x + int(round(.85 * d_)), y + int(round(.53 * d_))
                if not mask[w_, u] and w_ < 770:
                    F[y, x] = P[w_, u]
                    break
            else:
                F[y, x] = ledge
            continue
        if x < 1130:
            F[y, x] = P[y, x + 210]
            continue
        r = x
        while mask[y, r]:
            r += 1
        r = min(r + 2 + (r - x) % 60, P.shape[1] - 1)
        F[y, x] = F[y, r] if not mask[y, r] else P[y, min(r + 70, P.shape[1] - 1)]
ys, xs = np.nonzero(mask)
smooth = cv2.medianBlur(F, 5)
low = ys > edge(xs)
F[ys[low], xs[low]] = smooth[ys[low], xs[low]]
F_out = P.copy(); F_out[ys, xs] = F[ys, xs]
cv2.imwrite('/dev/shm/arm/erased.png', F_out[400:800, 970:1600])
with open('/dev/shm/arm/armfix.dat', 'wb') as f:
    f.write(b'DRAF' + struct.pack('<III', P.shape[1], P.shape[0], len(ys)))
    for py, px in zip(ys, xs):
        b, g, r = F_out[py, px]; f.write(struct.pack('<IBBB', py * P.shape[1] + px, r, g, b))
print(len(ys))
