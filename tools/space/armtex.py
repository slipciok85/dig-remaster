# The texture of the moving arm made from the painted one: every point of it is taken from where the engine
# would draw it while the arm lies on its rail, so that at rest it is the painting again.
import zlib, struct, sys, numpy as np, cv2
sys.path.insert(0, '/home/claude/work/space')
import armcut
P = armcut.P.astype(np.float32); A = armcut.A.astype(np.float32) / 255
d = open('/home/claude/work/space/arm_orig.dat', 'rb').read()
whole, packed = struct.unpack('<II', d[4:12]); a = bytearray(zlib.decompress(d[12:12 + packed]))
n, npo = struct.unpack('<II', a[:8])
sizes = [struct.unpack('<HH', a[8 + 4*i:12 + 4*i]) for i in range(n)]
o = 8 + 4*n + sum(w*h*4 for w, h in sizes[:0])
W, H = sizes[0]; start = 8 + 4*n
FINE, MIDDLE, KTALL, KJ = 2.1, (354 - 300 + 0.5) * 76 / 108 * 3, 1.2, 0.72
# the pose of the arm on its rail
sx, sy, ex, ey, tx, ty = 253.3, 130.4, 212.2, 104.4, 166.8, 75.2
AT = lambda x, y: np.array([(x + .5) * 4, (y + .5) * 4 * KTALL])
S, E_, T = AT(sx, sy), AT(ex, ey), AT(tx, ty)
S = S + (S - E_) / np.linalg.norm(S - E_) * 24
col = (np.arange(W) + .5) / FINE - .5
row = (np.arange(H) + .5 - MIDDLE) / FINE
s, v = np.meshgrid(col, row)
def seg(p, q, s0, s1, rig0, rig1, k0, k1, lift):
    L = np.linalg.norm(q - p); dx, dy = (q - p) / L; nx, ny = -dy, dx
    side = 1.0 if nx*.8 - ny*.6 >= 0 else -1.0
    r0, r1 = rig0*k0*KJ, rig1*k1*KJ; between = L - r0 - r1
    al = np.where(s < s0 + rig0, (s - s0)*k0*KJ, np.where(s > s1 - rig1, L - (s1 - s)*k1*KJ,
                  r0 + (s - s0 - rig0) / (s1 - rig1 - s0 - rig0) * between))
    k = k0 + (k1 - k0) * np.clip(al / L, 0, 1)
    b = v * k + lift * side
    X = p[0] + al*dx + b*nx; Y = p[1] + al*dy + b*ny
    # quarters of a pixel of the game, the upright ones square, into pixels of the painting
    return (X / 4 * 6).astype(np.float32) - .5, (Y / KTALL / 4 * 6).astype(np.float32) - .5
X1, Y1 = seg(S, E_, 100, 610, 10, 60, .88, .80, 3)
X2, Y2 = seg(E_, T, 610, 1212, 60, 95, .80, .66, 1)
upper = s < 610
X = np.where(upper, X1, X2); Y = np.where(upper, Y1, Y2)
pm = np.dstack([P * A[:, :, None], A * 255]).astype(np.float32)
tex = cv2.remap(pm, X, Y, cv2.INTER_CUBIC, borderValue=0)
tex = np.clip(tex, 0, 255); tex[:, :, :3] = np.minimum(tex[:, :, :3], tex[:, :, 3:])
# near the foot the nose of the shuttle stands before the arm: there the tube goes on as it was just before
mid = int(MIDDLE)
clean = next(c for c in range(int(100*FINE), W) if X1[mid, c] < 1480)
tex[:, int(90*FINE):clean] = tex[:, clean:clean + 1]
rgba = np.round(tex[:, :, [2, 1, 0, 3]]).astype(np.uint8)
delta = np.diff(rgba.astype(np.int16), axis=1, prepend=0).astype(np.uint8)
a[start:start + W*H*4] = delta.transpose(2, 0, 1).tobytes()
z = zlib.compress(bytes(a), 9)
open('/dev/shm/arm/arm.dat', 'wb').write(b'DRA2' + struct.pack('<II', len(a), len(z)) + z)
show = rgba.astype(float); bg = np.zeros((H, W, 3)) + (255, 0, 255)
Q = (show[:, :, :3] + bg * (1 - show[:, :, 3:] / 255)).astype(np.uint8)
cv2.imwrite('/dev/shm/arm/tex.png', Q[:, :, ::-1])
print(clean, len(z))
