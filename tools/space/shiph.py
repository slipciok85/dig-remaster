# How high the parts of the shuttle stand in the painting of room 2, so that shadows can lie on them as they are
# shaped. Written as shiph.dat: a quarter of the size of the painting, 0 for empty space, else the height.
# Heights are pixels of the room (six of the painting) above the floor of the bay, plus one.
import numpy as np, cv2, struct, zlib
W, H = 2000 // 4, 1200 // 4
h = np.zeros((H, W), np.float32)
def poly(pts, val):
    m = np.zeros((H * 4, W * 4), np.uint8); cv2.fillPoly(m, [np.int32(pts)], 255)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 127
def flat(pts, z): h[poly(pts, z)] = z
def slope(pts, p0, z0, p1, z1):          # from z0 at p0 to z1 at p1, level across
    m = poly(pts, 1); yy, xx = np.mgrid[0:H, 0:W] * 4.0
    d = np.array(p1, float) - p0; t = np.clip(((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]) / (d @ d), 0, 1)
    h[m] = (z0 + (z1 - z0) * t)[m]
def round_(pts, a, b, radius, base, top):  # a tube or hull lying from a to b
    m = poly(pts, 1); yy, xx = np.mgrid[0:H, 0:W] * 4.0
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a)
    off = np.abs((xx - a[0]) * -d[1] + (yy - a[1]) * d[0]) / radius
    h[m] = (base + (top - base) * np.sqrt(np.clip(1 - off * off, 0, 1)))[m]
# wings, low and flat
flat([(0,715),(200,720),(420,900),(300,1100),(0,960)], 14)
flat([(1250,578),(1345,576),(1500,668),(1800,660),(1897,722),(1890,765),(1755,840),(2000,1070),(2000,1120),(1600,860),(1430,760)], 14)
# the two pods of the engines and the fin
round_([(135,320),(150,248),(180,240),(215,200),(300,152),(400,150),(470,170),(585,325),(520,345),(430,385),(385,480),(330,470),(230,420),(160,375)], (200,240), (480,440), 130, 20, 62)
round_([(775,170),(900,180),(990,240),(1070,335),(1078,410),(1040,455),(1000,400),(890,345),(833,335),(870,240)], (850,190), (1050,420), 100, 20, 55)
flat([(575,0),(640,0),(675,290),(660,292),(600,120)], 60)
# the floor of the bay, the wall behind it with its quilt, the right wall
flat([(400,485),(1000,490),(1180,800),(1000,900),(770,900)], 1)
round_([(385,440),(420,390),(520,345),(690,330),(890,345),(1000,400),(1025,440),(1000,490),(940,645),(800,610),(600,560),(470,540),(400,485)], (400,440), (1020,450), 190, 4, 38)
slope([(1000,490),(1480,790),(1470,800),(1230,800),(1100,820),(940,650)], (1010,700), 2, (1190,590), 30)
flat([(1010,470),(1050,455),(1560,790),(1540,800),(1480,800),(1005,505)], 32)
# the left wall and the open door beyond it
slope([(355,485),(392,482),(760,895),(720,900)], (740,890), 26, (380,490), 32)
slope([(0,592),(215,590),(330,540),(385,490),(720,895),(765,1000),(770,1025),(718,1100),(660,1190),(300,1200),(215,1120),(90,860)], (170,900), 14, (470,720), 34)
# the machine in the bay
flat([(690,690),(740,672),(1000,650),(1085,715),(1040,755),(975,760),(970,835),(900,835),(895,780),(760,780),(735,840),(700,760),(675,745)], 18)
# the hull in front: a round nose on its way down to the floor of the bay
round_([(925,1025),(990,915),(1080,845),(1200,800),(1330,785),(1500,790),(1600,820),(1690,900),(1830,1110),(1900,1200),(870,1200)], (1310,790), (1500,1200), 470, 12, 66)
round_([(720,1200),(770,1020),(775,895),(930,1025),(870,1200)], (900,1000), (860,1200), 200, 10, 28)
h = cv2.GaussianBlur(h, (5, 5), 0) * (h > 0)
# The asteroid at the other end of the room: a flat dome, as large as its small painting says.
full = np.zeros((H, 5856 // 4), np.float32); full[:, :W] = h
yy, xx = np.mgrid[0:H, 0:5856 // 4] * 4.0 + 2.0
dx, dy = (xx / 6 - 823.700) * 0.8333 / 97.939, (yy / 6 - 98.167) / 97.939
small = cv2.imread('/home/claude/work/testdata/dig-space.png', cv2.IMREAD_UNCHANGED)[:512, :512, 3]
there = (np.maximum(abs(dx), abs(dy)) < 0.99) & (cv2.remap(small, np.float32((dx + 1) * 256), np.float32((dy + 1) * 256), cv2.INTER_LINEAR) > 127)
full[there] = (4 + 30 * np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1)))[there]
# No steps from one part to the next: where the height jumps, the edge of a shadow that lies across it is torn. And no gaps:
# every spot has a height, that of the nearest part. Where the sky begins is known to the shader, much finer than here.
_, near = cv2.distanceTransformWithLabels((full <= 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
value = np.zeros(near.max() + 1, np.float32); value[near[full > 0]] = full[full > 0]
full = np.maximum(cv2.GaussianBlur(value[near], (0, 0), 16), 0.01)
h, W = full, 5856 // 4
out = np.where(h > 0, np.clip(np.round(h * 3) + 1, 1, 255), 0).astype(np.uint8)
z = zlib.compress(out.tobytes(), 9)
open('/home/claude/work/testdata/shiph.dat', 'wb').write(b'DRSH' + struct.pack('<III', W, H, len(z)) + z)
cv2.imwrite('/dev/shm/shiph.png', out)
print(len(z))
