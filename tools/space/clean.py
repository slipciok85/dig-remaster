# Two faults of the small painting of the shuttle that flies (dig-space.png): specks of nonsense that a network left
# on its white nose, and a ragged black rim round the engines.
import numpy as np, cv2
F = '/home/claude/work/testdata/dig-space.png'
im = cv2.imread(F, cv2.IMREAD_UNCHANGED)
rgb, a = im[:, :, :3].copy(), im[:, :, 3].copy()
x0, y0, x1, y1 = 1024 + 735, 742, 1024 + 860, 832          # the nose
q = rgb[y0:y1, x0:x1].astype(int)
bad = ((q.max(2) - q.min(2) > 70) | (q.mean(2) < 150)).astype(np.uint8)
bad = cv2.dilate(bad, np.ones((3, 3), np.uint8)) * 255
rgb[y0:y1, x0:x1] = cv2.inpaint(rgb[y0:y1, x0:x1], bad, 4, cv2.INPAINT_TELEA)
print('specks', int((bad > 0).sum()))
# the black rim: beside the engines and the fin only what is close round something that is lit stays
for box in (np.s_[0:400, 1024 + 180:1024 + 820], np.s_[380:485, 1024 + 215:1024 + 345]):
    lit = ((rgb[box].mean(2) >= 24) & (a[box] >= 40)).astype(np.uint8)
    lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    keep = cv2.morphologyEx(lit, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8)) * 255
    alpha = a[box]
    print('rim', int(((alpha > 40) & (keep == 0)).sum()))
    alpha[:] = np.minimum(alpha, cv2.GaussianBlur(keep, (3, 3), 0))
# two more specks of the same kind, green ones, left of the middle of the nose
t = rgb[:1024, 1024:].astype(int)
green = ((t[:, :, 1] - np.maximum(t[:, :, 0], t[:, :, 2]) > 40) & (a[:1024, 1024:] > 100)).astype(np.uint8)
green = cv2.dilate(green, np.ones((3, 3), np.uint8)) * 255
rgb[:1024, 1024:] = cv2.inpaint(rgb[:1024, 1024:], green, 3, cv2.INPAINT_TELEA)
cv2.imwrite(F, np.dstack([rgb, a]), [cv2.IMWRITE_PNG_COMPRESSION, 9])
