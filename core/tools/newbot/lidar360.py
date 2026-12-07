"""lidar360.py OUT_PREFIX F1.jsonl F2.jsonl ...: fuse lidar dumps taken during a stepwise in-place turn into one 2D map in
the first scan's base frame. Removes body-fixed returns (cells occupied in >60% of scans, in the base frame), then
registers each scan to the growing map (scan-to-map ICP, rotation + translation, initialised from the previous pose).
Writes OUT_PREFIX.npy (points) and OUT_PREFIX.png, prints per-scan poses."""
import json, sys, numpy as np, cv2, warnings
from scipy.spatial import cKDTree
warnings.filterwarnings('ignore')
L = np.array([0.14, 0.0])
def load(f):
    S = [json.loads(l) for l in open(f)]; R = np.array([s['ranges'] for s in S], float); R[R <= 0.06] = np.nan; r = np.nanmedian(R, 0)
    a = S[0]['angle_min'] + np.arange(len(r)) * S[0]['angle_increment']; ok = np.isfinite(r) & (r < 4)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1) + L
scans = [load(f) for f in sys.argv[2:]]
C = 0.03; cnt = {}
for P in scans:
    for k in set(map(tuple, np.floor(P / C).astype(int))): cnt[k] = cnt.get(k, 0) + 1
body = {k for k, n in cnt.items() if n > 0.6 * len(scans)}
np.save(sys.argv[1] + '_body.npy', np.array(sorted(body)))
scans = [P[[tuple(k) not in body for k in np.floor(P / C).astype(int)]] for P in scans]
scans = [P[(np.abs(P[:, 0]) > 0.20) | (np.abs(P[:, 1]) > 0.34)] for P in scans]
ARMZ = lambda P: (P[:, 0] > 0.0) & (P[:, 0] < 0.40) & (P[:, 1] > -0.40) & (P[:, 1] < -0.10)   # the arm (front right)
scans = [P[~ARMZ(P)] for P in scans]
def tf(P, th, t): c, s = np.cos(th), np.sin(th); return P @ np.array([[c, s], [-s, c]]) + t
def icp(P, M, th, t):
    tree = cKDTree(M)
    for _ in range(30):
        Q = tf(P, th, t); d, i = tree.query(Q); m = d < max(0.15, np.percentile(d, 60))
        A, B = P[m], M[i[m]]; ma, mb = A.mean(0), B.mean(0); H = (A - ma).T @ (B - mb)
        U, S, Vt = np.linalg.svd(H); Rm = (U @ Vt).T
        if np.linalg.det(Rm) < 0: Vt[1] *= -1; Rm = (U @ Vt).T
        th = np.arctan2(Rm[1, 0], Rm[0, 0]); t = mb - ma @ Rm.T
    return th, t, float(np.median(tree.query(tf(P, th, t))[0]))
poses = [(0.0, np.zeros(2), 0.0)]; M = scans[0]
th, t = 0.0, np.zeros(2)
for P in scans[1:]:
    best = None
    for d0 in (-np.radians(8.5), -np.radians(6), -np.radians(11), 0.0):   # CW step -> world frame angle decreases
        r = icp(P, M, th + d0, t)
        if best is None or r[2] < best[2]: best = r
    th, t, e = best; poses.append(best); M = np.vstack([M, tf(P, th, t)])
for k, (th, t, e) in enumerate(poses): print('scan %2d yaw %7.1f deg  t %+.3f %+.3f  med err %.3f' % (k, np.degrees(th), t[0], t[1], e))
np.save(sys.argv[1] + '.npy', M)
sc = 150; W = H = 900; img = np.full((H, W, 3), 255, np.uint8)
def px(x, y): return int(W / 2 - y * sc), int(H / 2 - x * sc)
for rr in [0.5, 1, 1.5, 2, 2.5]: cv2.circle(img, px(0, 0), int(rr * sc), (225, 225, 225), 1); cv2.putText(img, '%.1fm' % rr, px(rr, 0.02), 0, 0.4, (150, 150, 150), 1)
for x, y in M: cv2.circle(img, px(x, y), 2, (200, 60, 0), -1)
cv2.rectangle(img, px(0.185, 0.325), px(-0.185, -0.325), (0, 160, 0), 2); cv2.circle(img, px(0, 0), int(0.374 * sc), (0, 160, 0), 1)
cv2.arrowedLine(img, px(0, 0), px(0.3, 0), (0, 0, 255), 2)
th, t, _ = poses[-1]; cv2.arrowedLine(img, px(*t), px(*(t + 0.3 * np.array([np.cos(th), np.sin(th)]))), (255, 0, 255), 2)
cv2.putText(img, 'lidar map, start-pose base frame (up = start heading, red); magenta = final heading', (8, 18), 0, 0.5, (0, 0, 0), 1)
cv2.imwrite(sys.argv[1] + '.png', img)
