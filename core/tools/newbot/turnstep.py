"""turnstep.py PREV.jsonl CUR.jsonl: estimate the base rotation between two lidar dumps (rotation about the base centre,
lidar at base (0.14, 0)), and flag lidar points (in the unoccluded sector) that lie inside the body sweep circle but
outside the footprint. Prints JSON: rot_deg (+ = robot turned CW), fit_cm, hazards, nearest outside point."""
import json, sys, numpy as np
from scipy.spatial import cKDTree
L = np.array([0.14, 0.0]); HX, HY, RS = 0.185, 0.325, 0.374
def load(p):
    S = [json.loads(l) for l in open(p)]; R = np.array([s['ranges'] for s in S], float); R[R <= 0.06] = np.nan
    import warnings; warnings.filterwarnings('ignore'); r = np.nanmedian(R, 0)
    a = S[0]['angle_min'] + np.arange(len(r)) * S[0]['angle_increment']; ad = np.degrees(a) % 360
    ok = np.isfinite(r) & ((ad < 140) | (ad > 320)) & (r < 4)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1) + L      # base frame
def rot(P, d): t = np.radians(d); c, s = np.cos(t), np.sin(t); return P @ np.array([[c, s], [-s, c]])
A, B = load(sys.argv[1]), load(sys.argv[2])
tb = cKDTree(B); best = None
for d in np.arange(-25, 25.01, 0.25):       # robot CW by d -> world appears CCW by d
    e = np.mean(np.minimum(tb.query(rot(A, d))[0], 0.10))
    if best is None or e < best[0]: best = (e, d)
out = (np.abs(B[:, 0]) > HX + 0.01) | (np.abs(B[:, 1]) > HY + 0.01)
rr = np.hypot(*B.T); haz = B[out & (rr < RS + 0.03)]
near = B[out][np.argmin(rr[out])] if out.any() else None
print(json.dumps(dict(rot_deg=round(float(best[1]), 2), fit_cm=round(100 * best[0], 2), n=len(B), hazards=haz.round(3).tolist()[:6],
                      nearest_outside=None if near is None else [round(float(v), 3) for v in near], nearest_r=None if near is None else round(float(np.hypot(*near)), 3))))
