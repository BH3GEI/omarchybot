"""rotfit.py BEFORE.npz AFTER.npz: read-only analysis of two heightmap.py grids taken before/after an in-place base
rotation. Static world cells (height > 3 cm) must move by one 2D rigid motion in the arm frame; its fixed point is the
base's rotation centre (= base centre) in the arm frame. Also reports which objects moved with the robot (identity fit).
Prints JSON plus per-blob residuals under both hypotheses."""
import json, sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def load(p):
    z = np.load(p); med = z['med']; X0, Y0, C = float(z['X0']), float(z['Y0']), float(z['C'])
    return med, X0, Y0, C


def pts(med, X0, Y0, C, lo=0.03, hi=0.40):
    a, b = np.where(np.nan_to_num(med, nan=-1) > lo)
    keep = med[a, b] < hi
    return np.stack([X0 + (a[keep] + .5) * C, Y0 + (b[keep] + .5) * C], 1), med[a[keep], b[keep]]


def blobs(med, X0, Y0, C, lo=0.03):
    m = np.nan_to_num(med, nan=-1) > lo
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        a, b = np.where(lab == i)
        if len(a) < 15: continue
        P = np.stack([X0 + (a + .5) * C, Y0 + (b + .5) * C], 1)
        out.append(dict(P=P, h=float(np.median(med[a, b])), x=[round(P[:, 0].min(), 2), round(P[:, 0].max(), 2)],
                        y=[round(P[:, 1].min(), 2), round(P[:, 1].max(), 2)], n=len(a)))
    return out


def tf(P, th, t): c, s = np.cos(th), np.sin(th); return P @ np.array([[c, s], [-s, c]]) + t


def score(Pb, tree_a, th, t):
    d, _ = tree_a.query(tf(Pb, th, t)); return np.mean(np.minimum(d, 0.05))


mb, X0, Y0, C = load(sys.argv[1]); ma, *_ = load(sys.argv[2])
Bb, Ba = blobs(mb, X0, Y0, C), blobs(ma, X0, Y0, C)
Pa, _ = pts(ma, X0, Y0, C); ta = cKDTree(Pa)
# world = the biggest blob before (sill) plus all blobs with x > 0.15 (valve); fit on the sill + valve only
world = [b for b in Bb if b['x'][1] > 0.15]
Pw = np.concatenate([b['P'] for b in world])
best = (1e9, None)
for th in np.radians(np.arange(-10, 10.01, 0.25)):
    for tx in np.arange(-0.06, 0.0601, 0.005):
        for ty in np.arange(-0.06, 0.0601, 0.005):
            s = score(Pw, ta, th, np.array([tx, ty]))
            if s < best[0]: best = (s, (th, tx, ty))
s0, (th, tx, ty) = best
# refine
from scipy.optimize import minimize
r = minimize(lambda v: score(Pw, ta, v[0], v[1:]), [th, tx, ty], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6))
th, tx, ty = r.x; t = np.array([tx, ty])
# fixed point c: c = c R + t  ->  c (I - R) = t
c_, s_ = np.cos(th), np.sin(th); R = np.array([[c_, s_], [-s_, c_]])
cen = np.linalg.solve((np.eye(2) - R).T, t) if abs(th) > 1e-3 else None
res = []
for b in Bb:
    e_world = score(b['P'], ta, th, t); e_body = score(b['P'], ta, 0.0, np.zeros(2))
    res.append(dict(x=b['x'], y=b['y'], h=round(b['h'], 3), n=b['n'], err_world_cm=round(100 * e_world, 2),
                    err_body_cm=round(100 * e_body, 2), moves_with='robot' if e_body < e_world else 'world'))
print(json.dumps(dict(yaw_deg=round(float(np.degrees(th)), 2), t_cm=[round(100 * tx, 2), round(100 * ty, 2)],
                      fit_err_cm=round(100 * r.fun, 2), base_centre_in_arm_frame_m=None if cen is None else [round(float(v), 3) for v in cen],
                      blobs=res), indent=1))
