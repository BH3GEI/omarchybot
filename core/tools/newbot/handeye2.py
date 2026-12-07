"""handeye2.py BOT FRAMES_DIR [OUT_JSON]: multi-view self-calibration of the wrist camera from daemon frames (*.pk.npz).
The scene (floor, sill, the free-standing valve) is static while the arm moves, so every frame's depth cloud must land on
the same surfaces in the arm frame. Fit, on top of the current rkin_geom calibration:
  camera mount rotation correction (rotvec, 3), mount translation correction (3), joint offsets j2/j3/j4 (3)
by point-to-plane ICP between all overlapping frame pairs (coarse to fine), plus: the floor (lowest dense horizontal
surface) horizontal. j1 (pan) and the depth scale stay fixed (a pan offset is not observable from a static scene).
Validation printed before/after: cross-frame point-to-plane residual, floor tilt, and the orange lever centroid spread
(far vs near views). Read-only on the robot; writes the calibration only to OUT_JSON (not installed)."""
import glob, json, os, sys
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin

BOT, DIR = sys.argv[1], sys.argv[2]; OUT = sys.argv[3] if len(sys.argv) > 3 else None
ARM = rkin.Arm(BOT); G = rkin.G[BOT]
CAL = os.environ.get('CAL')                      # optional start calibration (levelcal-style json)
if CAL:
    c = json.load(open(CAL)); ARM.Rx = np.array(c['Rx']); ARM.tx = np.array(c['tx']); ARM.delta = np.array(c['delta'])
Rx0, tx0, d0 = ARM.Rx.copy(), ARM.tx.copy(), ARM.delta.copy()
NPTS = int(os.environ.get('NPTS', 1200)); rng = np.random.default_rng(0)

F = []
for f in sorted(glob.glob(os.path.join(DIR, '**', '*.pk.npz'), recursive=True)):
    z = np.load(f); j = json.loads(str(z['joints']))
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * ARM.S; K = json.loads(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:3, 0:W:3]; dd = d[::3, ::3]; m = (dd > 0.18) & (dd < 1.0)
    P = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    if len(P) < 800: continue
    _, nb = cKDTree(P).query(P, 16); Q = P[nb] - P[nb].mean(1, keepdims=True)
    ev, evec = np.linalg.eigh(np.einsum('nki,nkj->nij', Q, Q)); N = evec[:, :, 0]
    flat = ev[:, 0] / (ev.sum(1) + 1e-12) < 0.02                       # keep locally planar points only
    P, N = P[flat], N[flat]
    if len(P) < 500: continue
    k = rng.choice(len(P), min(NPTS, len(P)), replace=False)
    im = cv2.imdecode(z['color_jpg'], 1).astype(int); b, g, r = im[..., 0], im[..., 1], im[..., 2]
    om = (r > g + 50) & (r > b + 60) & (r > 120); om = cv2.morphologyEx(om.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    dfull = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * ARM.S
    vs, us = np.nonzero(om & (dfull > 0.12) & (dfull < 1.0)); L = None
    if len(vs) > 150:
        dz = dfull[vs, us]; near = dz < np.percentile(dz, 10) + 0.03
        L = np.stack([(us - K['cx']) / K['fx'] * dz, (vs - K['cy']) / K['fy'] * dz, dz], 1)[near]
    F.append(dict(f=os.path.basename(f), q=ARM.q(raw), P=P[k], N=N[k], L=L, rng=float(np.median(P[:, 2]))))
print('frames', len(F), 'with lever', sum(fr['L'] is not None for fr in F), flush=True)

def cams(x):
    dl = d0.copy(); dl[1:4] += x[6:9]; Rx = Rotation.from_rotvec(x[:3]).as_matrix() @ Rx0; tx = tx0 + x[3:6]; out = []
    for fr in F:
        p, R = rkin.CHAIN.forward(fr['q'] + dl); out.append((p + R @ tx, R @ Rx))
    return out

def world(x):
    cs = cams(x); return cs, [fr['P'] @ Rc.T + pc for (pc, Rc), fr in zip(cs, F)], [fr['N'] @ Rc.T for (pc, Rc), fr in zip(cs, F)]

def corr(x, maxd):
    _, W, Nw = world(x); tr = [cKDTree(w) for w in W]; C = []
    for i in range(len(F)):
        for j in range(len(F)):
            if i == j: continue
            dist, k = tr[j].query(W[i], distance_upper_bound=maxd); ok = np.isfinite(dist)
            ok &= np.abs(np.sum(Nw[i] * Nw[j][np.minimum(k, len(W[j]) - 1)], 1)) > 0.8
            if ok.sum() > 60: C.append((i, j, np.nonzero(ok)[0], k[ok]))
    return C

def floor_tilt(W):
    allp = np.vstack(W); fl = allp[allp[:, 2] < np.percentile(allp[:, 2], 15)]
    c = fl.mean(0); n = np.linalg.svd(fl - c, full_matrices=False)[2][2]; n *= np.sign(n[2]); return n, fl

def res(x, C):
    _, W, Nw = world(x); r = []
    for i, j, a, b in C: r.append(np.sum(Nw[j][b] * (W[i][a] - W[j][b]), 1))
    r = np.concatenate(r); n, _ = floor_tilt(W)
    return np.r_[r / np.sqrt(len(r)) * 30, n[0] * 3, n[1] * 3, x[3:6] * 1.0, x[6:9] * 0.05]

def report(x, tag):
    cs, W, Nw = world(x); C = corr(x, 0.03)
    rr = np.concatenate([np.abs(np.sum(Nw[j][b] * (W[i][a] - W[j][b]), 1)) for i, j, a, b in C])
    n, fl = floor_tilt(W)
    Ls = [(fr['rng'], np.median(fr['L'] @ Rc.T + pc, 0)) for (pc, Rc), fr in zip(cs, F) if fr['L'] is not None]
    Lm = np.array([l for _, l in Ls]); rg = np.array([g for g, _ in Ls]); far, near = rg > np.median(rg), rg <= np.median(rg)
    print(f'{tag}: p2plane median {np.median(rr)*1000:.1f} mm p90 {np.percentile(rr,90)*1000:.1f} pairs {len(C)} | floor tilt '
          f'{np.degrees(np.arccos(n[2])):.1f} deg z {np.median(fl[:,2]):+.3f} | lever med {np.median(Lm,0).round(3).tolist()} '
          f'iqr {(np.percentile(Lm,75,0)-np.percentile(Lm,25,0)).round(3).tolist()} far {np.median(Lm[far],0).round(3).tolist()} '
          f'near {np.median(Lm[near],0).round(3).tolist()}', flush=True)

x = np.zeros(9); report(x, 'before')
LO = np.r_[[-0.6] * 3, [-0.05] * 3, [-0.6] * 3]; HI = -LO
for maxd in [0.10, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02]:
    C = corr(x, maxd); x = least_squares(res, x, args=(C,), bounds=(LO, HI), loss='soft_l1', f_scale=0.3,
                                         x_scale=np.r_[[0.05] * 3, [0.01] * 3, [0.05] * 3], max_nfev=40).x
    print(f' maxd {maxd}: rot {np.degrees(x[:3]).round(2).tolist()} t cm {(x[3:6]*100).round(2).tolist()} dj2-4 deg {np.degrees(x[6:9]).round(2).tolist()}', flush=True)
report(x, 'after')
if OUT:
    dl = d0.copy(); dl[1:4] += x[6:9]
    json.dump(dict(bot=BOT, Rx=(Rotation.from_rotvec(x[:3]).as_matrix() @ Rx0).tolist(), tx=(tx0 + x[3:6]).tolist(), delta=dl.tolist(),
                   n_frames=len(F), src=DIR, start=CAL or 'rkin_geom'), open(OUT, 'w'), indent=1)
    print('wrote', OUT)
