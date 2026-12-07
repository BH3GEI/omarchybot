"""levelcal.py BOT FRAMES_DIR [OUT_JSON]: refit the per-bot camera mount (Rx, tx) and pitch-joint offsets (delta j2-j4)
from recorded daemon frames (*.pk.npz with joints), using the scene itself as the target: the floor and the sill top are
both horizontal, each at one height that is the same in every frame.
Per frame: RANSAC planes in the camera frame; with the current calibration, near-horizontal planes (|n_z| > 0.7) are
labelled floor (lower) or sill (z > floor + 0.15). Then least squares over
  rotvec correction on Rx (3), tx correction (3), delta j2/j3/j4 (3), floor height, sill height (2)
with residuals: plane normal x/y in the arm frame (must be 0) and plane offset vs the common height, for every labelled plane.
Prints the residuals before/after, per-pose sill heights, and writes the corrected calibration (not installed)."""
import glob, json, os, sys
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin

TW = float(os.environ.get('TW', 2.0))   # weight of the camera-offset prior (per m)
DW = float(os.environ.get('DW', 0.3))   # weight of the joint-offset prior (per rad)
BOT, DIR = sys.argv[1], sys.argv[2]; OUT = sys.argv[3] if len(sys.argv) > 3 else None
ARM = rkin.Arm(BOT); G = rkin.G[BOT]; Rx0 = np.array(G['Rx']); tx0 = np.array(G['tx']); d0 = np.array(G['delta'])

def planes(Xc, k=3, tol=0.008, it=250, rng=np.random.default_rng(0)):
    out = []; P = Xc
    for _ in range(k):
        if len(P) < 500: break
        best = None
        for _ in range(it):
            a, b, c = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(b - a, c - a); l = np.linalg.norm(n)
            if l < 1e-9: continue
            n /= l; d = -n @ a; m = np.abs(P @ n + d) < tol
            if best is None or m.sum() > best[0].sum(): best = (m, n, d)
        m = best[0]
        if m.sum() < 400: break
        Q = P[m]; c = Q.mean(0); n = np.linalg.svd(Q - c)[2][2]          # refit on inliers
        out.append((n, -n @ c, int(m.sum()), c)); P = P[~m]
    return out

frames = []
for f in sorted(glob.glob(os.path.join(DIR, '**', '*.pk.npz'), recursive=True)):
    z = np.load(f); j = json.loads(str(z['joints']))
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * ARM.S; K = eval(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:6, 0:W:6]; dd = d[::6, ::6]; m = (dd > 0.15) & (dd < 1.3)
    Xc = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    frames.append(dict(f=os.path.basename(f), raw=raw, pl=planes(Xc)))

def cam(raw, p):
    dl = d0.copy(); dl[1:4] += p[6:9]
    q = ARM.q(raw) + dl; pp, R = rkin.CHAIN.forward(q)
    Rx = Rotation.from_rotvec(p[:3]).as_matrix() @ Rx0
    return pp + R @ (tx0 + p[3:6]), R @ Rx

# label planes with the current calibration
p0 = np.zeros(11); obs = []
for fr in frames:
    pc, Rc = cam(fr['raw'], p0)
    hz = []
    for n, d, cnt, c in fr['pl']:
        na = Rc @ n; ca = pc + Rc @ c
        if abs(na[2]) > 0.7: hz.append((ca[2], n, d, cnt, c))
    if not hz: continue
    for h, n, d, cnt, c in hz:
        lab = 'floor' if h < -0.15 else ('sill' if h > -0.08 else None)
        if lab: obs.append((fr, lab, n, d, cnt, c))
p0[9], p0[10] = -G['floor_h'], 0.0
print('frames', len(frames), 'planes', len(obs), 'floor', sum(o[1] == 'floor' for o in obs), 'sill', sum(o[1] == 'sill' for o in obs))

def res(p, detail=False):
    r = []; rows = []
    for fr, lab, n, d, cnt, c in obs:
        pc, Rc = cam(fr['raw'], p); na = Rc @ n; s = 1 if na[2] > 0 else -1; na = na * s; dd = d * s
        hgt = (pc + Rc @ c)[2]                                                   # height where the plane was seen (inlier centroid)
        tgt = p[9] if lab == 'floor' else p[10]
        w = 1.0
        r += [w * na[0] * 0.3, w * na[1] * 0.3, w * (hgt - tgt)]
        rows.append((fr['raw'], lab, hgt, np.degrees(np.arccos(min(1, na[2])))))
    r += list(p[:9] * np.array([0.02] * 3 + [TW] * 3 + [DW] * 3))           # weak prior: small corrections
    return (np.array(r), rows) if detail else np.array(r)

def report(p, tag):
    r, rows = res(p, True); n = len(rows)
    tilt = np.array([x[3] for x in rows]); hs = np.array([x[2] for x in rows if x[1] == 'sill']); hf = np.array([x[2] for x in rows if x[1] == 'floor'])
    print(f'{tag}: tilt median {np.median(tilt):.1f} deg p90 {np.percentile(tilt, 90):.1f}; sill h {np.median(hs):+.3f} sd {hs.std():.3f} range {np.ptp(hs):.3f}; '
          f'floor h {np.median(hf) if len(hf) else float("nan"):+.3f} sd {hf.std() if len(hf) else float("nan"):.3f}')
    return rows

report(p0, 'before')
sol = least_squares(res, p0, loss='soft_l1', f_scale=0.01)
p = sol.x; rows = report(p, 'after')
print('rotvec deg', np.degrees(p[:3]).round(2).tolist(), 'tx cm', (p[3:6] * 100).round(2).tolist(), 'delta j2-4 deg', np.degrees(p[6:9]).round(2).tolist(),
      'floor', round(p[9], 3), 'sill', round(p[10], 3), 'sill-floor', round(p[10] - p[9], 3))
for raw, lab, h, t in sorted(rows, key=lambda x: (x[1], x[0]['2'])):
    if lab == 'sill': print(' sill', {k: raw[k] for k in '1234'}, f'h {h:+.3f} tilt {t:.1f}')
if OUT:
    dl = d0.copy(); dl[1:4] += p[6:9]
    json.dump(dict(bot=BOT, Rx=(Rotation.from_rotvec(p[:3]).as_matrix() @ Rx0).tolist(), tx=(tx0 + p[3:6]).tolist(), delta=dl.tolist(),
                   floor_h=float(-p[9]), sill_z=float(p[10]), n_planes=len(obs)), open(OUT, 'w'), indent=1)
    print('wrote', OUT)
