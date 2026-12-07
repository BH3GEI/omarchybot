"""clearance.py BOT [N]: read-only. From the newest N recorded daemon frames (~/dora-loop/data/<date>/*.pk.npz,
with joints), put depth into the arm frame (rkin) and report what is in front of the base:
  - x_min of points in the base corridor (|y| < 0.22 m) from 3 cm above the floor up to 0.5 m: nearest obstacle;
  - the sill face x (10th percentile of corridor points 3-10 cm above the floor);
  - floor-level objects (2-12 cm above the floor) in the corridor nearer than the sill face."""
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rkin
BOT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ARM = rkin.Arm(BOT); FLOOR = -rkin.G[BOT]['floor_h']
fs = sorted(glob.glob(os.path.expanduser('~/dora-loop/data/*/*.pk.npz')))[-N:]
P = []
for f in fs:
    z = np.load(f); j = json.loads(str(z['joints']))
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * ARM.S; K = eval(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:2, 0:W:2]; dd = d[::2, ::2]; m = (dd > 0.15) & (dd < 2.0)
    X = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pc, Rc = ARM.cam(raw); P.append(X @ Rc.T + pc)
P = np.concatenate(P); h = P[:, 2] - FLOOR
cor = P[(np.abs(P[:, 1]) < 0.22) & (P[:, 0] > 0.05)]; hc = cor[:, 2] - FLOOR
obst = cor[(hc > 0.03) & (hc < 0.5)]
face = cor[(hc > 0.03) & (hc < 0.10)]
out = dict(frames=len(fs), floor_z=round(FLOOR, 3), n_corridor=int(len(cor)),
           x_min_obstacle=None if not len(obst) else round(float(np.percentile(obst[:, 0], 1)), 3),
           sill_face_x=None if not len(face) else round(float(np.percentile(face[:, 0], 10)), 3),
           floor_seen_x=None if not len(cor) else [round(float(np.percentile(cor[np.abs(hc) < 0.02][:, 0], q)), 3) for q in (5, 50)] if np.any(np.abs(hc) < 0.02) else None)
print(json.dumps(out))
