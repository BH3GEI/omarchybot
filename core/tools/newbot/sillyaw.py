"""sillyaw.py BOT CAL_JSON SINCE UNTIL: read-only. Per daemon frame, fit the sill's vertical face plane in the arm frame
(points 3 cm above the floor to 3 cm below the sill top, x 0.25-0.55) and print the median face-normal yaw (deg) and
the face distance along its normal from the arm origin, plus the median of the 2D points (for the line)."""
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin
BOT, CAL, T0, T1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
A = rkin.Arm(BOT); c = json.load(open(CAL)); A.Rx = np.array(c['Rx']); A.tx = np.array(c['tx']); A.delta = np.array(c['delta'])
FL = -c['floor_h']; SILL = c['sill_z']
fs = [f for f in sorted(glob.glob(os.path.expanduser('~/dora-loop/data/*/*.pk.npz'))) if T0 < float(os.path.basename(f)[:13]) < T1]
yaws, ds = [], []
for f in fs:
    try: z = np.load(f); j = json.loads(str(z['joints']))
    except Exception: continue
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * A.S; K = eval(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:2, 0:W:2]; dd = d[::2, ::2]; m = (dd > 0.15) & (dd < 1.2)
    X = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pc, Rc = A.cam(raw); P = X @ Rc.T + pc
    k = (P[:, 2] > FL + 0.03) & (P[:, 2] < SILL - 0.03) & (P[:, 0] > 0.25) & (P[:, 0] < 0.55) & (np.abs(P[:, 1]) < 0.4)
    Q = P[k][:, :2]
    if len(Q) < 400 or np.ptp(Q[:, 1]) < 0.15: continue
    for _ in range(2):   # robust line fit
        mu = np.median(Q, 0); U, S, Vt = np.linalg.svd(Q - mu, full_matrices=False); n = Vt[1]
        if n[0] < 0: n = -n
        r = (Q - mu) @ n; Q = Q[np.abs(r) < 0.01]
    yaws.append(np.degrees(np.arctan2(n[1], n[0]))); ds.append(float(mu @ n))
yaws, ds = np.array(yaws), np.array(ds)
print(json.dumps(dict(frames=len(fs), used=len(yaws), yaw_deg=round(float(np.median(yaws)), 2), yaw_iqr=round(float(np.subtract(*np.percentile(yaws, [75, 25]))), 2),
                      dist_m=round(float(np.median(ds)), 4), dist_iqr=round(float(np.subtract(*np.percentile(ds, [75, 25]))), 4))))
