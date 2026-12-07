"""floorobj.py BOT CAL_JSON N [SINCE_T]: obstacles on the floor in front of the base, from the newest N daemon frames.
Depth -> arm frame (rkin + calibration override). Floor = fitted floor height from CAL_JSON. Points 1.5-25 cm above the floor
and below the sill (z < sill - 2 cm) are obstacles; they are gridded at 2 cm, and connected cells with
>= 3 frames of support are reported as boxes (arm frame, metres). Read-only."""
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin
BOT, CAL, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); SINCE = float(sys.argv[4]) if len(sys.argv) > 4 else 0
A = rkin.Arm(BOT); c = json.load(open(CAL)); A.Rx = np.array(c['Rx']); A.tx = np.array(c['tx']); A.delta = np.array(c['delta'])
FL = -c['floor_h']; SILL = c['sill_z']
fs = [f for f in sorted(glob.glob(os.path.expanduser('~/dora-loop/data/*/*.pk.npz'))) if float(os.path.basename(f)[:13]) > SINCE][-N:]
C = 0.02; votes = {}
for f in fs:
    z = np.load(f); j = json.loads(str(z['joints']))
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * A.S; K = eval(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:3, 0:W:3]; dd = d[::3, ::3]; m = (dd > 0.15) & (dd < 1.2)
    X = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pc, Rc = A.cam(raw); P = X @ Rc.T + pc
    h = P[:, 2] - FL; o = P[(h > 0.015) & (h < 0.25) & (P[:, 2] < SILL - 0.02)]
    for key in set(map(tuple, np.floor(o[:, :2] / C).astype(int))): votes[key] = votes.get(key, 0) + 1
    # also record maximum height per cell
cells = {k for k, n in votes.items() if n >= 3}
seen = set(); boxes = []
for k in cells:
    if k in seen: continue
    st = [k]; comp = []; seen.add(k)
    while st:
        a = st.pop(); comp.append(a)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                b = (a[0] + dx, a[1] + dy)
                if b in cells and b not in seen: seen.add(b); st.append(b)
    comp = np.array(comp) * C
    boxes.append(dict(n_cells=len(comp), x=[round(comp[:, 0].min(), 2), round(comp[:, 0].max() + C, 2)], y=[round(comp[:, 1].min(), 2), round(comp[:, 1].max() + C, 2)]))
boxes.sort(key=lambda b: -b['n_cells'])
print(json.dumps(dict(frames=len(fs), floor_z=round(FL, 3), sill_z=round(SILL, 3), boxes=boxes[:8])))
