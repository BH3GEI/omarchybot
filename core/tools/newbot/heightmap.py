"""heightmap.py BOT CAL_JSON N [SINCE_T] [OUT_NPZ] [UNTIL_T]: read-only. Fuse the newest N daemon frames (depth) into a 1 cm
height-above-floor grid in the arm frame (x forward, y left). Per cell: median height, max height, support count.
Used to measure the robot's own body (base deck, wheels) and nearby objects from the wrist depth camera."""
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin
BOT, CAL, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); SINCE = float(sys.argv[4]) if len(sys.argv) > 4 else 0
OUT = sys.argv[5] if len(sys.argv) > 5 else '/tmp/heightmap_%s.npz' % BOT
UNTIL = float(sys.argv[6]) if len(sys.argv) > 6 else 1e12
A = rkin.Arm(BOT); c = json.load(open(CAL)); A.Rx = np.array(c['Rx']); A.tx = np.array(c['tx']); A.delta = np.array(c['delta'])
FL = -c['floor_h']
MIN_D = float(os.environ.get('MIN_D', '0.12'))   # camera-range floor: >0.25 drops the gripper jaws seen in the wrist image
fs = [f for f in sorted(glob.glob(os.path.expanduser('~/dora-loop/data/*/*.pk.npz'))) if SINCE < float(os.path.basename(f)[:13]) < UNTIL][-N:]
C = 0.01; X0, X1, Y0, Y1 = -0.40, 0.80, -0.70, 0.70
nx, ny = int((X1 - X0) / C), int((Y1 - Y0) / C)
hs = [[[] for _ in range(ny)] for _ in range(nx)]
cnt = np.zeros((nx, ny), int); used = 0
for f in fs:
    try: z = np.load(f); j = json.loads(str(z['joints']))
    except Exception: continue
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * A.S; K = eval(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:4, 0:W:4]; dd = d[::4, ::4]; m = (dd > MIN_D) & (dd < 1.5)
    X = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pc, Rc = A.cam(raw); P = X @ Rc.T + pc
    ix = ((P[:, 0] - X0) / C).astype(int); iy = ((P[:, 1] - Y0) / C).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny); h = P[:, 2] - FL
    frame_cells = {}
    for a, b, hh in zip(ix[ok], iy[ok], h[ok]): frame_cells.setdefault((a, b), []).append(hh)
    for (a, b), l in frame_cells.items(): hs[a][b].append(float(np.median(l))); cnt[a, b] += 1
    used += 1
med = np.full((nx, ny), np.nan); mx = np.full((nx, ny), np.nan)
for a in range(nx):
    for b in range(ny):
        if cnt[a, b] >= 2: med[a, b] = np.median(hs[a][b]); mx[a, b] = np.percentile(hs[a][b], 90)
np.savez_compressed(OUT, med=med, mx=mx, cnt=cnt, X0=X0, Y0=Y0, C=C)
print(json.dumps(dict(frames=used, of=len(fs), out=OUT, floor_z=round(FL, 3), cells=int((cnt >= 2).sum()))))
