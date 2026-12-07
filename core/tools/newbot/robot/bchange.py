"""bchange.py BOT CAL_JSON [MINUTES=60]: read-only change detector for a robot that may not drive (tethered).
Fuses the daemon's wrist depth frames of the last MINUTES into a 1 cm height-above-floor grid (arm frame), compares it
with the reference grid ~/dora-loop/changes/ref.npz (made from the first run) and appends one json line per run to
~/dora-loop/changes/changes.jsonl: blobs of >= MIN_AREA cells whose height changed by > DH (appeared: higher now; gone).
Hourly grids are kept as hm_<unix>.npz (small). Runs from cron; never touches the servos."""
import glob, json, os, sys, time
import numpy as np, cv2, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rkin
BOT, CAL = sys.argv[1], sys.argv[2]; MIN = float(sys.argv[3]) if len(sys.argv) > 3 else 60
OUTD = os.path.expanduser('~/dora-loop/changes'); os.makedirs(OUTD, exist_ok=True)
DH, MIN_AREA, MIN_D = 0.04, 30, 0.25           # 4 cm, 30 cm^2, ignore depth < 25 cm (the gripper jaws)
A = rkin.Arm(BOT); c = json.load(open(CAL)); A.Rx = np.array(c['Rx']); A.tx = np.array(c['tx']); A.delta = np.array(c['delta'])
FL = -c['floor_h']; C = 0.01; X0, X1, Y0, Y1 = -0.40, 0.80, -0.70, 0.70; nx, ny = int((X1 - X0) / C), int((Y1 - Y0) / C)
now = time.time(); fs = [f for f in sorted(glob.glob(os.path.expanduser('~/dora-loop/data/*/*.pk.npz')))
                         if now - MIN * 60 < float(os.path.basename(f)[:13]) <= now][::2]
stack = []
for f in fs:
    try: z = np.load(f); j = json.loads(str(z['joints']))
    except Exception: continue
    if not j: continue
    raw = {k: v['pos'] for k, v in j.items()}
    d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED).astype(float) / 1000 * A.S; K = json.loads(str(z['intrinsics']))
    H, W = d.shape; v, u = np.mgrid[0:H:4, 0:W:4]; dd = d[::4, ::4]; m = (dd > MIN_D) & (dd < 1.5)
    X = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pc, Rc = A.cam(raw); P = X @ Rc.T + pc
    ix = ((P[:, 0] - X0) / C).astype(int); iy = ((P[:, 1] - Y0) / C).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny); idx = ix[ok] * ny + iy[ok]; h = P[ok, 2] - FL
    s = np.bincount(idx, h, nx * ny); n = np.bincount(idx, None, nx * ny)
    g = np.full(nx * ny, np.nan, np.float32); g[n > 0] = s[n > 0] / n[n > 0]; stack.append(g)
rec = dict(t=round(now), frames=len(stack))
if len(stack) < 20:
    rec['ev'] = 'too_few_frames'
else:
    S = np.array(stack); cnt = np.isfinite(S).sum(0).reshape(nx, ny)
    med = np.nanmedian(S, 0).reshape(nx, ny)
    med[cnt < 3] = np.nan
    np.savez_compressed(os.path.join(OUTD, 'hm_%d.npz' % now), med=med, cnt=cnt, X0=X0, Y0=Y0, C=C)
    ref = os.path.join(OUTD, 'ref.npz')
    if not os.path.exists(ref):
        np.savez_compressed(ref, med=med, cnt=cnt, X0=X0, Y0=Y0, C=C); rec.update(ev='ref', cells=int(np.isfinite(med).sum()))
    else:
        r = np.load(ref)['med']; both = np.isfinite(r) & np.isfinite(med); dz = np.where(both, med - r, 0)
        rec.update(ev='check', overlap=int(both.sum()), blobs=[])
        for sign, mask in (('appeared', dz > DH), ('gone', dz < -DH)):
            k, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for i in range(1, k):
                if st[i, cv2.CC_STAT_AREA] < MIN_AREA: continue
                cy, cx = cen[i]; sel = lab == i
                rec['blobs'].append(dict(kind=sign, area_cm2=int(st[i, cv2.CC_STAT_AREA]), x=round(X0 + (cx + .5) * C, 2),
                                         y=round(Y0 + (cy + .5) * C, 2), dh_cm=round(float(np.abs(dz[sel]).max()) * 100, 1)))
        rec['changed'] = bool(rec['blobs'])
open(os.path.join(OUTD, 'changes.jsonl'), 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec))
