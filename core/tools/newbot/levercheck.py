"""levercheck.py FRAMES_DIR CAL_JSON...: validation for a camera calibration of A. Per frame: orange lever blob (not touching the
image border, >= 60 % of its pixels with valid depth 0.15-0.8 m) -> nearest-surface orange points -> arm frame median.
A static lever must give the same point from every pose: prints median and spread (IQR, and z vs camera range)."""
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin
D = sys.argv[1]; fr = []
for f in sorted(glob.glob(os.path.join(D, '**', '*.pk.npz'), recursive=True)):
    z = np.load(f); raw = {k: v['pos'] for k, v in json.loads(str(z['joints'])).items()}; K = json.loads(str(z['intrinsics']))
    im = cv2.imdecode(z['color_jpg'], 1).astype(int); b, g, r = im[..., 0], im[..., 1], im[..., 2]
    om = ((r > g + 50) & (r > b + 60) & (r > 120)).astype(np.uint8); om = cv2.morphologyEx(om, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(om)
    if k < 2: continue
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); x, y, w, h, a = st[i]
    H, W = om.shape
    if a < 400 or (os.environ.get("BORDER") and (x <= 2 or y <= 2 or x + w >= W - 3 or y + h >= H - 3)): continue
    d = cv2.imdecode(z['depth_png'], -1).astype(float) / 1000; vs, us = np.nonzero(lab == i); dz = d[vs, us]; ok = (dz > 0.15) & (dz < 0.8)
    if ok.mean() < 0.6: continue
    vs, us, dz = vs[ok], us[ok], dz[ok]; near = dz < np.percentile(dz, 20) + 0.03
    fr.append((raw, K, us[near], vs[near], dz[near]))
print('usable frames', len(fr))
for cal in sys.argv[2:]:
    A = rkin.Arm('A')
    if cal != '-':
        c = json.load(open(cal)); A.Rx = np.array(c['Rx']); A.tx = np.array(c['tx']); A.delta = np.array(c['delta'])
    L = []; R = []
    for raw, K, us, vs, dz in fr:
        dd = dz * A.S; pc, Rc = A.cam(raw)
        L.append(np.median(np.stack([(us - K['cx']) / K['fx'] * dd, (vs - K['cy']) / K['fy'] * dd, dd], 1) @ Rc.T + pc, 0)); R.append(np.median(dz))
    L = np.array(L); R = np.array(R); iqr = np.percentile(L, 75, 0) - np.percentile(L, 25, 0)
    sl = np.polyfit(R, L[:, 2], 1)[0]
    print(f'{os.path.basename(cal):28s} lever med {np.median(L,0).round(3).tolist()} iqr cm {(iqr*100).round(1).tolist()} '
          f'sd cm {(L.std(0)*100).round(1).tolist()} dz/drange {sl:+.2f} range {R.min():.2f}-{R.max():.2f}')
