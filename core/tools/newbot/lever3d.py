"""lever3d.py BOT CAL_JSON EPISODE.npz...: lever position from episode keyframes under a calibration (rkin_geom-style
Rx/tx/delta overrides). For each keyframe: orange mask (RGB keyframes), depth on the mask, arm-frame points; prints the
median and spread of the orange points, plus the sill plane height under the jaws for reference. Read-only."""
import json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robot'))
import rkin
BOT, CAL = sys.argv[1], sys.argv[2]
A = rkin.Arm(BOT)
if CAL != '-':
    c = json.load(open(CAL)); A.Rx = np.array(c['Rx']); A.tx = np.array(c['tx']); A.delta = np.array(c['delta'])
for fn in sys.argv[3:]:
    e = np.load(fn, allow_pickle=True); info = json.loads(str(e['key_info'])); names = json.loads(str(e['key_names']))
    for k, nm in enumerate(names):
        rgb = e[f'key{k}_rgb']; d = e[f'key{k}_depth'].astype(float) / 1000 * A.S; K = info[k]['intr']
        jv = info[k]['joints']; raw = {j: int(v['pos'] if isinstance(v, dict) else v) for j, v in jv.items()}
        r, g, b = [rgb[..., i].astype(int) for i in range(3)]
        m = (r > g + 50) & (r > b + 60) & (r > 120)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        pc, Rc = A.cam(raw)
        def arm(vs, us):
            dd = d[vs, us]; return np.stack([(us - K['cx']) / K['fx'] * dd, (vs - K['cy']) / K['fy'] * dd, dd], 1) @ Rc.T + pc
        vs, us = np.nonzero(m & (d > 0.1) & (d < 1.0))
        jaw = A.jaw(raw)
        line = f"{os.path.basename(fn)} {nm:12s} jaw {jaw.round(3).tolist()} orange {int(m.sum())} withdepth {len(vs)}"
        if len(vs) > 50:
            X = arm(vs, us); line += f" med {np.median(X, 0).round(3).tolist()} iqr {(np.percentile(X, 75, 0) - np.percentile(X, 25, 0)).round(3).tolist()}"
            # orange pixels whose depth is near the nearest orange depth (the lever, not what is behind it)
            dz = d[vs, us]; near = dz < np.percentile(dz, 10) + 0.03; Xn = X[near]
            line += f" near {np.median(Xn, 0).round(3).tolist()} n {int(near.sum())}"
        print(line)
