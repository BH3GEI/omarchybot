"""fit_load_A.py: per-joint load scale of the twin (STS 'present load', 0..1000) from A's recorded episodes.
For quasi-static samples (joints steady over 3 samples, gripper closed) the twin is posed at the same ticks, settled,
and its actuator torque compared with the real load; scale = median(real / twin) per joint -> sim/load_A.json."""
import sys, json, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'core/tools/newbot/robot'))
import numpy as np, mujoco
import newbot_twin as nt
nt.LOAD_SCALE = {}                     # fit against the unscaled twin torque
tw = nt.Twin((0.9, 0.9, 0.0), False, "none", 0)
S = []
for f in sorted(glob.glob(str(HERE.parent / 'core/data/real/A/episodes/*/ep_*.npz')))[::3]:
    z = np.load(f, allow_pickle=True); cols = list(json.loads(str(z['step_cols']))); s = z['steps']
    if len(s) < 5: continue
    P = s[:, [cols.index(f'j{j}_pos') for j in range(1, 7)]]; L = s[:, [cols.index(f'j{j}_load') for j in range(1, 7)]]
    for i in range(2, len(s), 4):
        if np.abs(P[i] - P[i - 2]).max() < 6 and P[i, 5] < 2200: S.append((P[i], L[i]))
S = S[:: max(1, len(S) // 120)]; print('samples', len(S))
R, Tw = [], []
for p, l in S:
    raw = {str(j + 1): int(p[j]) for j in range(6)}
    with tw.lock:
        mujoco.mj_resetData(tw.m, tw.d)
        for k, v in raw.items():
            tw.d.qpos[tw.qadr[int(k) - 1]] = tw.raw2q(k, v); sv = tw.servo[k]; sv.goal = sv.sp = float(v); sv.v = 0; tw.set_torque(k, 1)
        mujoco.mj_forward(tw.m, tw.d)
    tw.step(500)
    R.append(l[:4]); Tw.append([tw.load(str(j)) for j in range(1, 5)])
R, Tw = np.array(R, float), np.array(Tw, float)
out = {}
for j in range(4):
    ok = np.abs(Tw[:, j]) > 30
    r = R[ok, j] / Tw[ok, j]
    out[str(j + 1)] = float(np.median(r)) if ok.sum() > 10 else 1.0
    print(f'j{j+1}', 'n', int(ok.sum()), 'real |load| median', np.median(np.abs(R[:, j])).round(), 'twin', np.median(np.abs(Tw[:, j])).round(), 'scale', round(out[str(j + 1)], 2),
          'corr', round(float(np.corrcoef(R[ok, j], Tw[ok, j])[0, 1]), 2) if ok.sum() > 3 else None)
json.dump(out, open(HERE / 'load_A.json', 'w')) if '--write' in sys.argv else print('(dry: --write to save)', out)
