"""Wrist-camera closed-loop reach to the valve lever, FK-free (depth only, works in the dark).
Each frame: level frame from the floor/sill planes (approach.analyse) -> lever grasp point L (valve body + lever
segmentation) and the jaw centre Gc (old B camera->tcp extrinsic, rigid bracket) in the same frame. A local Jacobian
d(L-Gc)/dq for joints 1-4 is measured by small probe moves, then damped least-squares steps (shoulder heavily
penalised: centre of mass stays back) drive L - Gc to the goal offset (pre-grasp: lever 6 cm beyond the jaws).
usage: servo.py probe | servo.py pregrasp [ahead=0.06] | servo.py hover [hover=0.05]      always homes the arm at the end."""
import sys, os, json, math, time
import numpy as np
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv; sys.argv = ['approach', 'left', '0']
import approach as A
sys.argv = _argv
ROOT = A.ROOT
c = json.load(open(f'{ROOT}/valve_calib.json')); Rx = Ro.from_rotvec(c['rotvec']).as_matrix(); tx = np.array(c['t'])
G_TCP = np.array([0.0, 0.003, -0.036])            # grasp centre in the tcp frame (valve_run.py)
GC_CAM = Rx.T @ (G_TCP - tx)                       # jaw centre in the camera frame
JOINTS = ['1', '2', '3', '4']
W = np.array([1.0, 4.0, 1.0, 1.0])                 # step cost per joint (shoulder penalised)
PROBE = {'1': 40, '2': 40, '3': -60, '4': 60}       # probe sizes (ticks); j3 down = elbow opens forward
MAXSTEP = 80                                        # ticks per joint per servo step

TRK = {}   # tracking state: sill_d (camera->sill top distance), body_left, body_front

def level_frame(d, K):
    """camera point -> (fwd, left, height above the SILL TOP). The sill-top plane is the horizontal plane whose
    distance is closest to the tracked one (first frame: floor distance - SILL_H, or the plane at 0.24-0.36 m)."""
    from planecal import planes
    dd = d.astype(float) / 1000; H, Wd = dd.shape; v, u = np.mgrid[0:H, 0:Wd]; m = (dd > 0.15) & (dd < 1.6)
    P = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pl = planes(P[np.random.default_rng(0).choice(len(P), min(30000, len(P)), replace=False)], 6)
    if 'up' in TRK:   # follow the previous 'up' (works after a wrist roll), else the floor faces down in the image
        hz0 = [p for p in pl if -p['n'] @ TRK['up'] > 0.8 and p['cnt'] > 300]
    else:
        hz0 = [p for p in pl if p['n'][1] > 0.3 and p['cnt'] > 300]
    if not hz0: return None
    big = max(hz0, key=lambda q: q['cnt']); hz = [q for q in pl if abs(q['n'] @ big['n']) > 0.985 and q['cnt'] > 300]
    if 'sill_d' in TRK: ref = TRK['sill_d']
    else:
        fl = max(hz, key=lambda q: q['d']); ref = fl['d'] - A.SILL_H if fl['d'] > 0.38 else fl['d']
    sp = min(hz, key=lambda q: abs(q['d'] - ref))
    if abs(sp['d'] - ref) > 0.12: A.log(ev='sill_plane_jump', ref=ref, got=sp['d']); return None
    TRK['sill_d'] = sp['d']; up = -sp['n']; TRK['up'] = up
    fwd = np.array([0, 0, 1.]) - up * up[2]; fwd /= np.linalg.norm(fwd); left = np.cross(up, fwd)
    M = np.stack([fwd, left, up]); tf = lambda X: X @ M.T + np.array([0, 0, sp['d']])
    return tf(P), tf, sp['d']

def lever(Q):
    """valve body (12-16 cm above the sill top) + lever (6.5-11 cm, sticking out on the +left side), searched near
    the tracked body position"""
    bl, bf = TRK.get('body_left'), TRK.get('body_front')
    near = Q[(Q[:, 0] > 0.05) & (Q[:, 0] < 0.5) & (np.abs(Q[:, 1]) < 0.35)]
    if bl is not None: near = near[(np.abs(near[:, 1] - bl) < 0.15) & (np.abs(near[:, 0] - bf) < 0.12)]
    body = near[(near[:, 2] > 0.12) & (near[:, 2] < 0.16)]
    if len(body) < 150: return None
    if bl is None:   # first frame: the densest 10 cm column
        h, e = np.histogram(body[:, 1], bins=np.arange(-0.35, 0.36, 0.02)); c = e[h.argmax()] + 0.01
        body = body[np.abs(body[:, 1] - c) < 0.06]
    lc = float(np.median(body[:, 1])); bf2 = float(np.percentile(body[:, 0], 10))
    if np.ptp(body[:, 1]) > 0.2: A.log(ev='body_wide', ptp=float(np.ptp(body[:, 1])))
    TRK['body_left'], TRK['body_front'] = lc, bf2
    lv = near[(near[:, 2] > 0.06) & (near[:, 2] < 0.11) & (near[:, 1] > lc + 0.045) & (near[:, 1] < lc + 0.16) & (np.abs(near[:, 0] - bf2) < 0.07)]
    if len(lv) < 60: return dict(body_left=lc, body_front=bf2, n=int(len(lv)))
    tip = float(np.percentile(lv[:, 1], 97)); root = lc + 0.045
    g = np.array([np.median(lv[:, 0]) + 0.008, max((root + tip) / 2, tip - 0.02), np.median(lv[:, 2])])   # outer part: clear of the body
    return dict(body_left=lc, body_front=bf2, tip=tip, grasp=g, n=int(len(lv)))

def observe(tag):
    d, K, st = A.snap(tag); lf = level_frame(d, K)
    if lf is None: return None, st
    Q, tf, off = lf; L = lever(Q)
    if not L or 'grasp' not in L: A.log(ev='lever_not_seen', tag=tag, info=L); return None, st
    gc = tf(GC_CAM[None])[0]
    e = L['grasp'] - gc
    A.log(ev='obs', tag=tag, lever=L['grasp'].round(3).tolist(), jaw=gc.round(3).tolist(), err=e.round(3).tolist(), tip=round(L['tip'], 3), n=L['n'],
          joints={k: (v['pos'], v['load']) for k, v in st['joints'].items()})
    return e, st

def cur(st): return {k: st['joints'][k]['pos'] for k in JOINTS}
import bots
LIM = {k: bots.LIMITS[k] for k in '1234'}
QCMD = dict(bots.START)   # start pose; commands are tracked, never re-sent from readings

def setj(q):
    q = {k: int(min(max(v, LIM[k][0] + 25), LIM[k][1] - 25)) for k, v in q.items()}
    QCMD.update(q); return A.pose('set ' + ' '.join(f'{k}={v}' for k, v in q.items()))

def jacobian(st0, e0):
    q0 = dict(QCMD); m0 = cur(st0); J = np.zeros((3, 4))
    for i, k in enumerate(JOINTS):
        q = dict(q0); q[k] = q0[k] + PROBE[k]; setj(q); e, st = observe(f'probe_{k}')
        if e is None: raise SystemExit(f'lost the lever while probing j{k}')
        dq = st['joints'][k]['pos'] - m0[k]
        J[:, i] = (e - e0) / dq; setj(q0)
    A.log(ev='jacobian', J=J.round(6).tolist()); return J

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'probe'
    ahead = float(dict(a.split('=') for a in sys.argv[2:] if '=' in a).get('ahead', 0.06))
    setj(dict(QCMD)); e0, st0 = observe('start')
    if e0 is None: return
    J = jacobian(st0, e0); e, st = observe('after_probe')
    if mode == 'probe' or e is None: return
    hover = float(dict(a.split('=') for a in sys.argv[2:] if '=' in a).get('hover', 0.05))
    goal = np.array([ahead, 0.0, 0.0]) if mode == 'pregrasp' else np.array([0.0, 0.0, -hover])   # err = lever - jaw
    for it in range(15):
        r = e - goal
        if np.linalg.norm(r) < 0.012: A.log(ev='PREGRASP_REACHED', err=e.round(3).tolist()); break
        # damped weighted least squares: min |J dq + r|^2 + lam |W dq|^2
        lam = 0.05 * np.trace(J.T @ J) / 4; Wm = np.diag(W ** 2)   # damping scaled to the measured Jacobian
        dq = -np.linalg.solve(J.T @ J + lam * Wm, J.T @ r)
        s = min(1.0, MAXSTEP / max(1e-9, np.abs(dq).max())); dq *= s
        q = {k: QCMD[k] + int(round(dq[i])) for i, k in enumerate(JOINTS)}; m_before = cur(st)
        A.log(ev='step', it=it, resid=r.round(3).tolist(), dq=dq.round(0).tolist())
        res = setj(q); e_new, st = observe(f'it{it:02d}')
        if e_new is None: break
        ld = {k: abs(v['load']) for k, v in st['joints'].items()}
        if ld['2'] > 200 or max(ld.values()) > 600: A.log(ev='LOAD_ABORT', loads=ld); break
        if max(v['temp'] for v in st['joints'].values()) >= 50: A.log(ev='TEMP_ABORT'); break
        # Broyden update keeps the Jacobian honest as the arm moves
        dqa = np.array([st['joints'][k]['pos'] - m_before[k] for k in JOINTS], float)
        if np.linalg.norm(dqa) > 5: J += np.outer((e_new - e) - J @ dqa, dqa) / (dqa @ dqa)
        e = e_new

if __name__ == '__main__':
    try: main()
    finally:
        try: A.log(ev='home', joints=A.pose('home'))
        except BaseException as ex: A.log(ev='home_failed', err=str(ex))
