"""Look-then-move reach to the valve lever (depth only). Each round: lever grasp point measured relative to the
wrist camera (servo.lever, accurate), placed in the arm base frame with the plane-calibrated FK (~5 deg, i.e. 1-2 cm at
this range), IK (kin.Arm) for the TCP so the jaw centre goes to the lever + hover offset, move at most STEP, look again.
Errors shrink as the camera gets closer. Load/temperature guards as in servo.py; always homes at the end.
usage: lookmove.py [hover=0.06] [rounds=6]"""
import sys, os, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
_argv = sys.argv; sys.argv = ['servo', 'hover']
import servo as S
sys.argv = _argv
A = S.A
import kin
KW = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
HOVER = float(KW.get('hover', 0.06)); ROUNDS = int(KW.get('rounds', 6)); STEP = 0.04
import bots
cal = json.load(open(f'{S.ROOT}/{bots.CAL}'))
RNG = bots.LIMITS
ARM = kin.Arm(RNG, bot='B'); ARM.delta = np.array(cal['delta']); ARM.floor = (np.array([0, 0, 1.]), cal['x'][9])
RXC = np.array(cal['Rx']); TXC = np.array(cal['tx'])

import cv2
AUTO = KW.get('prior') == 'auto'
PRIOR = np.array([float(v) for v in ('0,0,0' if AUTO else KW.get('prior', '0.32,0.08,-0.04')).split(',')])   # lever grasp point, arm frame
LEVER_Z = float(PRIOR[2])   # lever mid-height in the arm base frame
SAG = np.zeros(3)           # integrated (commanded - reached) jaw position, added to commands
Z0 = LEVER_Z                # the first accepted height: LEVER_Z may never drift more than 1.5 cm from it

def rgb_lever(tag, K, raw):
    """close range (lever inside the depth min range): orange mask in the brightened colour image, pixel rays
    intersected with the horizontal plane z = LEVER_Z (arm base frame) through the FK camera pose"""
    if LEVER_Z is None: return None
    z = np.load(f'{A.OUT}/{tag}.npz'); b = cv2.convertScaleAbs(z['color_bgr'], alpha=4, beta=10).astype(int)
    m = ((b[..., 2] > b[..., 1] + 20) & (b[..., 2] > b[..., 0] + 15) & (b[..., 2] > 35)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 300: return None
    vs, us = np.nonzero(lab == i)
    p, R = kin.CHAIN.forward(ARM.q(raw) + ARM.delta); Rc = R @ RXC; pc = p + R @ TXC
    rays = np.stack([(us - K['cx']) / K['fx'], (vs - K['cy']) / K['fy'], np.ones(len(us))], 1) @ Rc.T
    t = (LEVER_Z - pc[2]) / rays[:, 2]; ok = t > 0
    W = pc + rays[ok] * t[ok, None]
    if len(W) < 100: return None
    c = W.mean(0); u, s_, vt = np.linalg.svd(W - c, full_matrices=False); ax = vt[0]
    proj = (W - c) @ ax; ends = [c + ax * np.percentile(proj, 3), c + ax * np.percentile(proj, 97)]
    tip = max(ends, key=lambda e: e[1])   # the lever points to +y (left) from the body
    g = tip - 0.02 * (tip - c) / np.linalg.norm(tip - c)
    return dict(Lw=g, n=int(len(W)), length=float(np.ptp(proj)))

_SH = kin.load_urdf_chain(kin._SO101_URDF, 'base_link', 'upper_arm_link')
def envelope_ok(raw):
    """shoulder-load envelope (measured on A 2026-11-06: wrist 0.158 m ahead of the shoulder -> j2 load 60, 0.201 m -> 320):
    wrist <= 0.165 m and TCP <= 0.30 m ahead of the shoulder, horizontally along the pan heading"""
    q = ARM.q(raw) + ARM.delta; sh = _SH.forward(q[:2])[0]; hdg = np.array([np.cos(q[0]), np.sin(q[0]), 0])
    xw = float((kin._PTS[1].forward(q[:4])[0] - sh) @ hdg); xt = float((kin.CHAIN.forward(q)[0] - sh) @ hdg)
    return (xw <= 0.165 and xt <= 0.30), dict(x_wrist=round(xw, 3), x_tcp=round(xt, 3))

def accept(Lw, tol):
    global PRIOR
    if AUTO and not PRIOR.any(): return True       # bootstrapping: checked by the two-view agreement in main()
    if np.linalg.norm(Lw - PRIOR) > tol: return False
    PRIOR = 0.7 * PRIOR + 0.3 * Lw; return True

def look(tag):
    global LEVER_Z
    d, K, st = A.snap(tag); S.TRK.pop('body_left', None); S.TRK.pop('body_front', None)
    lf = S.level_frame(d, K)
    raw = {k: v['pos'] for k, v in st['joints'].items()}
    L = None
    if lf is not None:
        Q, tf, off = lf; L = S.lever(Q)
        if L and 'grasp' in L:   # depth fix: check against the prior before trusting it
            e1 = tf(np.eye(3)) - tf(np.zeros((1, 3))); Xc = e1 @ (L['grasp'] - np.array([0, 0, off]))
            p, R = kin.CHAIN.forward(ARM.q(raw) + ARM.delta); Lw = p + R @ TXC + (R @ RXC) @ Xc
            if not accept(Lw, 0.07): A.log(ev='depth_fix_rejected', tag=tag, lever_w=Lw.round(3).tolist(), prior=PRIOR.round(3).tolist()); L = None
    if not L or 'grasp' not in L:
        r = rgb_lever(tag, K, raw)
        if r is not None and not accept(r['Lw'], 0.08): A.log(ev='rgb_fix_rejected', tag=tag, lever_w=r['Lw'].round(3).tolist()); r = None
        if r is None: A.log(ev='lever_not_seen', tag=tag, info=L); return None, st
        p, R = kin.CHAIN.forward(ARM.q(raw) + ARM.delta); Gw = p + R @ S.G_TCP
        A.log(ev='look_rgb', tag=tag, lever_w=r['Lw'].round(3).tolist(), jaw_w=Gw.round(3).tolist(), err=(r['Lw'] - Gw).round(3).tolist(),
              n=r['n'], length=round(r['length'], 3), joints={k: (v['pos'], v['load']) for k, v in st['joints'].items()})
        return dict(Lw=r['Lw'], Gw=Gw, R=R, p=p, raw=raw), st
    # level frame -> camera frame (tf(X) = X @ M.T + [0,0,off], M orthonormal)
    e1 = tf(np.eye(3)) - tf(np.zeros((1, 3)))   # rows: images of camera axes = M.T rows
    M = e1.T
    Xc = M.T @ (L['grasp'] - np.array([0, 0, off]))
    p, R = kin.CHAIN.forward(ARM.q(raw) + ARM.delta); Rc = R @ RXC; pc = p + R @ TXC
    Lw = pc + Rc @ Xc; Gw = p + R @ S.G_TCP; LEVER_Z = float(np.clip(Lw[2], Z0 - 0.015, Z0 + 0.015))
    A.log(ev='look', tag=tag, lever_cam=Xc.round(3).tolist(), lever_w=Lw.round(3).tolist(), jaw_w=Gw.round(3).tolist(),
          err=(Lw - Gw).round(3).tolist(), joints={k: (v['pos'], v['load']) for k, v in st['joints'].items()})
    return dict(Lw=Lw, Gw=Gw, R=R, p=p, raw=raw), st

def bootstrap():
    """prior=auto: two depth fixes from pans 120 ticks apart (pan deadband ~30) must agree within 2 cm"""
    global PRIOR, LEVER_Z, Z0
    fixes = []
    for k, dj in enumerate((0, 120)):
        q = dict(S.QCMD); q['1'] = S.QCMD['1'] + dj; S.setj(q); o, st = look(f'boot{k}')
        if o is None or not any(e['ev'] == 'look' and e.get('tag') == f'boot{k}' for e in A.LOG[-3:]): return None
        fixes.append(o['Lw'])
    if np.linalg.norm(fixes[0] - fixes[1]) > 0.02: A.log(ev='bootstrap_disagree', fixes=[f.round(3).tolist() for f in fixes]); return None
    PRIOR = np.mean(fixes, 0); LEVER_Z = Z0 = float(PRIOR[2]); A.log(ev='prior_set', prior=PRIOR.round(3).tolist())
    S.setj(dict(S.QCMD, **{'1': S.QCMD['1'] - 120})); return look('start')[0]

def main():
    if AUTO: o = bootstrap()
    else: S.setj(dict(S.QCMD)); o, st = look('start')
    if o is None: return None
    return hover_loop(o)

def hover_loop(o, hover=None, rounds=None, tagp='r'):
    """look-then-move until the jaw centre is within 1 cm of lever + hover; returns the last observation (or None)"""
    hover = HOVER if hover is None else hover; rounds = ROUNDS if rounds is None else rounds
    target = None
    for r in range(rounds):
        tgt = o['Lw'] + np.array([0, 0, hover])
        target = tgt if target is None else 0.5 * target + 0.5 * tgt      # smooth successive estimates
        d = target - o['Gw']; n = np.linalg.norm(d)
        if n < 0.01: A.log(ev='HOVER_REACHED', err=d.round(3).tolist()); return o
        g_next = o['Gw'] + d * min(1, STEP / n)
        floor_z = min(PRIOR[2], Z0) + 0.03            # hard guard: never put the jaws below lever + 3 cm while hovering
        if g_next[2] < floor_z: A.log(ev='z_guard', want=float(g_next[2]), clamp=float(floor_z)); g_next[2] = floor_z
        XMAX = 0.32                                    # reach cap (arm base frame): beyond this the shoulder load jumps (A: 320 at x=0.37)
        if g_next[0] > XMAX: A.log(ev='reach_cap', want=float(g_next[0])); return None
        cmd_pt = g_next + SAG                          # sag compensation: command beyond the goal by the last observed sag
        if cmd_pt[0] > XMAX + 0.02: cmd_pt[0] = XMAX + 0.02
        tcp = cmd_pt - o['R'] @ S.G_TCP
        try: sol = ARM.ik(tcp, o['raw'])
        except ValueError as ex: A.log(ev='ik_fail', err=str(ex)); return None
        q = dict(S.QCMD); q.update({k: v for k, v in sol.items() if k in S.JOINTS})
        ok, arms = envelope_ok(dict(o['raw'], **q))
        if not ok: A.log(ev='ENVELOPE_STOP', arms=arms); return None
        A.log(ev='move', r=r, to=g_next.round(3).tolist(), cmd={k: q[k] for k in S.JOINTS})
        S.setj(q); o2, st = look(f'{tagp}{r:02d}')
        ld = {k: abs(v['load']) for k, v in st['joints'].items()}
        if ld['2'] > 200 or max(ld.values()) > 600: A.log(ev='LOAD_ABORT', loads=ld); return None
        if max(v['temp'] for v in st['joints'].values()) >= 52: A.log(ev='TEMP_ABORT'); return None
        if o2 is None: return None
        if o2['Gw'][2] < min(PRIOR[2], Z0) + 0.02: A.log(ev='JAW_LOW_ABORT', jaw=o2['Gw'].round(3).tolist(), lever_z=float(PRIOR[2])); return None
        SAG[:] = np.clip(SAG + 0.7 * (g_next - o2['Gw']), -0.06, 0.06); A.log(ev='sag', sag=SAG.round(3).tolist())
        o = o2
    return None

def safe_home():
    """lift the TCP 8 cm straight up (IK) before folding home, so the fold never sweeps through the object"""
    try:
        out, rc = A.run('cat /tmp/newbot_state.json')
        st = json.loads(out[out.index('{'):]); raw = {k: v['pos'] for k, v in st['joints'].items()}
        if raw['2'] > S.bots.START['2'] + 100:
            p, R = kin.CHAIN.forward(ARM.q(raw) + ARM.delta)
            sol = ARM.ik(p + np.array([0, 0, 0.08]), raw)
            q = dict(S.QCMD); q.update({k: v for k, v in sol.items() if k in S.JOINTS}); S.setj(q); A.log(ev='lifted', cmd=q)
    except BaseException as ex: A.log(ev='lift_failed', err=str(ex))
    try: A.log(ev='home', joints=A.pose('home'))
    except BaseException as ex: A.log(ev='home_failed', err=str(ex))

if __name__ == '__main__':
    try: main()
    finally: safe_home()
