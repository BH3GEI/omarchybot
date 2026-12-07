"""dora_grasp.py BOT [prior=x,y,z] [dry=1]: on-robot grasp planner. It never touches the servos: it only writes
~/dora-loop/plan.json (atomically), and the 50 Hz daemon dora_motion.py turns that into continuous motion.

One attempt, as one continuous flow:
  SURVEY (default path) -> SEEK (2 consistent lever fixes near the prior) -> APPROACH (target = lever + 6 cm, sag-compensated)
  -> ROLL_OPEN (j5 +90 deg, j6 open, still hovering) -> DESCEND (8 mm/s to the lever) -> CLOSE (until j6 stalls)
  -> LABEL (wrist image: orange lever pixels between the jaws) -> RELEASE -> RETURN (daemon: open, lift 6 cm, blend into the path)
  -> COOLDOWN -> next attempt.
dry=1: hover 10 cm above the lever, never open, roll or descend.
Perception, 2-4 Hz: depth -> arm frame through the plane-calibrated camera pose (rkin). The lever grasp point is the
median of the points in a box around the world prior. At close range (depth invalid), the orange mask in the x4-brightened
RGB is intersected with the lever-height plane. Every fix is gated by the prior (7 cm depth, 8 cm RGB) and nudges it 30 %.
Guards (the daemon has its own: envelope, loads, heat, z_floor):
  - hover z_floor = lever + 3 cm; descend z_floor = lever - 1 cm;
  - JAW_LOW: measured jaw below lever - 1.5 cm -> abort;
  - contact: during descend/close, the lever fix moves > 2 cm from where it was at hover -> abort (free-standing valve);
  - unreachable: the daemon holds at the envelope > 6 s -> log 'unreachable', return, long cooldown;
  - the gripper never carries anything: RETURN always releases before lifting (payload <= 0.5 kg; nothing is lifted).
Interlock: DESCEND (contact) runs only if ~/dora-loop/ALLOW_DESCEND exists; otherwise attempts end after the hover.
Episodes: ~/dora-loop/episodes/<BOT>/<date>/ep_XXXX.npz (harness/datalog.py format)."""
import io, json, os, sys, time, urllib.request
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rkin
from datalog import Episode
TMP = os.environ.get('DORA_TMP', '/tmp')     # the twin (sim/newbot_twin.py) points this at its own dir

BOT = sys.argv[1]; KW = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
HOME = os.path.expanduser('~/dora-loop'); PLAN = os.path.join(HOME, 'plan.json'); STATE = TMP + '/dora_motion_state.json'
ARM = rkin.Arm(BOT); G = rkin.G[BOT]
DRY = KW.get('dry', '0') == '1'
PRIOR = np.array([float(v) for v in KW['prior'].split(',')]) if 'prior' in KW else None
HOVER = 0.10 if DRY else 0.06
ROLL0 = G['roll0']; ROLL = ROLL0 + 1024; GOPEN, GCLOSED = 2700, 2040
DESC, LOAD_RISE = 0.045, 150     # descend depth below the aligned hover (m); j3/j4 |load| rise over the hover baseline = contact
COOLDOWN = float(KW.get('cooldown', 45)); UNREACH_COOLDOWN = 120
STOPS = [os.path.join(HOME, 'STOP'), TMP + '/dora_stop', os.path.join(HOME, 'STOP_GRASP')]
REF = G['ref']
SURVEY = dict(speed=60, waypoints=[
    {'1': REF['1'] - 250, '2': REF['2'], '3': REF['3'], '4': REF['4']},
    {'1': REF['1'], '2': REF['2'] + 40, '3': REF['3'] - 60, '4': REF['4'] + 150},
    {'1': REF['1'] + 250, '2': REF['2'], '3': REF['3'], '4': REF['4']},
    {'1': REF['1'], '2': REF['2'] + 20, '3': REF['3'] - 30, '4': REF['4'] - 100}], grip={'5': ROLL0, '6': 2100})

def log(**k):
    k['t'] = round(time.time(), 2)
    with open(os.path.join(HOME, 'grasp.log'), 'a') as f: f.write(json.dumps(k, default=float) + '\n')

def stopped(): return any(os.path.exists(p) for p in STOPS)

_seq = [int(time.time()) % 100000]
def write_plan(p):
    _seq[0] += 1; p = dict(p, seq=_seq[0])
    with open(PLAN + '.tmp', 'w') as f: json.dump(p, f, default=float)
    os.replace(PLAN + '.tmp', PLAN)

def target(goal, vmax, z_floor, grip=None):
    write_plan(dict(mode='target', target=[float(x) for x in goal], vmax=vmax, z_floor=float(z_floor), grip=grip or {}))

def state():
    for _ in range(5):
        try: return json.load(open(STATE))
        except Exception: time.sleep(0.05)
    return None

def idle():
    # between attempts: the owner's own plan if given (idle_plan=FILE), else the survey sweep
    f = KW.get('idle_plan')
    try: write_plan(json.load(open(os.path.join(HOME, f))) if f else SURVEY)
    except Exception as ex: log(ev='idle_plan_failed', err=repr(ex)[:200]); write_plan(SURVEY)

def snap():
    st0 = state()
    z = np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:%s/snap.npz' % os.environ.get('DORA_SNAP_PORT', '8890'), timeout=10).read()))
    st1 = state()
    K = eval(str(z['intrinsics'])); tf = float(z['t'])
    raw = {k: v['pos'] for k, v in st1['joints'].items()}
    H = np.array(st1.get('hist') or [], float)
    if len(H) >= 2 and H[0, 0] <= tf <= H[-1, 0]:      # joints interpolated to the frame's capture time
        raw = {str(j): int(round(np.interp(tf, H[:, 0], H[:, j]))) for j in range(1, 7)}
    elif len(H) and 0 < tf - H[-1, 0] < 0.25: raw = {str(j): int(H[-1, j]) for j in range(1, 7)}   # newest sample (frame slightly newer)
    elif len(H): log(ev='frame_time_outside_hist', dt=round(tf - H[-1, 0], 3))
    return dict(bgr=z['color_bgr'], d=z['depth_mm'], K=K, raw=raw, st=st1, st0=st0, t=tf)

def depth_fix(f, prior):
    """lever grasp point from depth: arm-frame points in a box around the prior"""
    d = f['d'].astype(float) / 1000 * ARM.S; K = f['K']; H, W = d.shape
    v, u = np.mgrid[0:H:2, 0:W:2]; dd = d[::2, ::2]; m = (dd > 0.15) & (dd < 1.2)
    X = np.stack([(u - K['cx']) / K['fx'] * dd, (v - K['cy']) / K['fy'] * dd, dd], -1)[m]
    pc, Rc = ARM.cam(f['raw']); P = X @ Rc.T + pc
    b = P[(np.abs(P[:, 0] - prior[0]) < 0.05) & (np.abs(P[:, 1] - prior[1]) < 0.035) & (np.abs(P[:, 2] - prior[2]) < 0.025)]
    if len(b) < 40: return None
    return np.array([np.percentile(b[:, 0], 20) + 0.008, np.median(b[:, 1]), np.median(b[:, 2])]), len(b)

def rgb_fix(f, lever_z):
    """close range: orange mask in the x4-brightened image, rays intersected with z = lever_z (arm frame)"""
    b = cv2.convertScaleAbs(f['bgr'], alpha=4, beta=10).astype(int)
    m = ((b[..., 2] > b[..., 1] + 20) & (b[..., 2] > b[..., 0] + 15) & (b[..., 2] > 35)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 300: return None
    vs, us = np.nonzero(lab == i); K = f['K']
    pc, Rc = ARM.cam(f['raw'])
    rays = np.stack([(us - K['cx']) / K['fx'], (vs - K['cy']) / K['fy'], np.ones(len(us))], 1) @ Rc.T
    t = (lever_z - pc[2]) / rays[:, 2]; ok = t > 0
    Wp = pc + rays[ok] * t[ok, None]
    if len(Wp) < 100: return None
    c = Wp.mean(0); _, _, vt = np.linalg.svd(Wp - c, full_matrices=False); ax = vt[0]
    pr = (Wp - c) @ ax; ends = [c + ax * np.percentile(pr, 3), c + ax * np.percentile(pr, 97)]
    tip = max(ends, key=lambda e: e[1])
    return tip - 0.02 * (tip - c) / max(np.linalg.norm(tip - c), 1e-6), int(len(Wp))

def orange_between_jaws(f):
    b = cv2.convertScaleAbs(f['bgr'], alpha=4, beta=10).astype(int)
    m = (b[..., 2] > b[..., 1] + 20) & (b[..., 2] > b[..., 0] + 15) & (b[..., 2] > 35)
    H, W = m.shape; jaws = (f['d'][int(H * .55):, :] == 0); cols = np.nonzero(jaws.mean(0) > 0.3)[0]
    if len(cols) < 20: return dict(orange_between=None, orange_total=float(m.mean()))
    band = m[int(H * .45):, cols.min():cols.max() + 1]
    return dict(orange_between=float(band.mean()), orange_total=float(m.mean()), gap=[int(cols.min()), int(cols.max())])

class World:
    def __init__(self, prior):
        self.P = None if prior is None else prior.copy(); self.Z0 = None if prior is None else float(prior[2])
        self.P0 = None if prior is None else prior.copy()
    def look(self, f, tol_d=0.07, tol_r=0.08):
        """returns (fix, source) gated by the prior, or (None, reason)"""
        if self.P is None: return None, 'no_prior'
        r = depth_fix(f, self.P)
        if r is not None:
            if np.linalg.norm(r[0] - self.P) <= tol_d and np.linalg.norm(r[0] - self.P0) <= 0.06: return self._accept(r[0]), 'depth'
            log(ev='depth_fix_rejected', fix=r[0].round(3).tolist(), prior=self.P.round(3).tolist())
        lz = float(np.clip(self.P[2], self.Z0 - 0.015, self.Z0 + 0.015))
        r = rgb_fix(f, lz)
        if r is not None:
            if np.linalg.norm(r[0] - self.P) <= tol_r and np.linalg.norm(r[0] - self.P0) <= 0.07: return self._accept(r[0]), 'rgb'
            log(ev='rgb_fix_rejected', fix=r[0].round(3).tolist())
        return None, 'not_seen'
    def _accept(self, x):
        self.P = 0.7 * self.P + 0.3 * x
        self.P[:2] = np.clip(self.P[:2], self.P0[:2] - 0.03, self.P0[:2] + 0.03)      # never drift > 3 cm from the world prior
        self.P[2] = float(np.clip(self.P[2], self.Z0 - 0.015, self.Z0 + 0.015)); return x

def vs_log(E, name, f):
    """log-only: what vservo.py would correct on this frame (never moves the arm)"""
    try:
        import vservo
        r = vservo.servo(cv2.cvtColor(f['bgr'], cv2.COLOR_BGR2RGB), f['raw'], f['K'], bot=BOT)
        E(ev='vservo', frame=name, dxyz=[round(float(v), 4) for v in r.get('dxyz', [0, 0, 0])], aligned=bool(r.get('aligned')),
          conf=round(float(r.get('confidence', 0)), 2), reason=r.get('reason'))
    except Exception as ex:
        E(ev='vservo_error', frame=name, err=repr(ex)[:200])

def keyframe(ep, name, f):
    ep.keyframe(name, f['bgr'][..., ::-1], f['d'], f['K'], f['raw'], f['t'])
def step(ep, st):
    if st: ep.step(st['t'], {k: {'pos': v['pos'], 'load': v['load'], 'temp': v['temp']} for k, v in st['joints'].items()})

def wait_state(ep, secs, cond=None, hz=4):
    t0 = time.time()
    while time.time() - t0 < secs and not stopped():
        st = state(); step(ep, st)
        if cond and st and cond(st): return st
        time.sleep(1 / hz)
    return None

def _version():
    # ~/dora-loop/VERSION (one line) overrides version= : lets a driver interleave variants attempt by attempt
    try: return open(os.path.join(HOME, 'VERSION')).read().strip() or KW.get('version', 'v0')
    except Exception: return KW.get('version', 'v0')

def hover_bias():
    """~/dora-loop/HOVER_BIAS: [dx, dy] added to the hover xy. 11-11: the camera/FK lever estimate sits ~12 cm beyond the
    lever the image servo finds, so the hover landed on the envelope edge (j2 ~300). The servo still does the final xy."""
    try: b = json.load(open(os.path.join(HOME, 'HOVER_BIAS'))); return np.array([float(b[0]), float(b[1]), 0.0])
    except Exception: return np.zeros(3)

def attempt(world, n):
    ep = Episode(BOT, task='lever_grasp', target='valve orange lever', root=os.path.join(HOME, 'episodes'),
                 notes=f'dora_grasp.py continuous; dry={DRY}', attempt=n, prior=None if world.P is None else world.P.tolist(),
                 version=_version())   # gate.py compares versions
    ev = []
    def E(**k): k['t'] = round(time.time(), 2); ev.append(k); log(**k)
    outcome = 'unknown'; failure = None; lab = {}
    try:
        # SEEK: the survey path keeps moving; need 2 consistent fixes
        write_plan(SURVEY); fixes = []; t0 = time.time()
        while time.time() - t0 < 60 and len(fixes) < 2 and not stopped():
            f = snap(); x, src = world.look(f); step(ep, f['st'])
            if x is not None:
                if fixes and np.linalg.norm(x - fixes[-1]) > 0.02: fixes = []
                fixes.append(x)
            time.sleep(0.3)
        if len(fixes) < 2: E(ev='lever_not_found'); failure = 'not_found'; return 'unknown', failure, ev, ep
        keyframe(ep, 'seek', f); E(ev='lever_found', lever=world.P.round(3).tolist())
        # 11-12: with the budget at 0 the loop still hovered and servoed ~250 times and heated j3 to 55 C (hot_fold).
        # No descent possible -> do not go out at all.
        try: _b = int(open(os.path.join(HOME, 'CONTACT_BUDGET')).read().strip())
        except Exception: _b = 0
        if _b <= 0 and os.path.exists(os.path.join(HOME, 'ALLOW_DESCEND')) and not os.path.exists(os.path.join(HOME, 'SERVO_ONLY')):   # no-contact servo tests (no ALLOW_DESCEND) still go out
            E(ev='budget_zero_skip'); return 'unknown', 'too_dark', ev, ep
        if not os.path.exists(os.path.join(HOME, 'ALLOW_BLIND')) and float(f['bgr'].mean()) < 30:
            # 11-11: at night every hover ended in vservo 'too dark' but still loaded j2 at the hover (268 > 250).
            # No image servo without light, so do not go out to hover at all; wait long and look again.
            E(ev='too_dark_skip', mean=round(float(f['bgr'].mean()), 1)); return 'unknown', 'too_dark', ev, ep
        # APPROACH (hover)
        sag = np.zeros(3); good = 0; t0 = time.time(); zf = world.P[2] + 0.03
        while not stopped():
            f = snap(); x, src = world.look(f); st = f['st']; step(ep, st)
            goal = world.P + np.array([0, 0, HOVER]) + hover_bias()
            if st.get('mode') == 'target' and st.get('xs'):
                sag = 0.8 * sag + 0.2 * np.clip(np.array(st['xs']) - np.array(st['jaw']), -0.04, 0.04)
            target(goal + sag, 0.02, zf + (sag[2] if sag[2] > 0 else 0))
            if 'jaw' not in st:          # the daemon has not entered target mode yet (was KeyError('jaw'), 74x by 11-10)
                if time.time() - t0 > 90: E(ev='hover_timeout', err=None); return 'unknown', 'hover_timeout', ev, ep
                time.sleep(0.2); continue
            jaw = np.array(st['jaw']); err = goal - jaw
            if st.get('mode') == 'target' and st.get('env_hold') and st.get('env_hold_s', 0) > 6:
                E(ev='unreachable', jaw=jaw.round(3).tolist(), lever=world.P.round(3).tolist(), err=err.round(3).tolist())
                if os.path.exists(os.path.join(HOME, 'ALLOW_DESCEND')) and abs(err[2]) < 0.03:
                    # 11-11: the FK lever estimate is several cm too far; the image servo pulls back toward the arm.
                    # Start the servo from where the envelope holds instead of giving up (envelope guard unchanged).
                    goal = np.r_[jaw[:2] - sag[:2], goal[2]]; E(ev='hover_clamped', jaw=jaw.round(3).tolist()); break
                keyframe(ep, 'unreachable', f); return 'unknown', 'unreachable', ev, ep
            if jaw[2] < world.P[2] + 0.015: E(ev='JAW_LOW_ABORT', jaw=jaw.round(3).tolist()); return 'unknown', 'jaw_low', ev, ep
            good = good + 1 if np.linalg.norm(err) < 0.015 else 0
            if good >= 3: break
            if time.time() - t0 > 90: E(ev='hover_timeout', err=err.round(3).tolist()); return 'unknown', 'hover_timeout', ev, ep
            time.sleep(0.2)
        keyframe(ep, 'hover', f); E(ev='hovered', jaw=jaw.round(3).tolist(), lever=world.P.round(3).tolist(), sag=sag.round(3).tolist())
        # SERVO_ONLY (11-12, B phase 0): run the image servo with no descent; CONTACT_BUDGET 0 then stops before descending
        servo_only = os.path.exists(os.path.join(HOME, 'SERVO_ONLY'))
        if DRY or not (servo_only or os.path.exists(os.path.join(HOME, 'ALLOW_DESCEND'))):
            # interlock: contact only when ~/dora-loop/ALLOW_DESCEND exists (2026-11-08: lever height not consistent
            # across views to better than several cm at night, so contact stays disabled)
            vs_log(E, 'hover', f)
            if not DRY and os.path.exists(os.path.join(HOME, 'ALLOW_OPEN')):
                # 2026-11-10: roll + open while still hovering (no descent, no contact) to record the open-jaw image
                # constants for vservo.py; then the finally-block plan returns roll/grip to the survey values
                target(goal + sag, 0.02, zf, grip={'5': ROLL, '6': GOPEN}); wait_state(ep, 4)
                f = snap(); keyframe(ep, 'rolled', f); E(ev='rolled_open_hover', j5=f['raw'].get('5'), j6=f['raw'].get('6'))
                vs_log(E, 'rolled', f)
            wait_state(ep, 5); return 'unknown', 'dry_run' if DRY else 'descend_disabled', ev, ep
        # VSERVO (2026-11-10): align the lever with the jaw gap in the wrist image (xy only, vservo.py). The FK /
        # hand-eye estimate of the lever is off by several cm, so from here on xy comes from the image, not world.P.
        # Done BEFORE the roll: the camera sits before the roll joint, so rolled jaws leave the image (seen 11-11 on
        # 22 rolled frames). Unrolled and closed, both jaw tips are visible; the roll turns about the jaw axis, so the
        # jaw centre (and the alignment) stays put.
        import vservo
        xy = (goal + sag)[:2].copy(); zh = (goal + sag)[2]; prev = None; spare = 1
        st0 = state() or f['st']
        sbase = {j: abs(st0['joints'][j]['load']) for j in ('1', '2', '3', '4')}   # 11-11: j1/j2 overload at a 14 cm left reach
        xy0 = xy.copy()
        for k in range(30):            # 11-11: 12 steps cut off a steady 595->213 px approach
            if stopped(): return 'unknown', 'stopped', ev, ep
            stc = state()
            if stc and max(abs(stc['joints'][j]['load']) - sbase[j] for j in sbase) > LOAD_RISE:   # bumped the valve body
                E(ev='SERVO_CONTACT_ABORT', loads={j: stc['joints'][j]['load'] for j in sbase}, base=sbase)
                keyframe(ep, 'servo_contact', f); return 'unknown', 'servo_contact', ev, ep
            r = vservo.servo(cv2.cvtColor(f['bgr'], cv2.COLOR_BGR2RGB), f['raw'], f['K'], bot=BOT)
            e = float(np.hypot(*r['px']['err'])) if r.get('px') else None
            E(ev='vservo_step', k=k, dxyz=r['dxyz'], aligned=r['aligned'], conf=r['confidence'], err_px=e, cut=r.get('cut'), reason=r.get('reason'), line=r.get('line'))
            if r['confidence'] <= 0 and k == 0 and str(r.get('reason', '')).startswith('too dark') \
                    and os.path.exists(os.path.join(HOME, 'ALLOW_BLIND')):
                # night test (2026-11-10): no image servo, descend at the FK hover xy and let load stop it. Tests the
                # descent, contact detection, close and the judge signals without light. Still uses CONTACT_BUDGET.
                E(ev='blind_descent', reason=r.get('reason')); break
            if r['confidence'] <= 0: keyframe(ep, 'vservo_lost', f); return 'unknown', 'vservo_lost', ev, ep
            if r['aligned']: break
            if r.get('cut'): prev = None          # partial blob: its centroid shifts as more comes into view
            elif prev is not None and e > prev + 80:         # 11-11: per-step noise ~ +-30 px; only a real rebound counts
                if spare == 0: keyframe(ep, 'vservo_diverge', f); return 'unknown', 'vservo_diverge', ev, ep
                spare -= 1
            if not r.get('cut'): prev = e if prev is None else min(prev, e)
            d = np.array(r['dxyz'][:2]); cap = 0.003 if k < 3 else 0.010
            if np.linalg.norm(d) > cap: d *= cap / np.linalg.norm(d)
            if np.linalg.norm(xy + d - xy0) > 0.06:       # travel cap 6 cm (11-11: a 14 cm left reach overloaded j1/j2) from the hover xy
                keyframe(ep, 'vservo_far', f); return 'unknown', 'vservo_far', ev, ep
            xy = xy + d
            target(np.r_[xy, zh], 0.01, zf, grip={'5': ROLL0, '6': 2100}); wait_state(ep, 1.5)   # 11-11: grip={} let j6 drift open (2104->2440)
            f = snap()
        else:
            keyframe(ep, 'vservo_timeout', f); return 'unknown', 'vservo_timeout', ev, ep
        keyframe(ep, 'aligned', f)
        # ROLL choice (11-11): the fixed +90 deg roll crossed a 55 deg handle at only ~35 deg and the jaws closed beside it.
        # Pick roll 0 or +90, whichever makes the jaw closing axis closer to perpendicular to the handle (no sign
        # ambiguity: the two candidates are 90 deg apart). Unrolled, the jaws also stay in the camera view.
        roll_t = ROLL
        ax = r.get('axis_deg') if isinstance(r, dict) else None
        jw = vservo.JAWS.get(BOT, {}).get('closed') or {}
        if ax is not None and jw.get('left') and jw.get('right'):
            close0 = np.degrees(np.arctan2(jw['right'][1] - jw['left'][1], jw['right'][0] - jw['left'][0]))
            c0 = abs(((ax - close0) + 90) % 180 - 90)          # crossing angle at roll 0, in [0, 90]
            roll_t = ROLL0 if c0 >= 35 else ROLL    # prefer no roll: the camera turns with the roll, unrolled it watches the descent
            E(ev='roll_choice', axis=ax, close0=round(float(close0), 1), cross0=round(float(c0), 1), roll=int(roll_t - ROLL0))
        # ROLL + OPEN while hovering at the aligned xy
        target(np.r_[xy, zh], 0.02, zf, grip={'5': roll_t, '6': GOPEN}); wait_state(ep, 4)
        f = snap(); keyframe(ep, 'rolled', f)
        # DESCEND (2026-11-10): a fixed RELATIVE depth below the aligned hover, slow, stopped by load. world.P[2]
        # (the lever height) is not trusted: it is off by several cm, and depth is invalid this close.
        # contact budget: ~/dora-loop/CONTACT_BUDGET holds how many descents are still allowed (missing or 0 -> none)
        bf = os.path.join(HOME, 'CONTACT_BUDGET')
        try: budget = int(open(bf).read().strip())
        except Exception: budget = 0
        if budget <= 0: E(ev='contact_budget_exhausted'); wait_state(ep, 3); return 'unknown', 'budget_exhausted', ev, ep
        with open(bf + '.tmp', 'w') as fb: fb.write(str(budget - 1))
        os.replace(bf + '.tmp', bf)
        st = f['st'] if 'jaw' in (f['st'] or {}) else state()
        if not st or 'jaw' not in st: E(ev='no_state_before_descend'); return 'unknown', 'no_state', ev, ep
        try: desc = min(0.10, float(open(os.path.join(HOME, 'DESC')).read()))   # optional per-test override (m)
        except Exception: desc = DESC
        z0 = float(st['jaw'][2]); zg = z0 - desc; jaw = np.array(st['jaw']); rise = {}
        base = {j: float(np.median([abs((state() or st)['joints'][j]['load']) for _ in range(5)])) for j in ('3', '4')}
        E(ev='descend_start', z0=round(z0, 3), zgoal=round(zg, 3), base=base)
        target(np.r_[xy, zg], 0.005, zg - 0.005, grip={'5': roll_t, '6': GOPEN})
        t0 = time.time(); hits = 0; why = 'timeout'
        while not stopped():
            st = state(); step(ep, st)
            if not st or 'jaw' not in st: time.sleep(0.1); continue
            jaw = np.array(st['jaw'])
            rise = {j: abs(st['joints'][j]['load']) - base[j] for j in base}
            hits = hits + 1 if max(rise.values()) > LOAD_RISE else 0
            if hits >= 2: why = 'contact'; break
            if jaw[2] < zg - 0.01: E(ev='JAW_LOW_ABORT', jaw=jaw.round(3).tolist(), zgoal=round(zg, 3)); return 'unknown', 'jaw_low', ev, ep
            if jaw[2] <= zg + 0.003: why = 'depth'; break
            if time.time() - t0 > 15: break
            time.sleep(0.1)
        # stop where we are: hold the measured jaw position
        target(np.r_[xy, jaw[2]], 0.005, min(jaw[2], zg) - 0.005, grip={'5': roll_t, '6': GOPEN})
        f = snap(); keyframe(ep, 'pre_close', f)
        E(ev='descended', why=why, jaw=jaw.round(3).tolist(), dz=round(float(jaw[2] - z0), 3), rise={j: round(v) for j, v in rise.items()})
        # CLOSE (hold position; the daemon stops squeezing when j6 stalls)
        target(np.r_[xy, jaw[2]], 0.005, min(jaw[2], zg) - 0.005, grip={'5': roll_t, '6': GCLOSED})
        st = wait_state(ep, 5, cond=lambda s: s.get('grip_stalled') or abs(s['joints']['6']['pos'] - GCLOSED) < 30)
        time.sleep(0.5); f = snap(); keyframe(ep, 'closed', f)
        lab = orange_between_jaws(f); E(ev='label_raw', **lab, j6=f['raw']['6'], stalled=f['st'].get('grip_stalled'))
        ob = lab.get('orange_between')
        outcome = 'unknown' if ob is None else ('success' if ob > 0.02 else 'failure'); failure = None if outcome != 'failure' else 'miss'
        return outcome, failure, ev, ep
        # (the old world.P-based DESCEND below is kept for reference and never runs)
        # DESCEND
        t0 = time.time(); nseen = 0
        while not stopped():
            f = snap(); x, src = world.look(f, tol_d=0.04, tol_r=0.04); st = f['st']; step(ep, st)
            if x is not None:
                nseen = 0
                if np.linalg.norm(x - Ph) > 0.02: E(ev='CONTACT_ABORT', fix=x.round(3).tolist(), hover_lever=Ph.round(3).tolist()); return 'unknown', 'lever_moved', ev, ep
            else:
                nseen += 1
                if nseen >= 4: E(ev='lost_lever_descend'); return 'unknown', 'lost_lever', ev, ep
            goal = world.P.copy()
            if st.get('xs'): sag = 0.8 * sag + 0.2 * np.clip(np.array(st['xs']) - np.array(st['jaw']), -0.04, 0.04)
            target(goal + sag, 0.008, world.P[2] - 0.01, grip={'5': ROLL, '6': GOPEN})
            jaw = np.array(st['jaw'])
            if jaw[2] < world.P[2] - 0.015: E(ev='JAW_LOW_ABORT', jaw=jaw.round(3).tolist()); return 'unknown', 'jaw_low', ev, ep
            if np.linalg.norm(goal - jaw) < 0.008 or time.time() - t0 > 20: break
            time.sleep(0.25)
        keyframe(ep, 'pre_close', f); E(ev='descended', jaw=jaw.round(3).tolist(), lever=world.P.round(3).tolist())
        # CLOSE (hold position; the daemon stops squeezing when j6 stalls)
        target(jaw + sag, 0.005, world.P[2] - 0.01, grip={'5': ROLL, '6': GCLOSED})
        st = wait_state(ep, 5, cond=lambda s: s.get('grip_stalled') or abs(s['joints']['6']['pos'] - GCLOSED) < 30)
        time.sleep(0.5); f = snap(); keyframe(ep, 'closed', f)
        lab = orange_between_jaws(f); E(ev='label_raw', **lab, j6=f['raw']['6'], stalled=f['st'].get('grip_stalled'))
        ob = lab.get('orange_between')
        outcome = 'unknown' if ob is None else ('success' if ob > 0.02 else 'failure'); failure = None if outcome != 'failure' else 'miss'
        return outcome, failure, ev, ep
    finally:
        # RELEASE + RETURN: the daemon opens the gripper and lifts before blending into the survey path
        write_plan(SURVEY)

def main():
    os.makedirs(HOME, exist_ok=True); open(os.path.join(HOME, 'grasp.pid'), 'w').write(str(os.getpid()))
    world = World(PRIOR); n = 0; log(ev='start', bot=BOT, prior=None if PRIOR is None else PRIOR.tolist(), dry=DRY)
    while not stopped():
        n += 1
        try: outcome, failure, ev, ep = attempt(world, n)
        except Exception as ex:
            import traceback; log(ev='attempt_error', err=repr(ex)[:300], tb=traceback.format_exc()[-600:]); idle(); time.sleep(30); continue
        ep.meta['events'] = ev
        ep.label(outcome, failure=failure, source='wrist_rgb_orange_between_jaws' if outcome != 'unknown' else None,
                 notes=failure)
        try: path = ep.save(); log(ev='episode', n=n, outcome=outcome, failure=failure, path=str(path))
        except Exception as ex: log(ev='episode_save_failed', err=repr(ex)[:200])
        cd = 600 if failure == 'too_dark' else UNREACH_COOLDOWN if failure in ('unreachable', 'not_found') else COOLDOWN
        idle()
        t0 = time.time()
        while time.time() - t0 < cd and not stopped(): time.sleep(2)
    idle(); log(ev='stop')
    try: os.remove(os.path.join(HOME, 'grasp.pid'))
    except OSError: pass

if __name__ == '__main__':
    main()
