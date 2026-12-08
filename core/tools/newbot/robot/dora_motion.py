"""dora_motion.py BOT: continuous-motion daemon. Runs ON the robot and owns the arm bus for its whole life.

Moving and thinking are separate, so the arm never waits on a decision:
  - motion loop, 50 Hz: always streams goal positions along a smooth closed path through waypoints
    (periodic Catmull-Rom in joint space, constant joint-space speed: no stop at waypoints);
  - plans: a planner (any process, any speed) writes ~/dora-loop/plan.json {"waypoints":[{"1":..,"2":..,"3":..,"4":..},..],
    "speed": ticks/s}. When it changes, the new path is blended in from the current commanded pose (no stop).
    Without a new plan the arm keeps following the current path;
  - camera thread: records a frame + the joint state every FRAME_S seconds (for perception/planners and datasets).
Safety (in the 50 Hz loop):
  - waypoints outside the folded envelope or the EEPROM limits are rejected (the plan is ignored, logged);
  - shoulder load |j2| > J2MAX or any |load| > 600 for 3 ticks -> travel BACK along the path (smooth reversal),
    3 trips within 60 s -> fold and pause 5 min;
  - any servo >= HOT C (55; same stop as pose.py, servo cut-off is 70) -> fold smoothly, torque off, wait until <= COOL C, resume (protects the servos; the only routine pause);
  - kill switch ~/dora-loop/STOP or /tmp/dora_stop -> fold, restore torque state, exit.
Target mode (grasping): plan.json {"mode":"target","target":[x,y,z] (jaw centre, arm frame, m),"vmax":m/s,"z_floor":m,
  "grip":{"5":raw,"6":raw},"seq":n}. The jaw setpoint moves towards the target at <= vmax and is tracked by incremental
  IK (rkin, roll fixed) every tick; a pose outside the shoulder-load envelope (wrist <= 0.165 m, TCP <= 0.30 m ahead
  of the shoulder) is never commanded: the setpoint holds at the closest reachable point (state env_hold=true).
  Gripper: j5/j6 stream towards "grip" at bounded speed; j6 closing stalls on an object -> squeeze stops (grip_stalled).
  Leaving target mode, STOP or overheating: open the gripper, lift the jaw 6 cm, then fold or blend into the path.
The base never moves. Log: ~/dora-loop/motion.log (JSON lines); live state: /tmp/dora_motion_state.json"""
import fcntl, glob, io, json, os, sys, threading, time, urllib.request
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rkin
TMP = os.environ.get('DORA_TMP', '/tmp')     # the twin (sim/newbot_twin.py) points this at its own dir

BOT = sys.argv[1]; HOME = os.path.expanduser('~/dora-loop'); os.makedirs(HOME, exist_ok=True)
_LOCK = open(TMP + '/newbot_arm.lock', 'w')
try: fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: raise SystemExit('ARM BUSY')
sys.path.insert(0, '/home/HwHiAiUser/calibrate-so101')
import test_chassis_and_arm as T
def _retry(f):
    def g(*a, **k):
        for i in range(4):
            try: return f(*a, **k)
            except RuntimeError:
                if i == 3: raise
                time.sleep(0.005)
    return g
for _n in ('read1', 'read2', 'write1', 'write2'): setattr(T.ServoBus, _n, _retry(getattr(T.ServoBus, _n)))
def _arm(p):
    with T.ServoBus(p) as b: return b.ping(1) is not None

HZ = 50; J2MAX = 250; HOT, COOL = 55, 46; WARM = 50; FRAME_S = 5.0
JS = (1, 2, 3, 4)
REF = {'A': {1: 2031, 2: 960, 3: 3070, 4: 2000}, 'B': {1: 1988, 2: 925, 3: 3077, 4: 2150}}[BOT]
# folded envelope (stage 1): shoulder and elbow stay near the folded reference; pan and wrist move freely within limits
ENV = {1: (REF[1] - 500, REF[1] + 500), 2: (REF[2] - 40, REF[2] + 120), 3: (REF[3] - 150, REF[3] + 10), 4: (REF[4] - 400, REF[4] + 400)}
DEFAULT_PLAN = dict(speed=60, waypoints=[
    {1: REF[1] - 350, 2: REF[2], 3: REF[3], 4: REF[4]},
    {1: REF[1], 2: REF[2] + 40, 3: REF[3] - 60, 4: REF[4] + 200},
    {1: REF[1] + 350, 2: REF[2], 3: REF[3], 4: REF[4]},
    {1: REF[1], 2: REF[2] + 20, 3: REF[3] - 30, 4: REF[4] - 150}])
ARM = rkin.Arm(BOT)
Z_ABS = -rkin.G[BOT]['floor_h'] + 0.14 + 0.04     # sill top + 4 cm: the jaw never goes lower, whatever the plan says
GOPEN = 2700
STOPS = [os.path.join(HOME, 'STOP'), TMP + '/dora_stop']

def log(**k):
    k['t'] = round(time.time(), 2)
    with open(os.path.join(HOME, 'motion.log'), 'a') as f: f.write(json.dumps(k) + '\n')

def safer(cur, cand):
    """a candidate pose is allowed if inside the envelope, or if it does not move further out of it (retreat)"""
    ok, e = ARM.envelope(cand)
    if ok: return True
    _, e0 = ARM.envelope(cur)
    return e['x_wrist'] <= e0['x_wrist'] + 1e-4 and e['x_tcp'] <= e0['x_tcp'] + 1e-4

def sm(v, bits): return -(v & ((1 << bits) - 1)) if v & (1 << bits) else v

class Path:
    """closed Catmull-Rom path through waypoints, parametrised by arc length in joint space (ticks)"""
    def __init__(self, wps):
        P = np.array([[w[j] for j in JS] for w in wps], float)
        self.P = P; n = len(P)
        pts = []
        for i in range(n):
            p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
            for s in np.linspace(0, 1, 40, endpoint=False):
                pts.append(0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3))
        pts.append(pts[0]); self.pts = np.array(pts)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1); self.L = np.concatenate([[0], np.cumsum(seg)])
        self.total = self.L[-1]
    def at(self, u):
        u = u % self.total; k = min(np.searchsorted(self.L, u, side='right') - 1, len(self.pts) - 2)
        a = (u - self.L[k]) / max(self.L[k + 1] - self.L[k], 1e-9)
        return self.pts[k] * (1 - a) + self.pts[k + 1] * a
    def nearest(self, q):
        k = int(np.argmin(np.linalg.norm(self.pts[:-1] - np.asarray(q, float), axis=1))); return float(self.L[k])

class Motion:
    def __init__(self, b):
        self.b = b; self.lim = {i: (b.read2(i, T.ADDR_MIN_LIMIT) + 20, b.read2(i, T.ADDR_MAX_LIMIT) - 20) for i in range(1, 7)}
        self.home = {i: b.read2(i, T.ADDR_PRESENT_POS) for i in range(1, 7)}
        self.torque0 = {i: b.read1(i, T.ADDR_TORQUE) for i in range(1, 7)}
        json.dump(dict(home=self.home, torque=self.torque0), open(os.path.join(HOME, 'home.json'), 'w'))
        self.state = {}; self.plan_mtime = None; self.cmd = None
        self.trips = []; self.dir = 1.0; self.rev_until = 0
        self.g = None; self.gt = None; self.g6hist = []; self.grip_stalled = False; self.g6bad = 0
    def valid(self, wps):
        for w in wps:
            for j in JS:
                v = w[j]; lo, hi = ENV[j]; l2, h2 = self.lim[j]
                if not (max(lo, l2) <= v <= min(hi, h2)): return f'j{j}={v} outside [{max(lo, l2)},{min(hi, h2)}]'
        return None
    def read(self):
        b = self.b; st = {}
        for i in range(1, 7):
            st[i] = dict(pos=b.read2(i, T.ADDR_PRESENT_POS), load=sm(b.read2(i, 60), 10), temp=b.read1(i, T.ADDR_PRESENT_TEMP))
        self.state = st; return st
    def write(self, q):
        for j, v in zip(JS, q): self.b.write2(j, T.ADDR_GOAL_POS, int(round(v)))
        self.cmd = np.asarray(q, float)
    def raw(self):
        r = {str(j): int(round(v)) for j, v in zip(JS, self.cmd)}; r['5'] = int(round(self.g[5])); r['6'] = int(round(self.g[6])); return r
    def grip_tick(self, dt):
        """stream j5/j6 towards self.gt; stop squeezing when j6 stalls on an object or its load is high"""
        for j, vmax in ((5, 300), (6, 200)):
            e = self.gt[j] - self.g[j]; self.g[j] += float(np.clip(e, -vmax * dt, vmax * dt))
            lo, hi = self.lim[j]; self.g[j] = float(np.clip(self.g[j], lo, hi))
        p6 = self.state[6]['pos']; self.g6hist = (self.g6hist + [p6])[-15:]
        closing = self.gt[6] < p6 - 30
        if closing and p6 - self.g[6] > 60 and len(self.g6hist) == 15 and abs(self.g6hist[0] - p6) < 8:
            self.g[6] = self.gt[6] = p6 - 25; self.grip_stalled = True; log(ev='grip_stalled', pos=p6, load=self.state[6]['load'])
        self.g6bad = self.g6bad + 1 if abs(self.state[6]['load']) > 500 else 0
        if self.g6bad >= 3: self.g[6] = self.gt[6] = p6 + 40; self.g6bad = 0; log(ev='grip_ease', load=self.state[6]['load'])
        for j in (5, 6): self.b.write2(j, T.ADDR_GOAL_POS, int(round(self.g[j])))
    def stream_jaw(self, goal, secs, vmax=0.04):
        """blocking helper (lift/retreat): move the jaw setpoint towards goal for at most secs, envelope-checked"""
        t0 = time.time(); xs = ARM.jaw(self.raw()); t1 = t0
        while time.time() - t0 < secs:
            now = time.time(); dt = now - t1; t1 = now
            d = np.asarray(goal) - xs; n = np.linalg.norm(d)
            if n < 0.003: break
            xs = xs + d * min(1, vmax * dt / n); sol = ARM.ik_step(self.raw(), xs, iters=1)
            q = np.array([sol[str(j)] for j in JS], float); q = self.cmd + np.clip(q - self.cmd, -6, 6)
            if safer(self.raw(), dict(self.raw(), **{str(j): int(v) for j, v in zip(JS, q)})): self.write(q)
            self.read(); self.grip_tick(dt); time.sleep(1 / HZ)
    def lift(self, dz=0.06):
        """open the gripper (never carry anything), then raise the jaw dz: used before any fold or path blend"""
        if self.g is None: return
        self.gt[6] = max(self.gt[6], GOPEN); t0 = time.time()
        while time.time() - t0 < 1.0: self.read(); self.grip_tick(1 / HZ); time.sleep(1 / HZ)
        j = ARM.jaw(self.raw()); self.stream_jaw(j + np.array([0, 0, dz]), 4.0); log(ev='lifted', jaw=j.round(3).tolist())
        # retract in Cartesian space towards the folded reference (shoulder load falls monotonically), then the
        # joint-space blend into the path is short; a joint-space blend from an extended pose swings the forearm forward
        pre = ARM.jaw(dict({str(k): v for k, v in REF.items()}, **{'5': int(self.g[5])}))
        self.stream_jaw(np.array([pre[0], pre[1], max(pre[2], ARM.jaw(self.raw())[2])]), 8.0, vmax=0.05)
        log(ev='retracted', jaw=ARM.jaw(self.raw()).round(3).tolist())
    def torque_on(self):
        b = self.b
        for i in range(1, 7):
            b.write2(i, T.ADDR_GOAL_POS, b.read2(i, T.ADDR_PRESENT_POS)); b.write2(i, T.ADDR_SPEED, 600); b.write1(i, T.ADDR_ACC, 40)
        for i in range(1, 7): b.write1(i, T.ADDR_TORQUE, 1)
        self.cmd = np.array([b.read2(j, T.ADDR_PRESENT_POS) for j in JS], float)
        self.g = {5: float(b.read2(5, T.ADDR_PRESENT_POS)), 6: float(b.read2(6, T.ADDR_PRESENT_POS))}; self.gt = dict(self.g)
    def glide(self, target, speed=120):
        """smooth (min-jerk) move of j1..j4 to target, still streaming at HZ; used for fold/unfold only"""
        a = self.cmd.copy(); bq = np.asarray(target, float); T_ = max(np.abs(bq - a).max() / speed, 0.5); t0 = time.time()
        while True:
            s = min((time.time() - t0) / T_, 1.0); m = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.write(a + (bq - a) * m); self.read()
            if s >= 1: break
            time.sleep(1 / HZ)
    def fold(self, lift=False):
        if lift: self.lift()
        self.glide([self.home[j] for j in JS])
        t0 = time.time()
        while time.time() - t0 < 3 and any(abs(self.state[j]['pos'] - self.home[j]) > 40 for j in JS): self.read(); time.sleep(0.05)
        for i in range(1, 7): self.b.write1(i, T.ADDR_TORQUE, self.torque0[i])
    def load_plan(self, force=False):
        p = os.path.join(HOME, 'plan.json')
        try: mt = os.path.getmtime(p)
        except OSError: mt = None
        if not force and mt == self.plan_mtime: return None
        self.plan_mtime = mt
        plan = DEFAULT_PLAN
        if mt is not None:
            try:
                raw = json.load(open(p))
                if raw.get('mode') == 'target':
                    t = np.array(raw['target'], float); assert t.shape == (3,) and np.all(np.isfinite(t))
                    tp = dict(mode='target', target=t, vmax=float(min(max(raw.get('vmax', 0.02), 0.003), 0.04)),
                              z_floor=max(float(raw.get('z_floor', Z_ABS)), Z_ABS), seq=raw.get('seq'),
                              grip={int(k): int(v) for k, v in raw.get('grip', {}).items() if k in ('5', '6')})
                    return tp
                plan = dict(speed=float(raw.get('speed', 90)), grip={int(k): int(v) for k, v in raw.get('grip', {}).items() if k in ('5', '6')},
                            waypoints=[{int(k): int(v) for k, v in w.items()} for w in raw['waypoints']])
                err = self.valid(plan['waypoints'])
                if err: log(ev='plan_rejected', err=err); plan = None if not force else DEFAULT_PLAN
            except Exception as ex: log(ev='plan_unreadable', err=str(ex)); plan = None if not force else DEFAULT_PLAN
        if plan is None: return None
        plan['speed'] = float(min(max(plan['speed'], 20), 150)); plan['mode'] = 'path'
        return plan

def camera(m, stop):
    out_root = os.path.join(HOME, 'data')
    while not stop.is_set():
        t0 = time.time()
        try:
            z = np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:%s/snap.npz' % os.environ.get('DORA_SNAP_PORT', '8890'), timeout=10).read()))
            d = os.path.join(out_root, time.strftime('%F')); os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, f'{time.time():.2f}.pk.npz'),
                     color_jpg=np.frombuffer(cv2.imencode('.jpg', z['color_bgr'], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), np.uint8),
                     depth_png=np.frombuffer(cv2.imencode('.png', z['depth_mm'])[1].tobytes(), np.uint8),
                     intrinsics=z['intrinsics'], t=z['t'], joints=json.dumps(m.state), cmd=json.dumps(None if m.cmd is None else m.cmd.tolist()))
        except Exception as ex: log(ev='frame_failed', err=str(ex)[:200])
        stop.wait(max(FRAME_S - (time.time() - t0), 0.1))

def stopped(): return any(os.path.exists(p) for p in STOPS)

def _pick(env,test):
    """ARM_PORT/BASE_PORT env wins; else the single matching bus. Several matches (e.g. a 2nd arm board plugged in) -> refuse instead of guessing."""
    if os.environ.get(env):return os.environ[env]
    m=[p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if test(p)]
    if len(m)!=1:raise SystemExit(f'{env}: {len(m)} matching buses {m}; set {env}=/dev/serial/by-id/...')
    return m[0]
def main():
    port = _pick('ARM_PORT',_arm)
    with T.ServoBus(port) as b:
        m = Motion(b); open(os.path.join(HOME, 'motion.pid'), 'w').write(str(os.getpid()))
        log(ev='start', bot=BOT, home=m.home)
        stop = threading.Event(); threading.Thread(target=camera, args=(m, stop), daemon=True).start()
        try:
            m.read(); m.torque_on()
            plan = m.load_plan(force=True)
            if plan['mode'] != 'path': plan = dict(DEFAULT_PLAN, mode='path', grip={})
            first = plan['waypoints'][0]
            m.glide([first[j] for j in JS]); path = Path(plan['waypoints']); speed = plan['speed']; u = 0.0
            bad = 0; t_last = time.time(); n = 0; old = None; BLEND_S = 2.5; errs = 0; tbuf = {}; tp_s = 0.0
            hist = []; mode = 'path'; tgt = None; xs = None; env_hold = False; env_since = None; trip_t = 0; retreat = None; seq = None; last_hold = 0.0
            while not stopped():
                now = time.time(); dt = min(now - t_last, 0.1); t_last = now
                heat = float(np.clip((HOT - 0.5 - tp_s) / (HOT - 0.5 - WARM), 0.25, 1.0))
                if mode == 'path':
                    env_hold = False; env_since = None
                    # direction: reverse smoothly while recovering from a load trip
                    want = -1.0 if now < m.rev_until else 1.0
                    m.dir += np.clip(want - m.dir, -dt / 0.8, dt / 0.8)
                    u += m.dir * speed * heat * dt
                    q = path.at(u)
                    if old is not None:                   # crossfade from the previous path / frozen pose (no stop)
                        w = min((now - old[2]) / (old[4] if len(old) > 4 else BLEND_S), 1.0); w = 10 * w ** 3 - 15 * w ** 4 + 6 * w ** 5
                        old[1] += m.dir * old[3] * dt; qo = old[0].at(old[1]) if hasattr(old[0], 'at') else old[0]
                        q = qo * (1 - w) + q * w
                        if w >= 1: old = None
                else:
                    # target mode: jaw setpoint xs -> target at <= vmax, incremental IK, envelope-checked every tick
                    goal = retreat if (retreat is not None and now < m.rev_until) else tgt['target'].copy()
                    if goal is not retreat: goal[2] = max(goal[2], tgt['z_floor'])
                    d = goal - xs; nd = np.linalg.norm(d); v = tgt['vmax'] * heat
                    xs_new = xs + (d * min(1.0, v * dt / nd) if nd > 1e-6 else 0)
                    sol = ARM.ik_step(m.raw(), xs_new, iters=1)
                    q = np.array([sol[str(j)] for j in JS], float); q = m.cmd + np.clip(q - m.cmd, -6, 6)
                    ok, envd = ARM.envelope(dict(m.raw(), **{str(j): int(v_) for j, v_ in zip(JS, q)}))
                    slid = False
                    if not ok:
                        # slide along the envelope (twin, 11-12): at the edge every step that also had an outward part was
                        # refused, so the arm froze and the image servo could not move it sideways. Drop the outward part
                        # and re-check; the envelope itself is unchanged and the hold is still reported (env_hold).
                        h_ = np.array([np.cos((m.cmd[0] - ARM.mid['1']) * rkin.TICK), np.sin((m.cmd[0] - ARM.mid['1']) * rkin.TICK), 0.0])
                        st_ = xs_new - xs; out_ = float(st_ @ h_)
                        if out_ > 0:
                            xs_try = xs + st_ - out_ * h_
                            sol = ARM.ik_step(m.raw(), xs_try, iters=1)
                            q2 = np.array([sol[str(j)] for j in JS], float); q2 = m.cmd + np.clip(q2 - m.cmd, -6, 6)
                            ok2, envd2 = ARM.envelope(dict(m.raw(), **{str(j): int(v_) for j, v_ in zip(JS, q2)}))
                            if ok2: xs = xs_try; q = q2; slid = True
                    if ok:
                        xs = xs_new
                        if env_since is not None and now - last_hold > 1.0: env_since = None; log(ev='env_resume')
                    else:
                        if env_since is None: env_since = now; log(ev='env_hold', env=envd, xs=xs.round(3).tolist(), slid=slid)
                        last_hold = now
                        if not slid: q = m.cmd.copy(); xs = ARM.jaw(m.raw())
                    env_hold = now - last_hold < 0.5
                try:
                    m.write(q); st = m.read(); errs = 0
                    if mode == 'target' or m.gt != m.g: m.grip_tick(dt)
                except RuntimeError as ex:
                    errs += 1
                    if errs >= 10: raise
                    continue
                n += 1; hist.append([now] + [st[i]['pos'] for i in range(1, 7)]); hist = hist[-75:]
                ld = {i: st[i]['load'] for i in st}
                for i in st:                          # temperature: median of the last 25 plausible reads (bus reads can garble)
                    if 0 < st[i]['temp'] < 90: tbuf.setdefault(i, []).append(st[i]['temp']); tbuf[i] = tbuf[i][-25:]
                tp = max((float(np.median(v_)) for v_ in tbuf.values() if len(v_) >= 10), default=0); tp_s = tp
                # j6 (gripper) is handled by grip_tick: squeezing an object must not look like an arm overload
                bad = bad + 1 if (abs(ld[2]) > J2MAX or any(abs(v_) > 600 for k, v_ in ld.items() if k != 6)) else 0
                if bad >= 3 and now >= m.rev_until:
                    m.trips = [t for t in m.trips if now - t < 60] + [now]; m.rev_until = now + 3; bad = 0; trip_t = now
                    log(ev='load_trip_reverse', mode=mode, load=ld, n_trips=len(m.trips))
                    if mode == 'target':              # back off: release, then up 4 cm and 4 cm towards the shoulder
                        m.gt[6] = max(m.gt[6], GOPEN); j_ = ARM.jaw(m.raw()); h_ = np.array([np.cos((m.cmd[0] - ARM.mid['1']) * rkin.TICK), np.sin((m.cmd[0] - ARM.mid['1']) * rkin.TICK), 0])
                        retreat = j_ + np.array([0, 0, 0.04]) - 0.04 * h_
                    if len(m.trips) >= 3:
                        log(ev='load_trips_fold_pause'); m.fold(lift=(mode == 'target')); mode = 'path'; time.sleep(300)
                        m.torque_on(); m.glide(path.at(u)); m.trips = []; t_last = time.time()
                if tp >= HOT:
                    log(ev='hot_fold', temp=tp, temps={i: tbuf[i][-5:] for i in tbuf}); m.fold(lift=(mode == 'target')); mode = 'path'
                    # resume when the joint(s) that tripped are back to COOL and nothing is above WARM. (11-12: the old rule,
                    # every joint <= COOL, never resumed: j1/j2 idle at 47-48 C with torque off, j3 had cooled to 42.)
                    hotj = [i for i in m.state if 0 < m.state[i]['temp'] < 90 and m.state[i]['temp'] >= HOT - 2]
                    while not stopped():
                        time.sleep(30); r = []; a = []
                        for _ in range(9):
                            m.read(); ok = [i for i in m.state if 0 < m.state[i]['temp'] < 90]
                            r.append(max([m.state[i]['temp'] for i in ok if i in hotj] or [0]))
                            a.append(max(m.state[i]['temp'] for i in ok))
                        json.dump(dict(t=time.time(), cooling=True, mode='cooling', cmd=m.cmd.tolist(), joints=m.state), open(TMP + '/dora_motion_state.json', 'w'))
                        if float(np.median(r)) <= COOL and float(np.median(a)) < WARM: break
                    log(ev='cooled'); tbuf = {}; m.torque_on(); m.glide(path.at(u)); t_last = time.time()
                if n % 5 == 0:                        # 10 Hz: new plan? live state (+ 1.5 s joint history for perception)
                    p = m.load_plan()
                    if p and p['mode'] == 'target':
                        if mode != 'target':
                            xs = ARM.jaw(m.raw()); mode = 'target'; log(ev='mode_target', xs=xs.round(3).tolist())
                            env_hold = False; env_since = None; last_hold = 0.0   # hold state is per target session
                        tgt = p; seq = p.get('seq'); retreat = None if now >= m.rev_until else retreat
                        for j, v_ in p['grip'].items():
                            if j == 6 and v_ > m.g[6] + 30: m.grip_stalled = False
                            m.gt[j] = float(v_)
                    elif p:
                        if mode == 'target':          # leave target mode: release, lift, then blend from the frozen pose
                            m.lift(); mode = 'path'; t_last = time.time(); now = t_last; env_hold = False; env_since = None
                            old = [m.cmd.copy(), 0.0, now, 0.0]; 
                            newp = Path(p['waypoints']); path = newp; u = newp.nearest(m.cmd); speed = p['speed']
                            old.append(max(BLEND_S, float(np.abs(newp.at(u) - m.cmd).max()) / 60.0))
                        else:
                            newp = Path(p['waypoints']); old = [path, u, now, speed]
                            path = newp; u = newp.nearest(m.cmd); speed = p['speed']
                        for j, v_ in p.get('grip', {}).items(): m.gt[j] = float(v_)
                        log(ev='plan_applied', n_wp=len(p['waypoints']), speed=speed)
                    if n % 5 == 0 or p:
                        jaw = ARM.jaw({**{str(i): st[i]['pos'] for i in st}})
                        json.dump(dict(t=now, mode=mode, seq=seq, u=float(u), heat_scale=heat, cmd=m.cmd.tolist(), grip_cmd=m.g, grip_stalled=m.grip_stalled,
                                       xs=None if xs is None or mode != 'target' else xs.tolist(), jaw=jaw.tolist(), env_hold=env_hold,
                                       env_hold_s=0 if env_since is None else now - env_since, trip_t=trip_t, joints=st, hist=hist[::3]),
                                  open(TMP + '/dora_motion_state.tmp', 'w'))
                        os.replace(TMP + '/dora_motion_state.tmp', TMP + '/dora_motion_state.json')
                time.sleep(max(1 / HZ - (time.time() - now), 0))
        except Exception as ex:
            log(ev='error', err=repr(ex)[:300])
            raise
        finally:
            stop.set()
            try: m.fold(lift=(locals().get('mode') == 'target'))
            except Exception as ex: log(ev='fold_failed', err=repr(ex)[:300])
            log(ev='exit');
            try: os.remove(os.path.join(HOME, 'motion.pid'))
            except OSError: pass

if __name__ == '__main__':
    main()
