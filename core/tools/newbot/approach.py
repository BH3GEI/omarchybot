"""Closed-loop base approach to a valve on the sill, depth only (works in the dark). Runs on the Mac, drives B over ssh.
Each round: compact wrist snapshot at the reference pose (j2=925 j3=3077 j4=2150 j1=1988) -> level frame from the
floor plane (locate.py) -> the valve nearest the requested side -> one straight move <= STEP toward the goal ->
heading check from the sill face (wallyaw logic), corrected if |yaw| > 3 deg.
usage: approach.py SIDE GOAL_FWD [GOAL_LEFT]   SIDE = left|right (which valve), goal in the level frame (m).
Writes data/real/B/<date>/approach/<run>/NN.npz and log.json."""
import sys, os, json, math, time, io, subprocess
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from remote import remote
from planecal import planes
from locate import objects

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PY = '/home/HwHiAiUser/.conda/envs/gosim/bin/python'
import bots
REF = bots.REF; BOT = bots.BOT
STEP, TOL, MAXR = 0.12, 0.025, 12
SILL_H = 0.142   # sill top above the floor (measured 0.137-0.157)
SIDE = sys.argv[1]; GF = float(sys.argv[2]); GL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
RUN = time.strftime('%H%M%S'); OUT = f'{ROOT}/data/real/{BOT}/{time.strftime("%Y-%m-%d")}/approach/{RUN}'; os.makedirs(OUT, exist_ok=True)
LOG = []

def log(**k):
    k['t'] = time.time(); LOG.append(k); print(json.dumps(k, default=float), flush=True)
    json.dump(LOG, open(f'{OUT}/log.json', 'w'), default=float, indent=1)

def run(cmd, data=None, timeout=120):
    try: r = remote(BOT, cmd, data=data, timeout=timeout)
    except subprocess.TimeoutExpired: return '', 124
    out = r.stdout.decode(errors='replace')
    if r.returncode not in (0, 255):   # the remote program failed: keep its reason (STOP, assertion) for the log
        err = '\n'.join(l for l in r.stderr.decode(errors='replace').splitlines() if 'setlocale' not in l)
        out += '\n[stderr] ' + err[-400:]
    return out, r.returncode

def pose(args):
    for k in range(10 if args == 'home' else 4):   # idempotent: same targets again; home tries harder
        out, rc = run(f'cat > /tmp/pose.py && cd /tmp && J2MAX=250 {PY} pose.py {args}', open(f'{ROOT}/tools/newbot/pose.py', 'rb').read(), 200)
        if '{"1"' in out or 'STOP' in out or 'BUSY' in out or '[stderr]' in out: break
        time.sleep(5 + 3 * k)
    if '{"1"' not in out: raise SystemExit(f'pose failed: {out[-400:]}')
    return json.loads(out[out.index('{"1"'):].splitlines()[0])

def snap(name):
    for k in range(4):
        try:
            r = remote(BOT, f'cat > /tmp/snap_robot.py && {PY} /tmp/snap_robot.py', data=open(f'{ROOT}/tools/newbot/snap_robot.py', 'rb').read(), timeout=120)
            z = np.load(io.BytesIO(r.stdout)); break
        except Exception:
            time.sleep(3)
    else: raise SystemExit('snapshot failed')
    bgr = cv2.imdecode(z['color_jpg'], cv2.IMREAD_COLOR); d = cv2.imdecode(z['depth_png'], cv2.IMREAD_UNCHANGED)
    st = json.loads(str(z['state']))
    np.savez_compressed(f'{OUT}/{name}.npz', color_bgr=bgr, depth_mm=d, intrinsics=z['intrinsics'], t=z['t'], state=z['state'])
    return d, eval(str(z['intrinsics'])), st

def analyse(d, K):
    """level frame (fwd, left, up from the floor below the camera), sill top height, objects, wall yaw (deg)"""
    d = d.astype(float) / 1000; H, W = d.shape; v, u = np.mgrid[0:H, 0:W]; m = (d > 0.15) & (d < 1.6)
    P = np.stack([(u - K['cx']) / K['fx'] * d, (v - K['cy']) / K['fy'] * d, d], -1)[m]
    pl = planes(P[np.random.default_rng(0).choice(len(P), min(30000, len(P)), replace=False)], 5)
    cands = [[q for q in pl if abs(q['n'] @ p['n']) > 0.985] for p in pl if p['n'][1] > 0.3]
    if not cands: return None
    grp = max(cands, key=lambda g: sum(q['cnt'] for q in g)); hz = sorted(grp, key=lambda q: -q['d']); fl = hz[0]; up = -fl['n']
    fwd = np.array([0, 0, 1.]) - up * up[2]; fwd /= np.linalg.norm(fwd); left = np.cross(up, fwd)
    Q = np.c_[P @ fwd, P @ left, P @ up + fl['d']]
    top = [q for q in hz[1:] if 0.08 < fl['d'] - q['d'] < 0.2]; hs = fl['d'] - top[0]['d'] if top else None
    if fl['d'] < 0.36 and hs is None:   # close in, the sill top fills the view: re-base heights on the floor below it
        hs = SILL_H; Q[:, 2] += SILL_H
    right = -left
    fr = [q for q in pl if abs(q['n'] @ up) < 0.15 and q['n'] @ fwd > 0.6 and q['cnt'] > 1200]
    yaw = None; face = None
    if fr:
        q = min(fr, key=lambda q: q['d']); yaw = math.degrees(math.atan2(q['n'] @ right, q['n'] @ fwd)); face = q['d']
    edge = None
    if hs is not None:
        tp = Q[np.abs(Q[:, 2] - hs) < 0.01]
        c = tp[np.abs(tp[:, 1]) < 0.1]
        if len(c) > 100: edge = float(np.percentile(c[:, 0], 2))
    obs = objects(Q, hs) if hs is not None else []
    valves = [o for o in obs if o['w'] < 0.22 and 0.05 < o['top'] - hs < 0.18 and o['n'] > 300] if hs else []
    return dict(cam_h=fl['d'] + (SILL_H if fl['d'] < 0.36 else 0), sill=hs, Q=Q, yaw=yaw, face=face, edge=edge, valves=valves)

def rotate(deg):
    dirn = 'ccw' if deg > 0 else 'cw'
    out, rc = run(f'cat > /tmp/rot.py && cd /tmp && {PY} rot.py {dirn} {abs(deg):.1f} 2>&1 | tr "\\r" "\\n" | grep 完成', open(f'{ROOT}/tools/newbot/rot.py', 'rb').read(), 120)
    log(ev='rotate', deg=deg, out=out.strip())

def drive(dx, dy, minf=int(os.environ.get('MINF', 330)), retried=False):
    before = run('stat -c %Y /tmp/newbot_drive.json 2>/dev/null || echo 0')[0].strip()
    out, rc = run(f'cat > /tmp/drive.py && cd /tmp && {PY} drive.py {dx:.3f} {minf} {dy:.3f}', open(f'{ROOT}/tools/newbot/drive.py', 'rb').read(), 120)
    if '{' not in out:   # connection lost: did it run? never re-send a drive blindly
        time.sleep(15)
        for k in range(6):
            after = run('stat -c %Y /tmp/newbot_drive.json 2>/dev/null || echo 0')[0].strip()
            if after: break
            time.sleep(5)
        if after and after != before: out = run('cat /tmp/newbot_drive.json')[0]
        elif after == before and not retried:   # result file untouched 15+ s later: it never started -> one retry
            log(ev='drive_not_started_retry'); return drive(dx, dy, minf, retried=True)
        else: log(ev='drive_unknown', before=before, after=after); raise SystemExit('drive result unknown - stop')
    line = [l for l in out.splitlines() if l.startswith('{')][-1]
    res = json.loads(line); res.pop('trace', None)
    log(ev='drive', dx=dx, dy=dy, res=res); return res

def main():
    st = pose(REF); log(ev='ref_pose', joints=st)
    total = np.zeros(2)
    for k in range(MAXR):
        d, K, s = snap(f'{k:02d}'); a = analyse(d, K)
        if a is None: log(ev='no_floor', k=k); break
        log(ev='seen', k=k, **{x: a[x] for x in ('cam_h', 'sill', 'yaw', 'face', 'edge')}, valves=a['valves'][:3])
        if a['yaw'] is not None and abs(a['yaw']) > 3:
            rotate(-a['yaw'] * 0.9 if a['yaw'] > 0 else -a['yaw'] * 0.9); continue
        vs = [v for v in a['valves'] if (v['left'] > -0.1 if SIDE == 'left' else v['left'] < 0.1)]
        if not vs: log(ev='valve_not_seen', k=k); break
        v = min(vs, key=lambda v: math.hypot(v['fwd'] - GF, v['left'] - GL))
        ex, ey = v['fwd'] - GF, v['left'] - GL
        if math.hypot(ex, ey) < TOL: log(ev='ARRIVED', valve=v, total=total.tolist()); break
        if a['edge'] is not None and a['edge'] < 0.07 and ex > 0: log(ev='edge_close_stop', edge=a['edge']); break
        n = math.hypot(ex, ey); sc = min(1, STEP / n); mx, my = ex * sc, ey * sc
        r = drive(mx, my); total += [mx, my]
        if r.get('stop') not in ('distance', None): log(ev='drive_stopped', why=r.get('stop')); break
    log(ev='done', total_cmd=total.tolist())

if __name__ == '__main__':
    try: main()
    finally:
        try: log(ev='home', joints=pose('home'))   # never leave the arm holding (j4 heats up)
        except BaseException as e: log(ev='home_failed', err=str(e))
