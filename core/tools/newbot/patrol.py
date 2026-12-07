"""patrol.py BOT MAP_PREFIX CYCLES: lidar-localised base patrol between waypoints, run from the Mac.

Map: MAP_PREFIX.npy (2D points, start-pose base frame, from lidar360.py) and MAP_PREFIX_body.npy (body-fixed cells).
Pose (x, y, th): world = R(th) @ p_robot + t. Each step: lidar dump -> ICP against the map -> pose; then one action:
  rotate in place (only if the sweep circle is clear) or translate <= 0.25 m (only if the swept, inflated footprint,
  arm zone included, holds no map or live-scan point). drive.py adds its own depth guard for forward motion.
Stops (exit 1) on: localisation error > 3 cm, blocked path/turn, a move that did not happen, a failing tool.
Turns alternate direction at the two ends so the net rotation stays bounded (cable rule: always unwind).
Log: evidence/newbots/patrol_<BOT>.log (json lines)."""
import json, math, os, subprocess, sys, time
import numpy as np
from scipy.spatial import cKDTree

BOT, MAP, CYCLES = sys.argv[1], sys.argv[2], int(sys.argv[3])
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LOG = os.path.join(ROOT, 'evidence/newbots/patrol_%s.log' % BOT)
M = np.load(MAP + '.npy'); BODY = {tuple(k) for k in np.load(MAP + '_body.npy').tolist()}
TREE = cKDTree(M)
L = np.array([0.14, 0.0]); HX, HY = 0.185, 0.325; ARM_X = 0.15; RS = 0.374; MARGIN = 0.05
PY_R = '/home/HwHiAiUser/.conda/envs/gosim/bin/python'
WAYS = [np.array([-0.6, -0.45]), np.array([-0.6, -1.0])]   # verified-clear strip; deeper aisle has chargers + cables on the floor


def log(**k):
    k['t'] = time.time(); print(json.dumps(k), flush=True)
    with open(LOG, 'a') as f: f.write(json.dumps(k) + '\n')


def remote(cmd, data=None, timeout=180):
    r = subprocess.run(["python3", os.path.join(ROOT, "remote.py"), BOT, cmd], input=data if data is not None else b"", capture_output=True, timeout=timeout)
    return r.stdout.decode(errors='replace')


def R(th): c, s = math.cos(th), math.sin(th); return np.array([[c, -s], [s, c]])


def scan():
    out = remote('~/dora-loop/lidar/lidar_once.sh 6 /home/HwHiAiUser/dora-loop/lidar/patrol_now.jsonl >/dev/null; cat ~/dora-loop/lidar/patrol_now.jsonl')
    S = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    if len(S) < 3: raise RuntimeError('lidar dump failed')
    Rg = np.array([s['ranges'] for s in S], float); Rg[Rg <= 0.06] = np.nan
    with np.errstate(all='ignore'): r = np.nanmedian(Rg, 0)
    a = S[0]['angle_min'] + np.arange(len(r)) * S[0]['angle_increment']; ok = np.isfinite(r) & (r < 4)
    P = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1) + L
    P = P[[tuple(k) not in BODY for k in np.floor(P / 0.03).astype(int)]]
    P = P[(np.abs(P[:, 0]) > 0.20) | (np.abs(P[:, 1]) > 0.34)]
    return P[~((P[:, 0] > 0.0) & (P[:, 0] < 0.40) & (P[:, 1] > -0.40) & (P[:, 1] < -0.10))]   # the arm (front right)


def icp(P, th, t):
    for _ in range(30):
        Q = P @ R(th).T + t; d, i = TREE.query(Q); m = d < max(0.12, np.percentile(d, 60))
        A, B = P[m], M[i[m]]; ma, mb = A.mean(0), B.mean(0); U, S_, Vt = np.linalg.svd((A - ma).T @ (B - mb))
        Rm = (U @ Vt).T
        if np.linalg.det(Rm) < 0: Vt[1] *= -1; Rm = (U @ Vt).T
        th = math.atan2(Rm[1, 0], Rm[0, 0]); t = mb - ma @ Rm.T
    return th, t, float(np.median(TREE.query(P @ R(th).T + t)[0]))


def localise(P, pose):
    best = None
    for dth in (0, math.radians(4), -math.radians(4), math.radians(10), -math.radians(10)):
        r = icp(P, pose[0] + dth, pose[1].copy())
        if best is None or r[2] < best[2]: best = r
    if best[2] > 0.02:                               # lost: global search over heading
        for dth in np.radians(np.arange(0, 360, 30)):
            r = icp(P, pose[0] + dth, pose[1].copy())
            if r[2] < best[2]: best = r
    return best


def blocked_translate(Pw, pose, d_robot, arm_x=None):
    th, t = pose; pts = Pw if arm_x == 0 else np.vstack([Pw, M]); AX = ARM_X if arm_x is None else arm_x

    def gap(q):   # distance from points to the body rectangle (arm zone included), 0 inside
        dx = np.maximum(np.maximum(-HX - q[:, 0], q[:, 0] - HX - AX), 0); dy = np.maximum(np.abs(q[:, 1]) - HY, 0)
        return np.hypot(dx, dy)
    q0 = (pts - t) @ R(th); g0 = gap(q0)
    selfp = (np.abs(q0[:, 0]) < HX) & (np.abs(q0[:, 1]) < HY)     # inside the body itself: self (e.g. the DCV box) or noise
    pts, q0, g0 = pts[~selfp], q0[~selfp], g0[~selfp]; base = g0 < MARGIN      # already within the margin at the start
    for f in np.linspace(0, 1, int(np.linalg.norm(d_robot) / 0.02) + 2)[1:]:
        q = (pts - (t + R(th) @ (f * d_robot))) @ R(th)       # world -> robot frame at that intermediate pose
        g = gap(q)
        hit = ((g < MARGIN) & ~base) | (base & (g < g0 - 0.005)) | (g < 0.01)   # new intrusions, or closing in on a near point
        if hit.any(): return q[hit][0].round(3).tolist()
    return None


def blocked_rotate(Pw, pose, deg, arm_x=None):
    th, t = pose; pts = Pw if arm_x == 0 else np.vstack([Pw, M]); q0 = (pts - t) @ R(th); AX = ARM_X if arm_x is None else arm_x
    for a in np.radians(np.linspace(0, deg, int(abs(deg) / 2) + 2)):
        q = q0 @ R(-a).T                                   # points in the robot frame after turning by a
        inside = (q[:, 0] > -HX - MARGIN) & (q[:, 0] < HX + AX + MARGIN) & (np.abs(q[:, 1]) < HY + MARGIN)
        if a == 0: base = inside                           # anything already inside at a = 0 is body / noise
        hit = inside & ~base
        if hit.any(): return dict(at_deg=round(math.degrees(a), 1), point=q[hit][0].round(3).tolist())
    return None


DRY = os.environ.get('DRY') == '1'


def rotate(deg):
    if DRY: log(ev='dry_rotate', deg=round(deg, 1)); sys.exit(0)
    d = 'cw' if deg < 0 else 'ccw'; cmd = max(2.0, abs(deg) * 0.92)
    for _ in range(3):
        out = remote('cd /tmp && %s rot.py %s %.1f 2>&1 | tr "\\r" "\\n" | grep 完成' % (PY_R, d, cmd))
        if '完成' in out: return out.strip()
        time.sleep(3)
    raise RuntimeError('rot.py failed')


def drive(dx, dy):
    if DRY: log(ev='dry_drive', dx=round(dx, 3), dy=round(dy, 3)); sys.exit(0)
    out = remote('cd /tmp && %s drive.py %.3f 380 %.3f 2>&1 | tail -1' % (PY_R, dx, dy))
    try: return json.loads(out.strip().splitlines()[-1])
    except Exception: raise RuntimeError('drive.py failed: ' + out[-300:])


PLAN_FLOOR = dict(speed=60, waypoints=[{"1": 1700, "2": 925, "3": 3077, "4": 2350}, {"1": 1988, "2": 925, "3": 3077, "4": 2450},
                                          {"1": 2280, "2": 925, "3": 3077, "4": 2350}, {"1": 1988, "2": 925, "3": 3077, "4": 2250}])
PLAN_AHEAD = dict(speed=40, waypoints=[{"1": 1900, "2": 925, "3": 3077, "4": 2000}, {"1": 1988, "2": 925, "3": 3077, "4": 2060},
                                       {"1": 2076, "2": 925, "3": 3077, "4": 2000}, {"1": 1988, "2": 925, "3": 3077, "4": 1960}])
C_ARM = np.array([-0.06, 0.256])          # base centre in the arm frame (camera self-model, 2026-11-09)


def set_plan(plan):
    remote("cd ~/dora-loop && cat > plan.tmp && mv plan.tmp plan.json", data=json.dumps(plan).encode())


def robot_time(): return float(remote('date +%s.%N').strip())


def floor_points(since):
    """Low obstacles (1.5-25 cm above the floor) from the daemon's wrist depth frames since `since`, robot frame."""
    remote('cd ~/dora-loop/cal && %s heightmap.py %s levelcal_%s.json 8 %.2f /tmp/hm_patrol.npz >/dev/null' % (PY_R, BOT, BOT, since))
    raw = subprocess.run(['python3', os.path.join(ROOT, 'remote.py'), BOT, 'cat /tmp/hm_patrol.npz'], input=b'', capture_output=True, timeout=120).stdout
    import io
    z = np.load(io.BytesIO(raw)); med, cnt = z['med'], z['cnt']; X0, Y0, C = float(z['X0']), float(z['Y0']), float(z['C'])
    a, b = np.where((cnt >= 2) & (np.nan_to_num(med, nan=-1) > 0.015) & (np.nan_to_num(med, nan=1) < 0.25))
    P = np.stack([X0 + (a + .5) * C, Y0 + (b + .5) * C], 1) - C_ARM
    seen = np.where(cnt >= 2); n_seen = len(seen[0])
    return P, n_seen


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


def main():
    if os.environ.get('ALLOW_BASE') != '1':
        log(ev='refused', why='A/B are tethered to floor chargers (short cables): base patrol is off. Set ALLOW_BASE=1 only with the operator\'s OK.'); return 1
    for f in ('rot.py', 'drive.py'):
        with open(os.path.join(ROOT, 'tools/newbot', f), 'rb') as fh: remote('cat > /tmp/%s' % f, data=fh.read())
    st = json.load(open(MAP + '_pose.json')) if os.path.exists(MAP + '_pose.json') else None
    pose = (st['th'], np.array(st['t'])) if st else (math.radians(178.8), np.array([-0.075, -0.075]))
    turn_dir = -1; legs = 0; target = 0
    it = 0; last_side = 0
    while legs < 2 * CYCLES:
        it += 1
        if it > 60 * CYCLES: log(ev='stop', why='too many steps'); return 1
        set_plan(PLAN_FLOOR); t_s = robot_time()
        P = scan(); time.sleep(max(0.0, 14 - (robot_time() - t_s)))      # >= 2 daemon frames of the floor
        th, t, e = localise(P, pose); pose = (th, t)
        F, n_seen = floor_points(t_s + 3.0)
        if e <= 0.03: json.dump(dict(th=th, t=t.tolist()), open(MAP + '_pose.json', 'w'))
        log(ev='pose', x=round(t[0], 3), y=round(t[1], 3), yaw_deg=round(math.degrees(th), 1), err_cm=round(100 * e, 2), target=target)
        if e > 0.03: log(ev='stop', why='localisation error %.1f cm' % (100 * e)); return 1
        Pw = P @ R(th).T + t; Fw = F @ R(th).T + t if len(F) else np.zeros((0, 2))
        LOW = MAP + '_low.npy'                     # persistent low-obstacle memory (world frame, 2 cm cells)
        mem = np.load(LOW) if os.path.exists(LOW) else np.zeros((0, 2))
        Fw = np.unique(np.round(np.vstack([mem, Fw]) / 0.02) * 0.02, axis=0); np.save(LOW, Fw)
        def blk_t(d): return blocked_translate(Pw, pose, d) or (blocked_translate(Fw, pose, d, arm_x=0) if len(Fw) else None)
        def blk_r(deg): return blocked_rotate(Pw, pose, deg) or (blocked_rotate(Fw, pose, deg, arm_x=0) if len(Fw) else None)
        log(ev='floor', low_obstacle_cells=len(F), floor_cells_seen=n_seen)
        w = WAYS[target]; d_world = w - t; dist = np.linalg.norm(d_world)
        if dist < 0.05:                       # arrived: turn around (alternating direction), switch target
            target = 1 - target; legs += 1
            want = math.atan2(*(WAYS[target] - t)[::-1]); err = wrap(want - th)
            deg = math.degrees(err)
            if abs(deg) < 90: log(ev='no_turnaround_needed', deg=round(deg, 1)); continue   # heading fixes happen on the way
            if deg * turn_dir < 0: deg += 360 * turn_dir      # alternate the turn direction at the two ends
            b = blk_r(deg)
            if b: log(ev='stop', why='turn blocked', point=b); return 1
            out = rotate(deg); log(ev='turn', deg=round(deg, 1), out=out); turn_dir = -turn_dir; pose = (pose[0] + math.radians(deg), pose[1])
            continue
        want = math.atan2(d_world[1], d_world[0]); err = wrap(want - th)
        if abs(err) > math.radians(6) and dist > 0.15:  # face the waypoint first
            b = blk_r(math.degrees(err))
            if not b:
                out = rotate(math.degrees(err)); log(ev='heading_fix', deg=round(math.degrees(err), 1), out=out); pose = (pose[0] + err, pose[1]); continue
            log(ev='heading_fix_skipped', why='turn blocked, translating instead (omni base)', point=b)
        cands = []                                  # direct step first, then detours (omni base), keep the best progress
        for ang in (0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90):
            for ln in (min(0.25, dist), 0.12):
                u = R(math.radians(ang)) @ (d_world / dist); step = u * ln
                cands.append((np.linalg.norm(w - (t + step)), ang, ln, R(th).T @ step))
        cands.sort(key=lambda c: (abs(c[1]) > 45, c[0])); d_robot = None; first_block = None
        for rem, ang, ln, dr in cands:
            if rem > dist - (0.03 if abs(ang) <= 45 else -0.02): continue   # progress, or a sideways step that is no worse
            if abs(ang) > 45 and last_side and np.sign(ang) != last_side: continue   # no back-and-forth sideways dithering
            b = blk_t(dr)
            if not b: d_robot = dr; break
            first_block = first_block or b
        if d_robot is None: log(ev='stop', why='path blocked (all detours)', point_robot=first_block); return 1
        last_side = int(np.sign(ang)) if abs(ang) > 45 else 0
        set_plan(PLAN_AHEAD); time.sleep(4)
        res = drive(float(d_robot[0]), float(d_robot[1])); log(ev='drive', cmd=d_robot.round(3).tolist(), res={k: res.get(k) for k in ('x', 'y', 'stop', 'front_mm')})
        if res.get('stop') != 'distance': log(ev='stop', why='drive stopped: %s' % res.get('stop')); return 1
    log(ev='done', legs=legs); return 0


if __name__ == '__main__':
    try: sys.exit(main())
    except Exception as ex: log(ev='stop', why='error %r' % ex); sys.exit(1)
