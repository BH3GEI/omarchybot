"""newbot_twin.py: digital twin of bot A for the on-robot "newbot" stack (tools/newbot/robot).

    sim/.venv/bin/python sim/newbot_twin.py [--home DIR] [--error none|random] [--seed N] [--loose] [--valve x,y,yaw]

What runs unchanged: dora_motion.py (the 50 Hz daemon, imported here and run in a thread), dora_grasp.py (separate
process, see run_twin.sh) and vservo.py. What is faked, and only that:
  - the STS3215 bus (module test_chassis_and_arm): registers for goal/present position, speed, ACC, torque, load, temp,
    EEPROM limits, backed by MuJoCo position actuators with the STS trapezoidal profile (same model as server.Servo);
  - the camera service http://127.0.0.1:8890/snap.npz: wrist RGB-D rendered from the twin with A's real colour
    intrinsics (from A's episodes) and A's fitted camera mount (rkin_geom.json Rx/tx); depth follows the Orbbec
    convention (true = mm/1000 * S, 0 where the range is below 0.15 m);
  - paths: HOME (-> DIR/dora-loop) and DORA_TMP (-> DIR/tmp) instead of the robot's ~ and /tmp.
Ground truth (twin only): GET /truth -> handle pose, jaw contacts, pipe tilt; GET /view.jpg -> third-person view.

Geometry: rkin's chain is the same SO-101 URDF as the MuJoCo arm (checked: identical FK). Joint truth =
(raw - EEPROM mid) * TICK + delta_true; --error none uses rkin's delta, random adds N(0, 0.03 rad) on joints 2-4 per
seed (the real calibration error is several cm at the TCP, which is why the stack servos on the image).
Scene: the real practice prop in front of A: a white pipe standing on the floor, a valve body on top and a flat orange
handle (~15 cm) pointing back toward A. --loose makes the pipe a free body (the real prop was pushed and fell over on
11-12); by default it is fixed, like a real valve."""
import argparse, io, json, math, os, re, sys, threading, time, types, queue, glob as _glob
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = Path(__file__).resolve().parent; ROBOT = HERE.parent / 'core' / 'tools' / 'newbot' / 'robot'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROBOT))
import numpy as np, mujoco, cv2
import twin, rkin

BOT = 'A'; GA = rkin.G[BOT]; H = float(GA['floor_h'])
INTR = dict(fx=695.5244140625, fy=695.61767578125, cx=644.560791015625, cy=362.8084411621094, width=1280, height=720)
MIN_RANGE = 0.15
ADDR = dict(ADDR_MIN_LIMIT=9, ADDR_MAX_LIMIT=11, ADDR_TORQUE=40, ADDR_ACC=41, ADDR_GOAL_POS=42, ADDR_SPEED=46,
            ADDR_PRESENT_POS=56, ADDR_LOAD=60, ADDR_PRESENT_TEMP=63)
STALL_NM = 2.9          # actuator forcerange in twin.build = full-scale load 1000
# signed per-joint scale to A's real load readings (fit_load_A.py: 172 static samples from A's episodes)
LOAD_SCALE = json.load(open(HERE / 'load_A.json')) if (HERE / 'load_A.json').exists() else {}

def scene_xml(valve=(0.46, 0.055, math.pi), loose=False, handle_len=0.15):
    """pipe + valve + handle. valve = (x, y, yaw) of the valve body in A's arm frame; yaw = direction the handle points
    (pi = back toward A). Top of the handle at arm z ~0.013 (the prior used on the real robot)."""
    x, y, yaw = valve; zt = 0.013 + H                          # handle top, world z (floor = 0)
    pipe_h = zt - 0.008 - 0.03                                 # pipe up to the valve body
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = handle_len / 2 * c, handle_len / 2 * s
    q = f'{math.cos(yaw/2):.5f} 0 0 {math.sin(yaw/2):.5f}'
    joint = '<freejoint/>' if loose else ''
    M = (lambda kg: f'mass="{kg}"') if loose else (lambda kg: '')
    mass = M(0.25)
    return (f'<body name="prop" pos="{x:.4f} {y:.4f} 0">{joint}'
            f'<geom name="pipe" type="cylinder" size="0.016 {pipe_h/2:.4f}" pos="0 0 {pipe_h/2:.4f}" rgba="0.93 0.93 0.93 1" class="prop" {mass}/>'
            f'<geom name="foot" type="cylinder" size="0.05 0.004" pos="0 0 0.004" rgba="0.9 0.9 0.9 1" class="prop" {M(0.1)}/>'
            f'<geom name="valve_body" type="box" size="0.02 0.02 0.015" pos="0 0 {pipe_h+0.015:.4f}" rgba="0.72 0.62 0.3 1" class="prop" {M(0.08)}/>'
            f'<geom name="stem" type="cylinder" size="0.006 0.004" pos="0 0 {pipe_h+0.034:.4f}" rgba="0.6 0.6 0.6 1" class="prop"/>'
            f'<geom name="handle" type="box" size="{handle_len/2:.4f} 0.010 0.004" pos="{hx:.4f} {hy:.4f} {zt-0.004:.4f}" quat="{q}" '
            f'rgba="0.95 0.42 0.08 1" class="prop" {M(0.03)}/></body>')

def fingers_xml():
    """The real jaws, placed where A's wrist camera sees them (the URDF jaws are not: with A's calibrated camera pose
    they project far outside the image). Closed (j6 = 2100) jaw tips at the pixels measured on the real robot
    (vservo_jaws.json, 121 frames), TIP_Z in front of the lens; fingers run from the bottom image edge to the tips.
    Each finger is FT thick along the closing axis; at j6 = 2100 the inner faces are GAP2100 apart and they touch at
    raw 2042 (A's measured empty close 2043-2076). The right (moving) finger slides along the closing axis, coupled
    linearly to the gripper joint (equality), so a blocked finger stalls j6 like the real servo."""
    J = json.load(open(ROBOT / 'vservo_jaws.json'))[BOT]['closed']; R, t = np.array(GA['Rx']), np.array(GA['tx'])
    def P(u, v, z): return t + R @ (np.array([(u - INTR['cx']) / INTR['fx'], (v - INTR['cy']) / INTR['fy'], 1.0]) * z)
    tl, tr = P(*J['left'], TIP_Z), P(*J['right'], TIP_Z)
    bl, br = P(J['left'][0] - 20, 720, TIP_Z - 0.035), P(J['right'][0] + 20, 720, TIP_Z - 0.035)
    c = (tr - tl) / np.linalg.norm(tr - tl)                       # closing axis (left -> right)
    out = []
    for name, tip, base, sgn in (('rf_fixed', tl, bl, -1), ('rf_moving', tr, br, 1)):
        d = tip - base; L = float(np.linalg.norm(d)); d /= L
        cc = c - (c @ d) * d; cc /= np.linalg.norm(cc); w = np.cross(d, cc)
        Rf = np.c_[cc, w, d]                                      # box axes: x = closing, y = width, z = along the finger
        ctr = (tip + base) / 2 - sgn * cc * 0.0                   # tip point = centre of the finger's end face
        out.append((name, ctr, Rf, L))
    return out, c

# TIP_Z: at A's 96 real hover poses the tips then sit 3.5 cm (IQR 3.3-3.6) above the lever, matching the real descents
# (4.2 cm went under the flat handle, 3.0 cm was right). FT: the tip pixels are 134 px apart = 1.5 cm at TIP_Z.
# FW: each real finger is ~130 px wide at the bottom image edge (~0.045 m away) = 0.9 cm.
TIP_Z, FT, FW, GAP2100, GOPEN_M = 0.08, 0.011, 0.009, 0.0044, 0.05
def build(valve, loose):
    # A's calibrated camera mount (camera pose validated on floor depth) and intrinsics; arm base at A's floor height
    twin.X_R = np.array(GA['Rx']); twin.X_t = list(GA['tx']); twin.H = H; twin.JAWS = None   # A's fingers are built below
    twin.INTR = dict(w=INTR['width'], h=INTR['height'], fx=INTR['fx'], fy=INTR['fy'], cx=INTR['cx'], cy=INTR['cy'])
    xml = twin.build('empty', extra=[scene_xml(valve, loose)])
    xml = xml.replace('sensorsize="0.00384 0.00217"', 'sensorsize="0.00384 0.00216"')
    # the URDF jaw boxes no longer collide (the real jaws are the rf_* fingers below)
    for g in ('finger_fixed', 'palm', 'finger_moving', 'jaw_base'):
        xml = re.sub(r'(<geom name="%s" class="armcol")' % g, r'\1 contype="0" conaffinity="0"', xml)
    fs, c = fingers_xml(); fx = ''
    for name, ctr, Rf, L in fs:
        q = twin.q2s(Rf); geom = f'type="box" size="{FT/2:.4f} {FW/2:.4f} {L/2:.4f}"'
        col = f'<geom name="{name}" class="armcol" {geom}/><geom name="{name}_vis" {geom} rgba="0.92 0.92 0.9 1" contype="0" conaffinity="0" group="5"/>'
        if name == 'rf_fixed': fx += f'<body name="{name}_b" pos="{ctr[0]:.5f} {ctr[1]:.5f} {ctr[2]:.5f}" quat="{q}">{col}</body>'
        else: fx += (f'<body name="{name}_b" pos="{ctr[0]:.5f} {ctr[1]:.5f} {ctr[2]:.5f}" quat="{q}"><inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
                     f'<joint name="rf_slide" type="slide" axis="1 0 0" range="-0.01 0.06" damping="0.5" armature="0.01"/>{col}</body>')
    xml = xml.replace('<site name="tcp"', fx + '<site name="tcp"', 1)
    # slide = k (q_gripper - q_2100): the gap opens GOPEN_M - GAP from 2042 to 2700 raw (gripper joint is linear in raw)
    lo, hi = GA['limits']['6']; qr = lambda r: -0.174533 + (r - lo) / (hi - lo) * 1.919863
    k = (GOPEN_M - 0.0) / (qr(2700) - qr(2042)); c0 = -k * qr(2100)
    xml = xml.replace('</worldbody>', '</worldbody><equality><joint joint1="rf_slide" joint2="gripper" polycoef="%.6f %.6f 0 0 0" solref="0.005 1"/></equality>' % (c0, k), 1)
    return xml

class Servo:
    """STS3215 position mode (as server.Servo): trapezoidal profile toward the goal, goal speed + ACC (x100 ticks/s^2)"""
    VMAX = 3400.0
    def __init__(s, pos): s.goal = s.sp = float(pos); s.v = 0.0; s.speed = 0; s.acc = 10; s.torque = 0
    def step(s, dt):
        vmax = s.VMAX if s.speed <= 0 else min(s.VMAX, s.speed); a = 1e9 if s.acc <= 0 else s.acc * 100.0
        e = s.goal - s.sp; vt = max(-vmax, min(vmax, math.copysign(math.sqrt(2 * a * abs(e)), e)))
        s.v += max(-a * dt, min(a * dt, vt - s.v))
        if abs(e) <= abs(s.v * dt): s.sp = s.goal; s.v = 0.0
        else: s.sp += s.v * dt

class Twin:
    def __init__(s, valve, loose, error, seed):
        s.lock = threading.RLock(); s.valve = valve
        s.m = mujoco.MjModel.from_xml_string(build(valve, loose)); s.d = mujoco.MjData(s.m)
        s.cam_id = mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_GEOM, 'cam_col'); s.cam_hits = {}
        s.arm = rkin.Arm(BOT); s.lim = s.arm.lim; s.mid = s.arm.mid
        s.delta = s.arm.delta.copy()
        if error == 'random': s.delta = s.delta + np.r_[0, np.random.default_rng(seed + 7919).normal(0, 0.03, 3), 0]
        s.jid = [s.m.joint(n).id for n in twin.JOINTS]; s.qadr = [s.m.jnt_qposadr[j] for j in s.jid]
        s.dadr = [s.m.jnt_dofadr[j] for j in s.jid]; s.aid = [s.m.actuator(n).id for n in twin.JOINTS]
        s.gain0 = s.m.actuator_gainprm[:, 0].copy(); s.bias0 = s.m.actuator_biasprm[:, :3].copy()
        ref = {str(k): v for k, v in GA['ref'].items()}
        raw0 = {'1': ref['1'], '2': ref['2'], '3': ref['3'], '4': ref['4'], '5': GA['roll0'], '6': 2100}
        s.servo = {k: Servo(v) for k, v in raw0.items()}
        for k, v in raw0.items(): s.d.qpos[s.qadr[int(k) - 1]] = s.raw2q(k, v); s.set_torque(k, 1); s.d.ctrl[s.aid[int(k) - 1]] = s.raw2q(k, v)
        s.sag = twin.Sag(s.m)   # elbow encoder-to-link compliance (twin.Sag), stopped by the real elbow hard stop
        s.m.jnt_range[s.m.joint('elbow_flex').id, 1] = s.raw2q('3', twin.ELBOW_STOP[BOT])
        for k in ('base_x', 'base_y', 'base_yaw'): s.m.dof_damping[s.m.jnt_dofadr[s.m.joint(k).id]] = 3e4   # the base never moves
        mujoco.mj_forward(s.m, s.d)
        for _ in range(300): s._phys()
        s.render = mujoco.Renderer(s.m, INTR['height'], INTR['width']); s.d.time = 0.0
    def raw2q(s, k, raw):
        if k == '6': lo, hi = s.lim['6']; return -0.174533 + (raw - lo) / (hi - lo) * 1.919863
        return (raw - s.mid[k]) * rkin.TICK + s.delta[int(k) - 1]
    def q2raw(s, k, q):
        if k == '6': lo, hi = s.lim['6']; return lo + (q + 0.174533) / 1.919863 * (hi - lo)
        return s.mid[k] + (q - s.delta[int(k) - 1]) / rkin.TICK
    def set_torque(s, k, on):
        i = s.aid[int(k) - 1]; s.servo[k].torque = int(bool(on))
        s.m.actuator_gainprm[i, 0] = s.gain0[i] if on else 0; s.m.actuator_biasprm[i, :3] = s.bias0[i] if on else 0
    def _phys(s):
        dt = s.m.opt.timestep; sag = s.sag.update(s.m, s.d, s.servo['3'].torque)
        for k, sv in s.servo.items():
            if sv.torque: sv.step(dt)
            else: sv.goal = sv.sp = s.q2raw(k, s.d.qpos[s.qadr[int(k) - 1]]); sv.v = 0
            s.d.ctrl[s.aid[int(k) - 1]] = s.raw2q(k, sv.sp) + (sag if k == '3' else 0.0)
        mujoco.mj_step(s.m, s.d)
        if s.cam_id >= 0 and s.d.ncon:   # the wrist camera case's contacts (DORA_TWIN_COLL=cam): deepest per partner geom
            g = s.d.contact.geom[:s.d.ncon]; k = np.nonzero((g == s.cam_id).any(1))[0]
            for i in k:
                o = int(g[i, 1] if g[i, 0] == s.cam_id else g[i, 0]); dep = -float(s.d.contact.dist[i])
                if dep > s.cam_hits.get(o, (0, 0))[0]: s.cam_hits[o] = (dep, round(s.d.time, 2))
    def step(s, n):
        with s.lock:
            for _ in range(n): s._phys()
    # --- bus view ---
    def present(s, k): return int(round(s.q2raw(k, s.d.qpos[s.qadr[int(k) - 1]] - (s.sag.v if k == '3' else 0.0))))
    def load(s, k):
        f = float(s.d.actuator_force[s.aid[int(k) - 1]]) if s.servo[k].torque else 0.0
        return int(np.clip(round(-f / STALL_NM * 1000 * LOAD_SCALE.get(k, 1.0)), -1000, 1000))
    # --- sensors (GL: main thread only) ---
    def snap(s):
        with s.lock:
            s.render.update_scene(s.d, 'wrist', WRIST_OPT); rgb = s.render.render().copy()
            s.render.enable_depth_rendering(); s.render.update_scene(s.d, 'wrist', WRIST_OPT); D = s.render.render().copy(); s.render.disable_depth_rendering()
            t = time.time()
        mm = np.where(D >= MIN_RANGE, np.round(D / s.arm.S * 1000), 0).astype(np.uint16)
        b = io.BytesIO(); np.savez(b, color_bgr=rgb[..., ::-1].copy(), depth_mm=mm, intrinsics=np.array(str(INTR)), t=np.array(t)); return b.getvalue()
    def view(s):
        with s.lock:
            cam = mujoco.MjvCamera(); cam.lookat[:] = [0.22, 0.03, H - 0.02]; cam.distance = 0.75; cam.azimuth = 215; cam.elevation = -22
            s.render.update_scene(s.d, cam); rgb = s.render.render().copy()
        return cv2.imencode('.jpg', rgb[..., ::-1])[1].tobytes()
    def truth(s):
        with s.lock:
            m, d = s.m, s.d; B = d.body('B').xpos
            g = m.geom('handle').id; hp = (d.geom_xpos[g] - B); hR = d.geom_xmat[g].reshape(3, 3)
            pr = d.body('prop'); tilt = math.degrees(math.acos(np.clip(pr.xmat.reshape(3, 3)[2, 2], -1, 1)))
            fid = {m.geom('rf_fixed').id: 'fixed', m.geom('rf_moving').id: 'moving'}; con = set(); hcon = {'fixed': 0, 'moving': 0}
            for c in d.contact[:d.ncon]:
                for a_, b_ in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if a_ in fid and b_ not in fid:
                        con.add(fid[a_] + ':' + (m.geom(b_).name or m.body(m.geom_bodyid[b_]).name))
                        if b_ == g: hcon[fid[a_]] += 1
            p, R = s.arm.fk({k: s.present(k) for k in '12345'})   # what the controller believes (model delta)
            gf, gm = d.geom_xpos[m.geom('rf_fixed').id] - B, d.geom_xpos[m.geom('rf_moving').id] - B
            gap = float(np.linalg.norm(gf - gm))
            tips = [d.geom_xpos[m.geom(n_).id] - B + d.geom_xmat[m.geom(n_).id].reshape(3, 3)[:, 2] * m.geom_size[m.geom(n_).id][2] for n_ in ('rf_fixed', 'rf_moving')]
            return dict(time=round(d.time, 3), handle_center=hp.round(4).tolist(), handle_axis=hR[:, 0].round(3).tolist(),
                        prop_pos=(pr.xpos - B).round(4).tolist(), prop_tilt_deg=round(tilt, 2), jaw_contacts=sorted(con),
                        handle_contacts=hcon, held=bool(hcon['fixed'] and hcon['moving']), jaw_true=((gf + gm) / 2).round(4).tolist(), jaw_model=(p + R @ rkin.G_TCP).round(4).tolist(),
                        finger_centre_dist=round(gap, 4), tips=[t_.round(4).tolist() for t_ in tips], slide=round(float(d.joint('rf_slide').qpos[0]), 4),
                        raw={k: s.present(k) for k in s.servo}, delta_err=(s.delta - s.arm.delta).round(4).tolist(),
                        cam_hits={(m.geom(o).name or m.body(m.geom_bodyid[o]).name): [round(v * 1000, 1), t_] for o, (v, t_) in s.cam_hits.items()})

# wrist view: only the floor, props and the real-jaw fingers (group 5, white); the URDF arm/jaw meshes are hidden (the
# real camera sits outside the wrist and sees only the two jaw tips at the bottom of the image)
WRIST_OPT = mujoco.MjvOption(); WRIST_OPT.geomgroup[:] = [1, 0, 0, 0, 0, 1]
TW = None; CALLS = queue.Queue()
def call(fn, timeout=20):
    box = {}; ev = threading.Event(); CALLS.put((fn, box, ev))
    if not ev.wait(timeout): raise TimeoutError('sim loop busy')
    if 'e' in box: raise box['e']
    return box['r']

class ServoBus:
    """test_chassis_and_arm.ServoBus on the twin"""
    def __init__(s, port): pass
    def __enter__(s): return s
    def __exit__(s, *a): return False
    def ping(s, i): return 1
    def read1(s, i, a):
        k = str(i)
        with TW.lock:
            if a == ADDR['ADDR_TORQUE']: return TW.servo[k].torque
            if a == ADDR['ADDR_PRESENT_TEMP']: return 38
        raise RuntimeError(f'read1 addr {a}')
    def read2(s, i, a):
        k = str(i)
        with TW.lock:
            if a == ADDR['ADDR_PRESENT_POS']: return TW.present(k)
            if a == ADDR['ADDR_MIN_LIMIT']: return int(TW.lim[k][0])
            if a == ADDR['ADDR_MAX_LIMIT']: return int(TW.lim[k][1])
            if a == ADDR['ADDR_LOAD']: l = TW.load(k); return abs(l) | (1 << 10 if l < 0 else 0)
            if a == ADDR['ADDR_GOAL_POS']: return int(round(TW.servo[k].goal))
        raise RuntimeError(f'read2 addr {a}')
    def write1(s, i, a, v):
        k = str(i)
        with TW.lock:
            if a == ADDR['ADDR_TORQUE']:
                if v and not TW.servo[k].torque: sv = TW.servo[k]; sv.goal = sv.sp = float(TW.present(k)); sv.v = 0
                TW.set_torque(k, v)
            elif a == ADDR['ADDR_ACC']: TW.servo[k].acc = int(v)
            else: raise RuntimeError(f'write1 addr {a}')
    def write2(s, i, a, v):
        k = str(i)
        with TW.lock:
            if a == ADDR['ADDR_GOAL_POS']:
                lo, hi = TW.lim[k]; TW.servo[k].goal = float(min(max(int(v), lo), hi))
            elif a == ADDR['ADDR_SPEED']: TW.servo[k].speed = int(v)
            else: raise RuntimeError(f'write2 addr {a}')

class Handler(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def send(s, body, ctype):
        s.send_response(200); s.send_header('Content-Type', ctype); s.send_header('Content-Length', str(len(body))); s.end_headers(); s.wfile.write(body)
    def do_GET(s):
        try:
            if s.path.startswith('/snap.npz'): return s.send(call(TW.snap), 'application/octet-stream')
            if s.path.startswith('/view.jpg'): return s.send(call(TW.view), 'image/jpeg')
            if s.path.startswith('/truth'): return s.send(json.dumps(TW.truth()).encode(), 'application/json')
            s.send_response(404); s.end_headers()
        except Exception as e:
            s.send_response(500); s.end_headers(); s.wfile.write(repr(e).encode())

def main():
    global TW
    ap = argparse.ArgumentParser(); ap.add_argument('--home', default=str(HERE / 'out' / 'newbot'))
    ap.add_argument('--error', default='none', choices=['none', 'random']); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--loose', action='store_true'); ap.add_argument('--valve', default='0.46,0.055,3.1416')   # handle 0.31-0.46: where A's survey saw it (real prior 0.40,0.055)
    ap.add_argument('--cam-err-deg', type=float, default=2.0); ap.add_argument('--cam-err-m', type=float, default=0.01)
    ap.add_argument('--port', type=int, default=8890); ap.add_argument('--no-daemon', action='store_true')
    a = ap.parse_args()
    home = Path(a.home).resolve(); (home / 'dora-loop').mkdir(parents=True, exist_ok=True); (home / 'tmp').mkdir(exist_ok=True)
    os.environ['HOME'] = str(home); os.environ['DORA_TMP'] = str(home / 'tmp')
    # the controller's calibration: rkin's joint model, and the twin's true camera mount + a calibration error
    # (default 2 deg / 1 cm, direction from the seed). dora_grasp.py must get the same DORA_GEOM (run_twin.sh).
    from scipy.spatial.transform import Rotation as Rot
    g = np.random.default_rng(a.seed + 31); geom = json.load(open(ROBOT / 'rkin_geom.json')); tc = dict(GA)
    u = g.normal(size=3); u /= np.linalg.norm(u); v = g.normal(size=3); v /= np.linalg.norm(v)
    geom[BOT]['Rx'] = (np.array(tc['Rx']) @ Rot.from_rotvec(u * np.radians(a.cam_err_deg)).as_matrix()).tolist()
    geom[BOT]['tx'] = (np.array(tc['tx']) + v * a.cam_err_m).tolist(); geom[BOT]['S'] = 1.0
    json.dump(geom, open(home / 'rkin_geom_twin.json', 'w')); os.environ['DORA_GEOM'] = str(home / 'rkin_geom_twin.json')
    rkin.G.clear(); rkin.G.update(geom)
    TW = Twin(tuple(float(v) for v in a.valve.split(',')), a.loose, a.error, a.seed)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f'newbot twin: home={home} error={a.error} seed={a.seed} loose={a.loose} valve={a.valve} snap http://127.0.0.1:{a.port}/snap.npz', flush=True)
    if not a.no_daemon:
        # dora_motion.py, unchanged, on the fake bus
        T = types.ModuleType('test_chassis_and_arm'); T.ServoBus = ServoBus
        for k, v in ADDR.items(): setattr(T, k, v)
        sys.modules['test_chassis_and_arm'] = T
        g0 = _glob.glob; _glob.glob = lambda p, *x, **k: ['SIM'] if p.startswith('/dev/serial') else g0(p, *x, **k)
        sys.argv = ['dora_motion.py', BOT]
        import dora_motion
        def run():
            try: dora_motion.main()
            finally: os._exit(0)
        threading.Thread(target=run, daemon=True).start()
    dt = TW.m.opt.timestep; t0 = time.monotonic(); s0 = TW.d.time; tl = 0.0
    # physics on the main thread (owns the GL context), paced to wall clock
    truth_log = open(home / 'dora-loop' / 'twin_truth.jsonl', 'a')   # ground truth every 0.25 s (twin only): gold labels
    while True:
        if TW.d.time - tl >= 0.25:
            tl = TW.d.time; tr = TW.truth(); tr['t'] = round(time.time(), 3); truth_log.write(json.dumps(tr) + '\n'); truth_log.flush()
        while not CALLS.empty():
            fn, box, ev = CALLS.get_nowait()
            try: box['r'] = fn()
            except Exception as e: box['e'] = e
            ev.set()
        TW.step(5)
        lag = (TW.d.time - s0) - (time.monotonic() - t0)
        if lag > 0: time.sleep(lag)
        elif lag < -0.5: t0 = time.monotonic(); s0 = TW.d.time

if __name__ == '__main__':
    main()
