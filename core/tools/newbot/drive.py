"""drive.py DIST_M [MINFRONT_MM] [DY_M]  (DY_M: also strafe left by DY_M; the move is a straight line along (DIST, DY))  -> straight line at 0.05 m/s, closed loop on wheel odometry.
Forward motion also needs the wrist depth (streamer 127.0.0.1:8890/snap.npz) to be fresh and to show nothing
in the image centre closer than MINFRONT_MM (default 380); otherwise it stops. Result -> /tmp/newbot_drive.json."""
import sys, time, json, glob, threading, io, urllib.request, subprocess
import fcntl
_LOCK = open('/tmp/newbot_base.lock', 'w')
try: fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: raise SystemExit('BASE BUSY')
import numpy as np
sys.path.insert(0, '/home/HwHiAiUser/calibrate-so101')
import test_chassis_and_arm as T
DIST = float(sys.argv[1]); MINF = float(sys.argv[2]) if len(sys.argv) > 2 else 380; V = 0.05
DY = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
import math
L = math.hypot(DIST, DY); assert L <= 0.35, 'max 0.35 m per call'
import os
NOGUARD = os.environ.get('NOGUARD') == '1'   # camera not looking ahead (arm folded): only short moves
assert not NOGUARD or L <= 0.08, 'NOGUARD moves are limited to 0.08 m'
IDS = [7, 8, 9]
def _base(p):
    if subprocess.run(['fuser', p], capture_output=True).returncode == 0: return False   # busy: the arm bus
    try:
        with T.ServoBus(p) as b: return all(b.ping(i) is not None for i in IDS)
    except Exception: return False   # e.g. the arm bus, held by the motion daemon
def _pick(env,test):
    """ARM_PORT/BASE_PORT env wins; else the single matching bus. Several matches (e.g. a 2nd arm board plugged in) -> refuse instead of guessing."""
    if os.environ.get(env):return os.environ[env]
    m=[p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if test(p)]
    if len(m)!=1:raise SystemExit(f'{env}: {len(m)} matching buses {m}; set {env}=/dev/serial/by-id/...')
    return m[0]
port = _pick('BASE_PORT',_base)
if subprocess.run(['fuser', port], capture_output=True).returncode == 0: raise SystemExit('base port busy')

front = {'t': 0, 'mm': None}
def watch():
    while not front.get('done'):
        try:
            z = np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:8890/snap.npz', timeout=3).read()))
            d = z['depth'] if 'depth' in z.files else z['depth_mm']; H, W = d.shape
            c = d[int(H*.25):int(H*.5), int(W*.3):int(W*.7)]; c = c[c > 150]
            front.update(t=time.time(), mm=float(np.percentile(c, 10)) if c.size > 500 else None)
        except Exception as e:
            print('depth err', e, file=sys.stderr); time.sleep(0.3)
if DIST > 0 and not NOGUARD:
    threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    while front['mm'] is None and time.time() - t0 < 10: time.sleep(0.2)
    if front['mm'] is None: raise SystemExit('no depth, not moving')
    print('front start %.0f mm' % front['mm'])
    if front['mm'] < MINF + 50: raise SystemExit('already too close')

x = y = 0.0; why = 'distance'; trace = []
with T.ServoBus(port) as bus:
    orig = T._enter_velocity_mode(bus, IDS)
    try:
        rates = T.wheel_tick_rates(V * DIST / L, V * DY / L, 0.0, IDS)
        for sid, r in rates.items(): bus.write2(sid, T.ADDR_SPEED, T.encode_speed(r))
        start = last = time.time(); tmax = L / V * 2 + 3
        while math.hypot(x, y) < L - 0.003:
            time.sleep(0.05); now = time.time(); dt = now - last; last = now
            sp = {sid: T.decode_speed(bus.read2(sid, T.ADDR_PRESENT_SPEED)) for sid in IDS}
            fx, fy, _ = T.body_velocity_from_ticks(sp); x += fx * dt; y += fy * dt
            trace.append([now - start, x, y, front['mm']])
            if now - start > tmax: why = 'timeout'; break
            if DIST > 0 and not NOGUARD:
                if now - front['t'] > 1.5: why = 'depth stale'; break
                if front['mm'] is not None and front['mm'] < MINF: why = 'front %.0f mm' % front['mm']; break
    finally:
        for sid in IDS: bus.write2(sid, T.ADDR_SPEED, 0)
        time.sleep(0.3)
        T._restore_wheel_state(bus, IDS, orig, False)
front['done'] = True
res = dict(cmd=DIST, cmd_y=DY, x=x, y=y, stop=why, front_mm=front['mm'], trace=trace[::4])
json.dump(res, open('/tmp/newbot_drive.json', 'w'))
print(json.dumps({k: v for k, v in res.items() if k != 'trace'}))
