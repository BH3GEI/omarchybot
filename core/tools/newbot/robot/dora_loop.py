"""dora_loop.py: runs ON the robot, forever, with no Mac or agent needed.
Each cycle runs one task (stage 1: a safe survey of reference poses), then homes the arm.
Safety:
  - every move goes through pose.py (exclusive arm lock, load/temperature stop, revert on stop);
  - the arm stays folded (only reference poses from bots: elbow on its stop, shoulder back);
  - if any servo reaches HOT C: home, torque off, rest until all servos are <= COOL C;
  - after a failed move: home, back off (1, 2, 4 ... up to 30 min), then continue;
  - kill switch: touch ~/dora-loop/STOP (or /tmp/dora_stop) -> home and exit;
  - the base never moves.
Data: ~/dora-loop/data/<date>/<cycle>_<tag>.pk.npz (JPG + PNG16 depth + intrinsics + joints); log: ~/dora-loop/loop.log
usage: dora_loop.py BOT   (BOT = A or B)"""
import json, os, subprocess, sys, time
import numpy as np, cv2, urllib.request, io

BOT = sys.argv[1]
HOME = os.path.expanduser('~/dora-loop'); PY = sys.executable
HOT, COOL = 48, 42
REST_S = 20                       # pause between cycles
POSE = os.path.join(HOME, 'pose.py')
STOPS = [os.path.join(HOME, 'STOP'), '/tmp/dora_stop']
# reference posture per robot (folded: shoulder back, elbow on its stop); only pan and wrist tilt vary
REF = {'A': dict(j2=960, j3=3070, j1=2031, tilts=(2000, 2150)),
       'B': dict(j2=925, j3=3077, j1=1988, tilts=(2150, 2300))}[BOT]
PANS = (-350, 0, 350)

def log(**k):
    k['t'] = round(time.time(), 1)
    with open(os.path.join(HOME, 'loop.log'), 'a') as f: f.write(json.dumps(k) + '\n')

def stopped(): return any(os.path.exists(p) for p in STOPS)

def pose(args, j2max=250):
    r = subprocess.run([PY, POSE] + args.split(), capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, J2MAX=str(j2max)))
    if r.returncode != 0 or '{"1"' not in r.stdout:
        raise RuntimeError((r.stdout + r.stderr)[-400:])
    return json.loads([l for l in r.stdout.splitlines() if l.startswith('{"1"')][-1])

def home():
    for i in range(5):
        try: return pose('home', j2max=900)
        except Exception as ex: log(ev='home_failed', i=i, err=str(ex)); time.sleep(5)
    log(ev='HOME_FAILED_GIVING_UP'); raise SystemExit(2)

def maxtemp(st): return max(v.get('temp', 0) for v in st.values())

def snap(path, st):
    z = np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:8890/snap.npz', timeout=15).read()))
    np.savez(path, color_jpg=np.frombuffer(cv2.imencode('.jpg', z['color_bgr'], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), np.uint8),
             depth_png=np.frombuffer(cv2.imencode('.png', z['depth_mm'])[1].tobytes(), np.uint8),
             intrinsics=z['intrinsics'], t=z['t'], joints=json.dumps(st))

def survey(cycle):
    out = os.path.join(HOME, 'data', time.strftime('%F')); os.makedirs(out, exist_ok=True)
    temps = []
    for tilt in REF['tilts']:
        for dp in PANS:
            if stopped(): return temps
            tag = f'{cycle:06d}_t{tilt}_p{dp:+d}'
            st = pose(f"set 2={REF['j2']} 3={REF['j3']} 4={tilt} 1={REF['j1'] + dp}")
            temps.append(maxtemp(st)); time.sleep(0.8)
            try: snap(os.path.join(out, tag + '.pk.npz'), st)
            except Exception as ex: log(ev='snap_failed', tag=tag, err=str(ex))
            if temps[-1] >= HOT: return temps
    return temps

def main():
    os.chdir(HOME); open(os.path.join(HOME, 'loop.pid'), 'w').write(str(os.getpid()))
    log(ev='start', bot=BOT); cycle = int(time.time()) % 1000000; fails = 0
    while not stopped():
        cycle += 1; temps = []
        try:
            temps = survey(cycle); fails = 0
            log(ev='cycle', cycle=cycle, task='survey', maxtemp=max(temps) if temps else None)
        except Exception as ex:
            fails += 1; log(ev='task_failed', cycle=cycle, err=str(ex), fails=fails)
        st = home()
        if fails:
            back = min(60 * 2 ** (fails - 1), 1800); log(ev='backoff', s=back)
            t0 = time.time()
            while time.time() - t0 < back and not stopped(): time.sleep(5)
        if maxtemp(st) >= HOT or (fails == 0 and temps and max(temps) >= HOT):
            log(ev='cooling', maxtemp=maxtemp(st))
            while not stopped():
                time.sleep(60)
                t = read_temp()
                if t is not None and t <= COOL: break
            log(ev='cooled')
        time.sleep(REST_S)
    home(); log(ev='stop_requested')
    os.remove(os.path.join(HOME, 'loop.pid'))

def read_temp():
    """max servo temperature, read directly from the bus while the arm is idle (torque off, lock free)"""
    code = ("import sys,glob;sys.path.insert(0,'/home/HwHiAiUser/calibrate-so101');import test_chassis_and_arm as T\n"
            "def _arm(p):\n    with T.ServoBus(p) as b:return b.ping(1) is not None\n"
            "port=next(p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if _arm(p))\n"
            "with T.ServoBus(port) as b:print(max(b.read1(i,T.ADDR_PRESENT_TEMP) for i in range(1,7)))")
    try: return int(subprocess.run(['flock', '/tmp/newbot_arm.lock', PY, '-c', code], capture_output=True, text=True, timeout=60).stdout.split()[-1])
    except Exception: return None

if __name__ == '__main__':
    main()
