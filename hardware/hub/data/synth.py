"""Synthetic dora-control topics (no hardware): `state` JSON (same schema as runtime.py), `command` JSON
(same schema as gateway.py) and `image` JPEG 640x480 (same as camera.py).

Frames are built from real robot camera stills (SEED_DIR/*.jpg): slow pan/zoom, cross-fades between
stills and per-frame sensor noise, so the H.264 bitrate is realistic-to-pessimistic rather than the
near-zero of a static test pattern. Joints follow smooth trajectories; commands arrive in bursts with
idle gaps (LLM thinking) so idle marks and labels get exercised.
Inputs: `tick_state`, `tick_image` (timers). Env: SEED_DIR, IDLE_GAP_S (default 8), BUSY_S (default 6).
"""
import glob, json, math, os, random, time
import cv2, numpy as np, pyarrow as pa
from dora import Node

SEEDS = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(os.path.expanduser(os.getenv('SEED_DIR', '.')), '*.jpg')))]
SEEDS = [s for s in SEEDS if s is not None and s.shape[:2] == (480, 640)] or [np.full((480, 640, 3), 128, np.uint8)]
IDLE_GAP = float(os.getenv('IDLE_GAP_S', '8')); BUSY = float(os.getenv('BUSY_S', '6'))
rng = np.random.default_rng(0)


def u8(b): return pa.array(list(b), type=pa.uint8()) if isinstance(b, (bytes, bytearray)) else pa.array(b, type=pa.uint8())


def frame(t):
    k = t / 20.0; i = int(k) % len(SEEDS); a = k - int(k)
    im = SEEDS[i] if a < 0.85 else cv2.addWeighted(SEEDS[i], 1 - (a - .85) / .15, SEEDS[(i + 1) % len(SEEDS)], (a - .85) / .15, 0)
    z = 1.08 + 0.05 * math.sin(t / 7); dx = 20 * math.sin(t / 3); dy = 10 * math.sin(t / 5)
    M = np.float32([[z, 0, -320 * (z - 1) + dx], [0, z, -240 * (z - 1) + dy]])
    im = cv2.warpAffine(im, M, (640, 480), borderMode=cv2.BORDER_REFLECT)
    im = np.clip(im.astype(np.int16) + rng.integers(-3, 4, im.shape, dtype=np.int16), 0, 255).astype(np.uint8)  # sensor noise
    return cv2.imencode('.jpg', im)[1].reshape(-1)


def main():
    node = Node(); t0 = time.time(); cmd_n = 0; active = None; results = {}; next_cmd = t0 + 1
    for event in node:
        if event['type'] == 'STOP': break
        if event['type'] != 'INPUT': continue
        now = time.time(); t = now - t0
        if event['id'] == 'tick_image':
            node.send_output('image', u8(frame(t))); continue
        # command bursts: BUSY seconds of 1 s commands, then IDLE_GAP of nothing (agent thinking)
        phase = t % (BUSY + IDLE_GAP)
        if active and now >= active['deadline']:
            results[active['id']] = {'status': random.choice(['done'] * 8 + ['failed'])}; active = None
        if phase < BUSY and active is None and now >= next_cmd:
            cmd_n += 1; c = {'id': f'syn-{cmd_n}', 'kind': 'joints', 'targets': {'2': 1500 + cmd_n % 7 * 20}, 'duration': 1.0,
                             '_received': time.monotonic()}
            node.send_output('command', u8(json.dumps(c).encode()))
            active = dict(c, deadline=now + 1.0); results[c['id']] = {'status': 'running'}; next_cmd = now + 1.1
        w = 2 * math.pi * t / 10
        joints = {str(j): {'pos': int(2048 + 400 * math.sin(w + j)), 'torque': 1} for j in range(1, 7)}
        st = {'ready': True, 'active': active and {k: v for k, v in active.items() if k != 'deadline'}, 'results': dict(list(results.items())[-50:]),
              'fault': None, 'posture': None,
              'hardware': {'grip': {'p0': 64, 'p': 64, 'torque_limit': 1000}, 'joints': joints,
                           'wheel_speed': {'7': 0, '8': 0, '9': 0}, 'body_velocity': [0.0, 0.0, 0.0], 'time': now},
              'last_command': None,
              'arm': {'q': [round(math.sin(w + j), 3) for j in range(5)], 'tcp': [0.26, 0.0, 0.1], 'pitch': 0.05, 'reach': 0.07}}
        node.send_output('state', u8(json.dumps(st).encode()))


if __name__ == '__main__': main()
