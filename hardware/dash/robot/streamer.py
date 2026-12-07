"""Dora on-robot camera/status streamer (read-only: never touches servos or serial ports).

Owns the head UVC webcam (JYU2C-2083) and the wrist Orbbec Gemini 335, serves on 127.0.0.1:8890:
  /head.mjpg /wrist.mjpg /depth.mjpg   MJPEG ~5 fps
  /head.jpg /wrist.jpg /depth.jpg      latest single frame
  /state.json                          CPU, temps, fps, frame ages, + /tmp/newbot_state.json
  /snap.npz                            latest full-res wrist color_bgr (uint8), depth_mm (uint16), intrinsics (JSON)
Idle (no client): head is only grabbed (MJPEG passthrough, no decode); wrist framesets are pulled but not converted.
Run with ~/.venvs/orbbec-cam/bin/python (has cv2, numpy, pyorbbecsdk). Logs go to stdout (the Orbbec SDK also prints there).
"""
import glob, io, json, os, sys, threading, time, traceback, subprocess
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

for k, v in (('OCTOS_CAMERA_COLOR_FORMAT', 'BGR'), ('OCTOS_CAMERA_OUTPUT_COLOR_FIX', 'swap_rb'), ('OCTOS_CAMERA_GAIN', '4')):
    os.environ.setdefault(k, v)
sys.path.insert(0, '/home/HwHiAiUser/octos-deploy/octos-dora-bridge/bridge')
import numpy as np, cv2

cv2.setNumThreads(1)
HOST, PORT = os.environ.get('STREAM_HOST', '127.0.0.1'), int(os.environ.get('STREAM_PORT', '8890'))
OUT_FPS = float(os.environ.get('STREAM_FPS', '5'))
JPEG_Q = int(os.environ.get('STREAM_JPEG_Q', '70'))
WRIST_FPS = int(os.environ.get('WRIST_FPS', '15'))
DEPTH_MAX_MM = 3000
STREAM_W = int(os.environ.get('STREAM_WIDTH', '640'))  # wrist/depth MJPEG width (snap.npz stays full-res)
ACTIVE_S = 3.0  # a stream counts as watched for this long after its last request
NEWBOT = '/tmp/newbot_state.json'
T0 = time.time()

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Rate:
    """Frames per second over a sliding window."""
    def __init__(s): s.ts = []
    def tick(s, t):
        s.ts.append(t)
        if len(s.ts) > 60: s.ts = s.ts[-60:]
    def fps(s):
        t = time.time(); ts = [x for x in s.ts if t - x < 5]
        return round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 2 and ts[-1] > ts[0] else 0.0


class Stream:
    """Latest encoded JPEG for one view, with a condition for waiters."""
    def __init__(s, name):
        s.name, s.cond = name, threading.Condition()
        s.jpeg, s.seq, s.t = None, 0, 0.0
        s.last_req = 0.0; s.clients = 0; s.out = Rate()
    def want(s): s.last_req = time.time()
    def active(s): return s.clients > 0 or time.time() - s.last_req < ACTIVE_S
    def put(s, jpeg, t):
        with s.cond:
            s.jpeg, s.t = jpeg, t; s.seq += 1; s.out.tick(time.time()); s.cond.notify_all()
    def wait(s, after, timeout):
        with s.cond:
            s.cond.wait_for(lambda: s.seq > after, timeout)
            return s.seq, s.jpeg, s.t


STREAMS = {n: Stream(n) for n in ('head', 'wrist', 'depth')}


# ---------------------------------------------------------------- head UVC webcam
def find_head(name='JYU2C-2083'):
    hits = []
    for p in glob.glob('/sys/class/video4linux/video*/name'):
        try:
            if name in open(p).read():
                hits.append(int(p.split('/')[-2][5:]))
        except OSError:
            pass
    return min(hits) if hits else None


class Head(threading.Thread):
    daemon = True
    def __init__(s):
        super().__init__(name='head'); s.dev = None; s.err = None; s.cap_rate = Rate(); s.t = 0.0
        s.shape = None; s.passthrough = None
    def open(s):
        s.dev = find_head()
        if s.dev is None: raise RuntimeError('head webcam JYU2C-2083 not found')
        cap = cv2.VideoCapture(s.dev, cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError(f'cannot open /dev/video{s.dev} (busy?)')
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand back the camera's own JPEG bytes: no decode, no re-encode
        return cap
    def run(s):
        while True:
            cap = None
            try:
                cap = s.open(); s.err = None; log(f'head: opened /dev/video{s.dev}')
                last = 0.0; fails = 0
                while True:
                    if not cap.grab():
                        fails += 1
                        if fails > 20: raise RuntimeError('head grab failing')
                        time.sleep(0.05); continue
                    fails = 0; t = time.time(); s.t = t; s.cap_rate.tick(t)
                    st = STREAMS['head']
                    if st.active() and t - last >= 1.0 / OUT_FPS - 0.01:
                        last = t
                        ok, buf = cap.retrieve()
                        if not ok: continue
                        if buf.ndim == 2 and buf.shape[0] == 1 or buf.ndim == 1:  # raw MJPEG bytes
                            jpeg = buf.tobytes(); s.passthrough = True
                        else:
                            s.passthrough = False; s.shape = buf.shape
                            jpeg = cv2.imencode('.jpg', buf, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes()
                        st.put(jpeg, t)
            except Exception as e:
                s.err = str(e); log('head error:', e)
            finally:
                if cap is not None: cap.release()
            time.sleep(3)


# ---------------------------------------------------------------- wrist Orbbec Gemini 335
def colorize_depth(depth_mm):
    d = np.minimum(depth_mm, DEPTH_MAX_MM)
    img = cv2.applyColorMap((d * (255.0 / DEPTH_MAX_MM)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth_mm == 0] = 0
    return img


class Wrist(threading.Thread):
    daemon = True
    def __init__(s):
        super().__init__(name='wrist'); s.err = None; s.cap_rate = Rate(); s.t = 0.0
        s.lock = threading.Condition(); s.snap = None; s.snap_t = 0.0; s.snap_req = 0.0
        s.intr = None; s.opened = False
    def process(s, frames, cam, obsdk, mod, t):
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        depth = mod._apply_enabled_depth_filters(depth, cam._depth_filter_list)
        bgr = mod._apply_output_color_fix(mod._color_frame_to_bgr(color, obsdk))
        depth_mm = np.clip(np.rint(mod._depth_frame_to_meters(depth) * 1000.0), 0, 65535).astype(np.uint16)
        if s.intr is None:
            i = mod._profile_intrinsics(cam._color_profile)
            s.intr = dict(fx=float(i.fx), fy=float(i.fy), cx=float(i.cx), cy=float(i.cy),
                          width=int(color.get_width()), height=int(color.get_height()))
        with s.lock:
            s.snap = (bgr, depth_mm); s.snap_t = t; s.lock.notify_all()
        return bgr, depth_mm
    def run(s):
        from octos_camera import orbbec_gemini335 as mod
        while True:
            cam = None
            try:
                cam = mod.Gemini335Camera(color_size=(848, 480), fps=WRIST_FPS, warmup_frames=30)
                cam.open(); s.err = None; s.opened = True
                import pyorbbecsdk as obsdk
                log(f'wrist: opened Gemini 335 @ {WRIST_FPS} fps')
                last = 0.0; misses = 0
                while True:
                    frames = cam._pipeline.wait_for_frames(1000)
                    if frames is None or frames.get_color_frame() is None or frames.get_depth_frame() is None:
                        misses += 1
                        if misses > 10: raise RuntimeError('wrist: no complete frames for ~10 s')
                        continue
                    misses = 0; t = time.time(); s.t = t; s.cap_rate.tick(t)
                    sw, sd = STREAMS['wrist'], STREAMS['depth']
                    want_stream = (sw.active() or sd.active()) and t - last >= 1.0 / OUT_FPS - 0.01
                    want_snap = s.snap_req > s.snap_t
                    if not (want_stream or want_snap):
                        continue  # idle: drop the frameset, keep only the timing
                    bgr, depth_mm = s.process(frames, cam, obsdk, mod, t)
                    if want_stream:
                        last = t
                        if STREAM_W and bgr.shape[1] > STREAM_W:
                            h = int(round(bgr.shape[0] * STREAM_W / bgr.shape[1]))
                            bgr = cv2.resize(bgr, (STREAM_W, h), interpolation=cv2.INTER_AREA)
                            depth_mm = cv2.resize(depth_mm, (STREAM_W, h), interpolation=cv2.INTER_NEAREST)
                        if sw.active(): sw.put(cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes(), t)
                        if sd.active(): sd.put(cv2.imencode('.jpg', colorize_depth(depth_mm), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes(), t)
            except Exception as e:
                s.err = str(e); s.opened = False; log('wrist error:', e); traceback.print_exc(); sys.stdout.flush()
            finally:
                try:
                    if cam is not None: cam.close()
                except Exception:
                    pass
            time.sleep(5)
    def get_snap(s, max_age=0.5, timeout=3.0):
        """Fresh processed frame: ask the capture thread to convert the next frameset."""
        with s.lock:
            if s.snap is not None and time.time() - s.snap_t <= max_age:
                return s.snap, s.snap_t
            s.snap_req = time.time()
            s.lock.wait_for(lambda: s.snap is not None and s.snap_t >= s.snap_req - 0.001, timeout)
            return s.snap, s.snap_t


HEAD, WRIST = Head(), Wrist()


# ---------------------------------------------------------------- state
class Cpu:
    def __init__(s): s.prev = None; s.pprev = None; s.lock = threading.Lock()
    @staticmethod
    def _sys():
        out = []
        for line in open('/proc/stat'):
            if not line.startswith('cpu'): break
            v = list(map(int, line.split()[1:])); out.append((line.split()[0], sum(v), v[3] + v[4]))
        return out
    @staticmethod
    def _proc():
        f = open('/proc/self/stat').read().rsplit(')', 1)[1].split()
        return int(f[11]) + int(f[12])
    def sample(s):
        with s.lock:
            now, cur, pc = time.time(), s._sys(), s._proc()
            res = {}
            if s.prev and now - s.prev[0] > 0.2:
                for (n, tot, idle), (_, tot0, idle0) in zip(cur, s.prev[1]):
                    dt = tot - tot0
                    res[n] = round(100.0 * (1 - (idle - idle0) / dt), 1) if dt > 0 else 0.0
                hz = os.sysconf('SC_CLK_TCK')
                res['streamer_pct_of_one_core'] = round(100.0 * (pc - s.prev[2]) / hz / (now - s.prev[0]), 1)
                res['window_s'] = round(now - s.prev[0], 1)
            s.prev = (now, cur, pc)
            return res


CPU = Cpu()
_temp_cache = {'t': 0.0, 'v': None}

def temps():
    if time.time() - _temp_cache['t'] > 10:
        v = {}
        try:
            out = subprocess.run(['npu-smi', 'info', '-t', 'temp', '-i', '0', '-c', '0'], capture_output=True, text=True, timeout=3).stdout
            for line in out.splitlines():
                if ':' in line: v['npu_soc_c'] = float(line.split(':')[1].strip())
        except Exception as e:
            v['npu_err'] = str(e)
        for p in glob.glob('/sys/class/hwmon/hwmon*/temp*_input') + glob.glob('/sys/class/thermal/thermal_zone*/temp'):
            try: v[p.split('/')[-2] + '/' + p.split('/')[-1]] = int(open(p).read()) / 1000.0
            except Exception: pass
        _temp_cache.update(t=time.time(), v=v)
    return _temp_cache['v']


def state():
    cpu, tc = CPU.sample(), temps()
    now = time.time()
    def age(t): return round(max(0.0, now - t), 2) if t else None
    st = {
        'host': os.uname().nodename, 'time': now, 'uptime_s': round(now - T0, 1),
        'loadavg': os.getloadavg(), 'cpu_pct': cpu, 'temps_c': tc,
        'mem_rss_mb': round(int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e6, 1),
        'head': {'dev': f'/dev/video{HEAD.dev}' if HEAD.dev is not None else None, 'capture_fps': HEAD.cap_rate.fps(),
                 'last_frame_age_s': age(HEAD.t), 'jpeg_passthrough': HEAD.passthrough, 'error': HEAD.err},
        'wrist': {'opened': WRIST.opened, 'capture_fps': WRIST.cap_rate.fps(), 'last_frame_age_s': age(WRIST.t),
                  'last_processed_age_s': age(WRIST.snap_t), 'intrinsics': WRIST.intr, 'error': WRIST.err},
        'streams': {n: {'out_fps': s.out.fps(), 'clients': s.clients, 'active': s.active(), 'last_out_age_s': age(s.t)}
                    for n, s in STREAMS.items()},
    }
    try:
        raw = open(NEWBOT).read()
        try: st['newbot'] = json.loads(raw)
        except ValueError: st['newbot'] = {'unparsed': raw[:4000]}
        st['newbot_age_s'] = round(now - os.path.getmtime(NEWBOT), 2)
    except FileNotFoundError:
        st['newbot'] = None
    except Exception as e:
        st['newbot'] = {'error': str(e)}
    return st


# ---------------------------------------------------------------- HTTP
BOUNDARY = b'doraframe'

class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(s, *a): pass
    def send(s, code, body, ctype, extra=()):
        s.send_response(code); s.send_header('Content-Type', ctype); s.send_header('Content-Length', str(len(body)))
        s.send_header('Cache-Control', 'no-store'); s.send_header('Access-Control-Allow-Origin', '*')
        for k, v in extra: s.send_header(k, v)
        s.end_headers(); s.wfile.write(body)
    def do_GET(s):
        path = s.path.split('?')[0]
        try:
            if path.endswith('.mjpg') and path[1:-5] in STREAMS: return s.mjpeg(STREAMS[path[1:-5]])
            if path.endswith('.jpg') and path[1:-4] in STREAMS: return s.jpg(STREAMS[path[1:-4]])
            if path == '/state.json': return s.send(200, json.dumps(state(), default=str).encode(), 'application/json')
            if path == '/snap.npz': return s.snapnpz()
            if path == '/':
                return s.send(200, b'dora streamer: /head.mjpg /wrist.mjpg /depth.mjpg /head.jpg /wrist.jpg /depth.jpg /state.json /snap.npz\n', 'text/plain')
            s.send(404, b'not found\n', 'text/plain')
        except (BrokenPipeError, ConnectionResetError):
            pass
    def jpg(s, st):
        st.want()
        seq, jpeg, t = st.wait(0, 0)
        if jpeg is None or time.time() - t > 2:
            seq, jpeg, t = st.wait(seq, 3.0)
        if jpeg is None: return s.send(503, b'no frame yet\n', 'text/plain')
        s.send(200, jpeg, 'image/jpeg', [('X-Frame-Time', f'{t:.3f}'), ('X-Seq', str(seq))])
    def mjpeg(s, st):
        s.send_response(200)
        s.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=' + BOUNDARY.decode())
        s.send_header('Cache-Control', 'no-store'); s.send_header('Connection', 'close'); s.end_headers()
        s.close_connection = True
        st.clients += 1; seq = 0
        try:
            while True:
                st.want()
                seq, jpeg, t = st.wait(seq, 2.0)
                if jpeg is None: continue
                s.wfile.write(b'--' + BOUNDARY + b'\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode() +
                              f'\r\nX-Frame-Time: {t:.3f}\r\n\r\n'.encode() + jpeg + b'\r\n')
                s.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            st.clients -= 1
    def snapnpz(s):
        (snap, t) = WRIST.get_snap()
        if snap is None: return s.send(503, json.dumps({'error': WRIST.err or 'no wrist frame'}).encode(), 'application/json')
        bgr, depth_mm = snap
        buf = io.BytesIO()
        np.savez(buf, color_bgr=bgr, depth_mm=depth_mm, intrinsics=np.array(json.dumps(WRIST.intr)), t=np.array(t))
        s.send(200, buf.getvalue(), 'application/octet-stream', [('X-Frame-Time', f'{t:.3f}')])


class Keyed(H):
    """Public side (frp -> 127.0.0.1:8891): every request needs the key from ~/dora-stream/key, as header
    X-Stream-Key or ?k=. Only light endpoints: single jpg frames and state; no mjpeg, no npz."""
    def do_GET(s):
        import hmac, urllib.parse
        q = urllib.parse.parse_qs(s.path.partition('?')[2])
        k = s.headers.get('X-Stream-Key') or (q.get('k') or [''])[0]
        path = s.path.split('?')[0]
        if path in ('/', '/index.html'):
            # the page itself carries no secret; its JS asks for the key and sends it with every request
            try: return s.send(200, open(os.path.expanduser('~/dora-stream/index.html'), 'rb').read(), 'text/html; charset=utf-8')
            except OSError: return s.send(404, b'no page\n', 'text/plain')
        if not KEY or not hmac.compare_digest(k.encode(), KEY.encode()): return s.send(403, b'forbidden\n', 'text/plain')
        if path.endswith('.mjpg') or path == '/snap.npz': return s.send(404, b'not on the public port\n', 'text/plain')
        return H.do_GET(s)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == '__main__':
    log(f'streamer pid {os.getpid()} on {HOST}:{PORT}, out {OUT_FPS} fps, q{JPEG_Q}, wrist {WRIST_FPS} fps')
    if os.environ.get('NO_HEAD') != '1': HEAD.start()
    if os.environ.get('NO_WRIST') != '1': WRIST.start()
    try: KEY = open(os.path.expanduser('~/dora-stream/key')).read().strip()
    except OSError: KEY = ''
    if KEY:
        threading.Thread(target=Server((HOST, int(os.environ.get('PUBLIC_PORT', '8891'))), Keyed).serve_forever, daemon=True).start()
        log('keyed public port up')
    Server((HOST, PORT), H).serve_forever()
