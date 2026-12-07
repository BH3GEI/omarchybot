#!/usr/bin/env python3
"""Dora live dashboard (Mac side, stdlib only).

Opens `ssh -N -L` tunnels to each bot's streamer (127.0.0.1:8890 on the bot), keeps them alive, and serves one page
at http://127.0.0.1:8899 with head / wrist RGB / depth for each bot plus the bot's state.json.
Upstream MJPEG is pulled lazily: only while a browser is asking for that view, so idle bots do no encoding.

  python3 dash/server.py              # both bots
  python3 dash/server.py --bots A     # only A
"""
import argparse, json, os, signal, socket, subprocess, sys, threading, time, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from remote import FRP, HOSTS, _pass  # password comes from ../.robot_ssh_pass (never stored elsewhere)

REMOTE_PORT = 8890
LOCAL_PORTS = {'A': 18891, 'B': 18892}
VIEWS = ('head', 'wrist', 'depth')
IDLE_STOP_S = 10.0
LOGDIR = HERE / 'logs'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Tunnel(threading.Thread):
    daemon = True

    def __init__(s, bot):
        super().__init__(name=f'tunnel-{bot}')
        s.bot, s.lport = bot, LOCAL_PORTS[bot]
        s.status, s.err, s.since, s.restarts = 'starting', None, time.time(), 0
        s.proc = None

    def cmd(s):
        return ['sshpass', '-e', 'ssh', '-N', '-L', f'127.0.0.1:{s.lport}:127.0.0.1:{REMOTE_PORT}', '-p', str(HOSTS[s.bot]),
                '-o', 'PubkeyAuthentication=no', '-o', 'ControlPath=none', '-o', 'ControlMaster=no',
                '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ExitOnForwardFailure=yes', '-o', 'ConnectTimeout=10',
                '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3', '-o', 'LogLevel=ERROR', 'HwHiAiUser@' + FRP]

    def port_open(s):
        try:
            with socket.create_connection(('127.0.0.1', s.lport), timeout=1):
                return True
        except OSError:
            return False

    def run(s):
        LOGDIR.mkdir(exist_ok=True)
        backoff = 2
        while True:
            s.status, s.since = 'connecting', time.time()
            errf = open(LOGDIR / f'tunnel_{s.bot}.log', 'ab')
            s.proc = subprocess.Popen(s.cmd(), stdin=subprocess.DEVNULL, stdout=errf, stderr=errf,
                                      env={**os.environ, 'SSHPASS': _pass()})
            t0 = time.time()
            while s.proc.poll() is None:
                if s.port_open():
                    if s.status != 'up':
                        s.status, s.since, s.err = 'up', time.time(), None
                        log(f'tunnel {s.bot}: up on 127.0.0.1:{s.lport}'); backoff = 2
                elif s.status == 'up' or time.time() - t0 > 30:
                    log(f'tunnel {s.bot}: local port not accepting, restarting'); s.proc.terminate(); break
                time.sleep(3)
            try:
                s.proc.wait(5)
            except subprocess.TimeoutExpired:
                s.proc.kill()
            errf.close()
            tail = (LOGDIR / f'tunnel_{s.bot}.log').read_bytes()[-300:].decode(errors='replace').strip().splitlines()
            s.err = f'ssh exited rc={s.proc.returncode}' + (f': {tail[-1]}' if tail else '')
            s.status, s.since, s.restarts = 'down', time.time(), s.restarts + 1
            log(f'tunnel {s.bot}: {s.err}; retry in {backoff}s')
            time.sleep(backoff); backoff = min(backoff * 2, 30)

    def stop(s):
        if s.proc and s.proc.poll() is None:
            s.proc.terminate()

    def info(s):
        return {'status': s.status, 'error': s.err, 'since': s.since, 'restarts': s.restarts, 'local_port': s.lport}


def explain(e, bot):
    t = TUNNELS.get(bot)
    if t and t.status != 'up':
        return f'SSH 隧道未连接（{t.status}）' + (f'：{t.err}' if t.err else '')
    if isinstance(e, (ConnectionResetError, ConnectionRefusedError, ConnectionError)) or 'reset' in str(e).lower():
        return '机器人上推流服务未运行（127.0.0.1:8890 无响应）'
    if 'timed out' in str(e).lower():
        return '请求超时'
    return f'{type(e).__name__}: {e}'


class Feed:
    """Latest JPEG of one bot view, pulled from the bot's MJPEG stream only while someone is watching."""

    def __init__(s, bot, view):
        s.bot, s.view = bot, view
        s.cond = threading.Condition()
        s.jpeg, s.seq, s.t, s.frame_time = None, 0, 0.0, None
        s.last_req, s.thread, s.err = 0.0, None, None

    def touch(s):
        s.last_req = time.time()
        with s.cond:
            if s.thread is None or not s.thread.is_alive():
                s.thread = threading.Thread(target=s.pull, daemon=True, name=f'feed-{s.bot}-{s.view}'); s.thread.start()

    def pull(s):
        url = f'http://127.0.0.1:{LOCAL_PORTS[s.bot]}/{s.view}.mjpg'
        while time.time() - s.last_req < IDLE_STOP_S:
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    s.err = None
                    while time.time() - s.last_req < IDLE_STOP_S:
                        line = r.readline()
                        if not line: raise ConnectionError('stream ended')
                        if not line.startswith(b'--'): continue
                        hdr = {}
                        while True:
                            h = r.readline()
                            if not h: raise ConnectionError('stream ended')
                            if h in (b'\r\n', b'\n'): break
                            k, _, v = h.decode(errors='replace').partition(':'); hdr[k.strip().lower()] = v.strip()
                        jpeg = r.read(int(hdr['content-length']))
                        with s.cond:
                            s.jpeg, s.t, s.frame_time = jpeg, time.time(), hdr.get('x-frame-time')
                            s.seq += 1; s.cond.notify_all()
            except Exception as e:
                s.err = explain(e, s.bot)
                time.sleep(2)

    def get(s, timeout=3.0):
        s.touch()
        with s.cond:
            if s.jpeg is None or time.time() - s.t > 3:
                seq = s.seq
                s.cond.wait_for(lambda: s.seq > seq, timeout)
            fresh = s.jpeg is not None and time.time() - s.t < 3
            return (s.jpeg if fresh else None), s.frame_time, s.err


TUNNELS, FEEDS = {}, {}
PAGE = (HERE / 'index.html')


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(s, *a):
        pass

    def send(s, code, body, ctype, extra=()):
        s.send_response(code)
        s.send_header('Content-Type', ctype); s.send_header('Content-Length', str(len(body)))
        s.send_header('Cache-Control', 'no-store')
        for k, v in extra: s.send_header(k, v)
        s.end_headers(); s.wfile.write(body)

    def sendj(s, code, obj):
        s.send(code, json.dumps(obj, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def do_GET(s):
        parts = s.path.split('?')[0].strip('/').split('/')
        try:
            if parts == [''] or parts == ['index.html']:
                return s.send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            if parts == ['api', 'bots']:
                return s.sendj(200, {b: TUNNELS[b].info() for b in TUNNELS})
            if len(parts) == 3 and parts[0] == 'api' and parts[1] in TUNNELS:
                bot, leaf = parts[1], parts[2]
                if leaf.endswith('.jpg') and leaf[:-4] in VIEWS:
                    jpeg, ft, err = FEEDS[bot, leaf[:-4]].get()
                    if jpeg is None:
                        return s.sendj(503, {'error': err or 'no frame', 'tunnel': TUNNELS[bot].status})
                    return s.send(200, jpeg, 'image/jpeg', [('X-Frame-Time', ft or '')])
                if leaf == 'state.json':
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{LOCAL_PORTS[bot]}/state.json', timeout=8) as r:
                            return s.send(200, r.read(), 'application/json')
                    except Exception as e:
                        return s.sendj(502, {'error': explain(e, bot), 'tunnel': TUNNELS[bot].info()})
            s.sendj(404, {'error': 'not found'})
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bots', default='A,B')
    ap.add_argument('--port', type=int, default=8899)
    a = ap.parse_args()
    bots = [b.strip().upper() for b in a.bots.split(',') if b.strip()]
    srv = Server(('127.0.0.1', a.port), H)  # bind first so a second copy fails fast
    for b in bots:
        TUNNELS[b] = Tunnel(b); TUNNELS[b].start()
        for v in VIEWS: FEEDS[b, v] = Feed(b, v)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    log(f'dashboard on http://127.0.0.1:{a.port}  bots={bots}')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for t in TUNNELS.values(): t.stop()
        log('stopped')


if __name__ == '__main__':
    main()
