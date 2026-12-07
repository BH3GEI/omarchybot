"""Episode recorder: dora-hub `dora-parquet-recorder` + episodes, segments, idle marks and labels.

Every wired input (except `tick`/`control`) is handed verbatim to the hub node's DoraParquetRecorder,
one Parquet file per input id. This wrapper adds what a 24h data flywheel needs on top:
  - episodes:  DATA_ROOT/<episode>/episode.json, opened at start, rotated by `ctl.py episode`
  - segments:  seg_NNNN/ every SEGMENT_S seconds (a Parquet file is only readable once its footer is
               written, so a crash loses at most one segment of state/command rows)
  - events.jsonl (line-flushed, crash-safe): episode/segment boundaries, idle spans
    (controller has no active command and nothing new for IDLE_AFTER_S -> waiting for the LLM agent),
    explicit agent marks (llm_wait), labels (auto: failed/cancelled/rejected commands, faults;
    manual: failure/correction/success/... from ctl.py)
  - `segment` output (JSON) so video.py writes its MP4 into the same segment directory.
Control: UDP JSON on 127.0.0.1:CTL_PORT (see ctl.py) or the optional `control` input (same JSON).
"""
import json, os, socket, threading, time, queue
import pyarrow as pa
from dora import Node
import dora_parquet_recorder.main as hub  # dora-hub node-hub/dora-parquet-recorder

ROOT = os.path.expanduser(os.getenv('DATA_ROOT', '~/dora-data'))
ROBOT = os.getenv('ROBOT', socket.gethostname())
SEGMENT_S = float(os.getenv('SEGMENT_S', '600'))
IDLE_AFTER_S = float(os.getenv('IDLE_AFTER_S', '2'))
STATE_INPUT = os.getenv('STATE_INPUT', 'state')
COMMAND_INPUT = os.getenv('COMMAND_INPUT', 'command')
CTL_PORT = int(os.getenv('CTL_PORT', '8899'))
COMPRESS = os.getenv('COMPRESS', 'zstd')
SKIP = {'tick', 'control'}


def compact(rec, d):
    """The hub recorder writes uncompressed Parquet (compression='NONE', hard-coded). Once a segment is
    closed, rewrite its files with zstd: JSON state shrinks ~30x for ~0.03 s CPU per 10 MB."""
    import pyarrow.parquet as pq
    rec.writer_thread.join()
    for f in os.listdir(d):
        if not f.endswith('.parquet'): continue
        p = os.path.join(d, f)
        try:
            pq.write_table(pq.read_table(p), p + '.tmp', compression=COMPRESS); os.replace(p + '.tmp', p)
        except Exception as e: print('compact failed', p, e, flush=True)


def jsonable(md):
    out = {}
    for k, v in (md or {}).items():
        try: json.dumps(v); out[k] = v
        except TypeError: out[k] = str(v)
    return out


class Episodes:
    def __init__(self, node):
        self.node = node; self.rec = None; self.ep = None; self.events = None
        self.idle_since = None; self.idle_open = False; self.last_activity = time.time()
        self.seen_status = {}; self.fault = None; self.counts = {}
        self.lock = threading.Lock()

    # ---- files -----------------------------------------------------------------------------
    def log(self, kind, **kw):
        rec = {'t_ns': time.time_ns(), 'kind': kind, **kw}
        if self.events: self.events.write(json.dumps(rec) + '\n'); self.events.flush()
        return rec

    def write_meta(self, **kw):
        self.ep.update(kw)
        p = os.path.join(self.ep['dir'], 'episode.json')
        with open(p + '.tmp', 'w') as f: json.dump(self.ep, f, indent=1)
        os.replace(p + '.tmp', p)

    def close_segment(self):
        if self.rec:
            rec, d = self.rec, hub.LOG_DIR; self.rec = None
            rec._shutdown()
            if COMPRESS != 'none': threading.Thread(target=compact, args=(rec, d)).start()

    def open_segment(self):
        self.close_segment()
        n = len(self.ep['segments']); d = os.path.join(self.ep['dir'], f'seg_{n:04d}')
        os.makedirs(d, exist_ok=True)
        hub.LOG_DIR = d  # hub recorder reads its module-level LOG_DIR when it opens files
        self.rec = hub.DoraParquetRecorder()
        self.seg_t0 = time.time()
        self.ep['segments'].append({'dir': os.path.basename(d), 't0_ns': time.time_ns()})
        self.write_meta(); self.log('segment', seg=n)
        self.announce()

    def announce(self):
        msg = {'episode': self.ep['id'], 'seg': len(self.ep['segments']) - 1,
               'dir': os.path.join(self.ep['dir'], self.ep['segments'][-1]['dir'])}
        self.node.send_output('segment', pa.array(list(json.dumps(msg).encode()), type=pa.uint8()))

    def start_episode(self, task=None, **extra):
        self.end_episode('rotated')
        n = sum(1 for x in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, x))) if os.path.isdir(ROOT) else 0
        ident = time.strftime('%Y%m%dT%H%M%S') + f'_{ROBOT}_e{n:04d}'
        d = os.path.join(ROOT, ident); os.makedirs(d, exist_ok=True)
        self.ep = {'id': ident, 'dir': d, 'robot': ROBOT, 'task': task or os.getenv('TASK', 'autonomous'),
                   'start_ns': time.time_ns(), 'end_ns': None, 'status': 'recording', 'segments': [], **extra}
        self.events = open(os.path.join(d, 'events.jsonl'), 'a')
        self.log('episode_start', task=self.ep['task'])
        self.open_segment()

    def end_episode(self, status='done'):
        if not self.ep: return
        self.close_idle()
        self.close_segment()
        self.log('episode_end', status=status)
        self.write_meta(end_ns=time.time_ns(), status=status, counts=self.counts)
        self.events.close(); self.events = None; self.ep = None; self.counts = {}

    # ---- idle / labels ---------------------------------------------------------------------
    def close_idle(self, t1_ns=None):
        # idle span = [t0_ns, t1_ns): t1_ns is the first activity (command receive time), so it stays outside
        if self.idle_open:
            self.log('idle_end', t0_ns=self.idle_since, t1_ns=t1_ns or time.time_ns()); self.idle_open = False
        self.idle_since = None

    def observe_state(self, raw):
        try: s = json.loads(raw)
        except Exception: return
        now = time.time()
        busy = bool(s.get('active'))
        if busy: self.last_activity = now
        for cid, r in (s.get('results') or {}).items():
            st = r.get('status')
            if self.seen_status.get(cid) != st:
                self.seen_status[cid] = st
                if st in ('failed', 'cancelled'): self.log('label', label=st, source='auto', cmd_id=cid)
        lc = s.get('last_command') or {}
        if lc.get('status') == 'rejected' and self.seen_status.get(('rej', lc.get('id'))) is None:
            self.seen_status[('rej', lc.get('id'))] = 1
            self.log('label', label='rejected', source='auto', cmd_id=lc.get('id'), error=lc.get('error'))
        if s.get('fault') != self.fault:
            self.fault = s.get('fault')
            if self.fault: self.log('label', label='fault', source='auto', error=self.fault)
        # idle = no active command and nothing new for IDLE_AFTER_S (controller waiting on the agent)
        if busy:
            self.close_idle()
        elif now - self.last_activity >= IDLE_AFTER_S and not self.idle_open:
            self.idle_since = int(self.last_activity * 1e9); self.idle_open = True
            self.log('idle_start', t0_ns=self.idle_since)

    def control(self, c):
        op = c.get('op')
        with self.lock:
            if op == 'episode': self.start_episode(c.get('task'), **(c.get('meta') or {}))
            elif op == 'end': self.end_episode(c.get('status', 'done'))
            elif not self.ep: return
            elif op == 'label':
                now = time.time_ns()
                self.log('label', label=c['label'], source=c.get('source', 'manual'), note=c.get('note'),
                         t0_ns=c.get('t0_ns', now), t1_ns=c.get('t1_ns', now))
            elif op == 'mark':  # explicit spans, e.g. kind=llm_wait state=start|stop from the agent harness
                self.log(f"{c['kind']}_{c.get('state', 'start')}", source=c.get('source', 'agent'), note=c.get('note'))
            elif op == 'task': self.write_meta(task=c['task']); self.log('task', task=c['task'])

    # ---- data ------------------------------------------------------------------------------
    def record(self, eid, value, md):
        if not self.ep: return
        if time.time() - self.seg_t0 >= SEGMENT_S: self.open_segment()
        md = jsonable(md); md['t_ns'] = time.time_ns()
        self.rec.handle_input(eid, value, md)
        self.counts[eid] = self.counts.get(eid, 0) + 1
        if eid == COMMAND_INPUT: self.last_activity = time.time(); self.close_idle(md['t_ns'])
        elif eid == STATE_INPUT: self.observe_state(value.to_numpy().tobytes())


def udp_loop(ctl_q):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(('127.0.0.1', CTL_PORT))
    while True:
        b, _ = s.recvfrom(65536)
        try: ctl_q.put(json.loads(b))
        except Exception as e: print('bad control message', e, flush=True)


def main():
    node = Node(); eps = Episodes(node); ctl_q = queue.Queue()
    threading.Thread(target=udp_loop, args=(ctl_q,), daemon=True).start()
    if os.getenv('AUTO_EPISODE', '1') == '1': eps.start_episode()
    try:
        for event in node:
            while not ctl_q.empty(): eps.control(ctl_q.get())
            if event['type'] == 'STOP': break
            if event['type'] != 'INPUT': continue
            eid = event['id']
            if eid == 'tick':
                if eps.ep: eps.announce()  # 1 Hz heartbeat so a late-starting video node finds the segment
                continue
            if eid == 'control': eps.control(json.loads(event['value'].to_numpy().tobytes())); continue
            with eps.lock: eps.record(eid, event['value'], event.get('metadata'))
    finally:
        with eps.lock: eps.end_episode('stopped')


if __name__ == '__main__': main()
