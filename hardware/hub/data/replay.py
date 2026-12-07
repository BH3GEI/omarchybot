"""Replay a recorded episode back into a dataflow, with the original topic ids, payloads and timing.

Reads <episode>/seg_*/<id>.parquet (dora-parquet-recorder rows: raw payload bytes + metadata JSON) and
<episode>/seg_*/<id>.mp4 + .frames.csv (video.py), merges them by original receive time and emits each
message on the output with the same id (state, command, image, ...). Video frames are decoded and
re-encoded as JPEG (IMAGE_FORMAT=jpeg, what dora-control camera/image carries) or sent raw bgr8.
Replaces dora-hub `replay-client` (dora-rs 0.3.5, joint positions from a dataset.parquet only).

Inputs: `tick` (timer, e.g. dora/timer/millis/5: emission granularity).
Outputs: the recorded ids you want back (declare them in the YAML and list them in OUTPUTS), plus `end`.
Env: EPISODE (dir, or `latest` under DATA_ROOT), OUTPUTS (default state,command,image), SPEED (1.0;
0 = as fast as possible), SKIP_IDLE (1 = drop idle spans marked in events.jsonl), IMAGE_FORMAT.
"""
import csv, glob, heapq, json, os, time
import av, cv2, numpy as np, pyarrow as pa, pyarrow.parquet as pq
from dora import Node

ROOT = os.path.expanduser(os.getenv('DATA_ROOT', '~/dora-data'))
EP = os.getenv('EPISODE', 'latest')
EP = max(glob.glob(os.path.join(ROOT, '*/episode.json')), key=os.path.getmtime).rsplit('/', 1)[0] if EP == 'latest' else os.path.expanduser(EP)
OUTPUTS = [x for x in os.getenv('OUTPUTS', 'state,command,image').split(',') if x]
SPEED = float(os.getenv('SPEED', '1')); SKIP_IDLE = os.getenv('SKIP_IDLE', '0') == '1'
IMAGE_FORMAT = os.getenv('IMAGE_FORMAT', 'jpeg')


def idle_spans():
    spans, open_t = [], None
    p = os.path.join(EP, 'events.jsonl')
    for line in open(p) if os.path.exists(p) else []:
        e = json.loads(line)
        if e['kind'] == 'idle_start': open_t = e['t0_ns']
        elif e['kind'] == 'idle_end' and open_t is not None: spans.append((open_t, e.get('t1_ns', e['t_ns']))); open_t = None
    return spans


def parquet_rows(path, eid):
    try: t = pq.read_table(path)
    except Exception as e: print('skip unreadable', path, e, flush=True); return
    for data, md in zip(t.column('data').to_pylist(), t.column('metadata').to_pylist()):
        md = json.loads(md); yield md.pop('t_ns'), eid, data, md


def video_rows(path, eid):
    times = [int(r['t_ns']) for r in csv.DictReader(open(path + '.frames.csv'))]
    with av.open(path + '.mp4') as c:
        for t, f in zip(times, c.decode(video=0)):
            yield t, eid, f, None


def main():
    node = Node(); idle = idle_spans() if SKIP_IDLE else []
    gens = []
    for seg in sorted(glob.glob(os.path.join(EP, 'seg_*'))):
        for p in glob.glob(os.path.join(seg, '*.parquet')):
            eid = os.path.basename(p)[:-8]
            if eid in OUTPUTS: gens.append(parquet_rows(p, eid))
        for p in glob.glob(os.path.join(seg, '*.mp4')):
            eid = os.path.basename(p)[:-4]
            if eid in OUTPUTS: gens.append(video_rows(p[:-4], eid))
    stream = heapq.merge(*gens, key=lambda r: r[0])
    nxt = next(stream, None); t_rec0 = nxt[0] if nxt else 0; t_wall0 = None; skipped = 0
    sent = {}; print('replaying', EP, 'outputs', OUTPUTS, 'skip_idle', SKIP_IDLE, flush=True)
    for event in node:
        if event['type'] == 'STOP': break
        if event['type'] != 'INPUT' or event['id'] != 'tick': continue
        now = time.monotonic()
        if t_wall0 is None: t_wall0 = now
        while nxt is not None and (SPEED == 0 or (nxt[0] - t_rec0 - skipped) / 1e9 <= (now - t_wall0) * SPEED):
            t, eid, data, md = nxt
            cut = next(((a, b) for a, b in idle if a <= t < b), None)
            if cut:  # jump over the idle span: shift the clock so the next active message is due now
                while nxt is not None and nxt[0] < cut[1]: nxt = next(stream, None)
                skipped += cut[1] - t; idle.remove(cut); continue
            meta = {'replay': True, 'recorded_t_ns': str(t)}
            if md: meta.update({k: v for k, v in md.items() if isinstance(v, (str, int, float, bool))})
            if isinstance(data, av.VideoFrame):
                bgr = data.to_ndarray(format='bgr24')
                if IMAGE_FORMAT == 'jpeg':
                    payload = cv2.imencode('.jpg', bgr)[1].reshape(-1); meta['encoding'] = 'jpeg'
                else: payload = bgr.reshape(-1); meta['encoding'] = 'bgr8'
                meta['width'], meta['height'] = bgr.shape[1], bgr.shape[0]
                node.send_output(eid, pa.array(payload, type=pa.uint8()), meta)
            else:
                node.send_output(eid, pa.array(np.frombuffer(data, np.uint8)), meta)
            sent[eid] = sent.get(eid, 0) + 1
            nxt = next(stream, None)
        if nxt is None:
            summary = {'episode': EP, 'sent': sent, 'wall_s': round(time.monotonic() - t_wall0, 2), 'idle_skipped_s': round(skipped / 1e9, 2)}
            print('replay done', summary, flush=True)
            time.sleep(1)  # inputs are separate streams: let the last data messages land before `end`
            node.send_output('end', pa.array(list(json.dumps(summary).encode()), type=pa.uint8()))
            break


if __name__ == '__main__': main()
