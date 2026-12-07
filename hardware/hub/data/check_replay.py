"""Sink for the replay demo: consumes replayed dora-control topics the way gateway.py does and verifies them
against the recording on disk. Writes replay_check.json (cwd) when replay.py sends `end`.
Checks: per-topic counts vs recording; state/command payloads byte-identical (blake2b digest over the stream, in
order) and parseable like gateway.py; JPEG frames decode to the recorded size; inter-arrival timing
error vs the recorded timeline (|replayed gap - recorded gap|), median and p95.
"""
import csv, glob, hashlib, json, os, time
import cv2, numpy as np, pyarrow.parquet as pq
from dora import Node


def main():
    node = Node(); h = {}; n = {}; prev = {}; err = []; shapes = set(); bad_json = 0; t0 = None; skip_idle = None
    for event in node:
        if event['type'] == 'STOP': break
        if event['type'] != 'INPUT': continue
        eid = event['id']; now = time.monotonic_ns(); t0 = t0 or now
        if eid == 'end':
            info = json.loads(event['value'].to_numpy().tobytes()); break
        b = event['value'].to_numpy().tobytes(); md = event.get('metadata') or {}
        n[eid] = n.get(eid, 0) + 1
        rt = int(md['recorded_t_ns'])
        if eid in prev: err.append(abs((now - prev[eid][0]) - (rt - prev[eid][1])) / 1e6)
        prev[eid] = (now, rt)
        if eid == 'image':
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); shapes.add(None if im is None else im.shape)
        else:
            h.setdefault(eid, hashlib.blake2b()).update(b)
            try: json.loads(b)
            except Exception: bad_json += 1
    ep = info['episode']; expect = {}; hx = {}
    for seg in sorted(glob.glob(os.path.join(ep, 'seg_*'))):
        for p in glob.glob(os.path.join(seg, '*.parquet')):
            k = os.path.basename(p)[:-8]; t = pq.read_table(p)
            expect[k] = expect.get(k, 0) + t.num_rows
            for d in t.column('data').to_pylist(): hx.setdefault(k, hashlib.blake2b()).update(d)
        for p in glob.glob(os.path.join(seg, '*.frames.csv')):
            k = os.path.basename(p)[:-11]; expect[k] = expect.get(k, 0) + sum(1 for _ in csv.reader(open(p))) - 1
    err.sort()
    res = {'episode': ep, 'replay': info, 'received': n, 'recorded': expect,
           'byte_identical': {k: h[k].hexdigest() == hx[k].hexdigest() for k in h if k in hx},
           'json_parse_failures': bad_json, 'image_shapes': [list(s) if s else None for s in shapes],
           'timing_err_ms': {'median': err[len(err) // 2] if err else None, 'p95': err[int(len(err) * .95)] if err else None, 'n': len(err)}}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open('replay_check.json', 'w'), indent=1)


if __name__ == '__main__': main()
