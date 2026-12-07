"""Measurement sink: per-input rate and age (now - t_cap) + snapshots, for checking the flow on B.
Wire any of: image (rgb8), depth (uint16), bbox (dora-yolo), objects (JSON string). Every PERIOD s it prints one JSON
line {input: {hz, age_ms_med, age_ms_p90}} and writes the newest frame/depth/objects to SNAP_DIR (default ~/hub-vision/snap).
"""
import os, time, json, collections
import numpy as np
from dora import Node

PERIOD = float(os.environ.get('PERIOD', '5'))
SNAP = os.path.expanduser(os.environ.get('SNAP_DIR', '~/hub-vision/snap'))
os.makedirs(SNAP, exist_ok=True)
node = Node()
stat = collections.defaultdict(list)
last, t_rep = {}, time.time()
for ev in node:
    if ev['type'] == 'STOP':
        break
    if ev['type'] != 'INPUT':
        continue
    now = time.time(); m = ev['metadata']; eid = ev['id']
    age = None
    if eid == 'objects':
        o = json.loads(ev['value'][0].as_py()); age = now - o['t']; last[eid] = o
    elif 't_cap' in m:
        age = now - m['t_cap']
    stat[eid].append((now, age))
    if eid in ('image', 'depth'):
        last[eid] = (ev['value'], m)
    if now - t_rep >= PERIOD:
        rep = {}
        for k, v in stat.items():
            ages = [a * 1000 for _, a in v if a is not None]
            rep[k] = dict(hz=round(len(v) / (now - t_rep), 1))
            if ages:
                rep[k].update(age_ms_med=int(np.median(ages)), age_ms_p90=int(np.percentile(ages, 90)))
        print('STATS', json.dumps(rep), flush=True)
        if 'image' in last:
            import cv2
            v, mm = last['image']; im = v.to_numpy().reshape(mm['height'], mm['width'], 3)
            cv2.imwrite(f'{SNAP}/color.jpg', im[..., ::-1])
        if 'depth' in last:
            v, mm = last['depth']; np.save(f'{SNAP}/depth_mm.npy', v.to_numpy().reshape(mm['height'], mm['width']))
            json.dump({k: mm[k] for k in ('fx', 'fy', 'cx', 'cy', 'width', 'height') if k in mm}, open(f'{SNAP}/K.json', 'w'))
        if 'objects' in last:
            json.dump(last['objects'], open(f'{SNAP}/objects.json', 'w'))
        stat.clear(); t_rep = now
