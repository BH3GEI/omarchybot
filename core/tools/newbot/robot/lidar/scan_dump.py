"""scan_dump.py: dora node. Saves N LaserScan messages (default 20) to $OUT (json lines) and exits. Read-only sensor tap."""
import json, os, sys
from dora import Node
N = int(os.environ.get('N', '20')); OUT = os.environ.get('OUT', '/tmp/scan_dump.jsonl')
node = Node(); n = 0
with open(OUT, 'w') as f:
    for ev in node:
        if ev['type'] != 'INPUT': continue
        v = ev['value'].to_pylist()
        t = v[0] if len(v) == 1 and isinstance(v[0], str) else bytes(v).decode()
        s = json.loads(t); f.write(json.dumps({k: s[k] for k in ('angle_min', 'angle_max', 'angle_increment', 'ranges', 'intensities', 'range_min', 'range_max')}) + '\n'); n += 1
        if n >= N: break
print('saved', n, OUT); sys.exit(0)
