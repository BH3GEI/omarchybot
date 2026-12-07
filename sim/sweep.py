"""sweep.py HOME VAR=v1,v2,.. [N]: interleave variants on the twin, one per attempt (same scene, same hour).
VAR is a control file in HOME/dora-loop (e.g. DESC=0.030,0.035,0.040). After every 'episode' line in grasp.log the next
variant is written to that file and VERSION=<var><value> (dora_grasp.py tags the next episode with it). Stops after N
episodes (default 30) by writing STOP_GRASP."""
import sys, json, time, itertools
from pathlib import Path
home = Path(sys.argv[1]) / 'dora-loop'; var, vals = sys.argv[2].split('='); vals = vals.split(','); N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
cyc = itertools.cycle(vals)
def put(v): (home / var).write_text(v); (home / 'VERSION').write_text(f'{var.lower()}{v}')
put(next(cyc)); log = home / 'grasp.log'; seen = 0
while not log.exists(): time.sleep(1)
with open(log) as f:
    f.seek(0, 2)
    while seen < N:
        l = f.readline()
        if not l: time.sleep(0.5); continue
        if '"episode"' in l:
            seen += 1; e = json.loads(l); print(seen, e.get('outcome'), e.get('failure'), (home / 'VERSION').read_text(), flush=True); put(next(cyc))
(home / 'STOP_GRASP').write_text('sweep done')
