"""Build the baseline's skill memory WITHOUT an LLM call (the relay returned 403 on 2026-11-06).

The memory entry is what harness/router.Memory.put stores after a successful agent episode: the agent's plan, the
target segment's descriptor and the winning variant. The plan and variant are copied from the LLM's own answer in
harness/out/eval7.log (seed 8: target = the orange lever part, hinge far_end, direction up, grasp auto, turn 90,
release, retreat; winning variant oblique, base 0). The descriptor is taken from a survey on seed 0 (not an eval
seed): the orange lever-sized segment, i.e. the segment that plan named.
    sim/.venv/bin/python phase3/baseline_memory.py"""
import sys,json,warnings
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parent/'harness')];warnings.filterwarnings('ignore')
from env import SimEnv
from router import Harness,Memory
TEXT='Turn the orange valve lever up by 90 degrees.'
PLAN={"target":"?","object":{"motion":"hinge","pivot":"far_end","direction":"up"},
      "steps":[{"op":"grasp","approach":"auto"},{"op":"turn","deg":90},{"op":"release"},{"op":"retreat"}],
      "success":{"kind":"rotated","min_deg":60},
      "why":"Grasp the free near end of the orange lever and rotate it upward about its far attached end (eval7.log, seed 8)."}
env=SimEnv('valve',0,'random');h=Harness(env,None,None,use_wm=False)
views,segs,planes=h.survey()
import perception as pc;print(pc.describe(segs))
# the LLM's choice in eval7 ('the orange lever'): the orange(-family) segment of lever size
lever=max((g for g in segs if g['color'].startswith('orange') and 4<=g['ext_cm'][0]<=9),key=lambda g:g['n'])
print('lever segment',lever['id'],lever['color'],lever['kind'],lever['ext_cm'],lever['top_cm'])
out=HERE/'out'/'baseline';out.mkdir(parents=True,exist_ok=True)
for p in (out/'memory.json',out/'variants.json'):
    if p.exists():p.unlink()
m=Memory(out/'memory.json');m.put(TEXT,dict(PLAN,target=lever['id']),lever,{'approach':'oblique','offset':0.0,'base_dx':0.0})
print(open(out/'memory.json').read())
