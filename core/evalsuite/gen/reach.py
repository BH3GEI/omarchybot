"""workspace probe: which grasp-point (x, z) are IK-reachable for each tool pitch (y=0). Design aid for placing generated tasks."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ['SUITE_GEN']='1';os.environ.setdefault('AISLE_SRC',str(ROOT.parent/'third_party'/'aisle'/'src'))
sys.path[:0]=[str(ROOT),str(ROOT/'harness'),str(ROOT.parent/'sim')]
import numpy as np
from evalsuite.gen.checks import make_env
from router import Harness
from skills import APPROACH
env=make_env('cup_push',0,0,limits=False);h=Harness(env,None,None,log=lambda *a:None,llm_budget=0,use_wm=False);mo=h.sk.mo;raw=env.raw()
ys=[float(v) for v in sys.argv[1].split(',')] if len(sys.argv)>1 else [0.0]
for y in ys:
  for name,pitch in APPROACH.items():
    print(f'y={y} {name} pitch {pitch}')
    for z in (-0.21,-0.19,-0.15,-0.10,-0.065,-0.03):
        row=''
        for x in np.arange(0.14,0.46,0.02):
            try:mo.solve(np.array([x,y,z]),pitch,raw=raw);row+='#'
            except ValueError:row+='.'
        print(f'  z {z:+.3f} x0.14..0.44 {row}')
