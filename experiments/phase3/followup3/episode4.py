"""Follow-up 3 episode: followup2/episode3.run_episode unchanged, with Skills3 (skills3.py) in place of Skills2.
Extra keywords: tilt_max (float|None), retract (bool), fast_range (bool). Everything else as episode3 (config D)."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE.parent/'followup2'),str(HERE.parent),str(HERE.parent/'followup')]
import episode3 as E3
from skills3 import Skills3

def run_episode(net,seed,error="random",tilt_max=None,retract=False,fast_range=False,regrasp_far_mm=0.0,**kw):
    cls=type('Skills3x',(Skills3,),dict(tilt_max=tilt_max,retract=retract,fast_range=fast_range,regrasp_far_mm=regrasp_far_mm))
    old=E3.Skills2;E3.Skills2=cls
    try:
        rec=E3.run_episode(net,seed,error,**kw)
    finally:E3.Skills2=old
    rec["fu3"]=dict(tilt_max=tilt_max,retract=retract,fast_range=fast_range,regrasp_far_mm=regrasp_far_mm)
    return rec
