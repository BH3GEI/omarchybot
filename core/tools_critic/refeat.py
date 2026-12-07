"""Add the survey-consistency features (critic.view_features) to gen.py records made before they existed.

    $PY tools_critic/refeat.py tools_critic/out/v2_train [--hard 0.6]

Per record without 'v_views': the same fresh twin and survey as gen.py (deterministic: gen.py's ref_shift_m is 0 for
every candidate), the target re-bound, its view features merged into every candidate's features. The survey must
find the target at the stored centroid (checked, else the record is left as is and reported)."""
import sys,json,glob,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import gen as G

def main():
    ap=argparse.ArgumentParser();ap.add_argument('data');ap.add_argument('--hard',type=float,default=0.0);ap.add_argument('--task',default='valve_turn')
    a=ap.parse_args();from evalsuite import hard as HD;G.HARD=HD.parse(a.hard)
    import critic as C
    for f in sorted(glob.glob(f'{a.data}/{a.task}_*.json'),key=lambda x:int(x.rsplit('_',1)[1][:-5])):
        r=json.load(open(f))
        if not r.get('cands') or 'v_views' in r['cands'][0]['feat']:continue
        env,h,segs,planes,plan,ref=G.setup(a.task,r['seed'],r['error'])
        d=float(np.linalg.norm(np.subtract(ref['ctr'],r['ref_ctr']))) if ref is not None else None
        if d is None or d>1e-6:print(r['seed'],'survey differs',d,flush=True);G._close(env);continue
        vf=C.view_features(h,ref)
        for c in r['cands']:c['feat'].update(vf)
        G._close(env);Path(f).write_text(json.dumps(r,default=float));print(r['seed'],{k:round(v,3) for k,v in vf.items()},flush=True)
if __name__=='__main__':main()
