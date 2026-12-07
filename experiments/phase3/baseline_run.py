"""Baseline = the existing harness (harness/run.py, unchanged code imported read-only), run on the phase-3 eval seeds.

Copy of harness/run.py restricted to the valve task, with three changes that do not touch the harness itself:
  * outputs go to phase3/out/baseline/ (not harness/out/runs)
  * --llm stub: agent.plan is replaced by a stub that raises. The harness counts the call it WANTED to make
    (rec['llm_calls'] += 1 on a failed call) and falls back to its no-LLM path (re-bind the same target, next variant).
    Used for the large eval so no LLM calls are spent; the skill memory comes from one real bootstrap episode.
  * truth success is recorded at both 70 deg (run.py's test) and 72 deg (= 80 % of 90, the phase-3 criterion).

  sim/.venv/bin/python phase3/baseline_run.py --seeds 0 --llm real --fresh-memory --tag bootstrap   # 1 real LLM call
  sim/.venv/bin/python phase3/baseline_run.py --seeds 8-47 --llm stub --tag eval                    # memory path"""
import sys,os,json,time,argparse,warnings
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'harness')];warnings.filterwarnings('ignore')
import numpy as np

TEXT='Turn the orange valve lever up by 90 degrees.'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',default='8');ap.add_argument('--error',default='random')
    ap.add_argument('--llm',choices=['real','stub'],default='stub');ap.add_argument('--fresh-memory',action='store_true')
    ap.add_argument('--memory',default=str(HERE/'out'/'baseline'/'memory.json'));ap.add_argument('--particles',type=int,default=3)
    ap.add_argument('--llm-budget',type=int,default=3);ap.add_argument('--tag',default='');ap.add_argument('--workers',type=int,default=7)
    a=ap.parse_args()
    from env import SimEnv
    import worldmodel as wmm
    import agent as agent_mod
    from router import Harness,Memory,VariantStats
    if a.llm=='stub':
        def stub(*x,**k):raise RuntimeError('LLM disabled for this eval (stub): counted as a requested call')
        agent_mod.plan=stub
    lo,_,hi=a.seeds.partition('-');seeds=range(int(lo),int(hi or lo)+1)
    Path(a.memory).parent.mkdir(parents=True,exist_ok=True)
    sp=Path(a.memory).with_name('variants.json')
    if a.fresh_memory:
        for p in (Path(a.memory),sp):
            if p.exists():p.unlink()
    # the experience prior is NOT updated during the eval (each eval episode sees the same memory + prior)
    stats=VariantStats(sp)
    if not a.fresh_memory:stats.add=lambda *x,**k:None   # read-only experience prior from the bootstrap
    mem=Memory(a.memory);wm=wmm.WorldModel(particles=a.particles,workers=a.workers)
    out=HERE/'out'/'baseline';fn=out/f"{time.strftime('%Y%m%d-%H%M%S')}{'-'+a.tag if a.tag else ''}.jsonl"
    for seed in seeds:
        print(f'=== valve seed {seed} error {a.error} llm {a.llm}',flush=True)
        env=SimEnv('valve',seed,a.error)
        if not a.fresh_memory:mem=Memory(a.memory)   # reload: the eval must not learn across episodes
        h=Harness(env,wm,mem if a.fresh_memory else _ReadOnly(mem),log=lambda *x:print(*x,flush=True),llm_budget=a.llm_budget,use_wm=True,stats=stats)
        try:rec=h.episode(TEXT)
        except Exception as e:
            import traceback;traceback.print_exc();rec={'task':TEXT,'ok':False,'crash':repr(e)[:300],'path':[]}
        deg=float(env.truth().get('valve_deg',0))
        rec.update(task_id='valve',seed=seed,error=a.error,llm_mode=a.llm,truth_deg=deg,truth_ok=deg>=72,truth_ok70=deg>=70)
        rec['selfcheck_agree']=bool(rec.get('ok'))==rec['truth_ok']
        from PIL import Image
        Image.fromarray(env.view()).save(out/f'{fn.stem}-{seed}.jpg')
        env.tw.render.close();env.tw.render=None
        open(fn,'a').write(json.dumps(rec,default=float)+'\n')
        print(f"RESULT seed {seed}: truth {deg:.1f} deg ok72={rec['truth_ok']} | robot says {rec.get('ok')} | path {'>'.join(rec['path'])} | "
              f"LLM {rec.get('llm_calls',0)} | WM {rec.get('wm_rollouts',0)} rollouts | sim {rec.get('sim_s')} s | wall {rec.get('wall_s')} s",flush=True)
    wm.close();print('summary',fn)

class _ReadOnly:
    """skill memory that is read but never written during the eval"""
    def __init__(s,m):s.m=m
    def get(s,*a):return s.m.get(*a)
    def put(s,*a):pass

if __name__=='__main__':main()
