"""Evaluate the harness on the twin. Ground truth (sim/truth) is read ONLY here, after each episode.

    sim/.venv/bin/python harness/run.py --tasks valve,duck --seeds 0-4 --error random [--no-wm] [--fresh-memory]
Writes harness/out/runs/<stamp>.jsonl and prints a table. Episodes share the skill memory in order, so the first
episode of a task goes through the agent and later ones can take the memory path."""
import sys,os,json,time,argparse,math,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));warnings.filterwarnings('ignore')
import numpy as np
import taskdef

TASKS={
 'valve':('valve','Turn the orange valve lever up by 90 degrees.',lambda t0,t:(t.get('valve_deg',0)>=taskdef.ROTATE_MIN_DEG,{'valve_deg':t.get('valve_deg')})),
 'duck': ('tabletop','Pick up the purple rubber duck and lift it.',lambda t0,t:_lifted(t0,t,'duck')),
 'screwdriver':('tabletop','Pick up the screwdriver.',lambda t0,t:_lifted(t0,t,'handTool_screwdriver_slotted_55mm_a01')),
 'can_push':('tabletop','Push the tomato soup can 5 cm to the left.',lambda t0,t:_moved(t0,t,'food_can_tomatoSoup_a01',[0,1])),
}
def _lifted(t0,t,b):
    dz=(t['bodies'][b]['world'][2]-t0['bodies'][b]['world'][2])*100
    return dz>=3 and b in t['contacts_gripper'],{'dz_cm':round(dz,1),'held':b in t['contacts_gripper']}
def _moved(t0,t,b,d):
    v=np.subtract(t['bodies'][b]['world'][:2],t0['bodies'][b]['world'][:2])*100;along=float(v@np.asarray(d))
    return along>=3,{'along_cm':round(along,1)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',default='valve');ap.add_argument('--seeds',default='0')
    ap.add_argument('--error',default='random');ap.add_argument('--no-wm',action='store_true');ap.add_argument('--fresh-memory',action='store_true')
    ap.add_argument('--memory',default=str(Path(__file__).parent/'out'/'memory.json'));ap.add_argument('--particles',type=int,default=3)
    ap.add_argument('--llm-budget',type=int,default=3);ap.add_argument('--prior',default='',help='task_id=calib.jsonl[,...]: seed the variant experience prior');ap.add_argument('--tag',default='')
    a=ap.parse_args()
    from env import SimEnv
    import worldmodel as wmm
    from router import Harness,Memory
    from llm import STATS
    lo,_,hi=a.seeds.partition('-');seeds=range(int(lo),int(hi or lo)+1)
    if a.fresh_memory and Path(a.memory).exists():Path(a.memory).unlink()
    from router import VariantStats
    sp=Path(a.memory).with_name('variants.json')
    if a.fresh_memory and sp.exists():sp.unlink()
    stats=VariantStats(sp)
    for kv in filter(None,a.prior.split(',')):
        t,f=kv.split('=');stats.seed(TASKS[t][1],f)
    mem=Memory(a.memory);wm=None if a.no_wm else wmm.WorldModel(particles=a.particles)
    out=Path(__file__).parent/'out'/'runs';out.mkdir(parents=True,exist_ok=True)
    fn=out/f"{time.strftime('%Y%m%d-%H%M%S')}{'-'+a.tag if a.tag else ''}.jsonl";rows=[]
    for task in a.tasks.split(','):
        scene,text,check=TASKS[task]
        for seed in seeds:
            print(f'=== {task} seed {seed} error {a.error}',flush=True)
            import llm;llm.TAPE_SCOPE=f'{task}-{seed}'
            env=SimEnv(scene,seed,a.error);t0=env.truth()
            h=Harness(env,wm,mem,log=lambda *x:print(*x,flush=True),llm_budget=a.llm_budget,use_wm=not a.no_wm,stats=stats,task_id='valve_turn' if task=='valve' else task)
            try:rec=h.episode(text)
            except Exception as e:
                import traceback;traceback.print_exc();rec={'task':text,'ok':False,'crash':repr(e)[:300],'path':[]}
            ok,info=check(t0,env.truth())
            rec.update(task_id=task,seed=seed,error=a.error,truth_ok=bool(ok),truth=info,wm=not a.no_wm)
            from PIL import Image
            Image.fromarray(env.view()).save(out/f'{fn.stem}-{task}-{seed}.jpg')
            env.tw.render.close();env.tw.render=None
            rows.append(rec);open(fn,'a').write(json.dumps(rec,default=float)+'\n')
            print(f"RESULT {task} seed {seed}: truth {'OK' if ok else 'FAIL'} {info} | robot says {rec.get('ok')} | path {'>'.join(rec['path'])} | "
                  f"LLM {rec.get('llm_calls',0)} calls {rec.get('llm_s',0)} s | WM {rec.get('wm_rollouts',0)} rollouts {rec.get('wm_s',0)} s | sim {rec.get('sim_s')} s | wall {rec.get('wall_s')} s",flush=True)
    if wm:wm.close()
    print('\nsummary',fn)
    for task in a.tasks.split(','):
        r=[x for x in rows if x['task_id']==task];n=len(r)
        print(f"  {task:12s} truth success {sum(x['truth_ok'] for x in r)}/{n}, robot-claimed {sum(bool(x.get('ok')) for x in r)}/{n}, false claims {sum(bool(x.get('ok')) and not x['truth_ok'] for x in r)}, "
              f"LLM calls {sum(x.get('llm_calls',0) for x in r)}, memory-path {sum('memory' in x['path'] for x in r)}")
if __name__=='__main__':main()
