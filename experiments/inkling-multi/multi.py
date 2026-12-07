"""Multi-robot coordination demo (twin-ink2): one coordinator LLM session assigns subtasks to robots; every robot runs
its own LLM-path episode (its own planning session) in its own process. Robots report their OWN claim (never ground
truth); the coordinator decides the next round from those reports. Ground truth is only used to score the mission.

    python -m evalsuite.multi OUT_DIR --scenario two|three [--hard 0.6] [--rounds 3]
    python -m evalsuite.multi OUT_DIR --offline N           # coordinator-only test on N synthetic boards (no sim)

Limits (minimal demo): the twin has one robot per MuJoCo world, so each station is its own world (same seed = same
layout); robots never touch each other's objects. A retry re-runs the station's episode from its initial state.
Coordinator input is kept short (Inkling is small): the mission, one line per robot and per subtask, and only the
reports of the last round."""
import os,sys,json,time,argparse,subprocess,itertools,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'harness')]
import llm

SYSTEM="""You coordinate a few mobile robot arms. Each subtask is at one station. A robot can work only at the station
where it stands; sending it to another station costs travel time (given). One robot does one subtask at a time; robots
work in parallel. Minimise total time. A robot that reported failure may be retried once, or the subtask given to
another robot. Answer with ONE JSON object only:
{"assign": [{"robot": "<id>", "subtask": "<id>"}], "done": false, "why": "<one sentence>"}
Use "assign": [] and "done": true when every subtask is reported done or cannot be done."""

def board_text(robots,subtasks,reports,travel):
    L=['Robots:']+[f"- {r['id']}: at {r['at']}, {r['state']}" for r in robots]
    L+=['Subtasks:']+[f"- {s['id']}: {s['text']} at {s['at']}, {s['state']}" for s in subtasks]
    L+=[f'Travel between stations: {travel} s. A subtask takes about 300 s.']
    if reports:L+=['Last round reports:']+[f"- {p['robot']} on {p['subtask']}: {'done' if p['claim'] else 'FAILED'} ({p['note']})" for p in reports]
    return '\n'.join(L)

def ask(robots,subtasks,reports,travel):
    t=time.time();txt=llm.chat(board_text(robots,subtasks,reports,travel)+'\n\nReturn the JSON.',system=SYSTEM,max_tokens=4000)
    try:j=llm.json_from(txt)
    except ValueError:j={'assign':[],'done':True,'why':'unparseable: '+txt[:120]}
    return j,round(time.time()-t,1)

def valid(j,robots,subtasks):
    """assignments that name a free robot and an open subtask, each at most once"""
    R={r['id']:r for r in robots};S={s['id']:s for s in subtasks};used_r=set();used_s=set();ok=[]
    for a in j.get('assign') or []:
        r,s=str(a.get('robot')),str(a.get('subtask'))
        if r in R and s in S and r not in used_r and s not in used_s and S[s]['state']!='done':ok.append((r,s));used_r.add(r);used_s.add(s)
    return ok

SCEN={'two':dict(robots=[('R1','S1'),('R2','S2')],subtasks=[('V1','S1',1000),('V2','S2',1003)]),
      'three':dict(robots=[('R1','S1'),('R2','S2')],subtasks=[('V1','S1',1000),('V2','S2',1003),('V3','S2',1005)])}

def run_live(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);sc=SCEN[a.scenario]
    robots=[dict(id=i,at=st,state='free') for i,st in sc['robots']]
    subtasks=[dict(id=i,at=st,seed=sd,text='turn the valve lever up 90 deg',state='open',truth=None,tries=0) for i,st,sd in sc['subtasks']]
    hard=dict(level=a.hard,axes=None,fix={}) if a.hard>0 else None
    log=open(out/'mission.log','a');P=lambda *x:(print(*x,flush=True),print(*x,file=log,flush=True))
    reports=[];T0=time.time();coord=[];rows=[]
    for rnd in range(a.rounds):
        j,dt=ask(robots,subtasks,reports,a.travel);asg=valid(j,robots,subtasks);coord.append(dict(round=rnd,s=dt,raw=j,valid=asg))
        P(f'round {rnd}: coordinator {dt} s -> {asg} done={j.get("done")} | {j.get("why")}')
        if not asg:break
        procs=[]
        for r,s in asg:
            S=next(x for x in subtasks if x['id']==s);R=next(x for x in robots if x['id']==r)
            moved=R['at']!=S['at'];R['at']=S['at'];R['state']='busy';S['tries']+=1
            job=dict(task='valve_turn',path='llm',seed=S['seed'],split='heldout',error='random',hard=hard,out=str(out/'rows'/f'{rnd}-{r}-{s}.json'))
            lf=open(out/f'{rnd}-{r}-{s}.log','w')
            procs.append((r,s,moved,subprocess.Popen([sys.executable,'-m','evalsuite.worker',json.dumps(job)],cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONUNBUFFERED='1')),time.time()))
        reports=[]
        for r,s,moved,p,t in procs:
            p.wait();row=json.loads(Path(out/'rows'/f'{rnd}-{r}-{s}.json').read_text())
            S=next(x for x in subtasks if x['id']==s);R=next(x for x in robots if x['id']==r);R['state']='free'
            S['state']='done' if row['claim'] else f"failed {S['tries']}x";S['truth']=row['ok']
            note=(row.get('evidence') or [''])[-1] or row.get('failure') or '';reports.append(dict(robot=r,subtask=s,claim=row['claim'],note=str(note)[:80]))
            rows.append(dict(round=rnd,robot=r,subtask=s,seed=S['seed'],moved=moved,ok=row['ok'],claim=row['claim'],failure=row.get('failure'),wall_s=row['wall_s'],
                             llm_in=row.get('llm_in',0),llm_out=row.get('llm_out',0),llm_call_s=row.get('llm_call_s'),travel_s=a.travel if moved else 0))
            P(f'  {r} {s} seed {S["seed"]}: claim {row["claim"]} truth {row["ok"]} {row.get("failure") or ""} wall {row["wall_s"]} s llm {row.get("llm_call_s")}')
        if all(x['state']=='done' for x in subtasks):
            j,dt=ask(robots,subtasks,reports,a.travel);coord.append(dict(round=rnd+1,s=dt,raw=j,valid=valid(j,robots,subtasks)));P(f'final check {dt} s: done={j.get("done")}');break
    res=dict(scenario=a.scenario,mission_ok=all(x['truth'] for x in subtasks),claimed=all(x['state']=='done' for x in subtasks),
             wall_s=round(time.time()-T0,1),coord=coord,episodes=rows,subtasks=[{k:x[k] for k in ('id','seed','state','truth','tries')} for x in subtasks],stats=llm.STATS|{'log':None})
    (out/'mission.json').write_text(json.dumps(res,indent=1,default=str));P('mission',res['mission_ok'],'claimed',res['claimed'],'wall',res['wall_s'])

# --------------------------------------------------------------------------------------------- offline (no sim)
def best_makespan(robots,subtasks,travel,work=300):
    """brute force: every map subtask->robot; each robot does its subtasks in sequence, travel when station changes"""
    best=None
    for m in itertools.product(range(len(robots)),repeat=len(subtasks)):
        t=0
        for i,r in enumerate(robots):
            mine=[s for s,k in zip(subtasks,m) if k==i];at=r['at'];tt=0
            for s in sorted(mine,key=lambda s:s['at']!=at):tt+=(travel if s['at']!=at else 0)+work;at=s['at']
            t=max(t,tt)
        best=t if best is None else min(best,t)
    return best
def makespan_of(plan_rounds,robots,subtasks,travel,work=300):
    at={r['id']:r['at'] for r in robots};busy={r['id']:0 for r in robots};S={s['id']:s for s in subtasks};done=set()
    for asg in plan_rounds:
        for r,s in asg:
            if s in done:continue
            busy[r]+=(travel if S[s]['at']!=at[r] else 0)+work;at[r]=S[s]['at'];done.add(s)
    return max(busy.values()) if len(done)==len(subtasks) else None
def run_offline(a):
    rng=random.Random(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);fo=open(out/'offline.jsonl','a')
    for k in range(a.offline):
        nr=rng.choice([2,3,4]);ns=rng.choice([2,3,4,5]);st=[f'S{i+1}' for i in range(rng.choice([2,3]))];travel=rng.choice([30,120,600])
        robots=[dict(id=f'R{i+1}',at=rng.choice(st),state='free') for i in range(nr)]
        subtasks=[dict(id=f'T{i+1}',at=rng.choice(st),text='turn a valve lever',state='open') for i in range(ns)]
        at0={r['id']:r['at'] for r in robots};opt=best_makespan(robots,subtasks,travel);rounds=[];t=time.time();calls=[];bad=0;raws=[]
        for rnd in range(ns+1):   # simulated execution: everything assigned succeeds
            j,dt=ask(robots,subtasks,[],travel);calls.append(dt);raws.append(j);asg=valid(j,robots,subtasks);bad+=len(j.get('assign') or [])-len(asg)
            if not asg:break
            rounds.append(asg)
            for r,s in asg:next(x for x in subtasks if x['id']==s)['state']='done';next(x for x in robots if x['id']==r)['at']=next(x for x in subtasks if x['id']==s)['at']
            if all(x['state']=='done' for x in subtasks):break
        for s in subtasks:s['state']='open'
        ms=makespan_of(rounds,[dict(id=i,at=x) for i,x in at0.items()],subtasks,travel) if rounds else None
        rec=dict(k=k,robots=nr,subtasks=ns,stations=len(st),travel=travel,opt=opt,got=ms,complete=ms is not None,invalid=bad,calls=calls,raw=raws,wall=round(time.time()-t,1))
        fo.write(json.dumps(rec)+'\n');fo.flush();print(rec,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('--scenario',default='two');ap.add_argument('--hard',type=float,default=0.6)
    ap.add_argument('--rounds',type=int,default=3);ap.add_argument('--travel',type=int,default=120);ap.add_argument('--offline',type=int,default=0);ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args();run_offline(a) if a.offline else run_live(a)
