#!/usr/bin/env python3
"""One-command evaluation of the Dora harness on the twin.

  suite.py run     [--tasks T,..] [--paths P,..] [--split heldout|train] [--n N] [--agent-n 8] [--jobs 6] [--tag X] [--rev COMMIT]
                   [--hard LEVEL [--axes a,b] [--hard-set axis=u]]   suite v2 difficulty for valve_turn (evalsuite/hard.py)
  suite.py table   RUN                     print the table of a run (directory or results.json)
  suite.py compare A B                     two runs (dirs / results.json): per cell success rates, paired test, other metrics
  suite.py compare --revs REV_A REV_B [run options]   run the suite on both commits with the same seeds, then compare
  suite.py retrain [--tasks T,..] [--paths P,..] [--before RUN]   re-teach libraries on train seeds, run before/after (same held-out seeds), compare
  suite.py teach   TASK [--seed S]        make the plan / descriptor library plans/<task>.json (one LLM run on a train seed)
  suite.py tasks                           the task definitions

Tasks: valve_turn pick_place find_avoid (harness paths: memory wm retry llm [full]) and handle_grasp (newbot stack, one native path).
Seeds: train 0-199, held-out 1000-1199, never overlapping. Everything runs with --error random (random joint-zero calibration
error per seed). Ground truth is read only to score. Results: <run>/rows.jsonl (one row per episode) and <run>/results.json.
LLM: if the relay (frp.example.com) is down, llm.py falls back to direct Kimi by itself; or force it:
  export DORA_LLM_PROVIDER=mine DORA_LLM_MODEL=kimi-for-coding-highspeed   (key is read from ~/.pi at run time, never stored in the repo)
At most 6 processes at a time (an episode with a world model counts 2, the newbot stack 2); at most 2 LLM episodes at once."""
import os,sys,json,math,time,argparse,subprocess,shutil,signal,platform
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
os.environ.setdefault('AISLE_SRC',str(HERE.parent/'third_party'/'aisle'/'src'))
PY=os.environ.get('SUITE_PY',sys.executable)
from evalsuite import tasks as T,paths as P

# ------------------------------------------------------------------------------------------------ statistics
def wilson(k,n,z=1.96):
    if n==0:return (float('nan'),float('nan'))
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return (max(0.0,c-h),min(1.0,c+h))
def binom_cdf(k,n,p=0.5):return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
def mcnemar_exact(b,c):
    """two-sided exact test on discordant pairs: b = A ok & B fail, c = A fail & B ok"""
    n=b+c
    return 1.0 if n==0 else min(1.0,2*binom_cdf(min(b,c),n))
def fisher_two_sided(a_s,a_n,b_s,b_n):
    N,K,n=a_n+b_n,a_s+b_s,a_n;tot=math.comb(N,n)
    pm=lambda k:math.comb(K,k)*math.comb(N-K,n-k)/tot;p0=pm(a_s)
    return min(1.0,sum(pm(k) for k in range(max(0,n-(N-K)),min(K,n)+1) if pm(k)<=p0*(1+1e-9)))
def diff_ci(a_s,a_n,b_s,b_n,z=1.96):
    """Newcombe's hybrid score interval for p_a - p_b"""
    l1,u1=wilson(a_s,a_n);l2,u2=wilson(b_s,b_n);p1,p2=a_s/a_n,b_s/b_n
    return (p1-p2-math.sqrt((p1-l1)**2+(u2-p2)**2),p1-p2+math.sqrt((u1-p1)**2+(p2-l2)**2))

# ------------------------------------------------------------------------------------------------ jobs
def valid_paths(task,paths):
    if T.TASKS[task]['kind']=='newbot':return ['native']
    return [p for p in paths if p!='native']
def seeds_for(split,n):
    base=T.HELDOUT if split=='heldout' else T.TRAIN;return list(base)[:n]
def weight(task,path):
    k=T.TASKS[task]['kind']
    if k=='newbot':return 2
    if k=='harness' and P.PATHS[path]['wm']:return 2
    return 1
def timeout_s(task,path=None):   # DORA_EPISODE_TIMEOUT: wall s per episode (a local CPU LLM takes ~17 min per plan)
    return float(os.environ.get('DORA_EPISODE_TIMEOUT') or (700 if T.TASKS[task]['kind']=='newbot' else 3600 if path=='react' or str(path).startswith('codepol') else 1500))

def make_jobs(a):
    cells=[]
    for task in a.tasks:
        for path in valid_paths(task,a.paths):
            n=min(a.n,a.agent_n) if path=='llm' else a.n
            cells.append((task,path,seeds_for(a.split,n)))
    jobs=[]
    for i in range(max(len(s) for _,_,s in cells) if cells else 0):   # round-robin: every cell gets seeds early
        for task,path,seeds in cells:
            if i<len(seeds):
                j=dict(task=task,path=path,seed=seeds[i],split=a.split,error=a.error)
                if hard_spec(a) and (task=='valve_turn' or T.TASKS[task].get('gen')):j['hard']=hard_spec(a)
                jobs.append(j)
    return jobs
def key(j):return (j['task'],j['path'],j['split'],j['seed'])
def hard_spec(a):
    """suite v2 difficulty (evalsuite/hard.py) from --hard/--axes/--hard-set; None = v1 (level 0)"""
    lv=float(getattr(a,'hard',0) or 0)
    if lv<=0:return None
    ax=[x for x in (getattr(a,'axes','') or '').split(',') if x] or None
    fix=dict(kv.split('=') for kv in (getattr(a,'hard_set','') or '').split(',') if kv)
    from evalsuite import hard;hard.parse(lv,ax,fix)   # validate names here, not in 100 workers
    return dict(level=lv,axes=ax,fix=fix)

def run(a):
    root=HERE;cleanup=None
    if a.rev:root,cleanup=checkout(a.rev)
    stamp=time.strftime('%Y%m%d-%H%M%S');out=Path(a.out) if a.out else HERE/'evalsuite'/'out'/f'{stamp}{"-"+a.tag if a.tag else ""}'
    out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
    rows_f=out/'rows.jsonl';done={}
    if rows_f.exists():
        for l in rows_f.read_text().splitlines():
            r=json.loads(l)
            if r.get('failure') in('llm_error',) and a.retry_infra:continue
            done[key(r)]=r
    jobs=[j for j in make_jobs(a) if key(j) not in done]
    for j in jobs:
        if T.TASKS[j['task']]['kind']!='newbot' and P.PATHS[j['path']]['library'] and not (root/'plans'/f"{j['task']}.json").exists():
            sys.exit(f"no plan library for {j['task']} (path {j['path']}): run  suite.py teach {j['task']}")
    meta=dict(args=vars(a),git=git_info(root),host=platform.node(),python=sys.version.split()[0],t0=time.time(),
              seeds={'train':[T.TRAIN.start,T.TRAIN.stop],'heldout':[T.HELDOUT.start,T.HELDOUT.stop]},path_defs=P.PATHS)
    (out/'meta.json').write_text(json.dumps(meta,indent=1,default=str))
    print(f'{len(jobs)} episodes to run ({len(done)} done) -> {out}',flush=True)
    running=[];queue=list(jobs);free=a.jobs;nport=0;llm_run=0
    def start(j):
        nonlocal nport
        name=f"{j['task']}-{j['path']}-{j['split']}-{j['seed']}";j=dict(j,out=str(out/'rows'/f'{name}.json'),port=8900+(os.getpid()%50)*20+nport%20);nport+=1
        (out/'rows').mkdir(exist_ok=True);lf=open(out/'logs'/f'{name}.log','w')
        pr=subprocess.Popen([PY,'-m','evalsuite.worker',json.dumps(j)],cwd=root,stdout=lf,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONUNBUFFERED='1'))
        return dict(job=j,pr=pr,t=time.time(),w=min(weight(j['task'],j['path']),a.jobs),llm=j['path'] in P.PATHS and P.PATHS[j['path']]['llm']>0 and T.TASKS[j['task']]['kind']!='newbot')
    nrows=0
    try:
        while queue or running:
            for r in list(running):
                code=r['pr'].poll();j=r['job'];lim=timeout_s(j['task'],j['path'])
                if code is None and time.time()-r['t']>lim:
                    os.killpg(r['pr'].pid,signal.SIGKILL);code='timeout'
                if code is None:continue
                running.remove(r);free+=r['w'];llm_run-=r['llm']
                try:row=json.loads(Path(j['out']).read_text())
                except Exception:
                    row=dict(task=j['task'],path=j['path'],seed=j['seed'],split=j['split'],error=j['error'],ok=False,claim=False,info={},route=[],n_attempts=0,llm_calls=0,llm_ok=0,llm_s=0,wm_rollouts=0,wm_s=0,sim_s=None,wall_s=round(time.time()-r['t'],1),limit=None,cmds=None,errs=[],evidence=[],
                             failure='timeout' if code=='timeout' else 'crash',crash=f'worker exit {code}')
                row['rev']=meta['git']['rev'];open(rows_f,'a').write(json.dumps(row,default=float)+'\n');done[key(row)]=row;nrows+=1
                print(f"[{nrows}/{len(jobs)}] {row['task']:12s} {row['path']:6s} {row['split']} seed {row['seed']:<5d} {'OK  ' if row['ok'] else 'FAIL'} {row.get('failure') or '':18s} llm {row['llm_ok']} wall {row['wall_s']}s",flush=True)
            for j in list(queue):
                w=min(weight(j['task'],j['path']),a.jobs);isllm=P.PATHS.get(j['path'],{}).get('llm',0)>0 and T.TASKS[j['task']]['kind']!='newbot'
                if w<=free and not (isllm and llm_run>=2):
                    queue.remove(j);r=start(j);running.append(r);free-=w;llm_run+=r['llm']
                if free<=0:break
            time.sleep(1.0)
    except KeyboardInterrupt:
        for r in running:os.killpg(r['pr'].pid,signal.SIGKILL)
        print('interrupted; rows so far are in',rows_f)
    finally:
        if cleanup:cleanup()
    res=summarize([json.loads(l) for l in rows_f.read_text().splitlines()],meta);(out/'results.json').write_text(json.dumps(res,indent=1,default=float))
    print(format_table(res));print('results:',out/'results.json');return out

def git_info(root):
    def g(*c):
        try:return subprocess.run(['git',*c],cwd=root,capture_output=True,text=True,timeout=20).stdout.strip()
        except Exception:return ''
    return dict(rev=g('rev-parse','--short','HEAD'),branch=g('rev-parse','--abbrev-ref','HEAD'),dirty=bool(g('status','--porcelain','--untracked-files=no')),subject=g('log','-1','--format=%s'))

def checkout(rev):
    """evaluate the code at REV: a detached worktree with the current evalsuite/ + plans/ copied in"""
    sha=subprocess.run(['git','rev-parse','--short',rev],cwd=HERE,capture_output=True,text=True,check=True).stdout.strip()
    top=HERE.parent;wtop=top.parent/f'suite-rev-{sha}';wt=wtop/'core'
    if wtop.exists():subprocess.run(['git','worktree','remove','--force',str(wtop)],cwd=top)
    subprocess.run(['git','worktree','add','--detach',str(wtop),sha],cwd=top,check=True,capture_output=True)
    for d in ('data','evidence'):
        if (HERE/d).exists() and not (wt/d).exists():(wt/d).symlink_to((HERE/d).resolve())
    for d in (('sim','simready_raw'),('third_party',)):
        s=top.joinpath(*d);t=wtop.joinpath(*d)
        if s.exists() and not t.exists():t.parent.mkdir(parents=True,exist_ok=True);t.symlink_to(s.resolve())
    for d in ('evalsuite','plans'):
        shutil.rmtree(wt/d,ignore_errors=True);shutil.copytree(HERE/d,wt/d,ignore=shutil.ignore_patterns('out','__pycache__'))
    def cleanup():subprocess.run(['git','worktree','remove','--force',str(wtop)],cwd=top,capture_output=True)
    return wt,cleanup

# ------------------------------------------------------------------------------------------------ summary
def summarize(rows,meta=None):
    cells={}
    for r in rows:cells.setdefault((r['task'],r['path'],r['split']),[]).append(r)
    out=[]
    for (task,path,split),rs in sorted(cells.items()):
        n=len(rs);k=sum(r['ok'] for r in rs);lo,hi=wilson(k,n);fails=Counter(r['failure'] for r in rs if not r['ok'])
        med=lambda v:sorted(v)[len(v)//2] if v else None
        out.append(dict(task=task,path=path,split=split,n=n,k=k,rate=k/n,ci=[lo,hi],failures=dict(fails.most_common()),
            claimed=sum(r['claim'] for r in rs),false_claims=sum(r['claim'] and not r['ok'] for r in rs),missed=sum((not r['claim']) and r['ok'] for r in rs),
            llm_calls=sum(max(r['llm_ok'],r['llm_calls']) for r in rs),llm_calls_mean=sum(max(r['llm_ok'],r['llm_calls']) for r in rs)/n,
            wall_s_median=med([r['wall_s'] for r in rs if r['wall_s'] is not None]),wall_s_total=round(sum(r['wall_s'] or 0 for r in rs)),
            sim_s_median=med([r['sim_s'] for r in rs if r['sim_s'] is not None]),wm_rollouts=sum(r['wm_rollouts'] for r in rs),
            seeds=[r['seed'] for r in rs],oks={str(r['seed']):bool(r['ok']) for r in rs}))
    return dict(meta=meta,cells=out)

def format_table(res):
    L=[f"{'task':13s} {'path':7s} {'split':8s} {'n':>3s} {'success':>8s} {'rate':>5s} {'95% CI':>13s} {'LLM calls':>9s} {'false/missed':>12s} {'wall med':>8s}  failures"]
    for c in res['cells']:
        f=', '.join(f'{k} {v}' for k,v in c['failures'].items())
        L.append(f"{c['task']:13s} {c['path']:7s} {c['split']:8s} {c['n']:3d} {c['k']:>4d}/{c['n']:<3d} {c['rate']*100:4.0f}% [{c['ci'][0]*100:3.0f},{c['ci'][1]*100:3.0f}]% {c['llm_calls']:5d} ({c['llm_calls_mean']:.1f}) {c['false_claims']:>5d}/{c['missed']:<6d} {c['wall_s_median'] or 0:7.0f}s  {f}")
    return '\n'.join(L)

def load(p):
    p=Path(p)
    if p.is_dir():
        if (p/'results.json').exists():
            r=json.loads((p/'results.json').read_text());r['rows']=[json.loads(l) for l in (p/'rows.jsonl').read_text().splitlines()];return r
        rows=[json.loads(l) for l in (p/'rows.jsonl').read_text().splitlines()];r=summarize(rows);r['rows']=rows;return r
    r=json.loads(p.read_text());rows=p.parent/'rows.jsonl'
    r['rows']=[json.loads(l) for l in rows.read_text().splitlines()] if rows.exists() else [];return r

def compare(A,B,alpha=0.05):
    ra,rb=load(A),load(B);ia={key(r):r for r in ra['rows']};ib={key(r):r for r in rb['rows']};L=[]
    cells=sorted({(r['task'],r['path'],r['split']) for r in ra['rows']}&{(r['task'],r['path'],r['split']) for r in rb['rows']})
    L.append(f"A = {A}  ({(ra.get('meta') or {}).get('git',{}).get('rev','?')})   B = {B}  ({(rb.get('meta') or {}).get('git',{}).get('rev','?')})   alpha {alpha}")
    L.append(f"{'task':13s} {'path':7s} {'split':8s} {'A':>9s} {'B':>9s} {'B-A':>7s} {'95% CI of B-A':>15s} {'paired n':>8s} {'p paired':>8s} {'p unpaired':>10s}  verdict")
    sig=0
    for task,path,split in cells:
        sa=[r for r in ra['rows'] if (r['task'],r['path'],r['split'])==(task,path,split)];sb=[r for r in rb['rows'] if (r['task'],r['path'],r['split'])==(task,path,split)]
        ka,kb=sum(r['ok'] for r in sa),sum(r['ok'] for r in sb);na,nb=len(sa),len(sb)
        common=[s for s in {r['seed'] for r in sa}&{r['seed'] for r in sb}]
        b_=sum(ia[(task,path,split,s)]['ok'] and not ib[(task,path,split,s)]['ok'] for s in common);c_=sum((not ia[(task,path,split,s)]['ok']) and ib[(task,path,split,s)]['ok'] for s in common)
        pp=mcnemar_exact(b_,c_) if common else float('nan');pu=fisher_two_sided(ka,na,kb,nb)
        lo,hi=diff_ci(kb,nb,ka,na);d=kb/nb-ka/na
        p=pp if len(common)>=max(na,nb)*0.8 else pu       # paired when the seeds match, else unpaired
        v='B better *' if p<alpha and d>0 else 'A better *' if p<alpha and d<0 else ('same (not significant)' if True else '')
        sig+=p<alpha
        L.append(f"{task:13s} {path:7s} {split:8s} {ka:>4d}/{na:<4d} {kb:>4d}/{nb:<4d} {d*100:+6.0f}% [{lo*100:+4.0f},{hi*100:+4.0f}]% {len(common):8d} {pp:8.3f} {pu:10.3f}  {v}")
    L.append(f'{sig} of {len(cells)} cells differ significantly (no multiple-comparison correction; 20 episodes per cell only detect large differences)')
    # cost
    for name,r in (('A',ra),('B',rb)):
        rows=r['rows'];L.append(f"{name}: LLM calls {sum(max(x['llm_ok'],x['llm_calls']) for x in rows)}, wall total {round(sum(x['wall_s'] or 0 for x in rows))}s, episodes {len(rows)}")
    return '\n'.join(L)

# ------------------------------------------------------------------------------------------------ teach
def teach(a):
    f=HERE/'plans'/f'{a.task}.json'
    for seed in range(a.seed,a.seed+6):
        out=HERE/'evalsuite'/'out'/'teach'/f'{a.task}-{seed}.json';out.parent.mkdir(parents=True,exist_ok=True)
        path='llm'
        j=dict(task=a.task,path=path,seed=seed,split='train',error='random',out=str(out),teach=True,port=8990)
        print(f'teach {a.task} on train seed {seed} (LLM path) ...',flush=True)
        subprocess.run([PY,'-m','evalsuite.worker',json.dumps(j)],cwd=HERE,stdout=open(out.with_suffix('.log'),'w'),stderr=subprocess.STDOUT)
        r=json.loads(out.read_text());print('  ',('OK' if r['ok'] else 'FAIL '+str(r['failure'])))
        if r['ok'] and f.exists():print('library written:',f);return
    sys.exit('teaching did not succeed in 6 seeds')

def retrain(a):
    """re-teach the plan libraries (train seeds only) -> evaluate before and after on the same held-out seeds -> compare. One command."""
    stamp=time.strftime('%Y%m%d-%H%M%S');root=HERE/'evalsuite'/'out'/f'{stamp}-retrain{"-"+a.tag if a.tag else ""}';root.mkdir(parents=True)
    tasks=a.tasks.split(',');bak=root/'plans_before';bak.mkdir()
    for t in tasks:
        f=HERE/'plans'/f'{t}.json'
        if f.exists():shutil.copy(f,bak/f.name)
    def opts(tag,out=''):
        return argparse.Namespace(tasks=tasks,paths=a.paths.split(','),split=a.split,n=a.n,agent_n=a.agent_n,jobs=a.jobs,error='random',tag=tag,out=out,rev='',retry_infra=False)
    print(f'== retrain {tasks}: old libraries saved in {bak}',flush=True)
    before=Path(a.before) if a.before else run(opts('before',str(root/'before')))
    taught=[]
    for t in tasks:
        try:teach(argparse.Namespace(task=t,seed=a.teach_seed));taught.append(t)
        except SystemExit as e:
            shutil.copy(bak/f'{t}.json',HERE/'plans'/f'{t}.json') if (bak/f'{t}.json').exists() else None
            print(f'teach {t} failed ({e}); old library restored, task skipped in the "after" run',flush=True)
    if not taught:sys.exit('nothing re-taught')
    tasks=taught
    after=run(opts('after',str(root/'after')))
    txt=compare(before,after);(root/'compare.txt').write_text(txt);print('\n== before (old library) vs after (re-taught)\n'+txt);print('saved:',root)
    for t in taught:print(f'plans/{t}.json re-taught (old copy: {bak/(t+".json")}); commit it if the numbers are better')

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);sub=ap.add_subparsers(dest='cmd',required=True)
    r=sub.add_parser('run');r.add_argument('--tasks',default='valve_turn,pick_place,find_avoid,handle_grasp');r.add_argument('--paths',default='memory,wm,retry,llm')
    r.add_argument('--split',default='heldout',choices=['heldout','train']);r.add_argument('--n',type=int,default=20);r.add_argument('--agent-n',type=int,default=8)
    r.add_argument('--jobs',type=int,default=6);r.add_argument('--error',default='random',choices=['random','fitted','none']);r.add_argument('--tag',default='');r.add_argument('--out',default='')
    r.add_argument('--rev',default='');r.add_argument('--retry-infra',action='store_true',help='with --out of an earlier run: re-run episodes that failed on an LLM error')
    r.add_argument('--hard',type=float,default=0.0,help='suite v2 difficulty level (valve_turn only; 0 = v1, bit-identical)');r.add_argument('--axes',default='',help='difficulty axes (default all): '+','.join(__import__('evalsuite.hard').hard.ORDER))
    r.add_argument('--hard-set',default='',help='fix the per-seed draw u of axes, e.g. friction=1.0 (calibration sweeps)')
    t=sub.add_parser('table');t.add_argument('run')
    c=sub.add_parser('compare');c.add_argument('a',nargs='?');c.add_argument('b',nargs='?');c.add_argument('--revs',nargs=2);c.add_argument('--alpha',type=float,default=0.05)
    c.add_argument('--tasks',default='valve_turn,pick_place,find_avoid,handle_grasp');c.add_argument('--paths',default='memory,wm,retry');c.add_argument('--split',default='heldout');c.add_argument('--n',type=int,default=20);c.add_argument('--agent-n',type=int,default=8);c.add_argument('--jobs',type=int,default=6);c.add_argument('--error',default='random')
    rt=sub.add_parser('retrain',help='teach (train seeds) -> run before/after -> compare; --before DIR reuses an earlier run as the "before" side')
    rt.add_argument('--tasks',default='pick_place,valve_turn');rt.add_argument('--paths',default='memory,wm,retry');rt.add_argument('--split',default='heldout');rt.add_argument('--n',type=int,default=20);rt.add_argument('--agent-n',type=int,default=8)
    rt.add_argument('--jobs',type=int,default=6);rt.add_argument('--tag',default='');rt.add_argument('--before',default='');rt.add_argument('--teach-seed',type=int,default=0)
    te=sub.add_parser('teach');te.add_argument('task');te.add_argument('--seed',type=int,default=0)
    sub.add_parser('tasks')
    a=ap.parse_args()
    if a.cmd=='run':
        a.tasks=a.tasks.split(',');a.paths=a.paths.split(',');run(a)
    elif a.cmd=='table':
        r=load(a.run);print(format_table(r))
    elif a.cmd=='compare':
        if a.revs:
            outs=[]
            for rev in a.revs:
                b=argparse.Namespace(**{**vars(a),'tasks':a.tasks.split(','),'paths':a.paths.split(','),'rev':rev,'tag':f'rev-{rev}','out':'','retry_infra':False});outs.append(run(b))
            print(compare(outs[0],outs[1],a.alpha))
        else:print(compare(a.a,a.b,a.alpha))
    elif a.cmd=='teach':teach(a)
    elif a.cmd=='retrain':retrain(a)
    elif a.cmd=='tasks':
        for k,v in T.TASKS.items():print(f"{k} [{v['kind']}] scene={T.CONFIG.get(k,{}).get('scene','(newbot twin)')}\n  {v['text']}\n  limits {v['limits']}\n  {v['doc']}\n  failure types: {', '.join(T.FAILURE_TYPES[k])}\n")
        for k,v in P.PATHS.items():print(f'path {k}: {v}')
if __name__=='__main__':main()
