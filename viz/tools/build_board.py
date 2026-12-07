"""Scoreboard data: every suite run (rows.jsonl) found in the evaluation worktrees -> viz/site/board.json.
  python3 viz/tools/build_board.py [ROOT=../]      (reads results only; copies of the same file are merged)
Per run x task x path: n, successes, Wilson 95 %, false claims, attempts, commands, sim/wall seconds, LLM calls, failure
types, mean true angle, and the per-seed outcome (for paired comparison on the page)."""
import sys,json,math,hashlib,re
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent));import taskmeta as TMM
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parents[1];ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[1]

# hand-written names for the runs of interest (from each worktree's STATUS.md); others get an automatic label
NAMES={
 'integ4/evalsuite/out/v2std-integ4':('twin-v2 默认开关（integ4）：DORA_TURN=student + critic 给 retry 排尝试顺序','integ4'),
 'taskgen/evalsuite/out/gen_c1':('提示词生成的 5 个新任务（taskgen，SUITE_GEN=1），memory / retry，留出 1000–1019','taskgen'),
 'base/evalsuite/out/v2std-base':('基线：全部开关关闭（twin-v2 bf9da09）','base'),
 'turn2/turn2_results/suite/v2std-stu':('DORA_TURN=student：蒸馏小网络读转角（棘轮停止 + 自检）','turn2'),
 'turn2/turn2_results/suite/v2std-axis':('DORA_TURN=axis：手写长轴读数（对照）','turn2'),
 'turn2/turn2_results/suite/v2std-truth':('DORA_TURN=truth：用真值读转角（上界，不可部署）','turn2'),
 'turn2/turn2_results/suite/v2std-stu-wm':('DORA_TURN=student，wm 路径','turn2'),
 'turn2/turn2_results/suite/v2std-stu-rel':('DORA_TURN=student，相对零点（重抽）','turn2'),
 'turn2/turn2_results/suite/v2std-stu-rel-retry':('DORA_TURN=student，相对零点，retry','turn2'),
 'turn2/turn2_results/suite/v2std-stu-tol15':('DORA_TURN=student，容差 15','turn2'),
 'critic2/critic2_results/v2std-critic-k0':('打分器 K=0：只用学到的打分器选方案（不想象）','critic2'),
 'critic2/critic2_results/v2std-critic-k3':('打分器前 3 名 → 想象核对','critic2'),
 'critic2/critic2_results/v2std-critic-retry':('打分器给 retry 排尝试顺序','critic2'),
 'critic2/critic2_results/rep-retry-off':('retry 打分器关，合计 1000–1159（原测 1000–1079 + 重复 1080–1159）','critic2'),
 'critic2/critic2_results/rep-retry-on':('retry 打分器开，合计 1000–1159（原测 1000–1079 + 重复 1080–1159）','critic2'),
}
def wilson(k,n,z=1.96):
    if n==0:return [None,None]
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [round(max(0,c-h),3),round(min(1,c+h),3)]
def mean(xs):
    xs=[x for x in xs if isinstance(x,(int,float))];return round(sum(xs)/len(xs),2) if xs else None

files=sorted(p for p in ROOT.glob('*/**/rows.jsonl') if p.relative_to(ROOT).parts[0] not in('lead',) and '/.venv' not in str(p))
by_hash=defaultdict(list)
for f in files:by_hash[hashlib.md5(f.read_bytes()).hexdigest()].append(f)
def canonical(fs):
    def rank(f):
        r=str(f.parent.relative_to(ROOT));wt=r.split('/')[0]
        return (r not in NAMES,not re.match(rf'{re.escape(wt)}/({re.escape(wt)}_results|evalsuite/out)/',r),len(r),r)
    return sorted(fs,key=rank)[0]
runs=[]
for h,fs in by_hash.items():
    f=canonical(fs);d=f.parent;rid=str(d.relative_to(ROOT))
    rows=[json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not rows:continue
    meta=json.loads((d/'meta.json').read_text()) if (d/'meta.json').exists() else {}
    a=meta.get('args',{});hard=a.get('hard') or 0
    seeds=sorted({r['seed'] for r in rows})
    tk={r['task'] for r in rows}
    std=bool(hard==0.6 and min(seeds)>=1000 and ((len(seeds)>=80 and 'valve_turn' in tk) or (len(seeds)>=20 and tk<=set(TMM.GEN) and len(tk)>=3)))
    name,wt=NAMES.get(rid,(None,rid.split('/')[0]))
    cells={}
    for (task,path),rr in sorted(((k,[r for r in rows if (r['task'],r['path'])==k]) for k in {(r['task'],r['path']) for r in rows})):
        rr={r['seed']:r for r in rr}.values()   # last row per seed (resumed runs)
        rr=list(rr);n=len(rr);k=sum(r['ok'] for r in rr)
        fc=sum(1 for r in rr if r.get('claim') and not r['ok'])
        cells[f'{task}|{path}']=dict(task=task,path=path,n=n,ok=k,ci=wilson(k,n),false_claims=fc,
            attempts=mean([r.get('n_attempts') for r in rr]),cmds=mean([r.get('cmds') for r in rr]),sim_s=mean([r.get('sim_s') for r in rr]),
            wall_s=mean([r.get('wall_s') for r in rr]),llm_calls=sum(r.get('llm_calls') or 0 for r in rr),wm_rollouts=mean([r.get('wm_rollouts') for r in rr]),
            deg=mean([(r.get('info') or {}).get(TMM.meta(task)['key']) for r in rr]) if task in TMM.TM else None,
            failures=dict(Counter(r.get('failure') or 'ok' for r in rr if not r['ok']).most_common()),
            seeds={str(r['seed']):[int(r['ok']),int(bool(r.get('claim'))),(r.get('info') or {}).get(TMM.meta(task)['key']),r.get('failure')] for r in rr})
    runs.append(dict(id=rid,name=name or rid.split('/')[-1],worktree=wt,aliases=[str(x.parent.relative_to(ROOT)) for x in fs if x!=f],
        standard=std,hard=hard,split=a.get('split'),host=meta.get('host'),t0=meta.get('t0') or f.stat().st_mtime,seeds=[min(seeds),max(seeds),len(seeds)],cells=cells))
runs.sort(key=lambda r:(not r['standard'],r['id']!='integ4/evalsuite/out/v2std-integ4',r['id']!='base/evalsuite/out/v2std-base',r['name'] is None,-r['t0']))
out=HERE/'site'/'board.json';out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(dict(built=__import__('time').strftime('%Y-%m-%d %H:%M'),runs=runs),ensure_ascii=False,default=float))
print(len(files),'files',len(runs),'distinct runs',sum(r['standard'] for r in runs),'standard',out.stat().st_size//1024,'KB')
for r in runs[:16]:print(' ','*' if r['standard'] else ' ',r['id'],'|',r['name'],'|',{k.split('|')[1]:f"{c['ok']}/{c['n']} fc{c['false_claims']}" for k,c in r['cells'].items()})
