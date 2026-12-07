"""孪生内自我改进回路（FRAMEWORK F 项）的离线回放：打分器从零开始，按轮次学会给 retry 路径排候选。

    $PY tools_critic/rsi.py --train tools_critic/out/v2_train --heldout tools_critic/out/v2_heldout [--rounds 8 --per 20]

数据是 gen.py 的穷举标注：每个种子的每个候选方案都在新孪生里实际执行过一次（real.ok）。回放时机器人看不到这些
标签，只有执行过的候选才算"经历"：
  每轮 --per 个新训练种子；机器人按当前打分器（第 0 轮没有打分器，用 IK 筛选顺序）依次尝试前 3 名，成功即停
  （= retry 路径，最多 3 次）；尝试过的候选连同结果进入数据集。
  用累计数据重训打分器（mlp5 或 --model 指定）；在固定验证种子（训练种子中预留，不参与收集）上算"首选成功率"，
  不低于当前在用的模型才收下，否则回滚（数据保留）。
  每轮在留出种子（1000–1079 的标注）上报告：首选成功率、retry 3 次内成功率、平均尝试次数。留出集不参与任何决定。
对照：screen（不用打分器）、full（同样的种子、穷举标签训练，信息上限）、prod（tools_critic/models/valve_v2_mlp5.json）。
需要 sklearn（同 train.py）。"""
import sys,json,argparse,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harness'))
import train as T

def order(r,score):
    """candidate indices in the order the robot tries them (higher score first; ties: screen order)"""
    s=np.asarray(score,float);return sorted(range(len(r['cands'])),key=lambda i:(-s[i],i))
def retry_outcome(r,o,k=3):
    """(success within k tries, tries used) for the try order o"""
    for n,i in enumerate(o[:k],1):
        if r['cands'][i]['real']['ok']:return 1.0,n
    return 0.0,min(k,len(o))

class Model:
    def __init__(s,kind,feats):s.kind=kind;s.feats=feats;s.m=None
    def X(s,cands):return np.array([[c['feat'].get(k,0.0) for k in s.feats] for c in cands],float)
    def fit(s,rows):
        X=s.X([c for c,_ in rows]);y=np.array([ok for _,ok in rows],float)
        if y.min()==y.max():s.m=None;return s
        s.m=T.make(s.kind).fit(X,y);return s
    def score(s,r):
        if s.m is None:return -np.arange(len(r['cands']),dtype=float)   # no model yet: screen order
        return s.m.predict_proba(s.X(r['cands']))[:,1]

def evaluate(S,score):
    first=T.decide(S,score);rt=[retry_outcome(r,order(r,score(r))) for r in S]
    return {'first':first,'retry':np.array([a for a,_ in rt]),'tries':np.array([b for _,b in rt],float)}
def ci(v,n=2000,seed=0):
    rng=np.random.default_rng(seed);b=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(n)];return np.percentile(b,[2.5,97.5])

def run(S,H,feats,a,split_seed,mode,log=print):
    """one replay of the loop; mode 'tries' = only the candidates the robot tried (retry, <= 3, stop at a success) are
    labelled; 'rehearse' = every screened candidate of the new seeds is executed in the twin (gen.py), the loop's own
    rehearsal. Returns the per-round rows and the final model's held-out evaluation."""
    rng=np.random.default_rng(split_seed);perm=rng.permutation(len(S));V=[S[i] for i in perm[:a.val]];pool=[S[i] for i in perm[a.val:]]
    data=[];cur=Model(a.model,feats);rows=[];vm=lambda m:float(evaluate(V,m.score)[a.accept].mean())
    for k in range(a.rounds+1):
        if k>0:
            new=pool[(k-1)*a.per:k*a.per]
            if not new:break
            for r in new:
                if mode=='rehearse':data+=[(c,bool(c['real']['ok'])) for c in r['cands']];continue
                for i in order(r,cur.score(r))[:3]:
                    ok=bool(r['cands'][i]['real']['ok']);data.append((r['cands'][i],ok))
                    if ok:break
            cand=Model(a.model,feats).fit(data);vo,vc=vm(cur),vm(cand);acc=vc>=vo
            if acc:cur=cand
        else:vo=vc=vm(cur);acc=True
        e=evaluate(H,cur.score)
        rows.append({'round':k,'seeds':k*a.per,'labels':len(data),'val_cur':round(vo,3),'val_new':round(vc,3),'accepted':bool(acc),
                     'held_first':round(float(e['first'].mean()),3),'held_retry':round(float(e['retry'].mean()),3),'held_tries':round(float(e['tries'].mean()),2)})
        log(f"  [{mode} split {split_seed}] round {k}: {k*a.per:3d} seeds {len(data):4d} labels | validation {vo:.3f} -> {vc:.3f} {'accept' if acc else 'roll back'}"
            f" | held-out first {rows[-1]['held_first']:.3f} retry {rows[-1]['held_retry']:.3f} tries {rows[-1]['held_tries']:.2f}")
    return rows,e,cur

def save(cur,a,feats,path,S):
    """the loop's final model in the critic format (harness/critic.py), for the closed-loop check"""
    d=T.export(cur.m,a.model,feats);d.update(task=a.task,source='rsi.py',trained=time.strftime('%Y-%m-%d %H:%M'))
    Path(path).parent.mkdir(parents=True,exist_ok=True);json.dump(d,open(path,'w'));print('saved',path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--heldout',required=True);ap.add_argument('--task',default='valve_turn')
    ap.add_argument('--rounds',type=int,default=8);ap.add_argument('--per',type=int,default=20);ap.add_argument('--val',type=int,default=30)
    ap.add_argument('--model',default='mlp5');ap.add_argument('--splits',default='0');ap.add_argument('--modes',default='tries,rehearse')
    ap.add_argument('--accept',default='retry',choices=['retry','first']);ap.add_argument('--prod',default=str(Path(__file__).resolve().parent/'models'/'valve_v2_mlp5.json'))
    ap.add_argument('--out');ap.add_argument('--save',help='write each final model as <SAVE>_<mode>_s<split>.json (critic format, DORA_WM_CRITIC)');a=ap.parse_args()
    S=T.load(a.train,a.task);H=T.load(a.heldout,a.task);_,_,_,feats=T.table(S)
    print(f'train {len(S)} seeds (validation {a.val} per split), held-out {len(H)} seeds; {len(feats)} features; model {a.model}; accept on validation {a.accept}')
    base={'screen':evaluate(H,lambda r:-np.arange(len(r['cands']),dtype=float))}
    try:
        import critic as C;pc=C.Critic(a.prod);base['prod']=evaluate(H,lambda r:pc.p([c['feat'] for c in r['cands']]))
    except Exception as e:print('prod model not evaluated:',repr(e)[:120])
    for k,v in base.items():print(f'  {k:7s} held-out first {v["first"].mean():.3f}  retry {v["retry"].mean():.3f}  tries {v["tries"].mean():.2f}')
    R=Path(__file__).resolve().parents[2];rel=lambda v:str(Path(v).resolve().relative_to(R)) if isinstance(v,str) and Path(v).exists() and Path(v).resolve().is_relative_to(R) else v
    out={'args':{k:rel(v) for k,v in vars(a).items()},'baselines':{k:{m:round(float(v[m].mean()),3) for m in v} for k,v in base.items()},'runs':{}}
    for mode in a.modes.split(','):
        finals=[];curves=[]
        for sp in [int(x) for x in a.splits.split(',')]:
            rows,e,cur=run(S,H,feats,a,sp,mode);finals.append(e)
            if a.save and cur.m is not None:save(cur,a,feats,f'{a.save}_{mode}_s{sp}.json',S);curves.append(rows);out['runs'][f'{mode}/{sp}']=rows
        n=min(len(c) for c in curves)
        print(f'{mode}: mean over {len(curves)} splits, held-out retry by round: '+' '.join(f"{np.mean([c[i]['held_retry'] for c in curves]):.3f}" for i in range(n))
              +' | first: '+' '.join(f"{np.mean([c[i]['held_first'] for c in curves]):.3f}" for i in range(n)))
        for f in finals:
            for b in base:
                d=f['retry']-base[b]['retry'];print(f"    final - {b} (held-out retry, paired over {len(d)} seeds): {d.mean():+.3f} +- {1.96*d.std(ddof=1)/np.sqrt(len(d)):.3f}")
    if a.out:Path(a.out).parent.mkdir(parents=True,exist_ok=True);json.dump(out,open(a.out,'w'),indent=1)

if __name__=='__main__':main()
