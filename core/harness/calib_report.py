"""Metrics for calibrate.py output: does imagination predict the twin?

    python harness/calib_report.py harness/out/calib_X.jsonl [--rows]
corr / AUC / Brier of the imagined p(success) against the twin's outcome (deg >= taskdef.ROTATE_MIN_DEG), the twin success of the variant
the world model would pick (its own ranking: p + 0.5 * progress) vs a random variant and the best one, and a stage-level
breakdown (probe.py events) of where imagination and the twin part ways."""
import sys,json,argparse,collections
import numpy as np
import taskdef

def auc(p,y):
    p=np.asarray(p,float);y=np.asarray(y,bool)
    if y.all() or (~y).all():return float('nan')
    pos=p[y];neg=p[~y];return float(np.mean([(a>b)+0.5*(a==b) for a in pos for b in neg]))

def stage(err,ev):
    """coarse outcome class of one run from its error string/dict and probe events"""
    if isinstance(err,dict):err=f"{err.get('what')} {err.get('stage') or ''}".strip()
    ev=ev or [];closes=[e for e in ev if e['e']=='close'];arcs=[e for e in ev if e['e']=='arc']
    if not closes:
        return 'nograsp:'+(err or 'none').split(' ')[0]+('/'+err.split(' ')[1] if err and len(err.split(' '))>1 else '')
    c=closes[0]
    if not c['hold']:return 'empty_close'
    if not c.get('touch'):return 'held_not_target'
    turned=max([a['deg'] for a in arcs]+[0]);cmd=sum(a['cmd'] for a in arcs)
    final=ev[-1]['deg'] if ev else 0
    if turned>=taskdef.ROTATE_MIN_DEG:return 'turned' if not err else 'turned_then:'+err.split(' ')[0]
    if arcs and cmd-turned>25:return 'slip(cmd%.0f/true%.0f)'%(cmd,turned)
    if err:return 'stuck:'+err.split(' ')[0]+(' '+' '.join(err.split(' ')[1:3]) if len(err.split(' '))>1 else '')
    return 'short'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('files',nargs='+');ap.add_argument('--rows',action='store_true');ap.add_argument('--thr',type=float,default=60)
    a=ap.parse_args();R=[json.loads(l) for f in a.files for l in open(f)]
    p=np.array([r['p'] for r in R]);y=np.array([r['real_deg']>=a.thr for r in R]);wd=np.array([np.mean([d or 0 for d in r['wm_deg']]) for r in R]);rd=np.array([r['real_deg'] for r in R])
    prog=np.array([np.mean([x or 0 for x in r.get('wm_prog') or [0]]) for r in R])
    print(f'rows {len(R)}  seeds {len(set(r["seed"] for r in R))}  real success {y.mean():.2f}  imagined mean p {p.mean():.2f}')
    print(f'corr(p, success) {np.corrcoef(p,y)[0,1]:.2f}  AUC(p) {auc(p,y):.2f}  AUC(p+0.5prog) {auc(p+0.5*prog,y):.2f}  Brier {np.mean((p-y)**2):.3f} (constant-rate Brier {np.mean((y.mean()-y)**2):.3f})')
    print(f'corr(WM mean deg, real deg) {np.corrcoef(wd,rd)[0,1]:.2f}')
    pick=[];rand=[];best=[]
    for s in sorted(set(r['seed'] for r in R)):
        rs=[r for r in R if r['seed']==s]
        sc=lambda r:(-(r['p']+0.5*np.mean([x or 0 for x in r.get('wm_prog') or [0]])),abs(r['variant'].get('base_dx',0)))
        b0=min(sc(r)[0] for r in rs);top=[r for r in rs if sc(r)[0]<=b0+1e-9]   # ties: a random pick among them
        top=[r for r in top if abs(r['variant'].get('base_dx',0))==min(abs(t['variant'].get('base_dx',0)) for t in top)]
        pick.append(np.mean([r['real_deg']>=a.thr for r in top]));rand.append(np.mean([r['real_deg']>=a.thr for r in rs]));best.append(any(r['real_deg']>=a.thr for r in rs))
    print(f'selection over {len(pick)} seeds: WM pick {np.mean(pick):.2f}  random {np.mean(rand):.2f}  best-available {np.mean(best):.2f}')
    T=[r for r in R if r.get('tp')]
    if T:
        td=np.array([r['tp']['deg'] or 0 for r in T]);ty=np.array([r['tp']['deg'] is not None and r['tp']['deg']>=a.thr for r in T]);ry=np.array([r['real_deg']>=a.thr for r in T])
        print(f'TRUE-particle fidelity ({len(T)} rows): outcome agreement {np.mean(ty==ry):.2f}  (imagined+ {ty.sum()}, real+ {ry.sum()}, both+ {(ty&ry).sum()})  corr deg {np.corrcoef(td,[r["real_deg"] for r in T])[0,1]:.2f}')
    conf=collections.Counter((('I+' if r['p']>=0.5 else 'I-'),('R+' if r['real_deg']>=a.thr else 'R-')) for r in R)
    print('confusion (imagined p>=.5 / real):',dict(conf))
    pairs=collections.Counter()
    for r in R:
        rs=stage(r['real_err'],r.get('real_ev'))
        we=(r.get('wm_err') or [None])[0];wst=(r.get('wm_stage') or [None])[0]
        ws=stage(f'{we} {wst or ""}'.strip() if we else None,(r.get('wm_ev') or [None])[0])
        pairs[(ws.split('(')[0],rs.split('(')[0])]+=1
        if a.rows:
            v=r['variant'];tps=stage(f"{r['tp']['err']} {r['tp']['stage'] or ''}".strip() if r['tp']['err'] else None,r['tp'].get('ev'))+f" {r['tp']['deg']}" if r.get('tp') else ''
            print(f"  s{r['seed']:<3d} {v['approach']:7s} dx{v.get('base_dx',0):+.2f} off{v.get('offset',0):+.1f} | WM p={r['p']:.2f} {r['wm_deg']} {ws:24s} | TP {tps:30s} | REAL {r['real_deg']:5.1f} {rs}")
    print('stage pairs (WM particle 0 -> twin), count:')
    for (w,rr),n in pairs.most_common():print(f'  {n:3d}  WM {w:30s} twin {rr}')
if __name__=='__main__':main()
