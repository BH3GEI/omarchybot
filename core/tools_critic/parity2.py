"""Offline (gen.py --imagine records, compute host A) vs closed loop (suite rows + logs, the compute host): same pick, same outcome?

    $PY tools_critic/parity2.py tools_critic/out/v2_heldout tools_critic/models/valve_v2_mlp5.json \
        wm_path=critic2_results/v2std-base K0=critic2_results/v2std-critic-k0 K3=critic2_results/v2std-critic-k3

Per policy and seed: the candidate the offline replay picks (offline.py's rules) and its recorded twin outcome, against
the variant the harness executed (first 'execute' line of the log) and the suite's outcome. A different pick means the
survey / screening / imagination differed between the two runs (x86 vs arm contact physics, or a code difference);
same pick but a different outcome means the execution itself is not reproducible across the machines."""
import sys,json,re,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harness'));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import critic as C
from train import load
from offline import wm_path,critic_k

def main():
    data,model=sys.argv[1:3];runs=dict(a.split('=',1) for a in sys.argv[3:]);cr=C.Critic(model)
    S={r['seed']:r for r in load(data,'valve_turn') if r.get('imagine_order')}
    key=lambda v:(v.get('approach'),round(v.get('base_dx',0),2),round(v.get('offset',0),1))
    for name,d in runs.items():
        rows={r['seed']:r for r in map(json.loads,open(f'{d}/rows.jsonl')) if r['path']=='wm'}
        n=same=agree=0;ok_off=ok_run=0;diff=[]
        for seed in sorted(set(S)&set(rows)):
            r=S[seed];p=cr.p([c['feat'] for c in r['cands']])
            i=wm_path(r)[0] if name=='wm_path' else critic_k(r,p,int(name[1:]))[0]
            pick=r['cands'][i];f=Path(d)/'logs'/f'valve_turn-wm-heldout-{seed}.log'
            m=re.search(r'execute (\{.*?\}) \(predicted',f.read_text()) if f.exists() else None
            ex=ast.literal_eval(m.group(1)) if m else None
            s=ex is not None and key(ex)==key(pick['variant']);o=bool(pick['real']['ok'])==bool(rows[seed]['ok'])
            n+=1;same+=s;agree+=s and o;ok_off+=bool(pick['real']['ok']);ok_run+=bool(rows[seed]['ok'])
            if not s:diff.append(seed)
        print(f'{name:8s} {n} seeds: same pick {same}, same pick and same outcome {agree}; success offline {ok_off}/{n}, closed loop {ok_run}/{n}; different picks: {diff}')
if __name__=='__main__':main()
