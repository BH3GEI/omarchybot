"""Does the harness (DORA_WM_CRITIC, K=0, wm path) pick and get what the offline data says?

    $PY tools_critic/parity.py tools_critic/out/heldout evalsuite/out/critic_k0 tools_critic/models/valve_logreg_fast.json

Per seed: the critic's pick on the generator's candidates (tools_critic/out/heldout) and that candidate's twin outcome,
against the variant the harness executed (its log) and the suite's outcome. Same pick + same outcome = the run-time
features equal the training features and the twin is deterministic for a variant."""
import sys,json,re,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harness'))
import numpy as np
import critic as C
data,run,model=sys.argv[1:4];cr=C.Critic(model);same=agree=n=0
rows={json.loads(l)['seed']:json.loads(l) for l in open(f'{run}/rows.jsonl') if json.loads(l)['path']=='wm'}
for seed in sorted(rows):
    f=Path(data)/f'valve_turn_{seed}.json'
    if not f.exists():continue
    r=json.load(open(f));cands=r['cands']
    for i,c in enumerate(cands):c['feat']=dict(c['feat'],s_rank=float(i),s_wide=float(abs(c['variant'].get('offset',0.0))>0))
    p=cr.p([c['feat'] for c in cands]);order=sorted(range(len(cands)),key=lambda i:(-p[i],abs(cands[i]['variant'].get('base_dx',0))))
    pick=cands[order[0]]
    log=open(f'{run}/logs/valve_turn-wm-heldout-{seed}.log').read();m=re.search(r'execute (\{.*?\}) \(predicted',log)
    ex=ast.literal_eval(m.group(1)) if m else None
    key=lambda v:(v.get('approach'),round(v.get('base_dx',0),2),round(v.get('offset',0),1))
    s=ex is not None and key(ex)==key(pick['variant']);o=bool(pick['real']['ok'])==bool(rows[seed]['ok'])
    n+=1;same+=s;agree+=s and o
    print(seed,'pick',key(pick['variant']),f"p {p[order[0]]:.2f}",'offline ok',pick['real']['ok'],'| harness executed',ex and key(ex),'ok',rows[seed]['ok'],'' if s else 'DIFFERENT PICK',('' if o else 'DIFFERENT OUTCOME') if s else '')
print(f'{n} seeds: same pick {same}, same pick and same outcome {agree}')
