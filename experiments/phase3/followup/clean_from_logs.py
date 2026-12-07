"""Clean-turn proxy from EXISTING logs (no re-run).

Baseline (out/baseline/eval_*.log): the harness prints 'turned N/M deg with grasp k' after every held arc (Skills.turn;
_arc raises 'dropped' as soon as the gripper stops reporting holding, so N is commanded arc while holding). One turn()
call = a run of these lines with k = 0,1,2,...; held_cmd = sum over turn() calls of the last N.
Proxy clean success = truth >= 72 AND held_cmd >= 72. This is the robot's commanded arc, not the true angle, so it
over-counts when the lever slips in the jaw or is already at the stop.

Old 'ours' logs (out/eval/ours_*.jsonl) do not hold the per-attempt arc; their proxy is 'the final attempt ended with no
skill error' (README's 15/34). The re-run with episode2 (fu_old_*) gives the true held-progress metric instead.

  sim/.venv/bin/python phase3/followup/clean_from_logs.py"""
import re,json,sys
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'out'
def baseline(log):
    rows={};seed=None;calls=[];cur=None
    for line in open(log):
        m=re.match(r'=== valve seed (\d+)',line)
        if m:seed=int(m.group(1));calls=[];cur=None;continue
        m=re.search(r'turned (\d+)/(\d+) deg with grasp (\d+)',line)
        if m:
            n,k=float(m.group(1)),int(m.group(3))
            if k==0 or cur is None:calls.append(0.0)
            calls[-1]=n;cur=k;continue
        m=re.match(r'RESULT seed (\d+): truth ([\d.\-]+)',line)
        if m:rows[int(m.group(1))]=dict(truth=float(m.group(2)),held_cmd=sum(calls))
    return rows
if __name__=='__main__':
    for tag in ('eval_random','eval_fitted'):
        rows=baseline(OUT/'baseline'/f'{tag}.log');n=len(rows)
        ok=sum(r['truth']>=72 for r in rows.values());clean=sum(r['truth']>=72 and r['held_cmd']>=72 for r in rows.values())
        print(f'baseline {tag}: n={n} success {ok} clean-proxy(held commanded >= 72) {clean}')
        json.dump(rows,open(OUT/'eval'/f'fu_baseline_{tag}_heldcmd.json','w'),indent=0)
    for tag in ('ours_random','ours_fitted'):
        rs=[json.loads(l) for l in open(OUT/'eval'/f'{tag}.jsonl')]
        ok=sum(r['truth_ok'] for r in rs);clean=sum(r['truth_ok'] and (r['attempts'][-1].get('err') is None) for r in rs)
        print(f'old {tag}: n={len(rs)} success {ok} clean-proxy(final attempt no error) {clean}')
