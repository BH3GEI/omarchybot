"""Follow-up 3: classify every non-clean episode of an eval log (reads existing jsonl only; nothing is re-run).
Categories (from the robot's own per-attempt record; truth only decides success/clean):
  model_error     the 7 cm servo correction on the first approach is > 40 mm (IK/model far off: seeds 10, 27)
  first_blocked   first attempt's first grasp ended `blocked` without the gripper ever holding (insert/approach hit the part)
  first_empty     first grasp closed on nothing (`empty_grasp`) / dropped before any turn
  first_other     first attempt never held for another reason (target_lost after a servo abort, ...)
  arc_stall       held, but the held arc ended in Stall/blocked/Rejected before 72 deg
  regrasp_fail    held arc ended (IK), and the ratchet re-grasp failed or pushed the part
  fallback_short  held all the way (>= 72 deg high-water while held) but final < 72 (fell back) -> success fails
  other
  sim/.venv/bin/python phase3/followup3/classify.py phase3/out/eval/fu2_D_random.jsonl ..."""
import sys,json,collections
def classify(r):
    A=r['attempts'];a0=A[0] if A else {}
    if r.get('servo7_first_mm') and r['servo7_first_mm']>40:return 'model_error'
    if not a0 or a0.get('err')=='nothing_found':return 'perception'
    e0=(a0.get('err') or '').split(' ')[0]
    if e0 in('blocked','Stall') and not a0.get('held') and not a0.get('turn_log'):return 'first_blocked'
    if e0 in('empty_grasp','dropped') or (not a0.get('held') and e0=='empty_grasp'):return 'first_empty'
    if not a0.get('held'):return 'first_other'
    if (r.get('hwm_hold_deg') or 0)>=72 and r['truth_deg']<72:return 'fallback_short'
    if e0 in('Stall','blocked','Rejected') :return 'arc_stall'
    return 'regrasp_fail'
if __name__=='__main__':
    for fn in sys.argv[1:]:
        rs=[json.loads(l) for l in open(fn)];C=collections.defaultdict(list)
        for r in rs:
            if r['truth_deg']>=72 and r.get('clean_ok'):continue
            C[classify(r)].append((r['seed'],'F' if r['truth_deg']<72 else 'u'))
        print(fn.split('/')[-1],len(rs),'episodes; non-clean',sum(map(len,C.values())))
        for k,v in sorted(C.items(),key=lambda x:-len(x[1])):print(f'  {k:15s} {len(v):2d}  fail {sum(x[1]=="F" for x in v)}  ',' '.join(f'{s}{t}' for s,t in sorted(v)))
