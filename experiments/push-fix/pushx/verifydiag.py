"""跑一局，每次 verify 时打印机器人的判断依据和仿真真值（底盘位置、目标物体位置），以及底盘位移的视觉估计所用参照物。
用法（core/ 下）：SUITE_GEN=1 DORA_TWIN_COLL=chassis,cam,cup $PY ../experiments/push-fix/pushx/verifydiag.py TASK PATH SEED BODY"""
import sys
sys.path[:0]=['.','harness','../sim']
import numpy as np
from evalsuite import worker as W
import router,perception as pc
task,path,seed,body=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
ov=router.Harness.verify
def verify(s,plan,ref,mot,result):
    d=s.env.tw.d;B=d.body('B').xpos[:2]*100;o=d.body(body).xpos[:2]*100
    r=ov(s,plan,ref,mot,result)
    print(f'  TRUTH base {B.round(1).tolist()} {body} {o.round(1).tolist()} base_shift {s.sk.state.get("base_shift")} base_seen {s.sk.state.get("base_seen")} -> {r}',flush=True)
    return r
router.Harness.verify=verify
om=pc.match
def match(segs,ref,max_dist=0.07):
    m=om(segs,ref,max_dist)
    print(f'    match {ref.get("color")} {np.round(ref["ctr"],3).tolist()} -> {None if m is None else (m["color"],np.round(m["ctr"],3).tolist())}',flush=True);return m
pc.match=match
W.run_harness(dict(task=task,path=path,seed=seed,split='train',error='random',hard={'level':0.6}))
