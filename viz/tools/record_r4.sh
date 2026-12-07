#!/bin/bash
# round 4 (twin-clip): re-record the 10 site episodes still rendered with the yellow URDF jaws, on twin-v2 50073d4+
# (DORA_TWIN_COLL=chassis, the default), each with the switches it was first recorded with, 2 at a time (the compute host budget),
# then render (real jaws + mount, *_col.mp4) and rebuild into viz/out/r4site (same id/title, note + one sentence).
#   nohup bash viz/tools/record_r4.sh [build] > viz/out/r4.log 2>&1 &
O=viz/out/r4;mkdir -p $O
if [ "$1" != build ];then
OLD=(DORA_GRIP=off DORA_TURN_REGRASP=6)          # before twin-grip (all valve episodes below predate it)
CR=tools_critic/models/valve_v2_mlp5.json
rec(){ g=$1;shift;env "$@" bash viz/tools/rerun.sh $O/$g 1 "${JOBS[@]}"; }
JOBS=(retry:1001 wm:1004);rec base "${OLD[@]}" DORA_TURN=off DORA_WM_CRITIC=off
JOBS=(retry:1014);rec turn "${OLD[@]}" DORA_TURN=student DORA_WM_CRITIC=off &
JOBS=(retry:1004);rec critic "${OLD[@]}" DORA_TURN=off DORA_WM_CRITIC=$CR DORA_WM_CRITIC_K=3 & wait
JOBS=(retry:1014 memory:1001);rec integ4 "${OLD[@]}"
JOBS=(door_push/memory:1000 cup_push/memory:1001);rec gen DORA_TWIN_COLL=chassis
JOBS=(button_press/retry:1003 stack_blocks/retry:1006);rec gen DORA_TWIN_COLL=chassis
fi   # 'build' = render + rebuild only
ren(){ [ -f $1/video.mp4 ] || { $PY viz/tools/render.py $1 $1/video.mp4 > $1/render.log 2>&1; echo rendered $1 $?; }; }   # (BSD xargs -I caps the line at 255 bytes)
set -- $O/*/trace/*/;while [ $# -gt 0 ];do ren $1 & [ $# -gt 1 ] && ren $2 & wait;shift 2 2>/dev/null || shift;done
rm -rf viz/out/r4site;mkdir -p viz/out/r4site;cp viz/site/episodes.json viz/out/r4site/
$PY - <<'P'
import json,sys
from pathlib import Path
sys.path.insert(0,'viz/tools');import build_episode as BE
S=Path('viz/out/r4site');old={x['id']:x for x in json.loads((S/'episodes.json').read_text())};O=Path('viz/out/r4')
M=[('base','valve_turn-retry-1001','retry-1001'),('base','valve_turn-wm-1004','wm-1004'),('turn','valve_turn-retry-1014','retry-1014-turn'),
   ('critic','valve_turn-retry-1004','retry-1004-critic'),('integ4','valve_turn-retry-1014','integ4-retry-1014'),('integ4','valve_turn-memory-1001','integ4-memory-1001'),
   ('gen','door_push-memory-1000','door_push-memory-1000'),('gen','cup_push-memory-1001','cup_push-memory-1001'),
   ('gen','button_press-retry-1003','button_press-retry-1003'),('gen','stack_blocks-retry-1006','stack_blocks-retry-1006')]
for g,tn,eid in M:
    tr=O/g/'trace'/tn;o=old[eid];oe=json.loads(Path(f'viz/site/ep/{eid}/ep.json').read_text())['row']
    if not (tr/'video.mp4').exists():print('MISSING',tr);continue
    BE.build(tr,tr/'video.mp4',eid,o['title'],o['note'].rstrip()+' chassis 碰撞开启后重录。',dest=S)
    r=json.loads((tr/'row.json').read_text())
    print('CMP',eid,'ok',oe['ok'],'->',r['ok'],'claim',oe['claim'],'->',r['claim'],'deg',(oe.get('info') or {}),'->',(r.get('info') or {}),'cmds',oe['cmds'],'->',r['cmds'],'sim',oe['sim_s'],'->',r['sim_s'],'att',oe['n_attempts'],'->',r['n_attempts'],flush=True)
P
du -sh viz/out/r4site
echo ALLDONE $(date)
