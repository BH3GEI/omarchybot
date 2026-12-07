#!/bin/bash
# twin-clip trial viewer on the compute host :8791 (the main :8790 service is not touched; the coordinator redeploys after merge).
#   nohup bash viz/tools/clip_site.sh STAGE... > viz/out/clip_site.log 2>&1 &        stages: rec render site serve
#   rec    record the 6 几何穿透 episodes again with DORA_TWIN_COLL on (code default), same jobs as cliprun.sh -> viz/out/clipon
#   render new render.py (orbit: real jaws + mount; *_col.mp4 collision view) on the old (COLL off) and new traces, 2 at a time
#   site   ~/dora/vizsite-clip = copy of ~/dora/vizsite (without play/) + this worktree's site code; the old episodes are
#          rebuilt in place from the re-rendered traces (same id/title/note), the COLL-on recordings added as <id>-coll
#   serve  serve.py on :8791, PID in ~/dora/vizclip.pid (only that PID is ever stopped)
S=$HOME/dora/vizsite-clip;O=viz/out/clip/trace;N=viz/out/clipon/trace
for st in "$@";do echo "=== $st $(date)"
case $st in
 rec) DORA_GRIP=off DORA_TURN_REGRASP=6 bash viz/tools/rerun.sh viz/out/clipon 1 retry:1014 button_press/retry:1002 && \
      bash viz/tools/rerun.sh viz/out/clipon 1 drawer_pull/retry:1002 cup_push/retry:1004 && \
      bash viz/tools/rerun.sh viz/out/clipon 1 stack_blocks/retry:1000 door_push/retry:1004;;
 render) ls -d $O/*/ $N/*/ 2>/dev/null | xargs -P 2 -I{} sh -c '$PY viz/tools/render.py {} {}video.mp4 > {}render.log 2>&1; echo rendered {} $?';;
 site) rm -rf $S;mkdir -p $S;rsync -a --exclude play/ ~/dora/vizsite/ $S/;cp viz/site/index.html viz/site/app.js viz/site/style.css $S/
      $PY - "$S" <<'P'
import sys,json,subprocess
from pathlib import Path
S=Path(sys.argv[1]);sys.path.insert(0,'viz/tools');import build_episode as BE
old={x['id']:x for x in json.loads((S/'episodes.json').read_text())}
M={'valve_turn-retry-1014':'retry-1014','button_press-retry-1002':'button_press-retry-1002','drawer_pull-retry-1002':'drawer_pull-retry-1002',
   'cup_push-retry-1004':'cup_push-retry-1004','stack_blocks-retry-1000':'stack_blocks-retry-1000','door_push-retry-1004':'door_push-retry-1004'}
for tn,eid in M.items():
    for tr,i,suf in [(Path('viz/out/clip/trace')/tn,eid,''),(Path('viz/out/clipon/trace')/tn,eid+'-coll','（DORA_TWIN_COLL 打开重录）')]:
        if not (tr/'video.mp4').exists():print('skip',tr);continue
        o=old.get(eid,{});note=(o.get('note','')+' ' if not suf else '同一 job 在 twin-clip 默认（相机壳、臂-底盘碰撞、杯子关节修正）下重录。')+'第三人称只画真正参与物理的白色夹爪和相机壳（灰色支架为示意，无碰撞）；可切换"显示碰撞体"。'
        BE.build(tr,tr/'video.mp4',i,o.get('title',tn)+suf,note,dest=S);print('built',i)
P
      true;;   # board.json: the copied main one
 serve) old=$(cat ~/dora/vizclip.pid 2>/dev/null);if [ -n "$old" ] && ps -p $old -o command= | grep -q serve.py;then kill $old;sleep 1;fi
      nohup $PY viz/tools/serve.py $S 8791 >> ~/dora/vizclip.log 2>&1 </dev/null & echo $! > ~/dora/vizclip.pid;sleep 2
      echo "pid $(cat ~/dora/vizclip.pid)";curl -s --noproxy '*' -o /dev/null -w '%{http_code}\n' -u "$(cat ~/dora/viz_auth 2>/dev/null)" localhost:8791/;;
esac;done
echo ALLDONE $(date)
