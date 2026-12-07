#!/bin/zsh
# Deploy the viewer + "在线运行" server to the compute host (run on the workstation):  viz/tools/deploy_play.sh [PLAY_TREE=this worktree]
#   code  : PLAY_TREE (round 3: the viz3 worktree itself = twin-v2 + integ4 defaults + taskgen) -> the compute host:~/dora/vizplay/code
#   site  : this worktree's viz/site/ -> the compute host:~/dora/vizsite/ (play/ = runs made from the page, never overwritten)
#   server: play.py on :8790, PID in ~/dora/vizserve.pid (the previous viewer server, if any, is stopped by that PID only)
set -e
H=${HOST:?set HOST to the compute host};V=${0:A:h:h:h};P=${1:-$V};P=${P:A};S='ssh -o ControlPath=none'
rsync -a --delete -e "$S" --exclude .git --exclude '.venv*' --exclude __pycache__ --exclude data --exclude evidence --exclude sim/simready_raw \
  --exclude 'out/' --exclude '*_results/' --exclude 'viz/site/' --exclude 'viz/shots/' $P/ $H:dora/vizplay/code/
rsync -a --delete -e "$S" --exclude 'play/' $V/viz/site/ $H:dora/vizsite/
ssh -o ControlPath=none $H 'bash -s' <<'R'
cd ~/dora/vizplay/code && for d in data evidence; do [ -e $d ] || ln -s ~/dora/shared/$d $d; done; [ -e sim/simready_raw ] || ln -s ~/dora/shared/simready_raw sim/simready_raw
old=$(cat ~/dora/vizserve.pid 2>/dev/null || true)
if [ -n "$old" ] && ps -p $old -o command= | grep -q 'viz'; then kill $old; sleep 1; fi
cd ~/dora
PY=$HOME/dora/venv3170/bin/python nohup $HOME/dora/venv3170/bin/python $HOME/dora/vizplay/code/viz/tools/play.py $HOME/dora/vizsite 8790 $HOME/dora/vizplay/code >> ~/dora/vizserve.log 2>&1 </dev/null &
echo $! > ~/dora/vizserve.pid; sleep 2; echo "server pid $(cat ~/dora/vizserve.pid)"; curl -s --noproxy '*' localhost:8790/api/play | head -c 300; echo
R
