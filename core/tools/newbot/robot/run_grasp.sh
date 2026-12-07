#!/bin/bash
# supervisor for the grasp planner: restarts dora_grasp.py after a crash (back-off) until STOP or STOP_GRASP exists
# usage: run_grasp.sh BOT [planner args...]
cd ~/dora-loop; exec 8>grasp_supervisor.lock; flock -n 8 || { echo "grasp supervisor already running"; exit 1; }
BOT=$1; shift; PY=/home/HwHiAiUser/.conda/envs/gosim/bin/python; back=30
echo $$ > grasp_supervisor.pid
while [ ! -f STOP ] && [ ! -f STOP_GRASP ] && [ ! -f /tmp/dora_stop ]; do
  t0=$(date +%s); $PY dora_grasp.py $BOT "$@" >> grasp.out 2>&1
  [ $(( $(date +%s) - t0 )) -gt 600 ] && back=30 || back=$(( back*2 > 1800 ? 1800 : back*2 ))
  echo "$(date +%F' '%T) dora_grasp exited, restart in ${back}s" >> grasp.out; sleep $back
done
rm -f grasp_supervisor.pid
