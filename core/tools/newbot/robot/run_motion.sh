#!/bin/bash
# supervisor: keeps dora_motion.py running (restarts after a crash with back-off) until ~/dora-loop/STOP exists
cd ~/dora-loop; exec 9>supervisor.lock; flock -n 9 || { echo "supervisor already running"; exit 1; }
BOT=$1; PY=/home/HwHiAiUser/.conda/envs/gosim/bin/python; back=30
echo $$ > supervisor.pid
while [ ! -f STOP ] && [ ! -f /tmp/dora_stop ]; do
  t0=$(date +%s); $PY dora_motion.py $BOT >> motion.out 2>&1
  [ $(( $(date +%s) - t0 )) -gt 600 ] && back=30 || back=$(( back*2 > 1800 ? 1800 : back*2 ))
  echo "$(date +%F' '%T) dora_motion exited, restart in ${back}s" >> motion.out; sleep $back
done
rm -f supervisor.pid
