#!/bin/zsh
# tools_critic/wait.sh <dir-on-mini> <n> : poll (<= 540 s) until <dir> has n json files, then print a status line
end=$((SECONDS+540))
until [ $SECONDS -ge $end ]; do
  c=$(ssh -o ControlPath=none ${HOST:?set HOST to the compute host} "ls ~/dora/wt/critic/$1 2>/dev/null | grep -c json")
  [ "$c" -ge "$2" ] && break; sleep 40
done
ssh -o ControlPath=none ${HOST:?set HOST to the compute host} "cd ~/dora/wt/critic; echo files \$(ls $1 | grep -c json) err \$(ls $1 | grep -c err); ps -o pid=,etime= -p \$(awk '{print \$2}' tools_critic/out/logs/pids | tr '\n' ,)0; uptime"
