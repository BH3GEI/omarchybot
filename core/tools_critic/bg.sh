#!/bin/bash
# tools_critic/bg.sh <tag> '<command>'   detached run on the mini (log tools_critic/out/logs/<tag>.log, PID appended to logs/pids)
cd "$(dirname "$0")/.." && mkdir -p tools_critic/out/logs
nohup bash -c "$2" > tools_critic/out/logs/$1.log 2>&1 < /dev/null &
echo "$1 $!" | tee -a tools_critic/out/logs/pids
