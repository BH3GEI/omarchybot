#!/bin/bash
# tools_critic/launch.sh <tag> <gen.py args...>   start one detached generator on the mini, log to tools_critic/out/logs/<tag>.log, print its PID
cd "$(dirname "$0")/.." && mkdir -p tools_critic/out/logs
tag=$1; shift
DORA_WM_WORKERS=1 nohup $PY tools_critic/gen.py "$@" > tools_critic/out/logs/$tag.log 2>&1 < /dev/null &
echo "$tag $!" | tee -a tools_critic/out/logs/pids
