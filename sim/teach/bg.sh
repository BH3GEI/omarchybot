#!/bin/bash
# bg.sh LOG CMD... : start CMD detached (nohup, stdin /dev/null, stdout+stderr -> LOG) and print its PID (also in LOG.pid).
# Through drun: lead/drun.sh ${HOST:?set HOST to the compute host} teach 'cd ~/dora/wt/teach; DORA_SKILL=student sim/teach/bg.sh sim/teach/out/x.log $PY ...'
# (never `cd X && nohup ... &`: that backgrounds a subshell which keeps ssh's stdout and drun waits for it)
log=$1; shift; mkdir -p "$(dirname "$log")"
nohup "$@" > "$log" 2>&1 < /dev/null &
echo $! | tee "$log.pid"
