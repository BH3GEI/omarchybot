#!/bin/bash
cd "$(dirname "$0")/../.."; export DATE=2026-11-06 J2MAX=250
st(){ python3 remote.py B 'cat /tmp/newbot_home.json 2>/dev/null | head -c 5' </dev/null 2>/dev/null; }
# make sure we start from home (torque off)
[ -n "$(st)" ] && bash tools/newbot/step.sh B x_pre_home home 2>&1 | tail -1
bash tools/newbot/step.sh B x1 set 2=925 3=3077 4=2050 1=1988 2>&1 | tail -1
bash tools/newbot/step.sh B x2 set 4=2300 2>&1 | tail -1
bash tools/newbot/step.sh B x3 set 4=2050 2>&1 | tail -1
bash tools/newbot/step.sh B x_home home 2>&1 | tail -1
