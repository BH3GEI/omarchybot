#!/bin/sh
# usage: run_horiz.sh <error-mode> <perceive|oracle> [seed]  -> runs the REAL valve_horiz.py on the twin, prints valve angle
cd "$(dirname "$0")";MODE=$1;SRC=$2;SEED=${3:-0}
pkill -f "server.py --scene" ;sleep 1
.venv/bin/python server.py --scene valve --error $MODE --seed $SEED --rate ${RATE:-1} > out/server-$MODE.log 2>&1 &
sleep 5
export DORA_SIM=http://127.0.0.1:8877 VALVE_OUT=$PWD/out/valve;P=$PWD/.venv/bin/python
cd ../core
if [ "$SRC" = perceive ]; then
  $P bot.py goto B 0.24 0.03 0.20 p=.35 >/dev/null 2>&1
  C=$($P -c "
import sys;sys.path.insert(0,'../sim');import check_lever as c,valve_bot as vb,numpy as np
img,D,i,r=vb.Cam().read('pre');L=vb.lever(img,D,i,r);a,b=np.array(L['ends'])
root,tip=(a,b) if a[0]>b[0] else (b,a)   # root = end farther from B
print(*np.round(L['ctr'],4),*np.round(root[:2],4))" 2>/dev/null)
else
  C=$(curl -s localhost:8877/sim/truth | $P -c "
import json,sys,numpy as np;t=json.load(sys.stdin);r=np.array(t['bodies']['valve_lever']['arm']);print(r[0]-0.032,r[1],r[2],r[0],r[1])")
fi
echo "grip/pivot: $C"
$P valve_horiz.py $C 2>&1 | grep -v -i warn | tail -${TAIL:-6}
curl -s localhost:8877/sim/truth | $P -c "import json,sys;t=json.load(sys.stdin);print('RESULT mode=$MODE src=$SRC seed=$SEED valve_deg',t['valve_deg'],'sim_t',t['time'],'contacts',t['contacts_gripper'])"
