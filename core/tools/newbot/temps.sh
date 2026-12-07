#!/bin/bash
# temps.sh [MAXC]: wait until every arm servo on B is below MAXC (default 44), printing the temperatures
cd "$(dirname "$0")/../.."; MAX=${1:-44}
while true; do
 t=$(python3 remote.py ${BOT:-B} "/home/HwHiAiUser/.conda/envs/gosim/bin/python -c \"
import sys,glob;sys.path.insert(0,'/home/HwHiAiUser/calibrate-so101');import test_chassis_and_arm as T
def _arm(p):
    with T.ServoBus(p) as b:return b.ping(1) is not None
port=next(p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if _arm(p))
with T.ServoBus(port) as b:print(max(b.read1(i,T.ADDR_PRESENT_TEMP) for i in range(1,7)))
\"" </dev/null 2>/dev/null | tail -1)
 echo "$(date +%T) max $t"; [ -n "$t" ] && [ "$t" -lt "$MAX" ] && break; sleep 60
done
