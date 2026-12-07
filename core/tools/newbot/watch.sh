#!/bin/bash
# watch.sh: read-only health watch of both robots every 10 min. Logs to evidence/newbots/watch.log.
# A running ~/dora-loop/motion.pid counts as the arm owner (it holds torque between moves).
# Robots are expected to be in continuous motion: alert if the daemon is missing or its state is stale.
# WATCH_RELAXED=1 (while another agent owns the arms): skip the torque-owner and daemon-missing alerts.
# Exits (so the session is notified) on: servo temp >=56, torque on with no arm lock held, streamer/frpc missing 3 checks in a row, or charger offline.
cd "$(dirname "$0")/../.."; L=evidence/newbots/watch.log; miss_A=0; miss_B=0
while true; do
 for B in A B; do
  r=$(timeout 90 python3 remote.py $B "pgrep -x frpc >/dev/null && echo FRP; grep -q ONLINE=1 /sys/class/power_supply/bq25700-charger/uevent && echo CHG; curl -sf -m 5 -o /dev/null 127.0.0.1:8890/snap.npz && echo CAM; flock -n /tmp/newbot_arm.lock true && echo FREE; [ -f ~/dora-loop/motion.pid ] && kill -0 \$(cat ~/dora-loop/motion.pid) 2>/dev/null && echo LOOP && python3 -c \"import json,time;rd=lambda: json.load(open('/tmp/dora_motion_state.json'));r=[(max(v['temp'] for v in rd()['joints'].values() if v['temp']<90),time.sleep(1.2))[0] for _ in range(3)];print('AGE',int(time.time()-rd()['t']),'T',min(r),'Q 1')\" || timeout 60 flock /tmp/newbot_arm.lock /home/HwHiAiUser/.conda/envs/gosim/bin/python -c \"
import sys,glob;sys.path.insert(0,'/home/HwHiAiUser/calibrate-so101');import test_chassis_and_arm as T
def _arm(p):
    with T.ServoBus(p) as b:return b.ping(1) is not None
port=next(p for p in sorted(glob.glob('/dev/serial/by-id/usb-1a86*')) if _arm(p))
with T.ServoBus(port) as b:print('T',max(b.read1(i,T.ADDR_PRESENT_TEMP) for i in range(1,7)),'Q',sum(b.read1(i,40) for i in range(1,7)))
\"" </dev/null 2>/dev/null | tr '\n' ' ')
  echo "$(date '+%F %T') $B $r" >> $L
  t=$(echo "$r" | sed -n 's/.*T \([0-9]*\).*/\1/p'); q=$(echo "$r" | sed -n 's/.*Q \([0-9]*\).*/\1/p')
  [ -n "$t" ] && [ "$t" -ge 56 ] && { echo "ALERT $B temp $t"; exit 1; }
  [ -z "$WATCH_RELAXED" ] && [ -n "$q" ] && [ "$q" -gt 0 ] && echo "$r" | grep -q FREE && ! echo "$r" | grep -q LOOP && { echo "ALERT $B torque on with no arm owner"; exit 1; }
  [ -z "$WATCH_RELAXED" ] && echo "$r" | grep -q FRP && ! echo "$r" | grep -q LOOP && { echo "ALERT $B motion daemon not running: $r"; exit 1; }
  a=$(echo "$r" | sed -n 's/.*AGE \([0-9]*\).*/\1/p'); [ -n "$a" ] && [ "$a" -gt 420 ] && { echo "ALERT $B motion state stale ${a}s"; exit 1; }
  if echo "$r" | grep -q "FRP.*CAM"; then eval miss_$B=0; else eval miss_$B=\$\(\( miss_$B + 1 \)\); fi
  [ "$(eval echo \$miss_$B)" -ge 3 ] && { echo "ALERT $B unreachable/streamer down x3: $r"; exit 1; }
  echo "$r" | grep -q FRP && ! echo "$r" | grep -q CHG && { echo "ALERT $B charger offline (cable unplugged?)"; exit 1; }
 done
 sleep 600
done
