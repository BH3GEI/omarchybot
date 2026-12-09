#!/bin/bash
# Start the 600 s show detached: three camera recorders + dual_show.py. usage: bash run_show.sh [SECONDS] [SCALE]
# Cameras on our robot: 12 = arm A wrist, 16 = arm B wrist, 14 = chassis front (check with v4l2-ctl --list-devices).
cd "$(dirname "$0")"; PY=${PY:-python3}; S=${1:-600}; SC=${2:-1.0}
mkdir -p /tmp/dual; rm -f /tmp/dualshow.log /tmp/dora_stop /tmp/dual/run_*
for c in 12:a 16:b 14:f; do $PY cam_rec.py ${c%%:*} $((S + 12)) 1 /tmp/dual/run_${c##*:}.mp4 >/dev/null 2>&1 & done
sleep 3
$PY dual_show.py "$S" "$SC" 12 AB > /tmp/dual/show.out 2>&1
echo "EXIT $?" >> /tmp/dual/show.out
