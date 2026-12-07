#!/bin/bash
# base_step.sh DX DY: straight base move (no rotation command; forward moves use NOGUARD, <= 8 cm, arm folded), then
# lidar-register against scan_0 and read the charger. One line per step -> ~/dora-loop/base/moves.jsonl (2026-11-11).
cd ~/dora-loop; P=/home/HwHiAiUser/.conda/envs/gosim/bin/python
c0=$(cat /sys/class/power_supply/bq25700-charger/status)
[ "$c0" = "Charging" ] || { echo "charger not charging before move: $c0"; exit 3; }
d=$(NOGUARD=1 nice -n 5 $P base/drive.py $1 380 $2 2>&1 | tail -1)
sleep 1
./lidar/lidar_once.sh 15 /home/HwHiAiUser/dora-loop/lidar/scan_now.jsonl >/dev/null
r=$($P lidar/scan_tool.py reg lidar/scan_0.jsonl lidar/scan_now.jsonl ${3:-0} ${4:-0.166} 2>/dev/null)
s=$($P lidar/scan_tool.py sectors lidar/scan_now.jsonl 2>/dev/null)
c1=$(cat /sys/class/power_supply/bq25700-charger/status); o1=$(cat /sys/class/power_supply/bq25700-charger/online)
echo "{\"t\": $(date +%s), \"dx_cmd\": $1, \"dy_cmd\": $2, \"drive\": $d, \"reg\": $r, \"sectors\": $s, \"charger\": \"$c1\", \"online\": $o1}" | tee -a base/moves.jsonl
