#!/bin/bash
# yawfix.sh DIR DEG TAG: rotate B by DEG (odometry), capture at the reference pose (j4=2300, j1=1988), print wall yaw
S=${SCRATCH:-/tmp/dora-scratch}; mkdir -p "$S"
cd "$(dirname "$0")/../.."
[ "$2" != 0 ] && python3 remote.py B "cat > /tmp/rot.py && cd /tmp && /home/HwHiAiUser/.conda/envs/gosim/bin/python rot.py $1 $2 2>&1 | tr '\r' '\n' | grep 完成" < tools/newbot/rot.py 2>&1 | grep -v setlocale
DATE=2026-11-06 bash $S/step.sh B $3 set 2=925 3=3077 4=2300 1=1988 2>&1 | tail -1
sim/.venv/bin/python tools/newbot/wallyaw.py data/real/B/2026-11-06/wrist/$3.npz 2>&1 | grep -v Warn
