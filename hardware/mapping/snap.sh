#!/bin/sh
# usage: mapping/snap.sh out.jpg   (head camera frame from A while the mapping flow runs)
cd "$(dirname "$0")/.." && python3 remote.py A '~/.conda/envs/gosim/bin/python -' < mapping/snap_remote.py >/dev/null 2>&1 && python3 remote.py A 'cat /tmp/mapA/snap.jpg' </dev/null 2>/dev/null > "$1"
