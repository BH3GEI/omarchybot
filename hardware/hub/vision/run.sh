#!/bin/bash
# Run the vision test flow on robot B (everything executes on B).
#   ~/hub-vision/app/run.sh [seconds=600]      logs: ~/hub-vision/logs/  (dora run output: flow.log)
# Refuses to start (exit 3) while another process may be using the wrist Orbbec; never kills anything.
# Viewer on the Mac: see view.sh next to this file.
set -u
DUR=${1:-600}
V=~/.venvs/hub-vision; APP=$(cd "$(dirname "$0")" && pwd); LOG=~/hub-vision/logs
mkdir -p $LOG

# --- is the Orbbec free? -------------------------------------------------------------------------------------------
busdev=$(lsusb -d 2bc5: | awk '{print $2"/"substr($4,1,3)}' | head -1)
[ -z "$busdev" ] && { echo "Orbbec not on USB"; exit 3; }
if fuser -s /dev/bus/usb/$busdev 2>/dev/null; then echo "Orbbec busy: $(fuser -v /dev/bus/usb/$busdev 2>&1 | tail -n +2)"; exit 3; fi
if pgrep -f 'orbbec-cam/bin/python' >/dev/null; then echo "Orbbec busy: an orbbec-cam python (depth.py / perceive helper) is running"; exit 3; fi
recent=$(find /tmp -maxdepth 1 -name 'codex-depth-*' -mmin -${QUIET_MIN:-10} 2>/dev/null | head -1)
[ -n "$recent" ] && { echo "Orbbec in active use: depth.py captured within ${QUIET_MIN:-10} min ($recent)"; exit 3; }

# --- rerun gRPC server on B (buffers; the Mac viewer attaches through an SSH forward) ----------------------------------
if ! pgrep -f 'rerun.*--serve-grpc' >/dev/null; then
  setsid nohup $V/bin/rerun --serve-grpc --port 9876 --server-memory-limit 300MB > $LOG/rerun-server.log 2>&1 < /dev/null &
  sleep 3
fi

cd "$APP"
exec $V/bin/dora run flow_vision.yml --stop-after ${DUR}s > $LOG/flow.log 2>&1
