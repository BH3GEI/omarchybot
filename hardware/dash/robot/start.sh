#!/bin/bash
# Start the dora camera/status streamer (127.0.0.1:8890). Idempotent.
cd ~/dora-stream
if [ -f stream.pid ] && kill -0 "$(cat stream.pid)" 2>/dev/null && grep -q streamer.py /proc/$(cat stream.pid)/cmdline; then
  echo "already running pid $(cat stream.pid)"; exit 0
fi
export OCTOS_CAMERA_COLOR_FORMAT=BGR OCTOS_CAMERA_OUTPUT_COLOR_FIX=swap_rb OCTOS_CAMERA_GAIN=4
# per-robot overrides, e.g. A's Orbbec delivers MJPG (already BGR): OCTOS_CAMERA_OUTPUT_COLOR_FIX=
[ -f ~/dora-stream/env ] && { set -a; . ~/dora-stream/env; set +a; }
nohup /home/HwHiAiUser/.venvs/orbbec-cam/bin/python -u ~/dora-stream/streamer.py >> ~/dora-stream/stream.log 2>&1 < /dev/null &
echo $! > stream.pid
echo "started pid $!"
# public relay (frp -> keyed port 8891), only if configured
if [ -f ~/dora-stream/frpc-stream.toml ]; then
  if [ -f frpc.pid ] && kill -0 "$(cat frpc.pid)" 2>/dev/null && grep -q frpc-stream /proc/$(cat frpc.pid)/cmdline; then echo "frpc already running"
  else nohup /usr/local/bin/frpc -c ~/dora-stream/frpc-stream.toml >/dev/null 2>&1 </dev/null & echo $! > frpc.pid; echo "frpc pid $!"; fi
fi
