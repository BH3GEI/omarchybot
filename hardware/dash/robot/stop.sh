#!/bin/bash
# Stop the streamer started by start.sh (only that pid).
cd ~/dora-stream
if [ -f frpc.pid ]; then F=$(cat frpc.pid); kill -0 "$F" 2>/dev/null && grep -q frpc-stream /proc/$F/cmdline && kill "$F" && echo "stopped frpc $F"; rm -f frpc.pid; fi
[ -f stream.pid ] || { echo "not running"; exit 0; }
P=$(cat stream.pid)
if kill -0 "$P" 2>/dev/null && grep -q streamer.py /proc/$P/cmdline; then
  kill "$P"; for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$P" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$P" 2>/dev/null && kill -9 "$P"
  echo "stopped $P"
else echo "stale pid $P"; fi
rm -f stream.pid
