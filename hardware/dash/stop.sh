#!/bin/bash
# Stop the Mac dashboard and its ssh tunnels.
cd "$(dirname "$0")"
[ -f dash.pid ] || { echo "not running"; exit 0; }
P=$(cat dash.pid)
if kill -0 "$P" 2>/dev/null; then
  kill "$P"; for i in $(seq 20); do kill -0 "$P" 2>/dev/null || break; sleep 0.25; done
  kill -0 "$P" 2>/dev/null && kill -9 "$P"
fi
# tunnels are children of the dashboard; clean up any left behind (only our own forward specs)
pkill -f -- '-L 127.0.0.1:1889[12]:127.0.0.1:8890' 2>/dev/null
rm -f dash.pid; echo "stopped"
