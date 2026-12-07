#!/bin/bash
# Start the Mac dashboard in the background: ./start.sh [A,B]
cd "$(dirname "$0")"; mkdir -p logs
if [ -f dash.pid ] && kill -0 "$(cat dash.pid)" 2>/dev/null; then echo "already running pid $(cat dash.pid): http://127.0.0.1:8899"; exit 0; fi
nohup python3 -u server.py --bots "${1:-A,B}" >> logs/dash.log 2>&1 < /dev/null &
echo $! > dash.pid; echo "started pid $!: http://127.0.0.1:8899"
