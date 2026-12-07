#!/bin/bash
# Copy robot/ files to ~/dora-stream on a bot: ./deploy_robot.sh A
cd "$(dirname "$0")"
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C robot streamer.py start.sh stop.sh index.html | python3 ../remote.py "${1:?bot A|B}" 'mkdir -p ~/dora-stream && tar xf - -C ~/dora-stream && rm -f ~/dora-stream/._* && ls ~/dora-stream'
