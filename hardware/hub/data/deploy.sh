#!/bin/sh
# Copy hub/data to a bot (~/dora-control-hub-data) via the dora-control SSH jump.  usage: deploy.sh A|B
set -e; cd "$(dirname "$0")"
COPYFILE_DISABLE=1 tar -cf - --exclude __pycache__ py *.py *.yml *.sh seed 2>/dev/null | python3 ../../remote.py "$1" 'mkdir -p ~/dora-control-hub-data && tar -xf - -C ~/dora-control-hub-data && ls ~/dora-control-hub-data'
