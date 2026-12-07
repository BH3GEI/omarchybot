#!/bin/sh
# start the held-out run only after the dev round (recorded PID) has exited, so at most 6 workers run
while kill -0 $1 2>/dev/null; do sleep 10; done
exec "$(dirname "$0")/run_heldout.sh"
