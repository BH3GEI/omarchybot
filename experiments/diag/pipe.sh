#!/bin/bash
# pipe.sh TAG [env...] : twin-pipe standard eval (valve_turn, --hard 0.6, heldout from 1000), output evalsuite/out/TAG
# PATHS (default wm), N (default 40), JOBS (default 3). Run detached on the compute host: sim/teach/bg.sh evalsuite/out/TAG.run diag/pipe.sh TAG ...
tag=$1;shift
mkdir -p evalsuite/out
env "$@" $SUITE_PY suite.py run --tasks valve_turn --paths ${PATHS:-wm} --split heldout --n ${N:-40} --hard 0.6 --jobs ${JOBS:-3} --out evalsuite/out/$tag > evalsuite/out/$tag.log 2>&1
echo done >> evalsuite/out/$tag.log
