#!/bin/bash
# std.sh TAG SEEDSPLIT_N [env...] : standard eval (valve_turn, memory/wm/retry, --hard 0.6, heldout), output evalsuite/out/TAG
tag=$1;shift
env "$@" $SUITE_PY suite.py run --tasks valve_turn --paths ${PATHS:-memory,wm,retry} --split heldout --n ${N:-80} ${SKIP:+--skip $SKIP} --hard 0.6 --jobs 4 --out evalsuite/out/$tag > evalsuite/out/$tag.log 2>&1
echo done >> evalsuite/out/$tag.log
