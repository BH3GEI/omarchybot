#!/bin/bash
cd "$(dirname "$0")/../.."; export DATE=2026-11-06 J2MAX=250
for s in "h1 2050" "h2 2400" "h3 2050" "h4 1700" "h5 2050"; do set -- $s
 bash tools/newbot/step.sh B $1 set 2=925 3=3077 1=1988 4=$2 2>&1 | tail -1; done
bash tools/newbot/step.sh B h_home home 2>&1 | tail -1
