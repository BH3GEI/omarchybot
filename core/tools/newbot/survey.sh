#!/bin/bash
# survey.sh PREFIX : pan/tilt sweep with the elbow on its hard stop (accurate FK), then home
cd "$(dirname "$0")/../.."; export DATE=2026-11-06 J2MAX=250
for j4 in 2050 2300; do for j1 in 1588 1788 1988 2188 2388; do
 bash tools/newbot/step.sh B $1_${j4}_$j1 set 2=925 3=3077 4=$j4 1=$j1 2>&1 | tail -1
done; done
bash tools/newbot/step.sh B $1_home home 2>&1 | tail -1
