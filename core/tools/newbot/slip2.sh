#!/bin/bash
cd "$(dirname "$0")/../.."; export DATE=2026-11-06 J2MAX=250
bash tools/newbot/step.sh B x1 set 4=2050 2>&1 | tail -1
bash tools/newbot/step.sh B x2 set 4=2300 2>&1 | tail -1
bash tools/newbot/step.sh B x3 set 4=2050 2>&1 | tail -1
bash tools/newbot/step.sh B x_home home 2>&1 | tail -1
