#!/bin/zsh
# pull harness/out back from a compute host (drun's pull filter misses nested out/ dirs here)
rsync -a -e 'ssh -o ControlPath=none' --max-size=20m ${1:?host}:dora/wt/wmfit/harness/out/ ${0:A:h}/out/
