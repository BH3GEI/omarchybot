#!/bin/sh
# usage: mapping/seg.sh '{"op":"rotate","rad":0.5}' [timeout]
cd "$(dirname "$0")/.." && python3 remote.py A "~/.conda/envs/adora/bin/python - '$1' ${2:-90}" < mapping/seg_remote.py 2>&1 | grep -v setlocale
