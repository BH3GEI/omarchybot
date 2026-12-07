#!/bin/sh
# diagnosis on TRAINING seeds only (62000+ sd 0.06 wider than the twin's 0.04; 63000+ sd 0.04)
cd "$(dirname "$0")/../.."
P=sim/.venv/bin/python
$P phase3/followup3/diag_first.py --seeds 62000-62047 --error-sd 0.06 --tag diag_D_sd06 > phase3/out/fu3/diag_D_sd06.log 2>&1
$P phase3/followup3/diag_first.py --seeds 63000-63047 --error-sd 0.04 --tag diag_D_sd04 > phase3/out/fu3/diag_D_sd04.log 2>&1
