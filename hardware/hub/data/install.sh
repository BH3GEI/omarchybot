#!/bin/sh
# Create ~/.venvs/hub-data on a bot (run there). Touches no other env.
#   sh install.sh            recorder/video/replay deps + dora-hub dora-parquet-recorder
#   sh install.sh lerobot    + lerobot 0.4.4 (last release for Python 3.11; LeRobot v3 dataset format) for export_lerobot.py
set -e
V=$HOME/.venvs/hub-data
# Python 3.11 from the adora env, which also provides the dora 1.0.0-rc.4 CLI that runs dora-control.
[ -x $V/bin/python ] || $HOME/.conda/envs/adora/bin/python3.11 -m venv $V
$V/bin/pip install -q -U pip
# dora-rs must match the daemon that runs the flow (adora CLI: 1.0.0-rc.4).
$V/bin/pip install -q "dora-rs==1.0.0rc4" pyarrow numpy av pandas \
  "git+https://github.com/dora-rs/dora-hub#subdirectory=node-hub/dora-parquet-recorder"
$V/bin/pip install -q opencv-python-headless
if [ "$1" = lerobot ]; then
  # A full `pip install lerobot==0.4.4` backtracks for a long time (old aiohttp sdists), and PyPI downloads from
  # the bots are very slow (~30 kB/s at times). Install lerobot without deps, add only what
  # lerobot.datasets needs, and let export_lerobot.py borrow torch/torchvision (2.10 CPU) from the gosim env
  # read-only (TORCH_SITE).
  $V/bin/pip install -q --no-deps lerobot==0.4.4
  $V/bin/pip install -q "datasets>=4,<5" "huggingface-hub<0.36,>=0.34.2" jsonlines "draccus==0.10.0" "einops<0.9" \
    "deepdiff<9" termcolor "packaging<26" pillow "fsspec<=2025.9.0"
fi
$V/bin/python -c "import dora, av, cv2, pyarrow, dora_parquet_recorder; print('hub-data ok', cv2.__version__, av.__version__)"
