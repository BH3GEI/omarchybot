#!/bin/bash
# Rebuild the two Rust dora-hub nodes (dora-object-to-pose, dora-rerun) against dora-node-api 1.0.1, on B.
# Why: the PyPI wheels (0.5.0) embed dora-node-api 0.5.0, whose register request a 1.0.x daemon drops
#   ("failed to send register request to dora-daemon: server disconnected unexpectedly", measured on B).
# Source: dora-hub @ deb4f52 (node code unmodified). Only Cargo manifests change: workspace members trimmed to these two,
# dora-node-api -> =1.0.1, and dora-rerun's rerun features drop "web_viewer" (we stream over gRPC; saves a long build).
# Runs niced (19) with 2 jobs so B's control flow keeps its CPU. Binaries: ~/hub-vision/bin/  log: ~/hub-vision/logs/build.log
set -ex
SRC=~/hub-vision/src/dora-hub
mkdir -p ~/hub-vision/src ~/hub-vision/bin
if [ ! -d $SRC ]; then
  git clone -q https://github.com/dora-rs/dora-hub $SRC
  git -C $SRC checkout -q deb4f52abe490a14ecaceda39375f3b2bb1c878d
fi
cd $SRC
git checkout -q -- Cargo.toml node-hub/dora-rerun/Cargo.toml Cargo.lock 2>/dev/null || true
python3 - <<'PY'
import re
p='Cargo.toml'; s=open(p).read()
s=re.sub(r'members = \[.*?\]', 'members = [\n    "node-hub/dora-rerun",\n    "node-hub/dora-object-to-pose",\n]', s, count=1, flags=re.S)
s=s.replace('dora-node-api = { version = "0.5.0"', 'dora-node-api = { version = "=1.0.1"')
open(p,'w').write(s)
p='node-hub/dora-rerun/Cargo.toml'; s=open(p).read()
s=s.replace('features = ["web_viewer", "image"]', 'features = ["image"]')
open(p,'w').write(s)
PY
rm -f Cargo.lock
export PATH=~/.cargo/bin:$PATH CARGO_TARGET_DIR=~/hub-vision/src/target
nice -n 19 cargo build --release -j 2 -p dora-object-to-pose
cp $CARGO_TARGET_DIR/release/dora-object-to-pose ~/hub-vision/bin/
nice -n 19 cargo build --release -j 2 -p dora-rerun
cp $CARGO_TARGET_DIR/release/dora-rerun ~/hub-vision/bin/
echo BUILD_DONE
