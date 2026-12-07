#!/bin/bash
# One-shot setup of ~/.venvs/hub-vision on robot B (all compute stays on the robot).
# Run on B:  bash install.sh   (log: ~/hub-vision/logs/install.log)
set -ex
V=~/.venvs/hub-vision
test -x $V/bin/python || ~/.conda/envs/gosim/bin/python3.11 -m venv $V   # only borrows the interpreter; gosim untouched
mkdir -p ~/hub-vision/weights ~/hub-vision/logs
P=$V/bin/pip
$P install -U pip wheel
$P install --index-url https://download.pytorch.org/whl/cpu torch torchvision
$P install dora-rs==1.0.1 dora-rs-cli==1.0.1 "numpy>=2" opencv-python-headless pyarrow
$P install ultralytics onnx onnxruntime
# dora-hub nodes; --no-deps: dora-rerun's deps (urdf loader, robot-descriptions) are unused here, rerun-sdk pinned below
$P install --no-deps dora-yolo==0.5.0 dora-pyorbbecksdk==0.5.0 dora-object-to-pose==0.5.0 dora-rerun==0.5.0
$P install rerun-sdk==0.24.1   # same rerun as compiled into dora-rerun 0.5.0 (rerun crate 0.24)
# pyorbbecsdk has no aarch64 wheel on PyPI: copy the known-good 1.3.1 build (SDK 1.10.16) from the orbbec-cam venv
SP=$V/lib/python3.11/site-packages; SRC=~/.venvs/orbbec-cam/lib/python3.11/site-packages
cp -a $SRC/pyorbbecsdk.cpython-311-aarch64-linux-gnu.so $SRC/libOrbbecSDK.so* $SRC/libdepthengine.so* $SRC/liblive555.so $SRC/libob_usb.so $SRC/pyorbbecsdk-1.3.1.dist-info $SP/
ls $SRC | grep -i -E "extension|OrbbecSDKConfig" && cp -a $SRC/extensions $SRC/OrbbecSDKConfig*.xml $SP/ 2>/dev/null || true
$P list
echo INSTALL_DONE
