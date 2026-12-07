#!/bin/bash
# Mac side: open the Rerun viewer on robot B's vision flow. Nothing is computed here; B streams, the Mac only displays.
#   hub/vision/view.sh
# 1) SSH local forward Mac:9876 -> B:127.0.0.1:9876 (rerun --serve-grpc on B) through the jump-host jump host
# 2) Rerun viewer 0.24.1 (must match the rerun 0.24 compiled into dora-rerun 0.5.0) attached to it
set -e
B=HwHiAiUser@${BOT_B_IP:?set BOT_B_IP}
ssh -J ${JUMP_HOST:?set JUMP_HOST} -o ExitOnForwardFailure=yes -fN -L 9876:127.0.0.1:9876 $B
trap 'pkill -f "9876:127.0.0.1:9876 $B" || true' EXIT
uvx --from rerun-sdk==0.24.1 rerun rerun+http://127.0.0.1:9876/proxy
