#!/bin/sh
# Mac side: forward each bot's loopback MCP endpoint (127.0.0.1:8808 on the bot) to the Mac.
#   hub/control/tunnel.sh [A|B|AB]   -> A on 127.0.0.1:8818, B on 127.0.0.1:8828 (foreground; Ctrl-C closes all)
# jump-host is only the jump host; the MCP server, tools and controller all run on the robot.
fwd(){ ssh -N -J ${JUMP_HOST:?set JUMP_HOST} -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
         -o ServerAliveCountMax=3 -L 127.0.0.1:$1:127.0.0.1:8808 HwHiAiUser@$2 & }
trap 'kill $(jobs -p) 2>/dev/null' INT TERM EXIT
case "${1:-AB}" in *A*) fwd 8818 ${BOT_A_IP:?set BOT_A_IP};; esac
case "${1:-AB}" in *B*) fwd 8828 ${BOT_B_IP:?set BOT_B_IP};; esac
wait
