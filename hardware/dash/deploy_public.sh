#!/bin/bash
# Deploy streamer + keyed public port + user-level frpc to both bots. Secrets: dash/.secrets (gitignored), frp token from ../the robot setup notes.
cd "$(dirname "$0")"
FRP_TOKEN=$(grep -oE 'TokenStart[A-Za-z0-9-]+TokenEnd' ../the robot setup notes | head -1); . ./.secrets
for spec in "A ${PORT_A:?set PORT_A} dora-a-stream" "B ${PORT_B:?set PORT_B} dora-b-stream"; do set -- $spec
  bash deploy_robot.sh $1 >/dev/null 2>&1
  sed -e "s/__FRP_TOKEN__/$FRP_TOKEN/" -e "s/__NAME__/$3/" -e "s/__PORT__/$2/" robot/frpc-stream.toml.tmpl | python3 ../remote.py $1 'umask 077; cat > ~/dora-stream/frpc-stream.toml' 2>/dev/null
  printf %s "$STREAM_KEY" | python3 ../remote.py $1 'umask 077; cat > ~/dora-stream/key' 2>/dev/null
  python3 ../remote.py $1 'cd ~/dora-stream && ./stop.sh; sleep 1; ./start.sh' </dev/null 2>&1 | grep -v setlocale
done
