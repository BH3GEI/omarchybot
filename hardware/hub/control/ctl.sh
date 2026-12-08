#!/bin/bash
# hub-control lifecycle on a bot, dora 1.0.1 (~/.venvs/hub-control). Private coordinator/daemon on their own
# ports and store, so `dora run` flows, other agents' `dora up` (default 6013, ~/.dora store) and this never mix.
#   ctl.sh up | down | status
#   ctl.sh start sim [A|B]      loopback hardware (flow-sim.yml), name hubctl-sim
#   ctl.sh start real A|B       real hardware (flow.yml), name hubctl-real  (stop the legacy flow first!)
#   ctl.sh stop sim|real        graceful: STOP event -> controller.stop() -> ports closed; SIGTERM after 5 s
#   ctl.sh list | logs <name> [node] | restart <name> <node>
#   ctl.sh env                  print exports for dynamic nodes / raw dora commands
set -euo pipefail
cd "$(dirname "$0")"
VENV=$HOME/.venvs/hub-control
export PATH=$VENV/bin:$PATH DORA_COORDINATOR_PORT=6213 DORA_DAEMON_LOCAL_LISTEN_PORT=53391
# fixed daemon zenoh endpoint: with --zenoh-no-multicast, dynamic nodes only receive large (shm/zenoh) payloads such
# as `state` when DORA_ZENOH_CONNECT names it (measured: without it the dynamic `script` node gets no inputs)
ZENOH=127.0.0.1:7461
STORE=$HOME/.hub-control/coordinator.redb
declare -A ARM=([A]=5B8E112751 [B]=5B79015346) BASE=([A]=5B79015830 [B]=5B79016073)   # keep in sync with hardware/deploy.py PORTS
port(){ echo /dev/serial/by-id/usb-1a86_USB_Single_Serial_$1-if00; }
running(){ pgrep -f "$VENV/bin/dora $1" >/dev/null; }
case "${1:-status}" in
  up)
    mkdir -p "$(dirname "$STORE")" logs
    running coordinator || { setsid nohup dora coordinator --port $DORA_COORDINATOR_PORT --store redb:$STORE >logs/coordinator.log 2>&1 </dev/null & sleep 2; }
    running daemon || { setsid nohup dora daemon --coordinator-port $DORA_COORDINATOR_PORT --local-listen-port $DORA_DAEMON_LOCAL_LISTEN_PORT --zenoh-no-multicast --zenoh-listen $ZENOH >logs/daemon.log 2>&1 </dev/null & sleep 3; }
    dora list ;;
  down)   dora down --coordinator-port $DORA_COORDINATOR_PORT ;;
  status) pgrep -af "$VENV/bin/dora (coordinator|daemon)" || echo "not up"; dora list 2>/dev/null || true ;;
  start)
    case "${2:?sim|real}" in
      sim)  mkfifo fake-kbd.fifo 2>/dev/null || true
            dora start flow-sim.yml --name hubctl-sim --detach --env BOT=${3:-A} ;;
      real) b=${3:?A|B}
            dora start flow.yml --name hubctl-real --detach --env BOT=$b --env ARM_PORT=$(port ${ARM[$b]}) --env BASE_PORT=$(port ${BASE[$b]}) ;;
    esac ;;
  stop)    dora stop "hubctl-${2:?sim|real}" --grace-duration 5s ;;
  list)    dora list ;;
  logs)    dora logs "${2:?name}" ${3:+--node $3} --tail "${TAIL:-40}" ;;
  restart) dora node restart "${3:?node}" -d "${2:?name}" ;;
  env)     echo "export PATH=$VENV/bin:\$PATH DORA_COORDINATOR_PORT=$DORA_COORDINATOR_PORT DORA_DAEMON_LOCAL_LISTEN_PORT=$DORA_DAEMON_LOCAL_LISTEN_PORT DORA_ZENOH_CONNECT=tcp/$ZENOH DORA_ZENOH_MULTICAST=off" ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
