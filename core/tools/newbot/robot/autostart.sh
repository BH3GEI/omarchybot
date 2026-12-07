#!/bin/bash
# autostart.sh [boot]: start the camera streamer, the motion supervisor and (if GRASP_ARGS exists) the grasp supervisor.
# Idempotent: start.sh checks its pid, both supervisors hold flocks. Honours ~/dora-loop/STOP (and STOP_GRASP).
# Installed as crontab '@reboot ~/dora-loop/autostart.sh boot'. Robot name comes from ~/dora-loop/BOT.
cd ~/dora-loop; L=~/dora-loop/autostart.log
[ "$1" = boot ] && sleep 45   # let USB serial, camera and network settle
BOT=$(cat ~/dora-loop/BOT 2>/dev/null) || { echo "$(date +%F' '%T) no BOT file" >> $L; exit 1; }
echo "$(date +%F' '%T) autostart $BOT $1" >> $L
bash ~/dora-stream/start.sh >> $L 2>&1
[ -f STOP ] && { echo "STOP present, arm not started" >> $L; exit 0; }
setsid nohup ./run_motion.sh $BOT >> $L 2>&1 < /dev/null &
if [ -f GRASP_ARGS ] && [ ! -f STOP_GRASP ]; then
  sleep 20
  setsid nohup ./run_grasp.sh $BOT $(cat GRASP_ARGS) >> $L 2>&1 < /dev/null &
fi
