# rotscan.sh BOT DIR DEG TAG : rotate base by DEG (wheel odometry) then pan sweep with wrist captures
BOT=$1;DIR=$2;DEG=$3;TAG=$4;S=${SCRATCH:-/tmp/dora-scratch}; mkdir -p "$S"
python3 remote.py $BOT "cat > /tmp/rot.py && cd /tmp && /home/HwHiAiUser/.conda/envs/gosim/bin/python rot.py $DIR $DEG 2>&1 | tr '\r' '\n' | grep 完成" < $S/rot.py 2>&1 | grep -v setlocale
[ -z "$TAG" ] && exit 0
for t in ${PANS:-2338 1988 1638}; do bash $S/step.sh $BOT ${TAG}_pan$t set 1=$t 2>&1 | grep -v setlocale | grep -v '^{'; done
bash $S/step.sh $BOT ${TAG}_home set 1=${PHOME:-1988} 2>&1 | grep STOP; true
