# usage: step.sh BOT TAG pose-args...   (moves, then grabs a wrist frame to data/real/BOT/2026-11-05/wrist/TAG.npz)
BOT=$1;TAG=$2;shift 2;S="$(cd "$(dirname "$0")" && pwd)"
D=data/real/$BOT/${DATE:-2026-11-05}/wrist;mkdir -p $D
out=$(python3 remote.py $BOT "cat > /tmp/pose.py && cd /tmp && J2MAX=${J2MAX:-400} /home/HwHiAiUser/.conda/envs/gosim/bin/python pose.py $*" < $S/pose.py 2>&1 | grep -v setlocale); echo "$out"; echo "$out" | grep -q '^{"1"' || { echo "POSE FAILED: $TAG"; exit 1; }
for k in 1 2 3 4; do python3 remote.py $BOT 'for i in 1 2 3; do curl -sf -m 10 127.0.0.1:8890/snap.npz && break; sleep 2; done' </dev/null > $D/$TAG.npz 2>/dev/null; [ -s $D/$TAG.npz ] && break; sleep 3; done
for k in 1 2 3 4; do python3 remote.py $BOT 'cat /tmp/newbot_state.json' </dev/null > $D/$TAG.joints.json 2>/dev/null; [ -s $D/$TAG.joints.json ] && break; sleep 3; done
sim/.venv/bin/python -c "
import numpy as np,cv2,sys
z=np.load('$D/$TAG.npz');d=z['depth'] if 'depth' in z.files else z['depth_mm'];rgb=z['rgb'] if 'rgb' in z.files else z['color_bgr'][...,::-1];v=d[d>0]
dv=cv2.applyColorMap(255-np.clip(d/3000*255,0,255).astype(np.uint8),cv2.COLORMAP_JET);dv[d==0]=0
cv2.imwrite('$D/$TAG.jpg',np.hstack([rgb[...,::-1],cv2.resize(dv,(rgb.shape[1],rgb.shape[0]))]))
print('$TAG depth valid %.2f median %.2f m'%((d>0).mean(),np.median(v)/1000))"
