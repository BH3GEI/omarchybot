#!/bin/bash
# batch.sh BOT NAME SPECFILE  -- run a pose/capture sequence ON the robot (survives ssh drops), then fetch results.
# SPECFILE lines:  TAG pose-args...        e.g.  v1_2050_1988 set 2=925 3=3077 4=2050 1=1988
#                  TAG home                (home is always appended if the last line is not 'home')
#                  -   set 4=2300          (TAG '-' = move without capture)
# Output: data/real/BOT/$DATE/wrist/TAG.{npz,joints.json,jpg}; log in .../NAME.log. env: DATE, J2MAX (default 250)
# (no set -e: grep with no match would silently abort the fetch)
cd "$(dirname "$0")/../.."
BOT=$1;NAME=$2;SPEC=$3;DATE=${DATE:-$(date +%F)};J2MAX=${J2MAX:-250}
D=data/real/$BOT/$DATE/wrist;mkdir -p $D
grep -qE '^[^ ]+ home' <(tail -1 $SPEC) || { echo "last line must be 'TAG home'" >&2; exit 2; }
R=/tmp/batch_$NAME
# robot-side runner
RUN=$(cat <<EOF
set -u;cd $R;PY=/home/HwHiAiUser/.conda/envs/gosim/bin/python
while read -r tag args; do
  [ -z "\$tag" ] && continue
  echo "\$(date +%s) \$tag \$args" >> log
  if ! J2MAX=$J2MAX \$PY /tmp/pose.py \$args > out_\$tag.txt 2>&1; then echo "FAIL \$tag" >> log; cat out_\$tag.txt >> log;
     [ "\$args" != home ] && J2MAX=$J2MAX \$PY /tmp/pose.py home >> log 2>&1; break; fi
  if [ "\$tag" != - ]; then
    sleep 1
    for i in 1 2 3 4 5; do curl -sf -m 10 127.0.0.1:8890/snap.npz -o \$tag.npz && [ -s \$tag.npz ] && break; sleep 2; done
    cp /tmp/newbot_state.json \$tag.joints.json
    \$PY - \$tag <<'PY' >> log 2>&1
import sys,numpy as np,cv2,json
t=sys.argv[1];z=np.load(t+'.npz')
np.savez(t+'.pk.npz',color_jpg=np.frombuffer(cv2.imencode('.jpg',z['color_bgr'],[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes(),np.uint8),
         depth_png=np.frombuffer(cv2.imencode('.png',z['depth_mm'])[1].tobytes(),np.uint8),intrinsics=z['intrinsics'],t=z['t'])
PY
  fi
done < spec
echo DONE >> log
EOF
)
if [ -z "$FETCH_ONLY" ]; then python3 remote.py $BOT "rm -rf $R; mkdir -p $R; cat > $R/bundle.tar; cd $R; tar xf bundle.tar; cp pose.py /tmp/pose.py; nohup setsid bash run.sh > run.out 2>&1 < /dev/null & echo started" \
  < <(T=$(mktemp -d); cp tools/newbot/pose.py $T/; cp $SPEC $T/spec; printf '%s\n' "$RUN" > $T/run.sh; tar cf - -C $T pose.py spec run.sh) 2>&1 | grep -v setlocale; fi
# poll
if [ -n "$FETCH_ONLY" ]; then python3 remote.py $BOT "cd $R && for f in *.npz; do case \$f in *.pk.npz) continue;; esac; t=\${f%.npz}; [ -f \$t.pk.npz ] || /home/HwHiAiUser/.conda/envs/gosim/bin/python -c \"import sys,numpy as np,cv2;t=sys.argv[1];z=np.load(t+'.npz');np.savez(t+'.pk.npz',color_jpg=np.frombuffer(cv2.imencode('.jpg',z['color_bgr'],[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes(),np.uint8),depth_png=np.frombuffer(cv2.imencode('.png',z['depth_mm'])[1].tobytes(),np.uint8),intrinsics=z['intrinsics'],t=z['t'])\" \$t; done; echo packed" </dev/null 2>&1 | grep -v setlocale; fi
for i in $(seq 1 240); do
  sleep 15
  s=$(python3 remote.py $BOT "tail -2 $R/log 2>/dev/null" </dev/null 2>/dev/null || true)
  echo "$s" | grep -q DONE && break
done
python3 remote.py $BOT "cat $R/log" </dev/null 2>/dev/null > $D/$NAME.log || true
python3 remote.py $BOT "cd $R && tar cf - *.pk.npz *.joints.json 2>/dev/null" </dev/null 2>/dev/null | tar xf - -C $D
grep -E "FAIL|STOP" $D/$NAME.log && echo "BATCH HAD FAILURES (see $D/$NAME.log)" || true
sim/.venv/bin/python - "$D" <<'PY' 2>&1 | grep -v Warn
import sys,glob,os,numpy as np,cv2
for f in glob.glob(sys.argv[1]+'/*.pk.npz'):
    z=np.load(f);out=f[:-7]+'.npz'
    np.savez_compressed(out,color_bgr=cv2.imdecode(z['color_jpg'],cv2.IMREAD_COLOR),depth_mm=cv2.imdecode(z['depth_png'],cv2.IMREAD_UNCHANGED),intrinsics=z['intrinsics'],t=z['t']);os.remove(f)
PY
# previews
sim/.venv/bin/python - "$D" "$SPEC" <<'PY' 2>&1 | grep -v Warn
import sys,numpy as np,cv2,os
D,spec=sys.argv[1:]
for l in open(spec):
    t=l.split()[0] if l.strip() else '-'
    f=f'{D}/{t}.npz'
    if t=='-' or not os.path.exists(f) or os.path.getsize(f)==0:continue
    z=np.load(f);d=z['depth_mm'];rgb=z['color_bgr'][...,::-1]
    dv=cv2.applyColorMap(255-np.clip(d/3000*255,0,255).astype(np.uint8),cv2.COLORMAP_JET);dv[d==0]=0
    cv2.imwrite(f'{D}/{t}.jpg',np.hstack([rgb[...,::-1],cv2.resize(dv,(rgb.shape[1],rgb.shape[0]))]))
    v=d[d>0];print('%s depth valid %.2f median %.2f m'%(t,(d>0).mean(),np.median(v)/1000))
PY
