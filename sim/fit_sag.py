"""fit_sag.py: elbow encoder-to-link compliance (twin.Sag) from B's plane-calibration frames (2026-11-06).

Real: tools/newbot/planecal.py fitted one rigid model (joint offsets + camera mount + world planes) to 24 wrist depth
frames (evidence/newbots/B_planecal.json). Per frame, the floor normal it predicts vs the one observed gives a pitch
residual. Six views were taken twice, with the elbow on its hard stop (s_a_*, j3 3071-3073, load ~-30) and holding
itself 50-57 ticks off it (s_b_*, j3 3016-3022, load 276-300). The rigid model cannot explain the difference: that is
the sag the encoder does not see. target = median pitch(s_b) - median pitch(s_a).
Twin: server.Twin is posed at the same views (joint angles of the planecal model; the elbow the same number of ticks
from the twin's stop), settled with the servos holding; hidden sag = link angle - encoder angle (= twin.Sag offset).
SAG_K = the elbow torque the twin's servo carries at the s_b poses / the real sag, i.e. away from the stop the twin
sags as much as the real arm did. Near the stop the twin's sag is capped by the stop (the s_b poses are only 4.5-5 deg
from it in encoder terms, so the twin reproduces ~4.7 of the 6 deg there). -> sim/sag.json with --write.
Then every frame is compared: |real pitch residual - twin hidden sag| (the rigid fit absorbs a common offset, so
both are taken relative to the median of the stop frames)."""
import sys,os,json,glob,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'core';sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'tools/newbot')]
os.environ.setdefault('BOT','B');os.chdir(ROOT)
import numpy as np
import planecal as PC,twin,server
from scipy.spatial.transform import Rotation as Ro
STOP=3073   # B's elbow hard stop (raw), the s_a frames

def real_frames():
    x=np.array(json.load(open('evidence/newbots/B_planecal.json'))['x']);dl=PC.base.copy();dl[1:4]+=x[:3]
    H,tx_,ty_=x[9:12];nf=-Ro.from_rotvec([tx_,ty_,0]).apply([0,0,1.])
    TAGS=[os.path.basename(f)[:-12] for f in sorted(glob.glob('data/real/B/2026-11-06/wrist/[stc]*.joints.json')) if 'home' not in f]+['g2_back']
    out=[]
    for t in TAGS:
        j=json.load(open(f'data/real/B/2026-11-06/wrist/{t}.joints.json'))['joints'];raw={k:v['pos'] for k,v in j.items()}
        _,o=PC.frame(t);q=PC.A.q(raw)+dl;p,R=PC.kin.CHAIN.forward(q);Rc=R@Ro.from_rotvec(x[3:6]).as_matrix()@PC.Rx0
        nc=Rc.T@nf;no=o['floor']['n'];pitch=math.degrees(math.atan2(no[2],no[1])-math.atan2(nc[2],nc[1]))
        out.append(dict(tag=t,raw=raw,load3=j['3'].get('load'),q=q,pitch=(pitch+180)%360-180))
    return out

def twin_hidden(F,k):
    """hidden elbow sag (deg) of the twin at each frame's pose"""
    twin.SAG_K=k;tw=server.Twin('empty',0,'none',render=False,slip='none');hi=tw.m.jnt_range[tw.m.joint('elbow_flex').id][1];out=[]
    for f in F:
        q=f['q'].copy();q[2]=hi-(STOP-f['raw']['3'])*twin.kin.TICK if hasattr(twin,'kin') else hi-(STOP-f['raw']['3'])*2*math.pi/4095
        for i in range(5):
            kk=str(i+1);sv=tw.servo[kk];sv.goal=sv.sp=tw.q2raw(kk,q[i]);sv.v=0;tw.d.qpos[tw.qadr[i]]=q[i]
        tw.step(1000)
        out.append(math.degrees(tw.d.qpos[tw.qadr[2]]-tw.raw2q('3',tw.present('3'))))
    return np.array(out)

if __name__=='__main__':
    F=real_frames();P=np.array([f['pitch'] for f in F]);A=np.array([f['tag'].startswith('s_a') for f in F]);B=np.array([f['tag'].startswith('s_b') for f in F])
    target=np.median(P[B])-np.median(P[A]);print(f'real pitch residual: stop frames median {np.median(P[A]):+.2f} deg, off-stop (s_b) {np.median(P[B]):+.2f} deg -> sag {target:.2f} deg')
    twin.SAG_K=None;tw=server.Twin('empty',0,'none',render=False,slip='none')
    hi=tw.m.jnt_range[tw.m.joint('elbow_flex').id][1];T=[]
    for f in [f for f,b in zip(F,B) if b]:
        q=f['q'].copy();q[2]=hi-(STOP-f['raw']['3'])*2*math.pi/4095
        for i in range(5):kk=str(i+1);sv=tw.servo[kk];sv.goal=sv.sp=tw.q2raw(kk,q[i]);sv.v=0;tw.d.qpos[tw.qadr[i]]=q[i]
        tw.step(1000);T.append(abs(tw.d.actuator_force[tw.aid[2]]))
    K=round(float(np.median(T)/math.radians(abs(target))),2);print(f'twin elbow servo torque at s_b {np.median(T):.3f} Nm -> SAG_K {K} Nm/rad')
    for k in (None,K):
        h=twin_hidden(F,k);d=np.median(h[B])-np.median(h[A])
        e=np.abs((P-np.median(P[A]))-(h-np.median(h[A])))   # both relative to the stop frames (the rigid fit absorbs a common offset)
        print(f'SAG_K {str(k):5s}: twin hidden sag stop {np.median(h[A]):+.2f}, s_b {np.median(h[B]):+.2f} -> {d:.2f} deg (real {target:.2f}) | per-frame |real - twin| median {np.median(e):.2f} deg (stop s_a {np.median(e[A]):.2f}, off-stop s_b {np.median(e[B]):.2f}, other 12 frames {np.median(e[~(A|B)]):.2f})')
    if '--write' in sys.argv:json.dump(dict(k_elbow=K,target_deg=round(float(target),2),twin_deg=round(float(d),2),note='fit_sag.py, B 2026-11-06 s_a/s_b planecal frames'),open(HERE/'sag.json','w'),indent=1)
