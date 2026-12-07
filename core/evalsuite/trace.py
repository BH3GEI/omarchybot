"""Episode recorder for the viewer (viz/). Off unless DORA_TRACE=<dir> is set; then each suite episode writes
<dir>/<task>-<path>-<seed>/ with
  model.mjb        the episode's MuJoCo model (after the seed / difficulty draw), for offline rendering
  qpos.npz         t (sim s) and qpos sampled every SAMPLE ticks (default 5 = 0.1 s)
  events.jsonl     one line per event, in sim time: log lines of the harness, commands sent, frames seen
  img/NNNN.jpg     the wrist frames the robot actually perceived (camera noise included), and Set-of-Mark overlays
  row.json         the suite row (written by the worker)
  live.npy         (DORA_TRACE_LIVE=N only) [t, qpos...] of the latest sample, rewritten every N samples; events.jsonl is
                   line-buffered so a reader can follow the episode while it runs
The recorder only reads state (qpos copies, the frames the robot already asked for, the log text): with the variable
set, episodes are identical to unrecorded ones; without it, no code here runs."""
import os,json,time
from pathlib import Path
import numpy as np

SAMPLE=int(os.environ.get('DORA_TRACE_SAMPLE','5'))
LIVE=int(os.environ.get('DORA_TRACE_LIVE','0'))
FRC=os.environ.get('DORA_TRACE_FRC','')=='1'      # also record ctrl + actuator_force per sample (diagnosis of turns; read only)
NOIMG=os.environ.get('DORA_TRACE_NOIMG','')=='1'  # skip the jpg frames (bulk runs)   # >0: also overwrite live.npy (t + qpos) every LIVE samples, for the "在线运行" live view

def wanted():return bool(os.environ.get('DORA_TRACE'))

class Trace:
    def __init__(s,env,name):
        s.dir=Path(os.environ['DORA_TRACE'])/name;(s.dir/'img').mkdir(parents=True,exist_ok=True)
        s.env=env;s.ev=open(s.dir/'events.jsonl','w',buffering=1);s.t=[];s.q=[];s.c=[];s.f=[];s.n=0;s.nimg=0;s.w0=time.time()
        import mujoco;mujoco.mj_saveModel(env.tw.m,str(s.dir/'model.mjb'),None);s._m=env.tw.m
        m=env.tw.m
        names=[m.joint(j).name for j in range(m.njnt)]
        s.meta=dict(nq=int(m.nq),joints={n:int(m.jnt_qposadr[j]) for j,n in enumerate(names)},sample_s=SAMPLE*env.TICK_STEPS*float(m.opt.timestep))
        s.sample()
    def emit(s,_k,**kw):
        s.ev.write(json.dumps(dict(t=round(float(s.env.clock()),3),w=round(time.time()-s.w0,2),k=_k,**kw),default=float)+'\n')
    def sample(s):
        d=s.env.tw.d;s.t.append(float(d.time));s.q.append(d.qpos.copy())
        if FRC:s.c.append(d.ctrl.copy());s.f.append(d.actuator_force.copy())
        if LIVE and len(s.q)%LIVE==1:
            tmp=s.dir/'live.tmp.npy';np.save(tmp,np.concatenate([[s.t[-1]],s.q[-1]]));os.replace(tmp,s.dir/'live.npy')
    def tick(s):
        s.n+=1
        if s.n%SAMPLE==0:s.sample()
    def log(s,*a):s.emit('log',text=' '.join(str(x) for x in a))
    def cmd(s,c):
        k=c.get('kind');x={kk:c[kk] for kk in ('joints','pose','velocity','duration','speed') if kk in c}
        s.emit('cmd',cmd=k,**x)
    def img(s,rgb,tag):
        if NOIMG:return
        from PIL import Image
        i=s.nimg;s.nimg+=1;f=f'img/{i:04d}.jpg'
        im=Image.fromarray(np.asarray(rgb));im.thumbnail((424,240));im.save(s.dir/f,quality=80)
        s.emit('img',tag=tag,f=f)
    def install_som(s):
        """record the Set-of-Mark overlays the agent / memory see (wraps perception.som; same return value)"""
        import perception as pc
        orig=pc.som
        def som(frame,segs,*a,**k):
            out=orig(frame,segs,*a,**k)
            try:s.img(out,'som')
            except Exception:pass
            return out
        pc.som=som
    def close(s,row=None):
        s.sample();s.ev.close()
        np.savez_compressed(s.dir/'qpos.npz',t=np.array(s.t),q=np.array(s.q),**(dict(ctrl=np.array(s.c),frc=np.array(s.f)) if FRC else {}))
        if s.env.tw.m is not s._m:s.meta['model_replaced']=True
        (s.dir/'meta.json').write_text(json.dumps(s.meta))
        if row is not None:(s.dir/'row.json').write_text(json.dumps(row,default=float))
