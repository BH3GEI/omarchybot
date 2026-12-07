"""look.py OUT SEED [VARIANT] [--policy teacher] : one (seed, variant) of the valve plan; at every final4 step save the
wrist RGB, the wrist depth (black = invalid) and two close-up third-person views of the jaws and the lever (side: along
the stem; top), plus a text line with the label and the lever-frame grasp point. For looking, not for data."""
import sys,os,json,math,argparse
sys.path[:0]=['harness','../sim','.']
from pathlib import Path
import numpy as np
from PIL import Image
ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('seed',type=int);ap.add_argument('variant',type=int,nargs='?',default=0)
ap.add_argument('--scene',default='valve');ap.add_argument('--policy',default='teacher');ap.add_argument('--student',default='');a=ap.parse_args()
import evalsuite.scenes
import mujoco
from env import SimEnv
from router import Harness
from evalsuite.worker import LibMemory
import executor,final4
from skills import SkillError
TASK='Turn the orange valve lever up by 90 degrees.'
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
def setup():
    env=SimEnv(a.scene,a.seed,'random');lines=[]
    h=Harness(env,None,LibMemory('plans/valve_turn.json',TASK,True),log=lambda *x:(lines.append(' '.join(map(str,x))),print(*x,flush=True)),llm_budget=0,use_wm=False)
    _,segs,_=h.survey();plan,_=h.mem.get(TASK,segs);ref=next(g for g in segs if g['id']==plan['target'])
    return env,h,segs,plan,ref
env,h,segs,plan,ref=setup();vs=h.screen(plan,ref,segs=segs)
if a.variant:env.tw.render.close();env.tw.render=None;env,h,segs,plan,ref=setup()   # one live renderer per process
v=vs[a.variant];print('variant',v)
n=[0];txt=[]   # close-ups reuse the twin's own renderer: a second GL context broke the wrist camera (target_lost)
def close_up(az,el,dist=0.16):
    c=mujoco.MjvCamera();c.lookat[:]=env.tw.d.geom('lever').xpos;c.distance=dist;c.azimuth=az;c.elevation=el
    o=mujoco.MjvOption();o.geomgroup[2]=0;o.geomgroup[3]=1   # collision geoms on, URDF jaw meshes off
    R=env.tw.render;R.update_scene(env.tw.d,c,o);return R.render().copy()
def pairs():
    m,d=env.tw.m,env.tw.d;nm=lambda g:m.geom(g).name or f'{m.body(m.geom_bodyid[g]).name}#{g}'
    return sorted({tuple(sorted((nm(c.geom1),nm(c.geom2)))) for c in d.contact[:d.ncon] if 'lever' in nm(c.geom1)+nm(c.geom2) or 'valve' in nm(c.geom1)+nm(c.geom2)})
def rec(sk,k,e,ctx):
    f=env.frame();d=f.depth.astype(float);vis=np.where(d>0,255-np.clip((d-100)/600*255,0,255),0).astype(np.uint8)
    yaw=math.degrees(env.tw.d.joint('base_yaw').qpos[0])
    img=np.concatenate([np.concatenate([f.rgb[::2,::2][:180,:240] if False else np.asarray(Image.fromarray(f.rgb).resize((480,272))),np.stack([np.asarray(Image.fromarray(vis).resize((480,272)))]*3,-1)],1),
                        np.concatenate([np.asarray(Image.fromarray(close_up(yaw+90,0)).resize((480,272))),np.asarray(Image.fromarray(close_up(yaw+180,-60)).resize((480,272)))],1)],0)
    Image.fromarray(img).save(out/f'{a.seed}_{a.variant}_{n[0]:02d}.png')
    l=dict(i=n[0],k=k,label_mm=np.round(final4.label(env.tw)*1000,1).tolist(),lever=final4.lever_frame(env.tw),contacts=env.tw._gripper_contacts(),jaw=env.raw()['6'],
           valid=round(float((f.depth>0).mean()),3),pairs=pairs(),clr=final4.clearances(env.tw),deg=round(math.degrees(env.tw.d.joint('valve').qpos[0]),1))
    txt.append(l);print('LOOK',json.dumps(l),flush=True);n[0]+=1
est=final4.TeacherEst(env) if a.policy=='teacher' else __import__('student').Est(a.student)
h.sk.final=final4.Final(est,rec=rec)
try:executor.run(h.sk,plan,v,ref,segs=segs)
except SkillError as e:print('skill error',e.info)
print('final deg',env.truth().get('valve_deg'));print('hist',json.dumps(h.sk.final.hist))
(out/f'{a.seed}_{a.variant}.json').write_text(json.dumps(dict(variant=v,steps=txt,hist=h.sk.final.hist,deg=env.truth().get('valve_deg'))))
