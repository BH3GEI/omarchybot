"""Five prompt-generated tasks (see prompts/*.md for the natural-language description each came from).
Each: scene(rng,P) -> list of xml strings (world frame), P = drawn difficulty {axis: value}; draw(); check/fail on ground truth;
PLAN = the plan a taught library holds (harness DSL); ANCHOR(t0) = arm-frame point of the target (for the oracle script)."""
import math
import numpy as np
from .common import geom,body,axis_value,yaw_of,sig,quat
H=0.2308
def J(rng,a):return rng.uniform(-a,a)

# ------------------------------------------------------------------------------------------------ drawer_pull
def drawer_scene(rng,P):
    fx=0.34+J(rng,.015);cy=J(rng,.02);fr=P.get('friction',0.5)
    cab=body('cabinet',(fx+0.02+0.07,cy,0.12),geom((0.07,0.15,0.12),'0.30 0.32 0.36 1'))
    dr=body('drawer',(fx-0.01,cy,0.17),
        geom((0.01,0.13,0.05),'0.35 0.45 0.65 1',cls='prop',mass=0.4)+geom((0.015,0.006,0.04),'0.95 0.55 0.1 1',pos=(-0.025,0,0),cls='prop',mass=0.02,name='handle'),
        joint=f'<joint name="slide" type="slide" axis="1 0 0" range="-0.16 0" damping="0.5" frictionloss="{fr}" armature="0.01"/>')
    return [cab,dr]
def drawer_check(t0,t1,aux):
    o=(t1['bodies']['drawer']['world'][0]-t0['bodies']['drawer']['world'][0])*100
    return o<=-8.0,{'open_cm':round(-o,2),'sig':sig(t1)}
def drawer_fail(t0,t1,aux,info):return 'no_pull' if info['open_cm']<0.5 else 'partial_pull'

# ------------------------------------------------------------------------------------------------ door_push
def door_scene(rng,P):
    hx=0.25+J(rng,.006);hy=0.04+J(rng,.012);fr=P.get('hinge',0.01)
    door=body('door',(hx,hy,0.0),geom((0.0075,0.04,0.075),'0.50 0.30 0.15 1',pos=(0,-0.04,0.085),cls='prop',mass=0.2),
        joint=f'<joint name="hinge" type="hinge" axis="0 0 1" range="0 1.9" damping="0.02" frictionloss="{fr}" armature="0.002"/>')
    post=body('post',(hx,hy+0.013,0.11),geom((0.012,0.11),'0.92 0.92 0.92 1',typ='cylinder',extra=' contype="0" conaffinity="0"'))
    return [door,post]
def door_check(t0,t1,aux):
    a=yaw_of(t1['bodies']['door']['quat'])
    return a>=40.0,{'door_deg':round(a,1),'sig':sig(t1)}
def door_fail(t0,t1,aux,info):return 'no_push' if info['door_deg']<3 else 'partial_open'

# ------------------------------------------------------------------------------------------------ cup_push
ZH=0.065
import os as _os
_COLL=set(filter(None,_os.environ.get('DORA_TWIN_COLL','chassis,cam,cup').split(',')))-{'off'}   # = sim/twin.COLL
# the cup's free joint: x/y drag 5 N s/m against contact blow-ups (round 9); twin-clip: nothing else (the old free joint
# also took the default class's frictionloss 0.03 N m + armature 0.02 on its rotations: a tilted cup could not fall)
_J0=' frictionloss="0" armature="0"'
CUPJ=(f'<joint name="cup_x" type="slide" axis="1 0 0" damping="5"{_J0}/><joint name="cup_y" type="slide" axis="0 1 0" damping="5"{_J0}/>'
      f'<joint name="cup_z" type="slide" axis="0 0 1" damping="0"{_J0}/><joint name="cup_rot" type="ball" damping="0"{_J0}/>') if 'cup' in _COLL else '<joint name="cupfree" type="free" damping="5"/>'
def cup_scene(rng,P):
    cx,cy=0.275+J(rng,.008),-0.02+J(rng,.02);zx,zy=cx+0.10+J(rng,.01),cy+J(rng,.02);m=P.get('mass',0.08)
    cup=body('cup',(cx,cy,0.075),geom((0.035,0.075),'0.10 0.60 0.65 1',typ='cylinder',cls='prop',mass=m,extra=' condim="3" friction="0.8 0.01 0.001" solref="0.01 1" solimp="0.9 0.95 0.001"'),joint=CUPJ)
    zone=body('zone',(zx,zy,0.002),geom((ZH,ZH,0.002),'0.15 0.65 0.25 1',extra=' contype="0" conaffinity="0"'))
    return [cup,zone]
def cup_check(t0,t1,aux):
    p=np.asarray(t1['bodies']['cup']['world']);z=np.asarray(t1['bodies']['zone']['world']);held='cup' in t1.get('contacts_gripper',[])
    inside=bool(abs(p[0]-z[0])<=ZH and abs(p[1]-z[1])<=ZH);up=bool(p[2]>0.065)
    d0=np.linalg.norm(p[:2]-np.asarray(t0['bodies']['cup']['world'])[:2])
    return inside and up,{'dist_zone_cm':round(float(np.linalg.norm(p[:2]-z[:2]))*100,1),'moved_cm':round(float(d0)*100,1),'z_cm':round(float(p[2])*100,1),'held':held,'sig':sig(t1)}
def cup_fail(t0,t1,aux,info):
    if info['moved_cm']<1:return 'no_push'
    if info['z_cm']<=6.5:return 'toppled'
    return 'missed_zone'

# ------------------------------------------------------------------------------------------------ button_press
def button_scene(rng,P):
    xf=0.36+J(rng,.01);cy=J(rng,.025);lock=P.get('latch',1.0)
    wall=body('panel',(xf+0.03,cy,0.13),geom((0.03,0.12,0.13),'0.40 0.40 0.42 1'))
    btn=body('button',(xf-0.042,cy,0.12),geom((0.03,0.12),'0.85 0.10 0.10 1',typ='cylinder',cls='prop',mass=0.05),
        joint=f'<joint name="press" type="slide" axis="1 0 0" range="0 0.012" damping="1" frictionloss="{lock}" armature="0.01"/>')
    return [wall,btn]
def button_check(t0,t1,aux):
    d=(t1['bodies']['button']['world'][0]-t0['bodies']['button']['world'][0])*1000
    return d>=10.0,{'press_mm':round(d,2),'sig':sig(t1)}
def button_fail(t0,t1,aux,info):return 'no_press' if info['press_mm']<1 else 'partial_press'

# ------------------------------------------------------------------------------------------------ stack_blocks
def stack_scene(rng,P):
    from evalsuite.scenes import _box
    hb=P.get('height',0.04);dx,dy=0.24+J(rng,.015),-0.09+J(rng,.015)
    bx,by=dx+0.04+J(rng,.015),dy+0.16+J(rng,.015)
    slab=_box('block',(dx,dy,0.04),(0.04,0.01,0.04),'0.55 0.25 0.75 1',free=True,mass=0.12,yaw=rng.uniform(-0.6,0.6)+1.5708)
    base=_box('base',(bx,by,hb/2),(0.04,0.04,hb/2),'0.15 0.30 0.85 1',free=True,mass=0.3)
    return [slab,base]
def stack_check(t0,t1,aux):
    p=np.asarray(t1['bodies']['block']['world']);b=np.asarray(t1['bodies']['base']['world']);half=t0['bodies']['base']['world'][2]
    inside=bool(abs(p[0]-b[0])<=0.04 and abs(p[1]-b[1])<=0.04);above=bool(p[2]-b[2]>=half+0.009);held='block' in t1.get('contacts_gripper',[])
    d0=np.linalg.norm(p[:2]-np.asarray(t0['bodies']['block']['world'])[:2])
    return inside and above and not held,{'dxy_cm':round(float(np.linalg.norm(p[:2]-b[:2]))*100,1),'dz_cm':round(float(p[2]-b[2]-half)*100,1),'moved_cm':round(float(d0)*100,1),'held':held,'sig':sig(t1)}
def stack_fail(t0,t1,aux,info):
    if info['held']:return 'still_held'
    if info['moved_cm']<1:return 'no_pick'
    return 'missed_base' if info['dxy_cm']>4 else 'fell_off'

def A(x,y,z):return (np.array([x,y,z])).tolist()
GEN={
 'drawer_pull':dict(target=('drawer','handle'),pick=dict(colors=('yellow','orange'),kind='part'),idx=1,scene=drawer_scene,check=drawer_check,fail=drawer_fail,axis=('friction',0.5,5.0),
   text='Pull the drawer open by at least 8 cm.',fails=['crash','timeout','llm_error','no_plan','no_pull','partial_pull','skill:*','false_claim'],
   anchor=lambda t0:np.asarray(t0['bodies']['drawer']['arm'])+[-0.025,0,0],
   plan={'target':'0','object':{'motion':'free'},'steps':[{'op':'grasp','approach':'auto'},{'op':'move','dx':-0.13,'dy':0,'dz':0},{'op':'release'},{'op':'retreat'}],'success':{'kind':'moved','min_cm':3},'why':'grasp the orange handle tab and pull the drawer toward the robot'}),
 'door_push':dict(target=('door',None),pick=dict(colors=('yellow','orange'),kind='object'),idx=2,scene=door_scene,check=door_check,fail=door_fail,axis=('hinge',0.01,0.15),
   text='Push the door open by at least 40 degrees.',fails=['crash','timeout','llm_error','no_plan','no_push','partial_open','skill:*','false_claim'],
   anchor=lambda t0:np.asarray(t0['bodies']['door']['arm'])+[0,-0.04,0.085],
   plan={'target':'0','object':{'motion':'free'},'steps':[{'op':'push','dir':[1,0],'dist':0.06},{'op':'retreat'}],'success':{'kind':'moved','min_cm':3},'why':'push the brown door away from the robot with closed jaws'}),
 'cup_push':dict(target=('cup',None),pick=dict(colors=('cyan',),kind='object'),idx=3,scene=cup_scene,check=cup_check,fail=cup_fail,axis=('mass',0.08,0.8),
   text='Push the teal cup into the green zone.',fails=['crash','timeout','llm_error','no_plan','no_push','toppled','missed_zone','skill:*','false_claim'],
   anchor=lambda t0:np.asarray(t0['bodies']['cup']['arm']),
   plan={'target':'0','object':{'motion':'free'},'steps':[{'op':'push','dir':[1,0],'dist':0.06},{'op':'retreat'}],'success':{'kind':'moved','min_cm':3},'why':'push the cup 8 cm ahead over the green zone'}),
 'button_press':dict(target=('button',None),pick=dict(colors=('red',),kind='object'),idx=4,scene=button_scene,check=button_check,fail=button_fail,axis=('latch',1.0,12.0),
   text='Press the red button all the way in.',fails=['crash','timeout','llm_error','no_plan','no_press','partial_press','skill:*','false_claim'],
   anchor=lambda t0:np.asarray(t0['bodies']['button']['arm']),
   plan={'target':'0','object':{'motion':'free'},'steps':[{'op':'push','dir':[1,0],'dist':0.014},{'op':'retreat'}],'success':{'kind':'moved','min_cm':1},'why':'push the red button straight in with closed jaws'}),
 'stack_blocks':dict(plan_fn=lambda t0,plan:dict(plan,steps=[dict(st,dz=round(st['dz']+2*t0['bodies']['base']['world'][2]-0.04,4)) if st['op']=='move' else st for st in plan['steps']]),target=('block',None),pick=dict(colors=('purple',),kind='object',min_top=7),idx=5,scene=stack_scene,check=stack_check,fail=stack_fail,axis=('height',0.04,0.08),
   text='Pick up the purple block and stack it on the blue base.',fails=['crash','timeout','llm_error','no_plan','no_pick','still_held','missed_base','fell_off','skill:*','false_claim'],
   anchor=lambda t0:np.asarray(t0['bodies']['block']['arm']),
   plan={'target':'0','object':{'motion':'free'},'steps':[{'op':'grasp','approach':'auto'},{'op':'lift','dz':0.07},{'op':'move','dx':0.04,'dy':0.16,'dz':-0.025},{'op':'release'},{'op':'retreat'}],'success':{'kind':'placed','min_cm':10},'why':'carry the purple slab onto the blue base and let go'}),
}
