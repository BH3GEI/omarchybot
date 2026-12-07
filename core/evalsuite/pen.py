"""Per-episode penetration (geometric penetration) and step-speed statistics (twin-mj4b). Off unless DORA_PEN=1; then the worker adds
row['pen']. Reads state only (contact list, mj_geomDistance, geom velocities): episodes are unchanged.
Categories (depth = -dist in mm, max over the episode; n1/n5 = controller ticks (20 ms) deeper than 1 / 5 mm):
  robot    real contacts robot collision geom <-> world (includes the real jaws, and the camera case when COLL has cam)
  jaw      the subset of `robot` on the real jaws (rf_fixed / rf_moving)
  world    real contacts world <-> world (props on the table, the cup, the door)
  housing  the wrist camera case as drawn (cam_box, no collision unless COLL=cam) vs world collision geoms, every 5 ticks
           (what clip_results called 相机壳插进按钮/杯子; same measure as viz/tools/clipdiag.py 'housing')
fast: max over ticks of (one physics step's travel of a collision geom) / (its smallest AABB half-extent); speculative
contacts only act on a geom when this exceeds 1 (MuJoCo 4 docs, computation/speculative). n_fast = ticks with any >1.
speed: phys_s = wall seconds inside physics stepping, steps = physics steps; sim_per_wall = sim s / phys_s."""
import os,time
import numpy as np

def wanted():return os.environ.get('DORA_PEN','') not in ('','0')

class Pen:
    def __init__(s,env):
        import mujoco;s.mj=mujoco;s.env=env;m=env.tw.m;s.m=m
        R=env._root;s.rob=np.array([R[g]=='B' for g in range(m.ngeom)])
        s.jaw=np.array([m.geom(g).name in ('rf_fixed','rf_moving') for g in range(m.ngeom)])
        s.cam=[g for g in range(m.ngeom) if m.geom(g).name=='cam_box']
        col=(m.geom_contype!=0)|(m.geom_conaffinity!=0)
        s.wcol=[g for g in range(m.ngeom) if col[g] and not s.rob[g] and m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_PLANE]
        s.fastg=[g for g in range(m.ngeom) if col[g] and (s.rob[g] or m.body_dofnum[m.geom_bodyid[g]]>0)]
        he=m.geom_aabb.reshape(-1,6)[:,3:];s.minhe=np.maximum(he.min(1),1e-4)
        s.rbound=m.geom_rbound.copy();s.dt=float(m.opt.timestep)
        s.st={k:dict(depth=0.0,n1=0,n5=0) for k in ('robot','jaw','world','housing')}
        s.n=0;s.fast=0.0;s.n_fast=0;s.phys_s=0.0;s.steps=0;s.v6=np.zeros(6);s.ft=np.zeros(6)
    def _upd(s,k,depth):
        x=s.st[k];x['depth']=max(x['depth'],depth);x['n1']+=depth>0.001;x['n5']+=depth>0.005
    def tick(s,phys_s,steps):
        s.phys_s+=phys_s;s.steps+=steps;s.n+=1;d=s.env.tw.d;m=s.m
        dep={'robot':0.0,'jaw':0.0,'world':0.0}
        for c in d.contact[:d.ncon]:
            g1,g2=c.geom1,c.geom2;p=-float(c.dist)
            r1,r2=s.rob[g1],s.rob[g2]
            if r1 and r2:continue
            if r1 or r2:
                dep['robot']=max(dep['robot'],p)
                if s.jaw[g1] or s.jaw[g2]:dep['jaw']=max(dep['jaw'],p)
            else:dep['world']=max(dep['world'],p)
        for k,v in dep.items():s._upd(k,v)
        if s.cam and s.n%5==0:
            h=0.0
            for g in s.wcol:
                dist=s.mj.mj_geomDistance(m,d,s.cam[0],g,0.01,s.ft)
                if dist<0:h=max(h,-dist)
            s._upd('housing',h)
        f=0.0
        for g in s.fastg:
            s.mj.mj_objectVelocity(m,d,s.mj.mjtObj.mjOBJ_GEOM,g,s.v6,0)
            f=max(f,s.dt*(np.linalg.norm(s.v6[3:])+np.linalg.norm(s.v6[:3])*s.rbound[g])/s.minhe[g])
        s.fast=max(s.fast,f);s.n_fast+=int(f>1)
    def row(s):
        out={k:dict(depth_mm=round(v['depth']*1000,2),n1=v['n1'],n5=v['n5']) for k,v in s.st.items()}
        sim=s.steps*s.dt
        sb=getattr(getattr(s.mj,'mjtEnableBit',None),'mjENBL_SPECULATIVE',None)
        out.update(mujoco=s.mj.__version__,spec=bool(sb is not None and s.m.opt.enableflags&int(sb)),ticks=s.n,fast=round(s.fast,3),n_fast=s.n_fast,steps=s.steps,phys_s=round(s.phys_s,2),
                   sim_per_wall=round(sim/s.phys_s,3) if s.phys_s else None,us_per_step=round(1e6*s.phys_s/s.steps,1) if s.steps else None)
        return out
