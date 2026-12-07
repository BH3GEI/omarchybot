"""Orbit-view hand for the viewer (render-time only: nothing here touches the MuJoCo model, so physics and the wrist camera
are untouched). The twin's physical hand is B's real jaws (sim/twin.real_jaws: two white boxes rf_fixed / rf_moving,
calibrated from the real wrist images) and the wrist camera case cam_box; the yellow URDF jaw meshes (group 2) are
the SO-101 drawing, have no collision and sit elsewhere, so the orbit view hides them (OPT_*) and draws a mount that
connects the real parts to the wrist servo instead:
  camera bracket  plate between the camera case and the wrist-roll servo (they are ~1 cm apart in the model)
  jaw block       block at the back of the fingers, reaching into the servo
add(scn,m,d) appends the pieces to a scene after Renderer.update_scene; option(col) gives the matching MjvOption."""
import numpy as np,mujoco
RGBA=np.array([0.62,0.62,0.66,1.0],np.float32)

def _aabb(m,d,g,F):
    Rf=d.xmat[F].reshape(3,3);pf=d.xpos[F];c=Rf.T@(d.geom_xpos[g]-pf);R=Rf.T@d.geom_xmat[g].reshape(3,3)
    if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
        i=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]]
    else:
        s=m.geom_size[g];v=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])*s
    w=(R@np.asarray(v).T).T+c;return w.min(0),w.max(0)

class Mount:
    """pieces as boxes in the gripper_frame_link frame, measured once from the model (all parts rigid in that frame
    except the moving finger, which only sets the block's extent at the model's reference pose)"""
    def __init__(s,m):
        s.ok=False
        try:
            s.F=m.body('gripper_frame_link').id;cam=m.geom('cam_box').id;fx=m.geom('rf_fixed_vis').id;mv=m.geom('rf_moving_vis').id
        except KeyError:return
        gl=m.body('gripper_link').id
        servo=[g for g in range(m.ngeom) if m.geom_bodyid[g]==gl and m.geom_group[g]==1 and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
        if not servo:return
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        sl,sh=_aabb(m,d,servo[0],s.F);cl,ch=_aabb(m,d,cam,s.F);fl,fh=_aabb(m,d,fx,s.F);ml,mh=_aabb(m,d,mv,s.F)
        s.boxes=[]
        def box(lo,hi):s.boxes.append(((np.asarray(lo)+hi)/2,(np.asarray(hi)-lo)/2))
        # camera bracket: a plate from the camera case's point nearest the servo to the servo's point nearest the case,
        # as wide as the case is long (capped at 3.6 cm), 6 mm thick
        Rf=d.xmat[s.F].reshape(3,3);pf=d.xpos[s.F]
        cc=Rf.T@(d.geom_xpos[cam]-pf);Rc=Rf.T@d.geom_xmat[cam].reshape(3,3);hc=m.geom_size[cam]
        sc=(sl+sh)/2;p1=cc+Rc@np.clip(Rc.T@(sc-cc),-hc,hc);p2=np.clip(cc,sl,sh)
        p2=p2+(p2-p1)/max(np.linalg.norm(p2-p1),1e-6)*0.006   # 6 mm into the servo
        u=p2-p1;L=np.linalg.norm(u)
        if L>0.003:
            u/=L;w=Rc[:,0]-u*(u@Rc[:,0]);w/=np.linalg.norm(w);v=np.cross(u,w)
            s.plates=[((p1+p2)/2,np.c_[w,v,u],np.array([min(hc[0],0.018),0.003,L/2]))]
        else:s.plates=[]
        # jaw block: behind both finger bases, from inside the servo to the outer finger face
        bz=min(fl[2],ml[2]);box((min(fl[0],ml[0],sh[0]-0.008),min(fl[1],ml[1]),bz-0.006),(max(fh[0],mh[0]),max(fh[1],mh[1]),bz+0.014))
        s.ok=True
    def add(s,scn,d,rgba=RGBA):
        if not s.ok:return
        Rf=d.xmat[s.F].reshape(3,3);pf=d.xpos[s.F]
        for c,R,h in [(c,np.eye(3),h) for c,h in s.boxes]+s.plates:
            if scn.ngeom>=scn.maxgeom:return
            g=scn.geoms[scn.ngeom];mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_BOX,h,pf+Rf@c,(Rf@R).flatten(),rgba);g.category=mujoco.mjtCatBit.mjCAT_DECOR
            scn.ngeom+=1

def option():
    """orbit view: everything but the URDF jaw meshes (group 2)"""
    o=mujoco.MjvOption();o.geomgroup[2]=0;return o

class Collision:
    """'显示碰撞体' variant of the orbit view: what the physics sees. Robot collision geoms red (group 3, the
    disabled URDF jaw boxes stay hidden), robot drawing faded, world geoms without collision faded and cyan, contacts."""
    def __init__(s,m):
        s.m=m;s.rgba=m.geom_rgba.copy();s.mat=m.geom_matid.copy();bid=m.body('B').id
        def inB(b):
            while b>0:
                if b==bid:return True
                b=m.body_parentid[b]
            return False
        s.new=m.geom_rgba.copy();s.newmat=m.geom_matid.copy()
        for g in range(m.ngeom):
            col=bool(m.geom_contype[g] or m.geom_conaffinity[g])
            if inB(m.geom_bodyid[g]):
                if m.geom_group[g]==3:s.new[g]=[0.95,0.15,0.1,0.7] if col else [0,0,0,0];s.newmat[g]=-1
                elif not col:s.new[g][3]=0.22
            elif not col and m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_PLANE:s.new[g]=[0.2,0.85,0.9,0.25];s.newmat[g]=-1
        s.o=mujoco.MjvOption();s.o.geomgroup[3]=1;s.o.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=1
    def __enter__(s):
        s.cw=(s.m.vis.scale.contactwidth,s.m.vis.scale.contactheight)
        s.m.geom_rgba[:]=s.new;s.m.geom_matid[:]=s.newmat;s.m.vis.scale.contactwidth=s.cw[0]*0.25;s.m.vis.scale.contactheight=s.cw[1]*0.25;return s
    def __exit__(s,*a):s.m.geom_rgba[:]=s.rgba;s.m.geom_matid[:]=s.mat;s.m.vis.scale.contactwidth,s.m.vis.scale.contactheight=s.cw
