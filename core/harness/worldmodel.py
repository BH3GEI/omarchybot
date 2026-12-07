"""World model: a physics belief built from what the robot perceived, used to IMAGINE a plan before running it.

belief_xml(...)  real2sim: the twin's robot (same arm/gripper/servos/controller) + support planes + obstacles
                 voxelised from the perceived point clouds + the target as a primitive with the motion model the agent
                 asserted (free body / hinge about a pivot+axis / fixed). Nothing comes from the simulator's ground truth.
imagine(...)     runs the SAME executor code (skills.py through the real controller gate) in that belief, from the
                 robot's present joints, for each plan variant x kinematic-error particle; returns predicted success
                 and failure modes. Perception inside a rollout is emulated eye-in-hand: target surface points are seen
                 through the particle's TRUE camera pose and mapped back through the planning model, so the 2-4 cm model
                 error shows up in imagination exactly as it does on the robot.
Particles: joint-zero errors on joints 2-4 ~ N(model, sigma); update() reweights them from what really happened."""
import os,sys,math,json,time,copy
import numpy as np
from env import ROOT,SimEnv
import kin
import taskdef
from geom import Model,FLOOR_Z,X_R,X_t,DEPTH_SCALE
from skills import Skills,SkillError,unit,rot
import twin

H=twin.H
def _w(p):return np.asarray(p,float)+[0,0,H]   # arm frame -> twin world (base at home)

def voxels(P,size=0.015,cap=350):
    k=np.unique(np.floor(np.asarray(P)/size).astype(int),axis=0)
    if len(k)>cap:k=k[np.random.default_rng(0).choice(len(k),cap,replace=False)]
    return (k+0.5)*size

def target_geom(seg,ext_min=0.008):
    """oriented box (centre, R, half sizes) from the target's points; the hidden side gets a thickness prior"""
    P=np.asarray(seg['P']);c=P.mean(0);U=np.linalg.svd(P-c,full_matrices=False)[2];R=U.T
    if os.environ.get('DORA_WM_GRAVBOX','1')!='0' and abs(R[2,0])<0.9 and np.ptp((P-c)@R[:,0])>2.5*np.ptp((P-c)@R[:,1]):
        # elongated, not vertical: box axes = long axis, horizontal across it, (near) vertical. The PCA cross-section of a
        # bar seen from above and one side mixes its width and height (lever 8x16 mm -> 13x7 mm PCA box, so the side
        # approach's fixed finger hit the box in imagination but not in the twin); gravity-aligned it reads 7x12 mm.
        a=R[:,0];b=np.cross([0,0,1.0],a);b/=np.linalg.norm(b);R=np.c_[a,b,np.cross(a,b)]
    if np.linalg.det(R)<0:R[:,2]*=-1
    q=(P-c)@R;lo,hi=np.percentile(q,2,0),np.percentile(q,98,0);h=np.maximum((hi-lo)/2,ext_min/2)
    # least extent (depth) is partly unseen: at least half the narrow side. A full square section (the old prior) made
    # an 8x16 mm lever 13x13 mm in belief, so the approaching finger pressed it down and imagination predicted slips
    # that never happened (calibrate.py, seed 0: oblique imagined 7 deg vs 88 deg in the twin)
    seen=h[2];h[2]=max(h[2],0.5*min(h[0],h[1],0.02))
    # the camera sees the box from above: the unseen thickness lies BELOW the visible surface, not around it
    # (centred on the surface, half of it stuck up through the real top and the approaching finger hit it)
    n=R[:,2] if R[2,2]>=0 else -R[:,2]
    return c+R@((hi+lo)/2)-n*(h[2]-seen),R,h

def on_self(Q,margin=0.03):
    """points on the robot's own chassis (twin.build's chassis box, arm frame) + margin: a survey view sees B's own deck
    front; as belief obstacles those points sat on the chassis and pushed the base 2.7 cm before the rollout began
    (calibrate.py seed 18: every belief view then saw the scene 3 cm off and lost the target)"""
    Q=np.atleast_2d(Q);return (Q[:,0]<twin.DECK_X+margin)&(Q[:,0]>-0.18-margin)&(np.abs(Q[:,1])<0.13+margin)&(Q[:,2]<margin)

VOX=0.01;REACH=0.30
def obstacle_voxels(segs,tgt,tree):
    """everything perceived except the target, as 1 cm voxels within REACH of the target, each coloured by the mean
    colour of its points. Imagination perceives the belief with the robot's own rendering + segmentation, so what the
    camera can mistake for the target must be there with its colour. Before: 350 voxels drawn at random from the whole
    survey, so A's body + the pipe beside the lever got ~55 scattered cubes and floor remnants floated above the floor.
    Dropped: flat, wide segments (support remnants: floor seen through a view whose kinematic error tilts it out of the
    plane fit); they are not obstacles, and the belief has its own floor."""
    c0=np.asarray(tgt['P']).mean(0);P=[];C=[];E=[]
    for s in segs:
        if s['id']==tgt['id'] or s.get('parent')==tgt['id']:continue
        ext=s.get('ext_cm',[0,0,0])
        if ext[2]<0.5 and ext[0]>8 and abs(s.get('axis',[0,0,0])[2])<0.3:continue   # flat support remnant
        Q=np.asarray(s['P']);d,_=tree.query(Q);k=(d>0.012)&(np.linalg.norm(Q[:,:2]-c0[:2],axis=1)<REACH)&(Q[:,2]>FLOOR_Z+0.008)&~on_self(Q)
        if not k.any():continue
        P.append(Q[k]);C.append(np.asarray(s['C'])[k] if 'C' in s else np.tile(s.get('rgb',[128,128,128]),(k.sum(),1)))
        eye=s.get('eye') or (Model().cam(s['raw'])[0].tolist() if 'raw' in s else [0,0,0.3]);E.append(np.tile(eye,(k.sum(),1)))
    if not P:return []
    if os.environ.get('DORA_WM_VOX','surf')=='surf':return surfels(np.vstack(P),np.vstack(C).astype(float),np.vstack(E),tree)
    P=np.vstack(P);C=np.vstack(C).astype(float);key=np.floor(P/VOX).astype(int)
    u,inv=np.unique(key,axis=0,return_inverse=True);inv=inv.ravel()
    col=np.zeros((len(u),3));np.add.at(col,inv,C);col/=np.bincount(inv)[:,None]
    V=(u+0.5)*VOX;h=VOX/2
    # quantisation moves a surface up to half a voxel: keep voxel boxes as clear of the target as its points were, or the
    # target merges with its neighbour in the rendered depth (no depth jump left to cut at) and is re-identified wrongly
    d,_=tree.query(V);k=d>0.012+h;V,col=V[k],col[k]
    return ['<body name="obst">'+''.join(f'<geom type="box" size="{h} {h} {h}" pos="{x:.4f} {y:.4f} {z:.4f}" class="obst" rgba="{r/255:.3f} {g/255:.3f} {b/255:.3f} 1"/>'
                                         for (x,y,z),(r,g,b) in zip(map(_w,V),col))+'</body>']

SURF=0.006;SURF_R=0.0045
def surfels(P,C,E,tree):
    """seen surface as spheres: one per SURF cell (mean point, mean colour), radius SURF_R, centre pushed SURF_R behind
    the surface along the camera ray, so the visible surface sits where it was seen (1 cm voxels put it up to 5 mm in
    front, which closed the gap the twin's fixed finger slides through beside the lever, calibrate.py seed 16)"""
    key=np.floor(P/SURF).astype(int);u,inv=np.unique(key,axis=0,return_inverse=True);inv=inv.ravel();n=np.bincount(inv)[:,None]
    agg=lambda X:(lambda S:(np.add.at(S,inv,X),S/n)[1])(np.zeros((len(u),X.shape[1])))
    Pm,Cm,Em=agg(P),agg(C),agg(E)
    ray=Pm-Em;ray/=np.linalg.norm(ray,axis=1,keepdims=True);X=Pm+ray*SURF_R
    d,_=tree.query(X);k=d>0.008+SURF_R;X,Cm=X[k],Cm[k]
    return ['<body name="obst">'+''.join(f'<geom type="sphere" size="{SURF_R}" pos="{x:.4f} {y:.4f} {z:.4f}" class="obst" rgba="{r/255:.3f} {g/255:.3f} {b/255:.3f} 1"/>'
                                         for (x,y,z),(r,g,b) in zip(map(_w,X),Cm))+'</body>']

def belief_xml(segs,target,motion,planes=(),base_dx=0.0):
    """motion: {'kind':'free'|'hinge'|'fixed','pivot':xyz,'axis':xyz}. Hinge prior: an articulated part seen at rest
    sits against a stop, so it can only turn the way the agent asked (+axis), not back."""
    from scipy.spatial.transform import Rotation
    extra=[];tgt=next(s for s in segs if s['id']==target);Pt=np.asarray(tgt['P'])
    from scipy.spatial import cKDTree
    tree=cKDTree(Pt)
    if os.environ.get('DORA_WM_VOX','new')=='old':
        obst=[]
        for s in segs:
            if s['id']==target or s.get('parent')==target:continue
            Q=np.asarray(s['P']);d,_=tree.query(Q);obst.append(Q[d>0.012])
        if obst:
            V=voxels(np.vstack(obst));V=V[V[:,2]>FLOOR_Z+0.008]
            extra.append('<body name="obst">'+''.join(f'<geom type="box" size="0.0075 0.0075 0.0075" pos="{x:.4f} {y:.4f} {z:.4f}" class="obst" rgba="0.5 0.5 0.55 1"/>' for x,y,z in map(_w,V))+'</body>')
    else:
        extra+=obstacle_voxels(segs,tgt,tree)
    for z in planes[1:]:   # non-floor support planes: a slab under them (extent unknown -> local)
        c=Pt.mean(0);extra.append(f'<body name="plane{z:.3f}" pos="{c[0]:.3f} {c[1]:.3f} {z+H-0.01:.4f}"><geom type="box" size="0.15 0.15 0.01" class="obst"/></body>')
    c,R,h=target_geom(tgt);q=Rotation.from_matrix(R).as_quat();cw=_w(c)
    tc='0.95 0.35 0.1 1' if tgt.get('rgb') is None else ' '.join(f'{c/255:.3f}' for c in tgt['rgb'])+' 1'
    geom=f'<geom name="target_geom" type="box" size="{h[0]:.4f} {h[1]:.4f} {h[2]:.4f}" quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" class="prop" rgba="{tc}" mass="0.01"/>'
    k=motion['kind']
    if k=='hinge':
        pv=np.asarray(motion['pivot'],float)
        if os.environ.get('DORA_WM_HINGE','body')=='body':
            # a hinge axis runs through the part's body, not along its visible top face: put the belief axis on the box's
            # centre line at the pivot end. The agent still turns about the pivot it perceived (top-face end), so the
            # belief now has the same pivot error as the twin, where the lever lagged the hand (cmd 90 -> 56-59 deg)
            # while a belief hinge placed exactly at the agent's pivot followed it perfectly (calibrate n2: 6 rows)
            pv=c+R[:,0]*(R[:,0]@(pv-c))
        pv=_w(pv);ax=unit(motion['axis'])
        extra.append(f'<body name="target" pos="{pv[0]:.4f} {pv[1]:.4f} {pv[2]:.4f}"><joint name="target_hinge" type="hinge" axis="{ax[0]:.4f} {ax[1]:.4f} {ax[2]:.4f}" range="-0.02 3.0" limited="true" damping="0.05" frictionloss="0.08" armature="0.0005"/>'
                     +geom.replace(f'<geom name="target_geom" type="box"',f'<geom name="target_geom" type="box" pos="{cw[0]-pv[0]:.4f} {cw[1]-pv[1]:.4f} {cw[2]-pv[2]:.4f}"')+'</body>')
    elif k=='free':
        extra.append(f'<body name="target" pos="{cw[0]:.4f} {cw[1]:.4f} {cw[2]+0.002:.4f}"><freejoint/>'+geom.replace('mass="0.01"','mass="0.05"')+'</body>')
    else:
        extra.append(f'<body name="target" pos="{cw[0]:.4f} {cw[1]:.4f} {cw[2]:.4f}">'+geom.replace(' class="prop"',' class="obst"')+'</body>')
    return twin.build('empty',0,extra=extra)

_CAM={}
def true_cam(delta,raw):
    """camera pose (arm frame, optical axes) of a robot whose true joint zeros are `delta`, at encoder reading `raw`,
    with the twin's own elbow sag (twin.Sag, shared with the twin) settled. Cached."""
    key=(tuple(np.round(delta,5)),tuple(sorted((k,int(v)) for k,v in raw.items())))
    if key not in _CAM:
        env=SimEnv(xml=twin.build('empty'),delta=list(delta),render=False,raw0=raw);env.tw.step(300)
        c=env.tw.d.cam('wrist');_CAM[key]=(c.xpos-[0,0,H],c.xmat.reshape(3,3)@np.diag([1,-1,-1]))
    return _CAM[key]

def particle_view(segs,delta,model=None):
    """the survey as seen by a particle: every segment's points were measured through the PLANNING model at the joints of
    their frame (seg['raw']); a particle is a hypothesis of the true kinematics, so in its world the same pixels sit at
    T_true(raw) T_model(raw)^-1 P. Without this the belief put the target where the planning model saw it and then
    looked at it again with the particle's (sagging, offset) camera, counting the model error twice (calibrate.py
    seed 16: lever seen 3.7 cm too high in imagination, a finger then hit it on the insert)."""
    model=model or Model();out=[]
    for g in segs:
        if 'raw' not in g:out.append(g);continue
        c,R=true_cam(delta,g['raw']);Pc=model.to_cam(np.asarray(g['P']),g['raw'])
        P=c+(Pc*DEPTH_SCALE)@R.T;ctr=P.mean(0);ax=np.linalg.svd(P-ctr,full_matrices=False)[2][0]
        if ax@np.asarray(g['axis'])<0:ax=-ax
        out.append(dict(g,P=P,ctr=ctr.tolist(),axis=ax.tolist(),eye=c.tolist()))
    return out

class OraclePerceiver:
    """eye-in-hand perception inside a belief rollout (no rendering)"""
    def __init__(s,env,model,ref):s.env=env;s.m=model;s.ref=ref
    def surface(s,eye,step=0.0015):
        """points on the faces of the belief box that face the camera (a real depth camera never sees the back faces),
        ~3 mm apart like a downsampled depth image. Back faces and a coarse grid biased the near-range registration by
        7-10 mm, the servo chased it and the finger pushed the part away (calibrate.py)."""
        tw=s.env.tw;g=tw.d.geom('target_geom');R=g.xmat.reshape(3,3);h=tw.m.geom_size[tw.m.geom('target_geom').id];pts=[]
        for a in range(3):
            b,c=[i for i in range(3) if i!=a]
            for sgn in (-1,1):
                n=R[:,a]*sgn;ctr=g.xpos+n*h[a]
                if n@(eye-ctr)<=0:continue
                ub=np.linspace(-h[b],h[b],max(2,int(2*h[b]/step)+1));uc=np.linspace(-h[c],h[c],max(2,int(2*h[c]/step)+1))
                U,V=np.meshgrid(ub,uc);L=np.zeros((U.size,3));L[:,a]=sgn*h[a];L[:,b]=U.ravel();L[:,c]=V.ravel();pts.append(L)
        return g.xpos+np.vstack(pts)@R.T if pts else np.zeros((0,3))
    def locate(s,ref,near=False):
        tw=s.env.tw;cam=tw.d.cam('wrist');W=s.surface(cam.xpos.copy());Rc=cam.xmat.reshape(3,3)@np.diag([1,-1,-1])   # optical frame
        Pc=(W-cam.xpos)@Rc
        intr=twin.INTR;z=Pc[:,2];ok=z>0.125
        u=intr['fx']*Pc[:,0]/np.maximum(z,1e-6)+intr['cx'];v=intr['fy']*Pc[:,1]/np.maximum(z,1e-6)+intr['cy']
        ok&=(u>=0)&(u<intr['w'])&(v>=0)&(v<intr['h'])
        if ok.sum()<8:return None
        P=s.m.to_base(Pc[ok]/DEPTH_SCALE,s.env.raw());c=P.mean(0)
        ax=np.linalg.svd(P-c,full_matrices=False)[2][0]
        if ax@np.asarray(ref['axis'])<0:ax=-ax
        return dict(ref,P=P,ctr=c.tolist(),axis=ax.tolist())

PLACE_TOL_CM=5.0     # 'placed': the object rests within this of where the plan's moves carry it (= router verify's tol_cm default)
PLACED_DEST=os.environ.get('DORA_WM_PLACED','dest')!='carry'   # 'carry' = the old proxy (moved >= min_cm), for A/B
PLACE_REST_CM=2.2    # and its centre at most this above where it started (evalsuite: on the floor or the 12 mm square)

def carry(plan):
    """(dx, dy) in m: where the plan's move steps carry the grasped object"""
    return np.sum([[float(st.get('dx',0)),float(st.get('dy',0))] for st in plan.get('steps',[]) if st.get('op')=='move'] or [[0.0,0.0]],axis=0)

def predicate(env,success,t0,plan=None):
    """success of the plan in the belief state: {'kind':'rotated','min_deg'} | {'kind':'lifted','min_cm'} | {'kind':'moved','min_cm'}
    | {'kind':'placed'}. 'placed' with the plan given is judged like the evaluator and the robot's own check: the object rests
    (not held, not lifted) within tol_cm of the carry destination; without the plan it falls back to the old carry-distance proxy."""
    tw=env.tw;k=success['kind']
    if k=='rotated':
        ang=abs(math.degrees(tw.d.joint('target_hinge').qpos[0]));return ang>=taskdef.ROTATE_MIN_DEG,{'deg':round(ang,1)}
    p=tw.d.body('target').xpos.copy();dz=(p[2]-t0[2])*100;dd=np.linalg.norm(p[:2]-t0[:2])*100
    if k=='lifted':return dz>=taskdef.threshold(success),{'dz_cm':round(dz,1)}
    if k=='placed' and plan is not None and PLACED_DEST:
        cv=carry(plan);dest=np.linalg.norm(p[:2]-t0[:2]-cv)*100;held='target' in tw._gripper_contacts()
        ok=dest<=success.get('tol_cm',PLACE_TOL_CM) and dz<=PLACE_REST_CM and not held
        return bool(ok),{'moved_cm':round(dd,1),'dest_cm':round(dest,1),'carry_cm':round(float(np.linalg.norm(cv))*100,1),'held':held,'dz_cm':round(dz,1)}
    if k in('moved','placed'):return dd>=taskdef.threshold(success),{'moved_cm':round(dd,1)}
    return False,{}

def progress(out,success):
    """0..1 fraction of the success threshold reached in a rollout"""
    k=success['kind']
    if k=='placed' and 'dest_cm' in out:   # how much of the way to the destination (1 = on it), 0 while still held
        return 0.0 if out.get('held') else float(max(0.0,min(1.0,1-out['dest_cm']/max(out['carry_cm'],1.0))))
    v={'rotated':out.get('deg',0),'lifted':out.get('dz_cm',0),'moved':out.get('moved_cm',0),'placed':out.get('moved_cm',0)}.get(k,0) or 0
    thr=taskdef.threshold(success)
    return float(max(0.0,min(1.0,v/thr)))

def _phys(env):
    """optional accuracy/speed trade for imagined rollouts (default off = identical to the twin). DORA_WM_PHYS='dt=0.004,cone=pyramidal,iters=30'"""
    spec=os.environ.get('DORA_WM_PHYS')
    if not spec:return
    import mujoco;o=env.tw.m.opt;kv=dict(x.split('=') for x in spec.split(','))
    if 'dt' in kv:o.timestep=float(kv['dt']);env.TICK_STEPS=max(1,int(round(0.02/o.timestep)))   # controller stays at 50 Hz
    if 'cone' in kv:o.cone=mujoco.mjtCone.mjCONE_PYRAMIDAL if kv['cone'].startswith('pyr') else mujoco.mjtCone.mjCONE_ELLIPTIC
    if 'iters' in kv:o.iterations=int(kv['iters']);o.ls_iterations=min(o.ls_iterations,int(kv['iters']))
    if 'impratio' in kv:o.impratio=float(kv['impratio'])

def rollout(args):
    """one imagined episode (picklable entry point for the process pool)"""
    xml,delta,raw0,plan,variant,ref,segs=args
    import executor
    rend=os.environ.get('DORA_WM_PERCEPT','render')=='render'
    t=time.time();env=SimEnv(xml=xml,delta=delta,render=rend,raw0=raw0);m=Model()
    _phys(env)
    env.wait(0.3);t0=env.tw.d.body('target').xpos.copy()
    if rend:   # the robot's own perception code on rendered belief frames (segmentation + re-identification included)
        import perception as pc;per=pc.CameraPerceiver(env,m)
    else:per=OraclePerceiver(env,m,ref)
    sk=Skills(env,m,per,log=lambda *a:None)
    ev=None
    if os.environ.get('DORA_WM_PROBE'):import probe;ev=probe.install(sk,probe.belief_truth(env))   # calibrate.py only
    err=None
    try:executor.run(sk,plan,variant,ref,base=True)
    except SkillError as e:err=e.info
    except Exception as e:err={'what':'exception','detail':repr(e)[:200]}
    ok,info=predicate(env,plan['success'],t0,plan)
    if rend:env.tw.render.close();env.tw.render=None
    return {'ok':bool(ok),'err':err,**info,'sim_s':round(env.clock(),1),'wall_s':round(time.time()-t,2),**({'ev':ev} if ev is not None else {})}

EARLY=os.environ.get('DORA_WM_EARLY','1') not in ('0','off','')   # twin-pipe: exact early stop of imagine() (default on since 11-22: n=80 rows identical, imagination -26%)

class WorldModel:
    def __init__(s,particles=None,sigma=None,workers=None,seed=0):
        # prior over the true joint zeros = the twin's own error model (twin.JOINT_ERR_SIGMA), not a separate guess
        particles=particles or int(os.environ.get('DORA_WM_PARTICLES',3));sigma=sigma or float(os.environ.get('DORA_WM_SIGMA',twin.JOINT_ERR_SIGMA))
        rng=np.random.default_rng(seed);base=np.array(kin.DELTA['B'],float)
        s.deltas=[base]+[base+np.r_[0,rng.normal(0,sigma,3),0] for _ in range(particles-1)];s.w=np.ones(len(s.deltas))/len(s.deltas)
        s.workers=workers or min(int(os.environ.get("DORA_WM_WORKERS",8)),os.cpu_count() or 2);s.pool=None;s.stats={'rollouts':0,'wall_s':0.0}
        s.frames=os.environ.get('DORA_WM_FRAMES','1')!='0'   # particle_view (0 = old planning-frame belief, for A/B)
        if not os.environ.get('DORA_WM_NOWARM'):s.warm()
    def _pool(s):
        if s.pool is None:s.pool=_shared_pool(s.workers)
        return s.pool
    def warm(s):
        """start the worker processes now (imports + first-use costs) so planning/LLM time hides it; non-blocking"""
        p=s._pool();s._warm=[p.submit(_noop,i) for i in range(s.workers)]
    def imagine(s,segs,plan,variants,raw0,planes=()):
        """-> list of (variant, p_success, outcomes) sorted best first"""
        ref=next(x for x in segs if x['id']==plan['target'])
        if os.environ.get('DORA_WM_DUMP'):   # record real imagine inputs for bench_imagine.py
            import pickle;d=os.environ['DORA_WM_DUMP'];os.makedirs(d,exist_ok=True)
            pickle.dump(dict(segs=[_slim(x) for x in segs],plan=plan,variants=variants,raw0=raw0,planes=planes,deltas=[x.tolist() for x in s.deltas]),open(f'{d}/{os.getpid()}-{int(time.time()*1000)}.pkl','wb'))
        jobs=[];t=time.time()
        xmls=[]
        for d in s.deltas:   # one belief world per particle (its own view of the survey), shared by all variants
            sv=particle_view(segs,d) if s.frames else segs;rv=next(x for x in sv if x['id']==plan['target'])
            dz=np.mean(np.asarray(rv['P'])[:,2])-np.mean(np.asarray(ref['P'])[:,2])
            xmls.append(belief_xml(sv,plan['target'],executor.motion_model(plan,rv),[z+dz for z in planes] if s.frames else planes))
        for vi,v in enumerate(variants):
            for di,d in enumerate(s.deltas):jobs.append((vi,di,(xmls[di],d.tolist(),raw0,plan,v,_slim(ref),None)))
        def score(vi,outs_v):
            o=[(s.w[di],out) for (a,di,_),out in outs_v]
            p=sum(w*out['ok'] for w,out in o)/sum(w for w,_ in o)
            prog=sum(w*progress(out,plan['success']) for w,out in o)/sum(w for w,_ in o)
            return (variants[vi],round(float(p),2),[dict(out,progress=round(progress(out,plan['success']),2)) for _,out in o],round(float(prog),2))
        if EARLY:
            # exact early stop: the pick below is the first by (-(p + prog/2), |base_dx|, input order) and p + prog/2 is at
            # most 1.5. Imagining in (|base_dx|, input order), the first variant that reaches 1.5 can no longer be beaten,
            # so the rest is skipped: same pick, fewer rollouts
            order=sorted(range(len(variants)),key=lambda i:(abs(variants[i].get('base_dx',0)),i));res=[];n=0
            for vi in order:
                js=[j for j in jobs if j[0]==vi];outs=list(s._pool().map(rollout,[j[2] for j in js]));n+=len(js)
                r=score(vi,list(zip(js,outs)));res.append(r)
                if r[1]==1.0 and r[3]==1.0:break
            s.stats['rollouts']+=n;s.stats['wall_s']+=time.time()-t;s.stats['skipped']=s.stats.get('skipped',0)+len(jobs)-n
            res.sort(key=lambda r:(-(r[1]+0.5*r[3]),abs(r[0].get('base_dx',0)),variants.index(r[0])))
            return [r[:3] for r in res]
        outs=list(s._pool().map(rollout,[j[2] for j in jobs]))
        s.stats['rollouts']+=len(jobs);s.stats['wall_s']+=time.time()-t
        res=[]
        for vi,v in enumerate(variants):
            res.append(score(vi,[(j,out) for j,out in zip(jobs,outs) if j[0]==vi]))
        # rank by success probability, then by expected progress toward the goal (a 70-deg turn beats a 5-deg one even
        # when both miss the threshold: the belief is coarse, so a near miss in imagination often succeeds for real)
        res.sort(key=lambda r:(-(r[1]+0.5*r[3]),abs(r[0].get('base_dx',0))))
        return [r[:3] for r in res]
    def update(s,observed_ok,predicted):
        """Bayesian reweighting of the kinematic-error particles from the real outcome of the executed variant"""
        lik=np.array([0.8 if o['ok']==observed_ok else 0.2 for o in predicted]);s.w=s.w*lik;s.w/=s.w.sum()
    def close(s):
        # the pool is resident and shared by every WorldModel in the process (workers keep their imports and IK caches); it is
        # shut down at interpreter exit, or explicitly with worldmodel.shutdown_pools()
        s.pool=None

_POOLS={}
def _shared_pool(n):
    p=_POOLS.get(n)
    if p is None or getattr(p,'_broken',False):
        import concurrent.futures,multiprocessing as mp,atexit
        p=_POOLS[n]=concurrent.futures.ProcessPoolExecutor(n,mp_context=mp.get_context('spawn'),initializer=_init_worker)
        if len(_POOLS)==1:atexit.register(shutdown_pools)
    return p
def shutdown_pools():
    for p in list(_POOLS.values()):p.shutdown(cancel_futures=True)
    _POOLS.clear()
def _noop(i):return i
def _slim(seg):return {k:(np.asarray(v).tolist() if k=='P' else v) for k,v in seg.items() if k!='mask'}
def _init_worker():
    import warnings;warnings.filterwarnings('ignore')
    import server,twin,kin,motion,skills,geom,perception   # heavy imports once per worker, not at the first rollout
    from scipy.optimize import minimize
import executor
