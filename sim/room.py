"""room.py: room-level scene for the twin, laid out from B's 2026-11-09 lidar map of the office.

Source: data/real/B/2026-11-09/B_lidar360.npy (23 scans fused by scan-to-map ICP, 3-8 mm; B's start-pose base frame,
x = start heading, y left, base centre at the origin) and B_lidar360_low.npy (floor obstacles 1.5-25 cm high that the
wrist depth found: chargers, a power strip, cable bundles). Heights and kinds from the head/wrist images
(evidence/newbots/*-spin*/grid.jpg, NOTES.md/PLAN.md):
  - the window front (the line ahead of the start pose): a sill ledge 0.145 m high (measured 0.139-0.147 by both
    bots), glass above it, a railing and frame posts;
  - straight runs over 1.2 m: walls; shorter runs and clusters: furniture and grey flight cases, 0.8 m high;
  - small clusters just in front of the window line: the window frame posts (black, full height); straight runs in
    front of the outermost window run: props standing on the sill (0.15 m);
  - floor obstacles: 3 cm cells.
Walls are found by sequential RANSAC on the map points (3 cm band), split where a run has a gap over 0.15 m.
The sill depth (0.45 m) puts its face where B's wrist depth measured it on 11-09: x 0.30-0.38 in the arm frame
(floorobj.py, PLAN.md); the lidar at 0.2 m sees over the 0.145 m sill to the window frame.
    python sim/room.py --write     -> sim/room_B.json (boxes, the twin builds the scene from it)
    python sim/room.py --check     -> simulated lidar in the twin room vs the real map (nearest-point distances)"""
import sys,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'core'
LIDAR_X,LIDAR_Z=0.14,0.20      # lidar on the base: 0.14 m ahead of the base centre (lidar360.py); height assumed
BASE_IN_ARM=np.array([-0.06,0.256])   # B's base rotation centre in the arm frame (self_model_B.json)

def lines(P,tol=0.03,min_in=35,gap=0.15,iters=600,seed=0):
    rng=np.random.default_rng(seed);P=P.copy();out=[]
    while len(P)>min_in:
        best=None
        for _ in range(iters):
            a,b=P[rng.choice(len(P),2,replace=False)];d=b-a;L=np.linalg.norm(d)
            if L<0.1:continue
            n=np.array([-d[1],d[0]])/L;m=np.abs((P-a)@n)<tol
            if best is None or m.sum()>best[0].sum():best=(m,a,d/L,n)
        m,a,u,n=best
        if m.sum()<min_in:break
        Q=P[m];t=(Q-a)@u;o=np.argsort(t);t=t[o];Q=Q[o];c=float(np.median((Q-a)@n))
        cuts=np.r_[0,np.nonzero(np.diff(t)>gap)[0]+1,len(t)]
        for i,j in zip(cuts[:-1],cuts[1:]):
            if j-i>=min_in//2 and t[j-1]-t[i]>0.15:out.append(dict(p0=(a+u*t[i]+n*c).tolist(),p1=(a+u*t[j-1]+n*c).tolist(),n=int(j-i)))
        P=P[~m]
    return out,P

def clusters(P,cell=0.05,min_pts=6):
    k=np.floor(P/cell).astype(int);cells={}
    for i,kk in enumerate(map(tuple,k)):cells.setdefault(kk,[]).append(i)
    seen=set();out=[]
    for c0 in cells:
        if c0 in seen:continue
        st=[c0];seen.add(c0);idx=[]
        while st:
            c=st.pop();idx+=cells[c]
            for dx in(-1,0,1):
                for dy in(-1,0,1):
                    nb=(c[0]+dx,c[1]+dy)
                    if nb in cells and nb not in seen:seen.add(nb);st.append(nb)
        if len(idx)>=min_pts:Q=P[idx];out.append(dict(lo=Q.min(0).tolist(),hi=Q.max(0).tolist(),n=len(idx)))
    return out

def layout():
    P=np.load(ROOT/'data/real/B/2026-11-09/B_lidar360.npy');low=np.load(ROOT/'data/real/B/2026-11-09/B_lidar360_low.npy')
    L,rest=lines(P);boxes=[]
    for s in L:
        p0,p1=np.array(s['p0']),np.array(s['p1']);mid=(p0+p1)/2;length=float(np.linalg.norm(p1-p0));ang=math.atan2(*(p1-p0)[::-1])
        ahead=0.4<mid[0]<1.3 and abs(math.cos(ang))<0.35 and abs(mid[1])<1.5   # runs across the start heading, just ahead: window front
        kind='window' if ahead and length>0.4 else ('wall' if length>1.2 else 'furniture')   # shorter runs: case and desk faces
        boxes.append(dict(kind=kind,c=mid.tolist(),len=length,yaw=ang,n=s['n']))
    # the window frame is the outermost run; runs in front of it are things standing on the sill (the lidar at 0.2 m
    # sees over the 0.145 m sill: the valves and other props on it)
    xw=max([b['c'][0] for b in boxes if b['kind']=='window'],default=0)
    for b in boxes:
        if b['kind']=='window' and b['c'][0]<xw-0.1:b['kind']='onsill'
    win=[b for b in boxes if b['kind']=='window']
    for c in clusters(rest):
        lo,hi=np.array(c['lo']),np.array(c['hi']);ctr=(lo+hi)/2
        near_win=any(abs((ctr-np.array(w['c']))@[-math.sin(w['yaw']),math.cos(w['yaw'])])<0.3 and abs((ctr-np.array(w['c']))@[math.cos(w['yaw']),math.sin(w['yaw'])])<w['len']/2+0.3 for w in win)
        if near_win and max(hi-lo)<0.15:boxes.append(dict(kind='post',c=ctr.tolist(),yaw=0.0,n=c['n']));continue   # window frame posts
        boxes.append(dict(kind='furniture',c=((lo+hi)/2).tolist(),len=float(max(hi[0]-lo[0],0.05)),wid=float(max(hi[1]-lo[1],0.05)),yaw=0.0,n=c['n']))
    obst=[dict(kind='low',c=p.tolist()) for p in low]
    return dict(boxes=boxes+obst,frame='B start-pose base frame (x = start heading, y left, base centre at 0); twin world = arm frame = base + (-0.06, 0.256)',
                n_points=len(P),n_unused=int(len(rest)))

H_WALL,H_FURN,H_SILL,SILL_D,T_WALL=2.6,0.8,0.145,0.45,0.06
def xml(R=None,shift=BASE_IN_ARM):
    """room_B.json -> MJCF bodies (static, class obst), in the twin world (= B's arm frame at the start pose)"""
    R=R or json.load(open(HERE/'room_B.json'));out=[]
    for i,b in enumerate(R['boxes']):
        x,y=np.array(b["c"])+shift;yw=b.get("yaw",0.0);q=f"{math.cos(yw/2):.5f} 0 0 {math.sin(yw/2):.5f}"
        if b['kind']=='wall':
            out.append(f'<geom name="room_wall{i}" type="box" size="{b["len"]/2+T_WALL/2:.3f} {T_WALL/2} {H_WALL/2}" pos="{x:.3f} {y:.3f} {H_WALL/2}" quat="{q}" class="obst" rgba="0.9 0.9 0.88 1"/>')
        elif b['kind']=='window':
            # the lidar sees the frame/railing line; the sill ledge sits in front of it (toward the room), glass behind
            nx,ny=-math.sin(b['yaw']),math.cos(b['yaw']);s=-1 if (nx*(x-shift[0])+ny*(y-shift[1]))>0 else 1   # unit normal toward the room
            sx,sy=x+s*nx*SILL_D/2,y+s*ny*SILL_D/2
            out.append(f'<geom name="room_sill{i}" type="box" size="{b["len"]/2:.3f} {SILL_D/2} {H_SILL/2}" pos="{sx:.3f} {sy:.3f} {H_SILL/2}" quat="{q}" class="obst" rgba="0.55 0.52 0.5 1"/>')
            out.append(f'<geom name="room_glass{i}" type="box" size="{b["len"]/2:.3f} 0.01 {(H_WALL-H_SILL)/2:.3f}" pos="{x:.3f} {y:.3f} {(H_WALL+H_SILL)/2:.3f}" quat="{q}" class="obst" rgba="0.75 0.85 0.95 0.25"/>')
            out.append(f'<geom name="room_rail{i}" type="box" size="{b["len"]/2:.3f} 0.015 0.015" pos="{x+s*nx*0.03:.3f} {y+s*ny*0.03:.3f} 1.05" quat="{q}" class="obst" rgba="0.1 0.1 0.1 1"/>')
            out.append(f'<geom name="room_post{i}" type="box" size="{b["len"]/2:.3f} 0.02 0.08" pos="{x:.3f} {y:.3f} {H_SILL+0.08:.3f}" quat="{q}" class="obst" rgba="0.15 0.15 0.15 1"/>')
        elif b['kind']=='furniture':
            w=b.get('wid',0.05)
            out.append(f'<geom name="room_furn{i}" type="box" size="{b["len"]/2+0.02:.3f} {w/2+0.02:.3f} {H_FURN/2}" pos="{x:.3f} {y:.3f} {H_FURN/2}" quat="{q}" class="obst" rgba="0.35 0.37 0.42 1"/>')
        elif b['kind']=='onsill':
            out.append(f'<geom name="room_onsill{i}" type="box" size="{b["len"]/2:.3f} 0.02 0.075" pos="{x:.3f} {y:.3f} {H_SILL+0.075:.3f}" quat="{q}" class="obst" rgba="0.85 0.85 0.85 1"/>')
        elif b['kind']=='post':
            out.append(f'<geom name="room_post_{i}" type="box" size="0.03 0.03 {H_WALL/2}" pos="{x:.3f} {y:.3f} {H_WALL/2}" class="obst" rgba="0.12 0.12 0.12 1"/>')
        else:
            out.append(f'<geom name="room_low{i}" type="box" size="0.012 0.012 0.015" pos="{x:.3f} {y:.3f} 0.015" class="obst" rgba="0.08 0.08 0.08 1"/>')
    return '<body name="room">'+''.join(out)+'</body>'

def scan(m,d,origin,n=450):
    """2D lidar in the twin: rays at LIDAR_Z from origin (world xy), static scene only (the robot excluded)"""
    import mujoco
    B=m.body('B').id;pts=[];g=np.zeros(1,np.int32);grp=np.array([1,1,1,1,1,1],np.uint8)
    for a in np.linspace(0,2*math.pi,n,endpoint=False):
        v=np.array([math.cos(a),math.sin(a),0.0]);r=mujoco.mj_ray(m,d,np.array([origin[0],origin[1],LIDAR_Z]),v,grp,1,B,g)
        if 0.06<r<4:pts.append(np.array(origin)+r*v[:2])
    return np.array(pts)

def check(R=None):
    sys.path[:0]=[str(HERE)];import twin,mujoco
    from scipy.spatial import cKDTree
    P=np.load(ROOT/'data/real/B/2026-11-09/B_lidar360.npy')+BASE_IN_ARM;keep=np.hypot(*(P-BASE_IN_ARM).T)<4;P=P[keep]
    res={}
    for name,scene in (('before (empty)','empty'),('room','room')):
        m=mujoco.MjModel.from_xml_string(twin.build(scene));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        S=scan(m,d,BASE_IN_ARM+[LIDAR_X,0])
        if len(S)==0:print(f'{name:15s}: twin lidar returns 0 of 450 rays; real map points covered 0%');continue
        dr=cKDTree(S).query(P)[0];ds=cKDTree(P).query(S)[0]
        print(f'{name:15s}: twin lidar returns {len(S)} of 450 rays | real map -> twin scan: median {np.median(dr)*100:.1f} cm, within 10 cm {np.mean(dr<0.10)*100:.0f}% | twin scan -> real map: median {np.median(ds)*100:.1f} cm, within 10 cm {np.mean(ds<0.10)*100:.0f}%')
        res[name]=(dr,ds)
    return res

if __name__=='__main__':
    if '--write' in sys.argv:
        R=layout();json.dump(R,open(HERE/'room_B.json','w'),indent=0)
        import collections;print('boxes',collections.Counter(b['kind'] for b in R['boxes']),'map points',R['n_points'],'not on a line',R['n_unused'])
    if '--check' in sys.argv:check()
