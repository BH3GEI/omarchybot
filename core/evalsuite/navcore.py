"""Planar base navigation for the omni base: footprint collision, grid A* for translation at a fixed heading, then an
in-place rotation to face the target. Pure numpy; used by the nav harness, and by the scene generator (so every
find_avoid layout is solvable with a margin by this planner using true positions: no layout is infeasible by luck)."""
import math,heapq
import numpy as np

# footprint in the arm frame: chassis x in [-0.18, 0.12], y +-0.13 (sim/twin.py)
FX0,FX1,FY=-0.18,0.12,0.13
CELL=0.03
STAND=0.21            # arm frame x at which the target should sit for a grasp
SPEED=0.06;WZ=0.2

def rot2(a):c,s=math.cos(a),math.sin(a);return np.array([[c,-s],[s,c]])

def hits(pts,pose,margin):
    """any obstacle point (N,2, start frame) inside the footprint (grown by margin) at pose=(x,y,heading)?"""
    if len(pts)==0:return False
    q=(pts-np.asarray(pose[:2]))@rot2(pose[2])          # rotate by -heading: rows q = R(-h)(p-b)
    return bool(np.any((q[:,0]>=FX0-margin)&(q[:,0]<=FX1+margin)&(np.abs(q[:,1])<=FY+margin)))

class Grid:
    def __init__(s,pts,heading,margin,x=(-0.4,1.1),y=(-0.8,0.8)):
        s.x0,s.y0=x[0],y[0];s.nx=int((x[1]-x[0])/CELL);s.ny=int((y[1]-y[0])/CELL);s.h=heading;s.margin=margin
        s.free=np.ones((s.nx,s.ny),bool)
        if len(pts):
            pts=np.unique(np.round(pts/0.02)*0.02,axis=0)
            R=rot2(heading)
            for i in range(s.nx):
                for j in range(s.ny):
                    pass
            # vectorised: every cell centre against every point, in chunks
            gx=s.x0+(np.arange(s.nx)+0.5)*CELL;gy=s.y0+(np.arange(s.ny)+0.5)*CELL
            C=np.stack(np.meshgrid(gx,gy,indexing='ij'),-1).reshape(-1,2)
            bad=np.zeros(len(C),bool)
            for k in range(0,len(pts),200):
                d=pts[k:k+200][None,:,:]-C[:,None,:]          # (cells, pts, 2)  p - b
                q=np.einsum('cpi,ij->cpj',d,R)
                bad|=np.any((q[...,0]>=FX0-margin)&(q[...,0]<=FX1+margin)&(np.abs(q[...,1])<=FY+margin),axis=1)
            s.free=~bad.reshape(s.nx,s.ny)
    def cell(s,p):return int((p[0]-s.x0)/CELL),int((p[1]-s.y0)/CELL)
    def ctr(s,c):return np.array([s.x0+(c[0]+0.5)*CELL,s.y0+(c[1]+0.5)*CELL])
    def ok(s,c):return 0<=c[0]<s.nx and 0<=c[1]<s.ny and s.free[c]
    def line_free(s,a,b):
        n=max(2,int(np.linalg.norm(b-a)/0.01));return all(s.ok(s.cell(a+(b-a)*t)) for t in np.linspace(0,1,n))
    def astar(s,a,b):
        sa,sb=s.cell(a),s.cell(b)
        if not s.ok(sb):return None
        # the start may sit inside the grown footprint of something near; let it leave
        openq=[(0,sa)];g={sa:0.0};par={}
        while openq:
            _,c=heapq.heappop(openq)
            if c==sb:break
            for dx in(-1,0,1):
                for dy in(-1,0,1):
                    if not dx and not dy:continue
                    n=(c[0]+dx,c[1]+dy)
                    if not s.ok(n) and n!=sa:continue
                    w=g[c]+math.hypot(dx,dy)+(0.0 if (dx==0 or dy==0) else 0.0)
                    if w<g.get(n,1e9):g[n]=w;par[n]=c;heapq.heappush(openq,(w+math.hypot(n[0]-sb[0],n[1]-sb[1]),n))
        if sb not in par and sb!=sa:return None
        path=[sb]
        while path[-1]!=sa:path.append(par[path[-1]])
        P=[a]+[s.ctr(c) for c in path[::-1][1:-1]]+[b]
        # shortcut smoothing with line-of-sight checks
        out=[P[0]];i=0
        while i<len(P)-1:
            j=len(P)-1
            while j>i+1 and not s.line_free(P[i],P[j]):j-=1
            out.append(P[j]);i=j
        return out

def goal_pose(target_xy,psi,stand=None):
    return np.asarray(target_xy)-(STAND if stand is None else stand)*np.array([math.cos(psi),math.sin(psi)]),psi

def plan(obs,target_xy,start=(0.0,0.0,0.0),margin=0.05,psis=None,avoid_target=0.0,stand=None):
    """-> list of candidate plans sorted by cost: {'psi','goal','waypoints','cost'}. Translation at the start heading,
    then rotate in place to psi. obs: (N,2) obstacle points in the start frame."""
    psis=np.radians([0,10,-10,20,-20,30,-30,45,-45,60,-60]) if psis is None else psis
    start=np.asarray(start,float);grid=Grid(obs,start[2],margin);out=[]
    for psi in psis:
        b,_=goal_pose(target_xy,psi,stand)
        # the final pose and every heading on the way must be clear
        steps=np.linspace(start[2],psi,max(2,int(abs(psi-start[2])/math.radians(5))+2))
        if any(hits(obs,(b[0],b[1],h),margin) for h in steps):continue
        P=grid.astar(start[:2],b)
        if P is None:continue
        L=sum(float(np.linalg.norm(P[i+1]-P[i])) for i in range(len(P)-1))
        out.append(dict(psi=float(psi),goal=b.tolist(),waypoints=[p.tolist() for p in P],cost=L/SPEED+abs(psi-start[2])/WZ))
    return sorted(out,key=lambda r:r['cost'])

def commands(wp,start_heading,psi):
    """waypoints (start frame) -> [(vx,vy,wz,t)] body-frame velocity commands"""
    cmds=[];h=start_heading
    for a,b in zip(wp[:-1],wp[1:]):
        d=np.asarray(b)-np.asarray(a);L=float(np.linalg.norm(d))
        if L<0.005:continue
        v=rot2(-h)@(d/L*SPEED);cmds.append((float(v[0]),float(v[1]),0.0,L/SPEED))
    dpsi=psi-start_heading
    if abs(dpsi)>math.radians(1):cmds.append((0.0,0.0,math.copysign(WZ,dpsi),abs(dpsi)/WZ))
    return cmds
