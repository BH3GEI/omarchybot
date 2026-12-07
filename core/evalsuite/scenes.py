"""Suite scenes, registered into sim/twin.py's SCENES by name. A scene is a function rng -> list of body items
(xml strings or simready tuples), exactly the signature twin.SCENES uses, so any scene that someone else adds to
twin.SCENES (e.g. a room scene) can be used by a task by name alone: see tasks.py CONFIG.

Initial-condition randomisation lives here and is driven only by the episode seed (rng), so train and held-out
seeds give different layouts and a seed always gives the same layout."""
import sys,math
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in (ROOT.parent/'sim',):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
import twin

def _box(name,pos,size,rgba,free=False,mass=0.2,yaw=0.0):
    j='<freejoint/>' if free else ''
    q=f'{math.cos(yaw/2):.5f} 0 0 {math.sin(yaw/2):.5f}'
    cls='prop' if free else 'obst';m=f' mass="{mass}"' if free else ''
    return (f'<body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{q}">{j}'
            f'<geom type="box" size="{size[0]} {size[1]} {size[2]}" rgba="{rgba}" class="{cls}"{m}/></body>')

def valve(rng):
    """the valve scene with the lever root jittered (+-1.5 cm x/y, +-1 cm z): the plan must be re-bound, not replayed"""
    root=(0.383+rng.uniform(-.015,.015),0.032+rng.uniform(-.015,.015),0.101+rng.uniform(-.01,.01))
    if HARD:   # suite v2 difficulty (evalsuite/hard.py): set by SuiteEnv for this episode only; empty = v1
        from evalsuite import hard;return hard.valve_items(root,HARD,twin)
    return [twin.valve_on_A(root=root)]
HARD={}   # per-episode difficulty parameters (hard.draw), set by envwrap.SuiteEnv before the twin is built

TABLE_Z=0.0    # no table: the base cannot reach table-height objects at the edge of its workspace (tried 7 cm: keep-out / blocked)
SLAB_H=float(__import__('os').environ.get('SUITE_SLAB_H','0.08'))   # slab height; the gaps gripper needs the pads >= 6 cm above the floor (TCP keep-out, see STATUS)
def pickplace(rng):
    """a purple 8x2x8 cm slab (120 g, pinch across the 2 cm: the jaws are single-sided and only hold thin things, like the screwdriver) on the floor and a green 13 cm square 17 cm away to its left.
    Duck +-1.5 cm, duck -> zone offset +-2 cm per seed."""
    dx,dy=0.24+rng.uniform(-.015,.015),-0.09+rng.uniform(-.015,.015)
    zx,zy=dx+0.04+rng.uniform(-.015,.015),dy+0.16+rng.uniform(-.015,.015)
    return [_box('block',(dx,dy,TABLE_Z+SLAB_H/2),(0.04,0.01,SLAB_H/2),'0.55 0.25 0.75 1',free=True,mass=0.12,yaw=rng.uniform(-0.6,0.6)+1.5708),_box('zone',(zx,zy,TABLE_Z+0.006),(0.065,0.065,0.006),'0.15 0.65 0.25 1')]

_ROOM_PTS=None
def room_points():
    """footprint points (arm frame, 2 cm apart) of the room's static geoms taller than 6 cm: the planner's ground truth for the room"""
    global _ROOM_PTS
    if _ROOM_PTS is None:
        import mujoco
        m=mujoco.MjModel.from_xml_string(twin.build('room'));d=mujoco.MjData(m);mujoco.mj_forward(m,d);rb=m.body('room').id;out=[]
        for g in range(m.ngeom):
            if m.geom_bodyid[g]!=rb or m.geom_type[g]!=6:continue
            sz=m.geom_size[g];pos=d.geom_xpos[g];R=d.geom_xmat[g].reshape(3,3)
            if pos[2]+sz[2]<0.06 or sz[2]>1.2 and pos[2]-sz[2]>0.5:continue   # floor clutter / things above the robot
            if m.geom_rgba[g][3]<0.5:continue                                     # glass (the sill / frame stand there)
            for u in np.arange(-sz[0],sz[0]+1e-9,0.02):
                for v in (-sz[1],sz[1]) if sz[1]<0.03 else np.arange(-sz[1],sz[1]+1e-9,0.02):
                    q=pos[:2]+R[:2,0]*u+R[:2,1]*v;out.append(q)
            for v in np.arange(-sz[1],sz[1]+1e-9,0.02):
                for u in (-sz[0],sz[0]):out.append(pos[:2]+R[:2,0]*u+R[:2,1]*v)
        _ROOM_PTS=np.array(out)
    return _ROOM_PTS

def findavoid_room(rng,n_obst=2):
    """find_avoid in the office room scene (twin.SCENES['room'], from B's lidar map): the duck stands in the free
    pocket ahead of the start pose, `n_obst` loose obstacles (0.3 kg) are added; walls, furniture and the window sill are the room.
    Accepted only if navcore finds a 6 cm-margin route from the TRUE room + obstacle positions."""
    return findavoid(rng,n_obst,room=True)

def findavoid(rng,n_obst=3,room=False):
    """tabletop stand-in for a room: the purple duck is 55-70 cm ahead (beyond the first reach) and `n_obst` obstacles
    (free bodies, 0.3 kg, different colours) sit between and around it. A layout is accepted only if the suite's planner
    finds a route with a 6 cm margin using the TRUE positions, so every episode is solvable; the harness has to find
    that route from what it sees."""
    from evalsuite import navcore
    cols=['0.85 0.15 0.15 1','0.15 0.35 0.85 1','0.9 0.8 0.1 1','0.3 0.3 0.3 1']
    for _ in range(3000):
        tx=0.62+rng.uniform(-.05,.08);ty=rng.uniform(-.10,.10);obs=[]
        if room:tx=rng.uniform(0.05,0.30);ty=rng.uniform(0.27,0.42)
        side=rng.choice([-1.0,1.0])
        for i in range(n_obst):
            # o0 blocks the straight start, o1 narrows one side of the final footprint, o2 sits behind/beside the duck
            ox,oy=([(rng.uniform(0.0,0.25),rng.uniform(0.22,0.32)),(tx+rng.choice([-1,1])*rng.uniform(.15,.25),ty-rng.uniform(0.0,.12)),(tx+rng.uniform(-.1,.1),ty+rng.uniform(.12,.18))][i%3] if room else
                  [(0.28+rng.uniform(-.02,.03),ty+rng.uniform(-.07,.07)),
                   (tx-0.15+rng.uniform(-.04,.04),ty+side*rng.uniform(.2,.3)),
                   (tx+0.16+rng.uniform(0,.03),ty-side*rng.uniform(0.0,.14))][i%3])
            sx,sy,sz=rng.uniform(.025,.045),rng.uniform(.025,.05),rng.uniform(.03,.07)
            obs.append((f'obst{i}',(ox,oy,sz),(sx,sy,sz),cols[i%4],rng.uniform(-1,1)))
        pts=np.array([[ox+dx,oy+dy] for _,(ox,oy,_z),(sx,sy,_s),_c,_y in obs for dx in np.linspace(-sx,sx,5) for dy in np.linspace(-sy,sy,5)])
        # no obstacle may touch the duck or sit inside the robot's start footprint
        if any(np.hypot(o[1][0]-tx,o[1][1]-ty)<0.15 for o in obs) or any((o[1][0]-o[2][0]<0.17 and o[1][1]-o[2][1]<0.18) for o in obs) or (not room and any(o[1][0]-o[2][0]<0.19 for o in obs)):continue
        if any(np.hypot(a[1][0]-b[1][0],a[1][1]-b[1][1])<0.12 for i,a in enumerate(obs) for b in obs[i+1:]):continue   # nothing overlaps at the start
        if room:
            rp=room_points()
            if np.min(np.hypot(*(rp-[tx,ty]).T))<0.12 or any(np.min(np.hypot(*(rp-o[1][:2]).T))<0.10 for o in obs):continue
            pts=np.vstack([pts,rp])
        if navcore.plan(pts,[tx,ty],margin=0.06):
            items=([twin.SCENES['room'](rng)[0]] if room else [])+[twin.duck('duck',(tx,ty,0))]
            items+=[_box(n,p,sz,c,free=True,mass=0.3,yaw=y) for n,p,sz,c,y in obs]
            return items
    raise RuntimeError('no feasible find_avoid layout')

REGISTRY={'suite_valve':valve,'suite_pickplace':pickplace,'suite_findavoid':findavoid,'suite_findavoid_room':findavoid_room}
def register():
    for k,v in REGISTRY.items():twin.SCENES[k]=v
register()
