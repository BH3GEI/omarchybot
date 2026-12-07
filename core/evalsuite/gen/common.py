"""helpers for generated tasks. World frame (floor z=0); arm frame = world - (0,0,H) while the base is parked."""
import math,os
import numpy as np
def quat(yaw):return f'{math.cos(yaw/2):.5f} 0 0 {math.sin(yaw/2):.5f}'
def geom(size,rgba,pos=(0,0,0),cls='obst',mass=None,name=None,typ='box',extra=''):
    m=f' mass="{mass}"' if mass else '';n=f' name="{name}"' if name else ''
    return f'<geom{n} type="{typ}" size="{" ".join(f"{v:.4f}" for v in size)}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" rgba="{rgba}" class="{cls}"{m}{extra}/>'
def body(name,pos,inner,yaw=0.0,joint=''):
    return f'<body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{quat(yaw)}">{joint}{inner}</body>'
def axis_value(task_idx,seed,spec,nom,ext):
    """nominal + level*u*(ext-nom), u per seed from its own generator (GEN_U env fixes u for calibration sweeps)"""
    if not spec:return nom,0.0
    u=float(os.environ['GEN_U']) if os.environ.get('GEN_U') else float(np.random.default_rng([int(seed),0x6E4,task_idx]).uniform())
    return round(nom+spec['level']*u*(ext-nom),4),round(u,4)
def yaw_of(quat_wxyz):
    w,x,y,z=quat_wxyz;return math.degrees(2*math.atan2(z,w))
def sig(t):
    """bit-level signature of a truth dict (positions, quaternions, time)"""
    import hashlib,json
    return hashlib.sha1(json.dumps([t['time']]+[(k,v['world'],v['quat']) for k,v in sorted(t['bodies'].items())]).encode()).hexdigest()[:12]
