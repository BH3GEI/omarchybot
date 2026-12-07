"""Suite v2: per-seed difficulty axes for valve_turn (`suite.py run --hard LEVEL [--axes a,b] [--hard-set axis=u]`).

LEVEL 0 (the default, or no --hard at all) is the old suite: nothing here is called, the twin, the scene and the
frames are bit-identical to suite v1. For LEVEL > 0 every enabled axis draws its value per seed from its OWN generator
(seed, axis index), so (a) a seed always gets the same draw, (b) switching one axis on or off never changes another
axis' draw, and (c) the base layout (lever root jitter, joint-error direction) stays the one of LEVEL 0 for that seed.

Each axis has a nominal value (= suite v1) and an extreme value; a seed draws u ~ U(0,1) and gets
    value = nominal + LEVEL * u * (extreme - nominal)
so LEVEL is the upper end of the per-seed range as a fraction of the axis' physical range (LEVEL 1 = uniform over the
whole range). --hard-set axis=u fixes u for every seed (calibration sweeps). The physical basis of every range is in
AXES[...]['why'] and in STATUS.md (twin-hard)."""
import math,json
import numpy as np

# The friction cap: the highest valve frictionloss the twin's SO-101 still turns with a perfect (privileged teacher) grasp
# and no model error (evalsuite/cap_sweep.sh, twin-hard STATUS). STANDARD = the calibrated suite v2 level.
FRIC_CAP=float(__import__('os').environ.get('SUITE_FRIC_MAX','1.0'))   # env override: only for the cap sweep itself

AXES={
 'friction':dict(nominal=0.08,extreme=FRIC_CAP,unit='N m',
   why='valve break-away/running torque (MuJoCo frictionloss, Coulomb). v1 0.08 N m (fric). Real quarter-turn ball valves need ~1 N m '
       '(1/4"-1/2", new). FRIC_CAP 1.0 N m is also the measured limit of the twin SO-101 with a perfect (privileged teacher) grasp and '
       'no model error (evalsuite/cap_sweep.sh: 0.08-0.25 8/8, 0.35 6/8, 0.5 4/8, 0.7 4/8, 1.0 5/8, 1.5 0/8 = stalls at ~12 deg; '
       'consistent with the jaw shear capacity 2 pads * mu 1.2 * 15 N * r 0.038 m ~ 1.4 N m).'),
 'lever':dict(nominal=0.0,extreme=1.0,unit='-',
   why='lever length 6.4 cm -> 4.0..10 cm (miniature 1/4" ball-valve handles are ~4-5 cm, 1/2" ~9-10 cm) and thickness 8 mm -> '
       '5..14 mm (bare 2-3 mm steel handle with a 3-5 mm vinyl sleeve). Sign of the change drawn per seed; magnitude u.'),
 'reach':dict(nominal=0.0,extreme=1.0,unit='-',
   why='lever root moved toward the edge of the arm workspace: +x up to REACH_DX (further from the shoulder), |y| up to REACH_DY, '
       'z +-REACH_DZ. Limits from the reachability sweep (STATUS): beyond them the 90 deg arc is not IK-feasible for the true arm.'),
 'clutter':dict(nominal=0.0,extreme=1.0,unit='-',
   why='things next to the lever, as on a real manifold: a neighbouring red handle (static, same size as the lever) 6-10 cm to one side, '
       'and a grey box (cable box / bracket, 3-4 cm) 4-6 cm to the other side of the stem, both clear of the lever\'s swept arc. u<1/3: none; '
       'u<2/3: the handle; else both.'),
 'joint':dict(nominal=1.0,extreme=2.0,unit='x',
   why='joint-zero calibration error on joints 2-4: v1 N(0, 0.04 rad); scaled up to 2x = 0.08 rad (4.6 deg = 52 ticks, the size of an '
       'EEPROM re-calibration slip / a horn re-seated one spline tooth off (STS3215 25-tooth spline = 14 deg/tooth is the upper bound)).'),
 'camera':dict(nominal=0.0,extreme=1.0,unit='-',
   why='wrist RGB-D noise, Orbbec Gemini 335 class: depth sigma = a*z^2 with a up to 0.02 /m (spec RMS ~1-2 % at 1-2 m, z^2 '
       'stereo law: 0.8-1.8 mm at 0.2-0.3 m), invalid-pixel dropout up to 8 % (specular / edges), RGB gain 1 +- 0.25 and pixel noise '
       'sigma up to 6 levels. Drawn per frame from a per-seed generator.'),
}
ORDER=list(AXES)
STANDARD=0.6
REACH_DX,REACH_DY,REACH_DZ=0.05,0.05,0.025     # metres (see 'reach'; set from the reachability sweep)

def parse(level=0.0,axes=None,fix=None):
    """-> spec dict or None (= v1)"""
    level=float(level or 0.0)
    if level<=0:return None
    axes=[a for a in (axes or ORDER) if a]
    for a in axes:assert a in AXES,f'unknown difficulty axis {a!r}; known: {ORDER}'
    fix={k:float(v) for k,v in (fix or {}).items()}
    for a in fix:assert a in AXES,a
    return dict(level=level,axes=axes,fix=fix)

def _u(seed,axis,n=1):
    return np.random.default_rng([int(seed),0x4A2D,ORDER.index(axis)]).uniform(0,1,n)

def draw(seed,spec):
    """-> per-seed parameters for the enabled axes (only those keys), JSON-friendly"""
    if not spec:return {}
    L=spec['level'];out={}
    for a in spec['axes']:
        r=_u(seed,a,6);u=spec['fix'].get(a,float(r[0]));s=L*u;A=AXES[a]
        if a=='friction':out[a]=round(A['nominal']+s*(A['extreme']-A['nominal']),4)
        elif a=='joint':out[a]=round(A['nominal']+s*(A['extreme']-A['nominal']),4)
        elif a=='lever':
            # length: shorter (to 4.0 cm) or longer (to 10 cm), thickness: thinner (to 5 mm) or thicker (to 14 mm)
            ln=0.064+s*(-0.024 if r[1]<0.5 else 0.036);th=0.008+s*(-0.003 if r[2]<0.5 else 0.006)
            out[a]=dict(len=round(ln,4),thick=round(th,4))
        elif a=='reach':
            out[a]=dict(dx=round(s*REACH_DX,4),dy=round(s*REACH_DY*(1 if r[1]<0.5 else -1),4),dz=round(s*REACH_DZ*(2*r[2]-1),4))
        elif a=='clutter':
            k=0 if s<1/3 else 1 if s<2/3 else 2;side=1 if r[1]<0.5 else -1
            out[a]=dict(n=k,side=side,handle_dy=round(side*(0.06+0.04*r[2]),4),box_dy=round(-side*(0.04+0.02*r[3]),4),box=round(0.015+0.005*r[4],4))
        elif a=='camera':
            out[a]=dict(a=round(0.02*s,5),drop=round(0.08*s,4),gain=round(1+0.25*s*(2*r[1]-1),4),pix=round(6*s,3))
    return json.loads(json.dumps(out,default=float))

# ----------------------------------------------------------------------------------------------- application
def valve_items(root,P,twin):
    """the valve scene with the drawn parameters (scenes.valve calls this only when a hard spec is active)"""
    rx,ry,rz=root
    if 'reach' in P:r=P['reach'];rx,ry,rz=rx+r['dx'],ry+r['dy'],rz+r['dz']
    kw={}
    if 'lever' in P:kw.update(lever_len=P['lever']['len'],lever_t=P['lever']['thick']/2)
    if 'friction' in P:kw['friction']=P['friction']
    items=[twin.valve_on_A(root=(rx,ry,rz),**kw)]
    if 'clutter' in P and P['clutter']['n']>0:
        c=P['clutter'];L=P.get('lever',{}).get('len',0.064);z=rz+twin.H
        # neighbouring handle: same box as the lever (static, red), on a parallel stem c['handle_dy'] away
        items.append(f'<body name="distract_handle" pos="{rx:.4f} {ry+c["handle_dy"]:.4f} {z:.4f}"><geom type="box" size="{L/2:.4f} 0.004 0.008" pos="{-L/2:.4f} 0 0" rgba="0.85 0.12 0.08 1" class="obst"/></body>')
        if c['n']>1:
            b=c['box'];items.append(f'<body name="distract_box" pos="{rx-L*0.6:.4f} {ry+c["box_dy"]:.4f} {z-0.01:.4f}"><geom type="box" size="{b:.4f} {b:.4f} {b+0.005:.4f}" rgba="0.45 0.45 0.47 1" class="obst"/></body>')
    return items

def delta(seed,P,arm_delta):
    """joint-zero error scaled by P['joint'] (same normal draw as server.Twin 'random')"""
    r=np.random.default_rng(seed+7919);return np.asarray(arm_delta,float)+P['joint']*np.r_[0,r.normal(0,0.04,3),0]

class CamNoise:
    def __init__(s,seed,c):s.c=c;s.rng=np.random.default_rng([int(seed),0xCA3])
    def __call__(s,f,depth_scale):
        c=s.c;r=s.rng;D=f.depth.astype(np.float64);v=D>0
        z=D*depth_scale/1000.0                                       # true metres
        D=np.where(v,D+r.normal(0,1,D.shape)*c['a']*z*z*1000.0/depth_scale,0)
        D=np.where(v&(r.uniform(0,1,D.shape)<c['drop']),0,D)
        f.depth=np.clip(np.round(D),0,65535).astype(np.uint16)
        rgb=f.rgb.astype(np.float64)*c['gain']+r.normal(0,c['pix'],f.rgb.shape)
        f.rgb=np.clip(np.round(rgb),0,255).astype(np.uint8);return f
