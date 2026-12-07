"""Pack the 2026-11-05 raw scan captures (data/real/<bot>/2026-11-05/wrist/*.npz) into one datalog episode per bot."""
import sys, json, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datalog import Episode
ROOT = Path(__file__).resolve().parent.parent / 'data' / 'real'
# base yaw (deg, wheel odometry, ccw +) of each capture group, from the rotation logs of that session
YAW = {'B': {'j4': 0, 'pan': 0, 'b45': 45.9, 'b90': 92.4, 'bm45': -45.7, 'bm90': -91.2, 'final': 0},
       'A': {'a0': 0, 'a0b': -2.0, 'a45': 45.2, 'a90': 91.4, 'am45': -48.0, 'am90': -93.7}}
HOME = {'B': {'1': 1988, '4': 2050}, 'A': {'1': 2031, '4': 1900}}
for bot in 'AB':
    d = ROOT / bot / '2026-11-05' / 'wrist'
    ep = Episode(bot, task='scan', target='static scene around the start pose', root=str(ROOT), date='2026-11-05',
                 notes='wrist camera level/forward; shoulder+elbow at rear limits; wrist pitch and pan only; base yaw by wheel odometry (±3 deg)')
    n = 0
    for f in sorted(d.glob('*.npz')):
        tag = f.stem
        if tag in ('j4_0',): continue                      # B: taken before the arm was powered (camera at the ceiling)
        z = np.load(f)
        if 'rgb' in z.files: rgb, depth, intr = z['rgb'], z['depth'], json.loads(str(z['intr']))
        else: rgb, depth, intr = z['color_bgr'][..., ::-1], z['depth_mm'], json.loads(str(z['intrinsics']))
        intr = {k: intr[k] for k in ('fx', 'fy', 'cx', 'cy', 'width', 'height')}
        group = tag.split('_')[0]
        js = f.with_suffix('.joints.json')
        try: joints = json.load(open(js))['joints']
        except (OSError, ValueError): joints = None
        target = dict(HOME[bot])
        m = re.search(r'(j4|pan)_?(\d+)$', tag)
        if m: target['4' if m.group(1) == 'j4' else '1'] = int(m.group(2))
        if group == 'j4': target['1'] = HOME[bot]['1']
        ep.keyframe(tag, rgb, depth, intr, joints=joints, base_yaw_deg=YAW[bot][group], target=target, joints_measured=joints is not None)
        n += 1
    ep.label('unknown', source='n/a (scan)')
    print(bot, n, 'keyframes ->', ep.save())
