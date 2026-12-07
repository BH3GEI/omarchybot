"""Real-robot episode log: one .npz per episode, layout documented in data/real/README.md.

    from datalog import Episode
    ep = Episode('B', task='grasp', target='white valve lever', root='data/real')
    ep.step(t, cmd={'4': 1900}, joints={'1': {'pos':..,'load':..,'cur':..,'temp':..}, ...}, base=(vx, vy, wz))
    ep.keyframe('pre_grasp', rgb, depth_mm, intr, joints)        # rgb uint8 HxWx3 (RGB order), depth uint16 mm
    ep.label(outcome='success'|'failure'|'unknown', failure=None|'slip'|'miss'|..., source='human'|'lift_depth'|...)
    path = ep.save()

The label source must not be one of the episode's own input signals (e.g. do not label grasp success from gripper
current and then use gripper current as a feature): that is what the rule-discovery pipeline would learn trivially."""
import json, time, subprocess, os
from pathlib import Path
import numpy as np

JOINTS = [str(i) for i in range(1, 7)]
FIELDS = ('pos', 'load', 'cur', 'temp', 'cmd')

def git_rev(repo=Path(__file__).resolve().parent.parent):
    try:
        r = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True)
        dirty = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip()
        return r.stdout.strip() + ('-dirty' if dirty else '')
    except Exception:
        return None

class Episode:
    def __init__(s, robot, task, target=None, root='data/real', date=None, notes=None, **meta):
        s.robot, s.task = robot, task
        s.dir = Path(root) / robot / (date or time.strftime('%Y-%m-%d'))
        s.meta = dict(robot=robot, task=task, target=target, start=time.time(), code=git_rev(), notes=notes, format=1, **meta)
        s.steps, s.keys, s.lab = [], [], dict(outcome='unknown', failure=None, source=None, notes=None)

    def step(s, t, joints, cmd=None, base=None):
        row = [t]
        for j in JOINTS:
            d = joints.get(j, {})
            row += [d.get(f, np.nan) if f != 'cmd' else (cmd or {}).get(j, np.nan) for f in FIELDS]
        row += list(base) if base is not None else [np.nan] * 3
        s.steps.append(row)

    def keyframe(s, name, rgb, depth_mm, intr, joints=None, t=None, **extra):
        s.keys.append(dict(name=name, rgb=np.asarray(rgb, np.uint8), depth=np.asarray(depth_mm, np.uint16),
                           info=dict(intr=intr, joints=joints, t=t or time.time(), **extra)))

    def label(s, outcome, failure=None, source=None, notes=None):
        assert outcome in ('success', 'failure', 'unknown')
        s.lab = dict(outcome=outcome, failure=failure, source=source, notes=notes)

    def save(s):
        s.dir.mkdir(parents=True, exist_ok=True)
        n = 1 + max([int(p.stem[3:]) for p in s.dir.glob('ep_*.npz')] or [0])
        path = s.dir / f'ep_{n:04d}.npz'
        cols = ['t'] + [f'j{j}_{f}' for j in JOINTS for f in FIELDS] + ['base_vx', 'base_vy', 'base_wz']
        arr = dict(steps=np.array(s.steps, float).reshape(-1, len(cols)), step_cols=np.array(json.dumps(cols)),
                   meta=np.array(json.dumps({**s.meta, 'end': time.time()})), label=np.array(json.dumps(s.lab)),
                   key_names=np.array(json.dumps([k['name'] for k in s.keys])),
                   key_info=np.array(json.dumps([k['info'] for k in s.keys], default=float)))
        for i, k in enumerate(s.keys):
            arr[f'key{i}_rgb'], arr[f'key{i}_depth'] = k['rgb'], k['depth']
        np.savez_compressed(path, **arr)
        return path

def load(path):
    z = np.load(path)
    keys = json.loads(str(z['key_names']))
    info = json.loads(str(z['key_info']))
    return dict(meta=json.loads(str(z['meta'])), label=json.loads(str(z['label'])),
                steps=z['steps'], step_cols=json.loads(str(z['step_cols'])),
                keyframes=[dict(name=n, rgb=z[f'key{i}_rgb'], depth=z[f'key{i}_depth'], **info[i]) for i, n in enumerate(keys)])
