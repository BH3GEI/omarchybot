"""Offline export: recorded dora-control episodes -> LeRobot v3 dataset (lerobot 0.4.x API, Python 3.11).

  export_lerobot.py <episode_dir>... --root ~/lerobot-data/A-flywheel [--repo-id dora/A-flywheel]
                    [--fps 30] [--cut-idle] [--min-s 2] [--vcodec h264|libsvtav1] [--verify]

Same pattern as dora-lerobot (record raw with a recorder node, build the dataset offline), but writing
through lerobot's own LeRobotDataset.create/add_frame/save_episode/finalize so the result loads with
LeRobotDataset(repo_id, root=...) for policy training.

Per source episode: the active spans (whole episode, or with --cut-idle the parts outside the idle spans
in events.jsonl = controller waiting on the LLM agent) become LeRobot episodes. On a fixed --fps grid:
  observation.state  latest controller state <= t: joints 1-6 (ticks), grip, wheels 7-9, body vel, TCP xyz, pitch,
                     busy (1.0 while the controller executes a command; no (1,)-shaped feature: numpy>=2.4 breaks it)
  action             observation.state at t + 1/fps (the executed trajectory)
  observation.images.<cam>  latest video frame <= t (RGB)
Labels (failure/correction/rejected/fault...), commands and source time spans go to meta/dora_source.jsonl,
keyed by LeRobot episode_index, so failures/corrections can be filtered or weighted at training time.
"""
import argparse, csv, glob, json, os, sys
import av, numpy as np, pyarrow.parquet as pq

# torch/torchvision: PyPI downloads from the bots are very slow, so by default reuse the aarch64 CPU torch
# already in the gosim env, read-only and appended last (venv packages win). TORCH_SITE='' disables.
_ts = os.getenv('TORCH_SITE', os.path.expanduser('~/.conda/envs/gosim/lib/python3.11/site-packages'))
if _ts and os.path.isdir(_ts):
    try: import torch  # noqa: F401
    except ImportError: sys.path.append(_ts)

NAMES = [f'j{i}' for i in range(1, 7)] + ['grip', 'w7', 'w8', 'w9', 'vx', 'vy', 'wz', 'tcp_x', 'tcp_y', 'tcp_z', 'pitch', 'busy']


def vec(s):
    hw = s['hardware']; arm = s.get('arm') or {}
    v = [hw['joints'][str(i)]['pos'] for i in range(1, 7)] + [hw.get('grip', {}).get('p', 0)]
    v += [hw['wheel_speed'].get(k, 0) for k in ('7', '8', '9')] + list(hw.get('body_velocity', [0, 0, 0]))
    v += list(arm.get('tcp', [0, 0, 0])) + [arm.get('pitch', 0), 1.0 if s.get('active') else 0.0]
    return np.asarray(v, np.float32)


def load(ep):
    meta = json.load(open(os.path.join(ep, 'episode.json')))
    events = [json.loads(l) for l in open(os.path.join(ep, 'events.jsonl'))]
    states, cmds, cams = [], [], {}
    for seg in sorted(glob.glob(os.path.join(ep, 'seg_*'))):
        for name, dst in (('state', states), ('command', cmds)):
            p = os.path.join(seg, name + '.parquet')
            if not os.path.exists(p): continue
            try: t = pq.read_table(p)
            except Exception as e: print('skip', p, e); continue
            for d, m in zip(t.column('data').to_pylist(), t.column('metadata').to_pylist()):
                dst.append((json.loads(m)['t_ns'], json.loads(d)))
        for p in glob.glob(os.path.join(seg, '*.mp4')):
            cams.setdefault(os.path.basename(p)[:-4], []).append(p[:-4])
    states.sort(key=lambda x: x[0]); cmds.sort(key=lambda x: x[0])
    return meta, events, states, cmds, cams


def frames(paths):
    """(t_ns, rgb) for every frame of a camera across segments."""
    for base in paths:
        times = [int(r['t_ns']) for r in csv.DictReader(open(base + '.frames.csv'))]
        with av.open(base + '.mp4') as c:
            for t, f in zip(times, c.decode(video=0)): yield t, f.to_ndarray(format='rgb24')


def spans(meta, events, states, cut_idle):
    t0, t1 = states[0][0], states[-1][0]
    if not cut_idle: return [(t0, t1)]
    idle, op = [], None
    for e in events:
        if e['kind'] == 'idle_start': op = e['t0_ns']
        elif e['kind'] == 'idle_end' and op is not None: idle.append((op, e.get('t1_ns', e['t_ns']))); op = None
    if op is not None: idle.append((op, t1))
    out, cur = [], t0
    for a, b in sorted(idle):
        if a > cur: out.append((cur, min(a, t1)))
        cur = max(cur, b)
    if cur < t1: out.append((cur, t1))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('episodes', nargs='+'); ap.add_argument('--root', required=True)
    ap.add_argument('--repo-id', default='dora/flywheel'); ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--cut-idle', action='store_true'); ap.add_argument('--min-s', type=float, default=2)
    ap.add_argument('--vcodec', default='h264'); ap.add_argument('--robot-type', default='dora-control-kiwi-so101')
    ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = os.path.expanduser(a.root); dt = int(1e9 / a.fps)
    first = load(a.episodes[0]); cams = sorted(first[4])
    shape = {}
    for c in cams: shape[c] = next(frames(first[4][c]))[1].shape
    feats = {'observation.state': {'dtype': 'float32', 'shape': (len(NAMES),), 'names': NAMES},
             'action': {'dtype': 'float32', 'shape': (len(NAMES),), 'names': NAMES}}
    for c in cams: feats[f'observation.images.{c}'] = {'dtype': 'video', 'shape': shape[c], 'names': ['height', 'width', 'channels']}
    ds = LeRobotDataset.create(a.repo_id, a.fps, feats, root=root, robot_type=a.robot_type, use_videos=True,
                               vcodec=a.vcodec, streaming_encoding=True)
    side = open(os.path.join(root, 'meta', 'dora_source.jsonl'), 'w'); ep_i = 0
    for ep in a.episodes:
        meta, events, states, cmds, camp = first if ep == a.episodes[0] else load(ep)
        # one decoder pass per camera per source episode; spans only move forward in time
        its = {c: frames(camp[c]) for c in cams}; cur = {c: next(its[c]) for c in cams}; nxtf = {c: next(its[c], None) for c in cams}; si = 0
        for s0, s1 in spans(meta, events, states, a.cut_idle):
            if (s1 - s0) / 1e9 < a.min_s: continue
            grid = range(s0, s1 - dt, dt); n = 0
            for t in grid:
                while si + 1 < len(states) and states[si + 1][0] <= t: si += 1
                j = si
                while j + 1 < len(states) and states[j + 1][0] <= t + dt: j += 1
                fr = {}
                for c in cams:
                    while nxtf[c] is not None and nxtf[c][0] <= t: cur[c] = nxtf[c]; nxtf[c] = next(its[c], None)
                    fr[f'observation.images.{c}'] = cur[c][1]
                s = states[si][1]
                ds.add_frame({'observation.state': vec(s), 'action': vec(states[j][1]), **fr, 'task': meta.get('task') or 'autonomous'})
                n += 1
            ds.save_episode()
            lab = [e for e in events if e['kind'] == 'label' and s0 - 1e9 <= e.get('t1_ns', e['t_ns']) and e.get('t0_ns', e['t_ns']) <= s1 + 1e9]
            side.write(json.dumps({'episode_index': ep_i, 'source_episode': meta['id'], 't0_ns': s0, 't1_ns': s1, 'frames': n,
                                   'labels': lab, 'commands': [c for t, c in cmds if s0 <= t <= s1]}) + '\n'); side.flush()
            print(f'episode {ep_i}: {meta["id"]} {(s1 - s0) / 1e9:.1f}s {n} frames, {len(lab)} labels', flush=True); ep_i += 1
    ds.finalize(); side.close()
    if a.verify:
        d = LeRobotDataset(a.repo_id, root=root)
        x = d[len(d) // 2]
        print('verify: episodes', d.num_episodes, 'frames', d.num_frames, 'fps', d.fps,
              {k: tuple(v.shape) for k, v in x.items() if hasattr(v, 'shape')}, 'task', x.get('task'))


if __name__ == '__main__': main()
