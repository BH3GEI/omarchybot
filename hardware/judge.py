#!/usr/bin/env python3
"""judge.py: the grasp judge ("is the lever between the jaws after closing?") and its certification. Runs on the Mac
over episode files pulled read-only from the robot (dora_grasp.py writes them to ~/dora-loop/episodes/<bot>/<date>/).

    judge.py pull A [N]                      copy the newest N episode files (default 200) -> data/real/A/episodes/
    judge.py run A                           judge every pulled episode -> data/real/A/judge.jsonl (one line per episode)
    judge.py sheet A                         labelling page -> data/real/A/label.html (open it, click, save labels.json)
    judge.py truth A                         (DORA_DATA=twin) gold labels from the twin's ground truth -> labels_truth.json
    judge.py certify A LABELS.json [--max-err 0.05]
                                             compare the judge with the human labels: errors and their 95 % upper bounds

Three independent signals, so the judge also works in the dark (the office lights are off at night):
  grip   the gripper (j6) stalled clearly above its empty-closed position -> something is between the jaws;
  load   |j6 load| at the end of closing;
  rgb    share of orange (lever) pixels between the jaws in the last key frame (the rule inside dora_grasp.py).
Verdict: success if grip says so and rgb does not contradict it (rgb is ignored when the frame is too dark).
Thresholds come from the first ~30 actively labelled episodes (calibrate), then the judge is frozen and certified on
~200 randomly chosen episodes the calibration never saw (THEORY.md 4.1). Only episodes with contact (descend enabled)
can be judged; hover-only episodes are skipped as 'no_contact'.
"""
import sys, os, json, glob, math, random, subprocess, base64, io
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from remote import remote

CFG = HERE / 'judge_cfg.json'
# DORA_DATA=twin: episodes from the digital twin (sim/run_twin.sh) in data/twin/<bot>/, gold labels from its ground truth
DATA = os.environ.get('DORA_DATA', 'real')
TWIN_HOME = Path(os.environ.get('TWIN_HOME', HERE / 'sim' / 'out' / 'newbot'))
DEFAULT = {'A': {'j6_empty': 2060, 'j6_margin': 40, 'rgb_min': 0.02, 'dark_mean': 25},
           'B': {'j6_empty': 2075, 'j6_margin': 40, 'rgb_min': 0.02, 'dark_mean': 25}}


def cfg(bot):
    c = json.loads(CFG.read_text()) if CFG.exists() else DEFAULT
    return c.get(bot, DEFAULT[bot])


def edir(bot):
    d = HERE / 'data' / DATA / bot / 'episodes'
    d.mkdir(parents=True, exist_ok=True)
    return d


def pull(bot, n=200):
    if DATA == 'twin':          # local copy from the twin's ~/dora-loop (no robot involved)
        import shutil
        src = TWIN_HOME / 'dora-loop' / 'episodes' / bot; k = 0
        for p in sorted(src.glob('*/ep_*.npz')):
            q = edir(bot) / p.parent.name / p.name
            if not q.exists(): q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q); k += 1
        print(f'{bot}: {k} new twin episodes -> {edir(bot)}'); return
    names = remote(bot, 'cd ~/dora-loop/episodes/%s && ls -t */ep_*.npz | head -n %d' % (bot, int(n)), timeout=60).stdout.decode().split()
    have = {p.parent.name + '/' + p.name for p in edir(bot).glob('*/ep_*.npz')}
    todo = [x for x in names if x not in have]
    for i in range(0, len(todo), 5):
        part = todo[i:i + 5]
        r = remote(bot, 'cd ~/dora-loop/episodes/%s && tar cf - %s' % (bot, ' '.join(part)), timeout=300)
        subprocess.run(['tar', 'xf', '-', '-C', str(edir(bot))], input=r.stdout, check=True)
    print(f'{bot}: {len(todo)} new, {len(have) + len(todo)} episode files in {edir(bot)}')


def features(path, c):
    z = np.load(path, allow_pickle=True)
    meta, lab = json.loads(str(z['meta'])), json.loads(str(z['label']))
    cols = json.loads(str(z['step_cols']))
    st = z['steps']
    names = json.loads(str(z['key_names']))
    ev = [e.get('ev') for e in meta.get('events', [])]
    # dora_grasp.py events: 'descended' (reached the lever), then CLOSE, then 'label_raw' (key frame 'closed')
    contact = 'label_raw' in ev and 'closed' in names
    f = dict(file=str(path.relative_to(HERE)), attempt=meta.get('attempt'), t=meta.get('start'), program=lab, contact=contact)
    if not contact or len(st) == 0:
        f['verdict'] = 'aborted' if 'descended' in ev else 'no_contact'
        return f
    # read the gripper AT the 'closed' key frame: later steps belong to RELEASE (the jaws reopen), which looked like
    # "something held" (j6 2139-2159) on the first five real empty closes (2026-11-11); the closed frame said 2043
    info = json.loads(str(z['key_info']))[names.index('closed')]
    tc = float(info.get('t') or 0)
    f['j6_end'] = float(info['joints']['6'])
    t = st[:, cols.index('t')]
    near = np.abs(t - tc) <= 1.0
    ld = st[:, cols.index('j6_load')]
    f['j6_load_end'] = float(np.nanmedian(np.abs(ld[near]))) if near.any() else None
    f['grip'] = f['j6_end'] >= c['j6_empty'] + c['j6_margin']
    rgb = None
    if names and 'rolled' not in names:      # rolled wrist: the jaws are out of the camera view, rgb says nothing
        im = z[f'key{names.index("closed")}_rgb']
        f['dark'] = float(im.mean()) < c['dark_mean']
        if not f['dark']:
            h, w = im.shape[:2]
            band = im[int(h * 0.55):, int(w * 0.35):int(w * 0.65)].astype(int)
            r, g, b = band[..., 0], band[..., 1], band[..., 2]
            orange = (r > 120) & (r > g + 40) & (g > b + 10)
            rgb = float(orange.mean())
    f['rgb_orange'] = rgb
    rgb_says = None if rgb is None else rgb >= c['rgb_min']
    f['verdict'] = 'success' if f['grip'] and rgb_says is not False else 'failure'
    f['signals_agree'] = rgb_says is None or rgb_says == f['grip']
    return f


def run(bot):
    c = cfg(bot)
    out = HERE / 'data' / DATA / bot / 'judge.jsonl'
    rows = [features(p, c) for p in sorted(edir(bot).glob('*/ep_*.npz'))]
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    from collections import Counter
    print(f'{bot}: {len(rows)} episodes judged -> {out}')
    print(dict(Counter(r['verdict'] for r in rows)))


def sheet(bot):
    rows = [json.loads(l) for l in (HERE / 'data' / DATA / bot / 'judge.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['verdict'] in ('success', 'failure')]
    random.Random(0).shuffle(rows)
    import cv2
    cards = []
    for r in rows:
        z = np.load(HERE / r['file'], allow_pickle=True)
        names = json.loads(str(z['key_names']))
        imgs = []
        for i in range(len(names)):
            im = z[f'key{i}_rgb'][::3, ::3]
            if im.mean() < 40:
                im = np.clip(im.astype(int) * 4, 0, 255).astype(np.uint8)
            ok, b = cv2.imencode('.jpg', cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
            imgs.append(f'<figure><img src="data:image/jpeg;base64,{base64.b64encode(b).decode()}"><figcaption>{names[i]}</figcaption></figure>')
        cards.append(f'<section data-f="{r["file"]}"><h3>回合 {r["attempt"]}</h3>{"".join(imgs)}'
                     f'<p><button data-v="success">夹住了把手</button><button data-v="failure">没夹住</button>'
                     f'<button data-v="unclear">看不清</button></p></section>')
    html = f'''<!doctype html><meta charset="utf-8"><title>抓取标注</title>
<style>
:root{{--bg:#fbf7f1;--fg:#2b2622;--card:#fff;--line:#e6dccf;--on:#c2652a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1d1a17;--fg:#eee6dc;--card:#29241f;--line:#433a31;--on:#e08a4f}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui;margin:0 auto;max-width:1100px;padding:16px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:12px 0}}
figure{{display:inline-block;margin:0 8px 8px 0}} img{{max-width:100%;width:420px;border-radius:6px}}
button{{font-size:16px;padding:8px 14px;margin-right:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}}
button.on{{background:var(--on);color:#fff;border-color:var(--on)}} #bar{{position:sticky;top:0;background:var(--bg);padding:8px 0}}
</style>
<div id="bar">已标 <b id="n">0</b> / {len(cards)}　<button id="save">保存 labels.json</button></div>
<p>每个回合看最后一张图：把手在两片夹爪之间就是"夹住了"。顺序是随机打乱的，请从上往下标，标到 200 个就够。</p>
{"".join(cards)}
<script>
const L={{}};const n=document.getElementById('n');
try{{Object.assign(L,JSON.parse(localStorage.getItem('labels')||'{{}}'))}}catch(e){{}}
function paint(){{document.querySelectorAll('section').forEach(s=>s.querySelectorAll('button').forEach(b=>b.classList.toggle('on',L[s.dataset.f]===b.dataset.v)));n.textContent=Object.keys(L).length}}
document.addEventListener('click',e=>{{const b=e.target.closest('section button');if(!b)return;L[b.closest('section').dataset.f]=b.dataset.v;try{{localStorage.setItem('labels',JSON.stringify(L))}}catch(e){{}}paint()}});
document.getElementById('save').onclick=()=>{{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)]));a.download='labels.json';a.click()}};
paint();
</script>'''
    p = HERE / 'data' / DATA / bot / 'label.html'
    p.write_text(html)
    print(f'{len(cards)} contact episodes -> {p}')


def truth(bot):
    """twin only: gold labels from the twin's ground truth (twin_truth.jsonl, every 0.25 s). An episode is a true
    success when both fingers touch the handle at the 'closed' key frame (median over the samples within 0.5 s)."""
    T = [json.loads(l) for l in (TWIN_HOME / 'dora-loop' / 'twin_truth.jsonl').read_text().splitlines()]
    tt = np.array([r['t'] for r in T]); L = {}
    for p in sorted(edir(bot).glob('*/ep_*.npz')):
        z = np.load(p, allow_pickle=True); names = json.loads(str(z['key_names']))
        if 'closed' not in names: continue
        tc = float(json.loads(str(z['key_info']))[names.index('closed')]['t'])
        near = [T[i] for i in np.nonzero(np.abs(tt - tc) <= 0.5)[0]]
        if not near: continue
        held = sum(r['held'] for r in near) * 2 > len(near)
        L[str(p.relative_to(HERE))] = 'success' if held else 'failure'
    out = HERE / 'data' / DATA / bot / 'labels_truth.json'; out.write_text(json.dumps(L, indent=1))
    from collections import Counter
    print(f'{bot}: {len(L)} gold labels from twin truth -> {out}', dict(Counter(L.values())))


def cp_upper(k, n, conf=0.95):
    """exact (Clopper-Pearson) one-sided upper bound on an error rate with k errors in n trials"""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        tail = sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1))
        lo, hi = (mid, hi) if tail > 1 - conf else (lo, mid)
    return hi


def certify(bot, labels, max_err=0.05):
    rows = {r['file']: r for r in map(json.loads, (HERE / 'data' / DATA / bot / 'judge.jsonl').read_text().splitlines())}
    L = {k: v for k, v in json.loads(Path(labels).read_text()).items() if v in ('success', 'failure') and k in rows}
    pos = [k for k, v in L.items() if v == 'success']
    neg = [k for k, v in L.items() if v == 'failure']
    fa = sum(rows[k]['verdict'] == 'success' for k in neg)   # judge says success, truth failure: the dangerous error
    fr = sum(rows[k]['verdict'] == 'failure' for k in pos)
    ua, ur = cp_upper(fa, len(neg)), cp_upper(fr, len(pos))
    ok = ua <= max_err and ur <= max_err
    print(json.dumps({'labelled': len(L), 'true_success': len(pos), 'true_failure': len(neg),
                      'false_accept': fa, 'false_accept_upper95': round(ua, 4),
                      'false_reject': fr, 'false_reject_upper95': round(ur, 4),
                      'max_err': max_err, 'certified': ok}, ensure_ascii=False))


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    if a[0] == 'pull': pull(a[1], a[2] if len(a) > 2 else 200)
    elif a[0] == 'run': run(a[1])
    elif a[0] == 'sheet': sheet(a[1])
    elif a[0] == 'truth': truth(a[1])
    elif a[0] == 'certify':
        m = float(a[a.index('--max-err') + 1]) if '--max-err' in a else 0.05
        certify(a[1], a[2], m)
    else:
        sys.exit(__doc__)
