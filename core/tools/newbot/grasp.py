"""One lever-grasp attempt on B (depth + dim RGB; no human). Phases:
  hover (lookmove, 6 cm above the lever grasp point) -> roll j5 +90 deg (jaws close front-back, across the paddle)
  -> open j6 -> re-aim at 4 cm (RGB fallback at close range) -> descend to the grasp point (+DZ) -> close slowly
  -> LABEL from the wrist image (orange lever pixels between the jaws; independent of gripper position/current)
  -> open -> retreat up -> home.
Each attempt is saved as a datalog episode (data/real/B/<date>/ep_XXXX.npz, task=lever_grasp) with the servo log.
usage: grasp.py [dz=0.0] [dy=0.0]   (dz/dy: deliberate offsets of the final grasp point, for success/failure balance)"""
import sys, os, json, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'harness')))
_argv = sys.argv; sys.argv = ['lookmove']
import lookmove as LM
sys.argv = _argv
S, A, ARM, kin = LM.S, LM.A, LM.ARM, LM.kin
from datalog import Episode
KW = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
DZ = float(KW.get('dz', 0.0)); DY = float(KW.get('dy', 0.0))
import bots
ROLL = bots.ROLL0 + 1024; GOPEN, GCLOSED = 2700, 2040
EP = Episode(bots.BOT, task='lever_grasp', target='valve orange lever', root=f'{S.ROOT}/data/real',
             notes=f'grasp.py dz={DZ} dy={DY}; label from wrist RGB (lever pixels between the jaws)')

def keyframe(name, tag):
    try:
        z = np.load(f'{A.OUT}/{tag}.npz'); st = json.loads(str(z['state']))
        EP.keyframe(name, z['color_bgr'][..., ::-1], z['depth_mm'], eval(str(z['intrinsics'])), st['joints'], float(z['t']))
        for k, v in st['joints'].items(): pass
        EP.step(float(z['t']), {k: v for k, v in st['joints'].items()}, cmd={k: S.QCMD.get(k) for k in S.JOINTS})
    except Exception as ex: A.log(ev='keyframe_failed', name=name, err=str(ex))

def setraw(q):
    """set any joints (incl. 5, 6) by raw ticks, clamped to the EEPROM limits"""
    lim = {'5': bots.LIMITS['5'], '6': bots.LIMITS['6'], **S.LIM}
    q = {k: int(min(max(v, lim[k][0] + 25), lim[k][1] - 25)) for k, v in q.items()}
    S.QCMD.update({k: v for k, v in q.items() if k in S.JOINTS})
    return A.pose('set ' + ' '.join(f'{k}={v}' for k, v in q.items()))

def jaw_region_orange(tag):
    """label: fraction of orange pixels in the band between the two jaw blobs at the bottom of the wrist image"""
    z = np.load(f'{A.OUT}/{tag}.npz'); b = cv2.convertScaleAbs(z['color_bgr'], alpha=4, beta=10).astype(int)
    m = (b[..., 2] > b[..., 1] + 20) & (b[..., 2] > b[..., 0] + 15) & (b[..., 2] > 35)
    H, W = m.shape; d = z['depth_mm']
    jaws = (d[int(H * .55):, :] == 0)      # jaws are too close for depth: invalid blobs at the bottom
    cols = np.nonzero(jaws.mean(0) > 0.3)[0]
    if len(cols) < 20: return dict(orange_between=None, orange_total=float(m.mean()))
    gap = (cols.min(), cols.max())
    band = m[int(H * .45):, gap[0]:gap[1] + 1]
    return dict(orange_between=float(band.mean()), orange_total=float(m.mean()), gap=[int(gap[0]), int(gap[1])])

def attempt():
    S.setj(dict(S.QCMD)); o, st = LM.look('start'); keyframe('start', 'start')
    if o is None: return 'no_lever'
    o = LM.hover_loop(o, hover=0.06, rounds=8, tagp='h')
    if o is None: return 'hover_failed'
    keyframe('hover', A.LOG[-1].get('tag', 'h00') if False else sorted([f[:-4] for f in os.listdir(A.OUT) if f.startswith('h') and f.endswith('.npz')])[-1])
    # roll so that the jaws close front-back, open the jaws
    setraw({'5': ROLL}); setraw({'6': GOPEN})
    o2, st = LM.look('rolled')
    if o2 is not None: o = o2
    # re-aim 4 cm above, then descend
    o3 = LM.hover_loop(o, hover=0.04, rounds=4, tagp='a')
    if o3 is not None: o = o3
    tgt = o['Lw'] + np.array([0, DY, DZ]); d = tgt - o['Gw']
    tcp = o['Gw'] + d - o['R'] @ S.G_TCP
    try: sol = ARM.ik(tcp, o['raw'])
    except ValueError as ex: A.log(ev='ik_fail_descend', err=str(ex)); return 'ik_fail'
    q = dict(S.QCMD); q.update({k: v for k, v in sol.items() if k in S.JOINTS})
    ok, arms = LM.envelope_ok(dict(o['raw'], **q))
    if not ok: A.log(ev='ENVELOPE_STOP', arms=arms); return 'envelope'
    A.log(ev='descend', to=tgt.round(3).tolist(), cmd=q); S.setj(q)
    d_, K, st = A.snap('pre_close'); keyframe('pre_close', 'pre_close')
    # close slowly: in steps, stop when the jaw stalls (position stops changing)
    g_prev = st['joints']['6']['pos']
    for g in np.linspace(GOPEN, GCLOSED, 6)[1:]:
        res = setraw({'6': int(g)}); gp = res['6']['pos']
        A.log(ev='close_step', cmd=int(g), pos=gp, load=res['6']['load'])
        if abs(gp - g) > 60 and abs(gp - g_prev) < 15: break     # stalled on something
        g_prev = gp
    d_, K, st = A.snap('closed'); keyframe('closed', 'closed')
    lab = jaw_region_orange('closed'); A.log(ev='label_raw', **lab)
    # release and retreat (up 6 cm)
    setraw({'6': GOPEN}); o4, st = LM.look('released')
    up = o['Gw'] + np.array([0, 0, 0.08]); tcp = up - o['R'] @ S.G_TCP
    try:
        sol = ARM.ik(tcp, {k: v['pos'] for k, v in st['joints'].items()}); q = dict(S.QCMD); q.update({k: v for k, v in sol.items() if k in S.JOINTS}); S.setj(q)
    except ValueError: pass
    setraw({'5': bots.ROLL0, '6': GCLOSED + 55})
    ob = lab.get('orange_between')
    if ob is None: return 'label_unknown'
    return 'success' if ob > 0.02 else 'failure'

if __name__ == '__main__':
    outcome = 'error'
    try: outcome = attempt()
    finally:
        LM.safe_home()
        lab = 'success' if outcome == 'success' else 'failure' if outcome == 'failure' else 'unknown'
        EP.label(lab, failure=None if lab != 'failure' else 'miss', source='wrist_rgb_orange_between_jaws', notes=outcome)
        try: EP.meta['servo_log'] = A.OUT; print('EPISODE', EP.save(), outcome)
        except Exception as ex: print('episode save failed', ex)
