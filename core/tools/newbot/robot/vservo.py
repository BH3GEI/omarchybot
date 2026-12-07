"""vservo.py: image-based lateral alignment of the jaw over the orange valve lever (pure functions; numpy + cv2).

    corr = servo(rgb, raw, K, bot='A')
    -> {'dxyz': [dx, dy, 0.0] (m, arm frame, |d| <= 1 cm), 'aligned': bool, 'confidence': 0..1, 'px': {...}}

Why: the wrist camera rides on the same link as the jaws, so the jaw tips sit at FIXED pixels. Aligning the lever with the
gap between the tips in the image does not depend on joint zeros or the camera mount (the parts the calibration gets
wrong). Only the DIRECTION of the correction uses the camera rotation, and it is applied in small steps, so a rotation
error of ~20 deg still converges (cos 20 = 0.94).

Contract (agreed with the robot owner session):
  - xy only. Depth is invalid at this range, so dz is always 0; how far to descend is left to the load guards,
    CONTACT_ABORT and JAW_LOW in dora_grasp.py. The valve stands free on the floor.
  - 'aligned' means only: the lever centroid lies in the pixel region between the two jaw tips.
  - confidence = 0 and dxyz = 0 when the lever is not seen or too small. A blob touching the image border (cut off)
    still steers toward its visible part, with confidence <= 0.3 and never 'aligned'.
  - each step is capped at 1 cm (MAX_STEP); dora_grasp applies its own cap too.
  - jaw tip pixels are MEASURED from recorded frames (median over frames, see measure_jaws), not projected through FK;
    separate constants for closed (j6 ~2100) and open (j6 ~2700) jaws. A missing constant -> confidence 0.
"""
import json, math, os
import numpy as np
import cv2

MAX_STEP = 0.010      # m per call
GAIN = 0.5            # fraction of the estimated error corrected per call
MIN_AREA = 150        # px (1280x720) for a lever blob
BORDER = 4            # px: a blob this close to the edge is treated as cut off
LINE_PERP, LINE_PAR, LINE_OVERLAP_M = 30, 47, 0.015   # px @1280x720: LINE_ALIGN tolerances (see servo())
DARK = 30             # mean pixel value below which the frame is too dark (night): confidence 0, never servo
# jaw tip pixels (x, y) at 1280x720, measured by measure_jaws() from A's daemon frames 2026-11-10/11 (121 closed frames).
# 'open' is None until frames with the jaws open (j6 ~2700) are recorded: then servo() refuses (confidence 0).
JAWS = {'A': {'closed': None, 'open': None}}
try:
    JAWS.update(json.load(open(os.environ.get('DORA_JAWS') or __file__.replace('vservo.py', 'vservo_jaws.json'))))
except Exception:
    pass


def normalise(rgb):
    """one brightness stretch for all channels (keeps the hue), so dark night frames and bright day frames look alike"""
    x = rgb.astype(np.float32)
    hi = float(np.percentile(x.max(axis=2), 99.5))
    return np.clip(x / max(hi, 20.0) * 255, 0, 255)


def orange_mask(rgb):
    n = normalise(rgb)
    r, g, b = n[..., 0], n[..., 1], n[..., 2]
    return (r > 110) & (r > g * 1.35 + 15) & (g > b * 0.9)


def find_lever(rgb, jaw_mask=None):
    m = orange_mask(rgb).astype(np.uint8)
    if jaw_mask is not None:
        m[jaw_mask] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = st[i]
    H, W = m.shape
    ys, xs = np.nonzero(lab == i)
    return dict(c=(float(cen[i][0]), float(cen[i][1])), area=int(a), bbox=[int(x), int(y), int(w), int(h)],
                cut=bool(x <= BORDER or y <= BORDER or x + w >= W - BORDER or y + h >= H - BORDER), xs=xs, ys=ys)


NEAR = 60    # px (1280 wide): the grasp point is the mean of lever pixels within this of the lever pixel nearest the jaws


def grasp_point(lev, tgt, W, H, s=1.0):
    """11-11: the lever is a ~15 cm handle; its centroid pulled the arm 14 cm left into a j1/j2 overload. Any part of
    the handle can be gripped, so aim at the part nearest the jaw gap. Cut = that near part touches the image border."""
    d = np.hypot(lev['xs'] - tgt[0], lev['ys'] - tgt[1])
    # 11-11 first contact: aiming at the very end let the jaws close beside the tip; take a band 30-100 px inside
    k = (d >= d.min() + 30 * s) & (d <= d.min() + 100 * s)
    if k.sum() < 50: k = d <= d.min() + NEAR * s
    u, v = float(lev['xs'][k].mean()), float(lev['ys'][k].mean())
    xs, ys = lev['xs'][k], lev['ys'][k]
    cut = bool(xs.min() <= BORDER or ys.min() <= BORDER or xs.max() >= W - 1 - BORDER or ys.max() >= H - 1 - BORDER)
    return u, v, cut


def measure_jaws(gray_frames):
    """jaw tips from many frames of the same jaw state: the jaws are static in the image, the scene is not.
    Returns {'left': (x, y), 'right': (x, y), 'mask_rle': ...} with the topmost point of each bright static blob."""
    A = np.stack([f / max(1.0, np.percentile(f, 99)) * 255 for f in gray_frames])
    med, sd = np.median(A, 0), A.std(0)
    H, W = med.shape
    m = (med > 200) & (sd < 40)
    m[: int(H * 0.7)] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    blobs = sorted([i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 800], key=lambda i: st[i, cv2.CC_STAT_AREA])[-2:]
    tips = []
    for i in blobs:
        ys, xs = np.nonzero(lab == i)
        top = ys.min()
        sel = ys <= top + 3
        tips.append((float(np.median(xs[sel])), float(top)))
    tips.sort()
    out = {'n_frames': len(gray_frames)}
    if len(tips) == 2:
        out.update(left=tips[0], right=tips[1])
    elif len(tips) == 1:
        out.update(left=tips[0], right=None)
    return out, (lab > 0) if n > 1 else None


def gap_region(jaws, up=70, down=25, shrink=0.15):
    (lx, ly), (rx, ry) = jaws['left'], jaws['right']
    w = rx - lx
    return dict(x0=lx + shrink * w, x1=rx - shrink * w, y0=min(ly, ry) - up, y1=max(ly, ry) + down,
                target=((lx + rx) / 2, (ly + ry) / 2 - up / 2))


def servo(rgb, raw, K, bot='A', lever_z=0.015, cam_pose=None):
    """rgb: HxWx3 RGB (uint8). raw: joint ticks {'1'..'6'}. K: intrinsics dict (fx, fy, cx, cy).
    cam_pose: optional (pc, Rc) camera pose in the arm frame; default from rkin (only its rotation matters much)."""
    zero = dict(dxyz=[0.0, 0.0, 0.0], aligned=False, confidence=0.0)
    state = 'open' if int(raw.get('6', 2100)) > 2400 else 'closed'
    jaws = JAWS.get(bot, {}).get(state)
    if not jaws or not jaws.get('right'):
        return dict(zero, reason=f'no measured jaw tips for {state} jaws')
    if float(rgb.mean()) < DARK:
        return dict(zero, reason=f'too dark (mean {rgb.mean():.0f} < {DARK}): no image servo at night')
    sx, sy = rgb.shape[1] / 1280.0, rgb.shape[0] / 720.0
    g = gap_region(jaws)
    tgt = (g['target'][0] * sx, g['target'][1] * sy)
    lev = find_lever(rgb)
    if lev is None or lev['area'] < MIN_AREA * sx * sy:
        return dict(zero, reason='lever not seen', lever=lev and {k: v for k, v in lev.items() if k not in ('xs', 'ys')})
    # a cut-off blob (2026-11-11 daylight: the lever ran off the bottom edge in 37/60 hovers) still gives the right
    # direction: move toward the visible part, low confidence, never 'aligned' until the whole lever is in view
    u, v, lev['cut'] = grasp_point(lev, tgt, rgb.shape[1], rgb.shape[0], sx)
    X = np.c_[lev['xs'], lev['ys']].astype(float); X -= X.mean(0)
    ev_ = np.linalg.eigh(X.T @ X)[1][:, -1]
    axis = float(np.degrees(np.arctan2(ev_[1], ev_[0])))          # handle long axis in the image (deg, mod 180)
    aligned = (not lev['cut']) and g['x0'] * sx <= u <= g['x1'] * sx and g['y0'] * sy <= v <= g['y1'] * sy
    if cam_pose is None:
        import rkin
        cam_pose = rkin.Arm(bot).cam(raw)
    pc, Rc = np.asarray(cam_pose[0]), np.asarray(cam_pose[1])
    ray = Rc @ np.array([(u - K['cx']) / K['fx'], (v - K['cy']) / K['fy'], 1.0])
    ray /= np.linalg.norm(ray)
    Z = float(np.clip((pc[2] - lever_z) / max(0.3, -ray[2]), 0.08, 0.6))   # rough range to the lever
    line = None
    if not aligned and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'LINE_ALIGN')):
        # 11-12 (B): the handle points along the approach and the reach limit stops the arm short. Any point along the
        # handle can be gripped, so 'aligned' = the jaw gap lies on the handle's centre line (perp < LINE_PERP px) AND
        # (revised condition) the handle's near end reaches >= LINE_OVERLAP_M past the jaw TIPS after counting the descent
        # parallax measured on A (+47 px) minus a 15 px margin. Pinching the very end is what tips the pipe over.
        P = np.c_[lev['xs'], lev['ys']].astype(float); c = P.mean(0)
        a = ev_ if (np.array(tgt) - c) @ ev_ >= 0 else -ev_          # unit axis pointing from the handle toward the jaws
        t = np.array(tgt) - c
        perp = abs(t[0] * a[1] - t[1] * a[0])
        end = float(((P - c) @ a).max())                              # handle's near end along the axis
        tip = float((np.array([tgt[0], tgt[1] + 35 * sy]) - c) @ a)  # jaw-tip line (gap target is up/2 = 35 px above it)
        need = tip + LINE_OVERLAP_M * K['fx'] / Z - (LINE_PAR - 15) * sy
        line = dict(perp=round(float(perp), 1), end=round(end, 1), tip=round(tip, 1), need=round(need, 1), Z=round(Z, 3))
        aligned = (not lev['cut']) and perp < LINE_PERP * sx and end >= need
    eu, ev = tgt[0] - u, tgt[1] - v                                         # where the lever must move in the image
    d_cam = np.array([-eu * Z / K['fx'], -ev * Z / K['fy'], 0.0])           # camera moves the other way
    d = Rc @ d_cam
    d[2] = 0.0
    d *= GAIN
    nrm = float(np.linalg.norm(d))
    if nrm > MAX_STEP:
        d *= MAX_STEP / nrm
    conf = float(min(1.0, lev['area'] / (4 * MIN_AREA * sx * sy)))
    if lev['cut']:
        conf = min(conf, 0.3)
    return dict(dxyz=[round(float(x), 4) for x in d], aligned=bool(aligned), confidence=round(conf, 2), cut=lev['cut'],
                px=dict(lever=[round(u, 1), round(v, 1)], target=[round(tgt[0], 1), round(tgt[1], 1)], err=[round(eu, 1), round(ev, 1)]),
                range_m=round(Z, 3), jaws=state, axis_deg=round(axis, 1), line=line)
