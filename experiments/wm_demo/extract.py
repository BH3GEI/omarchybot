"""Step 1: turn karto's saved posegraph into a (scan, pose) sequence.

Runs on robot A. Read-only on the map file; writes ~/wm_demo/data.npz.

The posegraph stores, for each of 393 keyframes: timestamp, odometric pose,
SLAM-optimized pose (robot base, map frame) and the laser points karto kept
in the ROBOT BASE frame (lidar extrinsic x=0.14 m already applied; verified by
checking which hypothesis makes consecutive keyframes overlap in the map). We
shift them back to the lidar's own frame (the ray origin), then bin into NB
angular bins (min range per bin).
"""
import json, os
import numpy as np

SRC = os.path.expanduser("~/adora_nano_dora_navigation/mapping/maps/room_20261028.posegraph.dora")
OUT = os.path.expanduser("~/wm_demo/data.npz")
NB = 180            # 2 deg bins (karto keeps ~140 pts/scan, 1 deg bins would be mostly holes)
RMIN, RMAX = 0.30, 8.0

d = json.load(open(SRC))["payload"]
L = d["laser"]; ex = (L["extrinsic_x"], L["extrinsic_y"], L["extrinsic_yaw"])
S = d["scans"]
N = len(S)
t = np.array([s["stamp"] for s in S])
opt = np.array([s["optimized_pose"] for s in S])
odo = np.array([s["odometric_pose"] for s in S])


def compose(a, b):
    """pose a (x,y,th) followed by b expressed in a's frame."""
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1],
                     a[..., 1] + s * b[..., 0] + c * b[..., 1],
                     a[..., 2] + b[..., 2]], -1)


def relative(a, b):
    """pose of b expressed in a's frame."""
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    th = np.arctan2(np.sin(b[..., 2] - a[..., 2]), np.cos(b[..., 2] - a[..., 2]))
    return np.stack([c * dx + s * dy, -s * dx + c * dy, th], -1)


exa = np.array(ex)
las_opt = compose(opt, np.broadcast_to(exa, opt.shape))   # lidar pose in map frame
las_odo = compose(odo, np.broadcast_to(exa, odo.shape))

scans = np.zeros((N, NB), np.float32)
valid = np.zeros((N, NB), bool)
npts = np.zeros(N, int)
for i, s in enumerate(S):
    P = np.asarray(s["points"], float)
    npts[i] = len(P)
    xr, yr = P[:, 0] - ex[0], P[:, 1] - ex[1]      # base frame -> lidar frame (extrinsic yaw is 0)
    r = np.hypot(xr, yr)
    a = np.arctan2(yr, xr) % (2 * np.pi)
    keep = (r >= RMIN)
    r = np.minimum(r[keep], RMAX); b = (a[keep] / (2 * np.pi) * NB).astype(int) % NB
    row = np.full(NB, np.inf)
    np.minimum.at(row, b, r)
    valid[i] = np.isfinite(row)
    scans[i] = np.where(valid[i], row, 0)

fill = valid.mean(0)
sector = fill > 0.05          # bins the lidar can actually see (rest is masked by the vendor driver)
# actions: lidar-frame motion between consecutive keyframes
act_odo = relative(las_odo[:-1], las_odo[1:])
act_opt = relative(las_opt[:-1], las_opt[1:])
np.savez(OUT, t=t, opt=opt, odo=odo, scans=scans, valid=valid, sector=sector,
         act_odo=act_odo, act_opt=act_opt, npts=npts)

print(f"keyframes={N} duration={t[-1]-t[0]:.0f}s dt_median={np.median(np.diff(t)):.2f}s pts/scan={npts.mean():.0f}")
print(f"visible bins={sector.sum()}/{NB} ({sector.sum()*360/NB:.0f} deg); fill rate inside visible sector={valid[:, sector].mean():.2f}")
print("visible sector bins:", np.where(sector)[0].min(), "-", np.where(sector)[0].max(), "missing:", np.where(~sector)[0][[0, -1]])
yaw = np.unwrap(opt[:, 2])
print(f"total rotation={np.degrees(yaw[-1]-yaw[0]):.0f} deg (path |dyaw| sum={np.degrees(np.abs(np.diff(yaw)).sum()):.0f}), path length={np.hypot(*np.diff(opt[:, :2], axis=0).T).sum():.2f} m")
e = act_odo - act_opt
print("odom-vs-slam action error: median |dx,dy| = %.4f m, median |dth| = %.2f deg" % (np.median(np.hypot(e[:, 0], e[:, 1])), np.degrees(np.median(np.abs(e[:, 2])))))
print("action stats (odo): |dth| deg pct 5/50/95:", np.round(np.degrees(np.percentile(np.abs(act_odo[:, 2]), [5, 50, 95])), 2),
      " |dxy| m pct:", np.round(np.percentile(np.hypot(act_odo[:, 0], act_odo[:, 1]), [5, 50, 95]), 4))
