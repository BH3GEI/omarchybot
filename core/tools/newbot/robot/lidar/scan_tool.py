"""scan_tool.py: read-only analysis of lidar_once.sh dumps (json lines of LaserScan).
    scan_tool.py sectors FILE            nearest range (m) per 30 deg sector (lidar frame, ccw from angle 0)
    scan_tool.py reg REF NEW             2D ICP of NEW onto REF -> dtheta (deg), dx, dy (m) of the base between them
Used for base moves of a tethered bot (2026-11-11): side clearance before strafing, yaw drift after each step."""
import json, sys
import numpy as np


def load(path):
    R = []
    for l in open(path):
        s = json.loads(l)
        r = np.array([np.nan if v is None else v for v in s['ranges']], float)
        R.append(r)
    n = min(len(r) for r in R)
    R = np.array([r[:n] for r in R])
    R[(R < 0.08) | (R > 8)] = np.nan
    r = np.nanmedian(R, axis=0)
    s = json.loads(open(path).readline())
    a = s['angle_min'] + np.arange(n) * s['angle_increment']
    return a, r


def pts(a, r, rmin=0.35):
    k = np.isfinite(r) & (r > rmin)     # nearer points ride along with the bot (own body, cable): they bias ICP to zero
    return np.c_[r[k] * np.cos(a[k]), r[k] * np.sin(a[k])]


def icp(P, Q, it=60, t0=(0.0, 0.0)):
    """align Q to P; returns R (2x2), t: P ~ R Q + t (t0: initial guess, e.g. the odometry)"""
    from scipy.spatial import cKDTree
    T = cKDTree(P); Rt, tt = np.eye(2), np.array(t0, float)
    for _ in range(it):
        Qm = Q @ Rt.T + tt
        d, i = T.query(Qm)
        k = d < max(0.05, np.percentile(d, 70))
        a, b = Qm[k], P[i[k]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        Ri = (U @ Vt).T
        if np.linalg.det(Ri) < 0: Vt[1] *= -1; Ri = (U @ Vt).T
        ti = cb - Ri @ ca
        Rt, tt = Ri @ Rt, Ri @ tt + ti
    return Rt, tt, float(np.median(d[k]))


if __name__ == '__main__':
    if sys.argv[1] == 'sectors':
        a, r = load(sys.argv[2])
        deg = np.degrees(a) % 360
        out = {}
        for s0 in range(0, 360, 30):
            k = (deg >= s0) & (deg < s0 + 30) & np.isfinite(r)
            out[s0] = round(float(r[k].min()), 3) if k.any() else None
        print(json.dumps(out))
    elif sys.argv[1] == 'reg':
        a0, r0 = load(sys.argv[2]); a1, r1 = load(sys.argv[3])
        t0 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.0, 0.0)
        R, t, res = icp(pts(a0, r0), pts(a1, r1), t0=t0)
        # P ~ R Q + t: a fixed point seen at Q in the new frame sits at P in the old one -> the base rotated by +th, moved by t
        th = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        print(json.dumps({'dtheta_deg': round(th, 2), 'dx': round(float(t[0]), 4), 'dy': round(float(t[1]), 4), 'resid_m': round(res, 4)}))
