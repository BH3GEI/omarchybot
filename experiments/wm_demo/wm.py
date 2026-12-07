"""Step 2: tiny lidar "world model" demo. Runs on robot A CPU (~minutes).

state  s_t : 180-bin lidar scan (2 deg bins, lidar frame, 0.3-8 m)
action a_t : lidar-frame motion (dx, dy, dyaw) between keyframes, from WHEEL ODOMETRY
target     : s_{t+1}, the next karto keyframe (~0.3 s later, ~3.4 deg rotation)

models
  a  "nothing changes"         s_{t+1} = s_t
  b  geometric (hand-written)  connect scan points into surface segments, move them by
                               the action, re-raycast from the new lidar pose
  c1 learned from scratch      tiny 1D CNN(s_t, a_t) -> s_{t+1}
  c2 learned residual          tiny 1D CNN(s_t, a_t, b's prediction) -> correction to b
"""
import json, os, time
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
HERE = os.path.expanduser("~/wm_demo")
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(HERE, "data.npz"))
SC, VA, SEC = D["scans"].astype(np.float64), D["valid"], D["sector"]
ODO_POSE, OPT_POSE = D["odo"], D["opt"]
N, NB = SC.shape
RMIN, RMAX = 0.30, 8.0
EXT = np.array([0.14, 0.0, 0.0])
ANG = (np.arange(NB) + 0.5) * 2 * np.pi / NB
U = np.c_[np.cos(ANG), np.sin(ANG)]
NXT, PRV = (np.arange(NB) + 1) % NB, (np.arange(NB) - 1) % NB
t0 = time.time()


# ---------------------------------------------------------------- poses / actions
def compose(a, b):
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1], a[..., 1] + s * b[..., 0] + c * b[..., 1], a[..., 2] + b[..., 2]], -1)


def relative(a, b):
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    th = np.arctan2(np.sin(b[..., 2] - a[..., 2]), np.cos(b[..., 2] - a[..., 2]))
    return np.stack([c * dx + s * dy, -s * dx + c * dy, th], -1)


LAS_ODO = compose(ODO_POSE, np.broadcast_to(EXT, ODO_POSE.shape))
LAS_OPT = compose(OPT_POSE, np.broadcast_to(EXT, OPT_POSE.shape))


def act(i, j, src="odo"):
    L = LAS_ODO if src == "odo" else LAS_OPT
    return relative(L[i], L[j])


# ---------------------------------------------------------------- model a & b
def fill(r, v):
    """give every visible-sector bin a value: copy the nearest valid bin (by angle)."""
    if not v.any():
        return r.copy()
    idx = np.where(v)[0]
    d = (np.arange(NB)[:, None] - idx[None]) % NB
    d = np.minimum(d, NB - d)
    return r[idx[d.argmin(1)]]


def geo(r, v, a):
    """hand-written rigid-motion world model with re-raycasting (handles occlusion via z-buffer)."""
    if not v.any():
        return np.zeros(NB), np.zeros(NB, bool)
    P = r[:, None] * U
    dx, dy, dth = a
    c, s = np.cos(dth), np.sin(dth)
    Q0 = P - [dx, dy]
    Q = np.c_[c * Q0[:, 0] + s * Q0[:, 1], -s * Q0[:, 0] + c * Q0[:, 1]]       # points in the NEW lidar frame
    seg = v & v[NXT] & (np.abs(r - r[NXT]) < np.maximum(0.2, 0.1 * np.minimum(r, r[NXT])))  # same surface?
    out = np.full(NB, np.inf)
    if seg.any():
        A, B = Q[seg], Q[NXT[seg]]
        Dd = B - A
        ux, uy = U[:, :1], U[:, 1:]
        det = -ux * Dd[None, :, 1] + Dd[None, :, 0] * uy
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (-A[None, :, 0] * Dd[None, :, 1] + Dd[None, :, 0] * A[None, :, 1]) / det
            ss = (ux * A[None, :, 1] - uy * A[None, :, 0]) / det
        hit = (np.abs(det) > 1e-9) & (ss >= 0) & (ss <= 1) & (tt > 0)
        out = np.where(hit, tt, np.inf).min(1)
    iso = v                                       # also splat every point into its own bin (keeps surface ends from eroding)
    if iso.any():
        q = Q[iso]
        b = ((np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi)) / (2 * np.pi) * NB).astype(int) % NB
        np.minimum.at(out, b, np.hypot(q[:, 0], q[:, 1]))
    ok = np.isfinite(out) & (out >= RMIN)
    return np.where(ok, np.minimum(out, RMAX), 0.0), ok


# ---------------------------------------------------------------- model c
class TinyWM(nn.Module):
    def __init__(self, cin, ch=24):
        super().__init__()
        L = []
        for i, dil in enumerate([1, 2, 4, 8, 1]):
            L += [nn.Conv1d(cin if i == 0 else ch, ch, 5, padding=2 * dil, dilation=dil, padding_mode="circular"), nn.GELU()]
        L += [nn.Conv1d(ch, 1, 1)]
        nn.init.zeros_(L[-1].weight); nn.init.zeros_(L[-1].bias)   # start as "no correction" (= model a for c1, = model b for c2)
        self.net = nn.Sequential(*L)

    def forward(self, x):
        return self.net(x)[:, 0]


ASCALE = np.array([50.0, 50.0, 10.0])


def features(r, v, a, residual):
    """per-bin input channels. base = what the network corrects (current scan for c1, geometric guess for c2)."""
    rf = fill(r, v) * SEC
    ch = [rf / 4, v.astype(float), SEC.astype(float)] + [np.full(NB, x) for x in a * ASCALE]
    base = rf
    if residual:
        br, bv = geo(r, v, a)
        bf = fill(br, bv) * SEC if bv.any() else rf
        ch += [bf / 4, bv.astype(float)]
        base = bf
    return np.stack(ch), base


def build(pairs, residual):
    X, B, Y, M = [], [], [], []
    for i, j in pairs:
        x, base = features(SC[i], VA[i], act(i, j), residual)
        X.append(x); B.append(base); Y.append(SC[j]); M.append(VA[j] & SEC)
    f = lambda z: torch.tensor(np.array(z), dtype=torch.float32)
    return f(X), f(B), f(Y), f(M)


def train(pairs, residual, seed=0, iters=1500):
    torch.manual_seed(seed); np.random.seed(seed)
    X, B, Y, M = build(pairs, residual)
    m = TinyWM(X.shape[1])
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for it in range(iters):
        idx = torch.randint(0, len(X), (32,))
        pred = B[idx] + m(X[idx])
        loss = ((pred - Y[idx]).abs() * M[idx]).sum() / M[idx].sum()      # L1 on bins the lidar actually saw
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m, float(loss.detach())


def c_predict(m, r, v, a, residual):
    x, base = features(r, v, a, residual)
    with torch.no_grad():
        y = base + m(torch.tensor(x[None], dtype=torch.float32))[0].numpy()
    return np.clip(y, RMIN, RMAX) * SEC, SEC.copy()


NPARAMS = sum(p.numel() for p in TinyWM(8).parameters())


# ---------------------------------------------------------------- splits (by time)
def blocks_split(bs=30):
    blk = np.arange(N) // bs
    test_blk = blk % 4 == 3
    tr = [(i, i + k) for k in (1, 2, 3) for i in range(N - k) if blk[i] == blk[i + k] and not test_blk[i]]
    te = [(i, i + 1) for i in range(N - 1) if blk[i] == blk[i + 1] and test_blk[i]]
    return tr, te, test_blk


def chrono_split(cut=275):
    tr = [(i, i + k) for k in (1, 2, 3) for i in range(cut - k)]
    te = [(i, i + 1) for i in range(cut + 1, N - 1)]
    return tr, te, np.arange(N) >= cut


def all_preds(i, j, models):
    r, v = SC[i], VA[i]
    P = {"a": (r.copy(), v.copy())}
    P["b"] = geo(r, v, act(i, j, "odo"))
    P["b_slam"] = geo(r, v, act(i, j, "opt"))
    for name, (m, res) in models.items():
        P[name] = c_predict(m, r, v, act(i, j, "odo"), res)
    return P


def evaluate(te, models):
    names = ["a", "b", "b_slam"] + list(models)
    err = {k: [] for k in names}; reveal = []; perbin = {k: np.full((len(te), NB), np.nan) for k in names}
    for n, (i, j) in enumerate(te):
        P = all_preds(i, j, models)
        tm = VA[j] & SEC
        _, bv = P["b"]
        reveal.append((~bv)[tm])
        for k in names:
            r, v = P[k]
            e = np.abs(fill(r, v) - SC[j])
            err[k].append(e[tm]); perbin[k][n, tm] = e[tm]
    reveal = np.concatenate(reveal)
    res = {}
    for k in names:
        e = np.concatenate(err[k])
        res[k] = dict(median=float(np.median(e)), mean=float(e.mean()), p90=float(np.percentile(e, 90)),
                      median_seen=float(np.median(e[~reveal])), median_new=float(np.median(e[reveal])) if reveal.any() else None)
    res["_frac_new_surface_bins"] = float(reveal.mean())
    res["_n_test"] = len(te)
    return res, perbin


# ---------------------------------------------------------------- run
LOG = {"n_keyframes": int(N), "bins": NB, "params_c1": sum(p.numel() for p in TinyWM(6).parameters()), "params_c2": NPARAMS}
RESULTS, KEEP = {}, {}
for split_name, split in [("interleaved", blocks_split), ("chronological", chrono_split)]:
    tr, te, test_mask = split()
    runs = []
    for seed in range(2):
        c1, l1 = train(tr, False, seed)
        c2, l2 = train(tr, True, seed)
        models = {"c1": (c1, False), "c2": (c2, True)}
        res, perbin = evaluate(te, models)
        runs.append(res)
        if seed == 0:
            KEEP[split_name] = dict(tr=tr, te=te, test_mask=test_mask, models=models, perbin=perbin)
        print(f"[{time.time()-t0:5.0f}s] {split_name} seed{seed}: n_train={len(tr)} n_test={len(te)} " +
              " ".join(f"{k}={res[k]['median']:.3f}" for k in ["a", "b", "b_slam", "c1", "c2"]), flush=True)
    agg = {}
    for k in ["a", "b", "b_slam", "c1", "c2"]:
        agg[k] = {m: [float(np.mean([r[k][m] for r in runs])), float(np.std([r[k][m] for r in runs]))]
                  for m in ["median", "mean", "p90", "median_seen", "median_new"]}
    agg["frac_new_surface_bins"] = runs[0]["_frac_new_surface_bins"]
    agg["n_train_pairs"], agg["n_test"] = len(tr), len(te)
    RESULTS[split_name] = agg

# ---------------------------------------------------------------- figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"a": "#8a8985", "b": "#2a78d6", "b_slam": "#2a78d6", "c1": "#eb6834", "c2": "#1baf7a", "true": INK}
LAB = {"a": "a: nothing changes", "b": "b: geometric (odom action)", "b_slam": "b*: geometric (SLAM action, oracle)",
       "c1": "c1: learned from scratch", "c2": "c2: learned residual on b", "true": "true next scan"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
DEG = np.degrees(ANG); DEGS = np.where(DEG > 180, DEG - 360, DEG)        # signed bearing, 0 = forward, + = left
ORD = np.argsort(DEGS)
VIS = SEC[ORD]
K = KEEP["interleaved"]; models = K["models"]


def unwrapped(ax, r, v, **kw):
    rr = np.where(v, r, np.nan)[ORD]
    ax.plot(DEGS[ORD], rr, **kw)


# fig1: dataset
fig = plt.figure(figsize=(12, 7.5))
ax = fig.add_subplot(2, 2, 1, projection="polar")
i0 = 200
ax.scatter(ANG[VA[i0]], SC[i0][VA[i0]], s=6, color=INK)
bl = ANG[~SEC]; ax.fill_between(np.linspace(bl.min(), bl.max(), 50), 0, 8, color="#f1f0ec")
ax.set_rmax(6); ax.set_title(f"one keyframe (#{i0}) in the lidar frame\n{SEC.sum()} of {NB} 2-deg bins visible; grey = blind sector masked by driver", fontsize=9)
ax.set_theta_zero_location("N")
ax = fig.add_subplot(2, 2, 2)
yaw = np.degrees(np.unwrap(OPT_POSE[:, 2]))
tm = K["test_mask"]
ax.scatter(np.arange(N), yaw, s=6, c=np.where(tm, COL["c1"], COL["b"]))
ax.set_xlabel("keyframe index"); ax.set_ylabel("robot heading (deg, unwrapped)")
ax.set_title("heading over the run: blue = train blocks, orange = test blocks (interleaved split)", fontsize=9)
ax.axvline(275, color=INK2, ls=":", lw=1); ax.text(277, yaw.min(), "chronological split: test = right of this line", fontsize=8, color=INK2)
ax = fig.add_subplot(2, 2, 3)
ax.plot(OPT_POSE[:, 0], OPT_POSE[:, 1], color=INK2, lw=1)
ax.scatter(OPT_POSE[:, 0], OPT_POSE[:, 1], s=8, c=np.arange(N), cmap="Blues")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("robot path (SLAM poses): ~2 spots + two ~0.3 m legs", fontsize=9)
ax = fig.add_subplot(2, 2, 4)
ao = act(np.arange(N - 1), np.arange(1, N), "odo"); ap = act(np.arange(N - 1), np.arange(1, N), "opt")
ax.scatter(np.degrees(ao[:, 2]), np.hypot(ao[:, 0], ao[:, 1]) * 100, s=8, color=COL["b"], label="odometry action (model input)")
ax.scatter(np.degrees(ap[:, 2]), np.hypot(ap[:, 0], ap[:, 1]) * 100, s=8, color=COL["c1"], label="SLAM-corrected motion")
ax.set_xlabel("yaw change per step (deg)"); ax.set_ylabel("lidar translation per step (cm)")
ax.set_title("actions: almost all are ~+3.4 deg turns (CCW); few CW turns; few straight steps", fontsize=9); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_dataset.png"), dpi=130); plt.close(fig)

# fig2: overlays
te = K["te"]
cands = {"turn": [p for p in te if act(*p)[2] > 0.04], "cw": [p for p in te if act(*p)[2] < -0.04],
         "move": [p for p in te if np.hypot(*act(*p)[:2]) > 0.03]}
pick = []
for nm in ["turn", "cw", "move"]:
    if cands[nm]:
        pick.append((nm, cands[nm][len(cands[nm]) // 2]))
fig = plt.figure(figsize=(4.6 * len(pick), 8.2))
for c, (nm, (i, j)) in enumerate(pick):
    P = all_preds(i, j, models); a = act(i, j)
    ax = fig.add_subplot(2, len(pick), c + 1, projection="polar"); ax.set_theta_zero_location("N")
    ax.scatter(ANG[VA[j]], SC[j][VA[j]], s=14, color=INK, label=LAB["true"], zorder=5)
    for k, sz in [("a", 5), ("b", 16), ("c2", 4)]:
        r, v = P[k]; ax.scatter(ANG[v & SEC], r[v & SEC], s=sz, color=COL[k], label=LAB[k], zorder=6)
    ax.set_rmax(5)
    ax.set_title(f"test #{i}->{j}  action: dyaw={np.degrees(a[2]):+.1f} deg, dx={a[0]*100:+.1f} cm, dy={a[1]*100:+.1f} cm", fontsize=8.5)
    if c == 0: ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.25, -0.25))
    ax = fig.add_subplot(2, len(pick), len(pick) + c + 1)
    unwrapped(ax, SC[j], VA[j], color=INK, marker="o", ms=3, lw=0, label="true next")
    for k in ["a", "b", "c1", "c2"]:
        r, v = P[k]; unwrapped(ax, fill(r, v), SEC, color=COL[k], lw=1.2, label=LAB[k])
    ax.set_xlim(-70, 140); ax.set_xlabel("bearing (deg, 0 = forward, + = left)"); ax.set_ylabel("range (m)")
    ax.set_title("same, unrolled (only the visible sector)", fontsize=8.5)
    if c == 0: ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_overlays.png"), dpi=130); plt.close(fig)

# fig3: error vs angle
pb = K["perbin"]
fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
for k in ["a", "b", "c1", "c2"]:
    med = np.nanmedian(pb[k], 0)
    axs[0].plot(DEGS[ORD][VIS], med[ORD][VIS], color=COL[k], lw=1.6, label=LAB[k])
axs[0].set_ylabel("median |error| per bin (m)"); axs[0].legend(fontsize=8)
axs[0].set_title("where in the field of view do models fail? (interleaved test set)", fontsize=9)
# fraction of bins b cannot raycast (new surface) per angle
newfrac = np.zeros(NB); cnt = np.zeros(NB)
for (i, j) in te:
    _, bv = geo(SC[i], VA[i], act(i, j)); tm = VA[j] & SEC
    newfrac += tm & ~bv; cnt += tm
axs[1].bar(DEGS[ORD][VIS], (newfrac / np.maximum(cnt, 1))[ORD][VIS], width=1.6, color=COL["a"])
axs[1].set_ylabel("share 'new surface'"); axs[1].set_xlabel("bearing (deg, 0 = forward, + = left). Robot mostly turns left (+)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_error_vs_angle.png"), dpi=130); plt.close(fig)

# fig4: imagination rollouts
H = 10
blk = np.arange(N) // 30
starts = [i for i in range(N - H) if K["test_mask"][i] and blk[i] == blk[i + H]][::2]
roll = {k: np.zeros((len(starts), H)) for k in ["a", "b", "b_slam", "c1", "c2"]}
example = None
for n, s0 in enumerate(starts):
    st = {k: (SC[s0].copy(), VA[s0].copy()) for k in roll}
    for h in range(H):
        i, j = s0 + h, s0 + h + 1
        for k in roll:
            r, v = st[k]
            if k == "b": st[k] = geo(r, v, act(i, j, "odo"))
            elif k == "b_slam": st[k] = geo(r, v, act(i, j, "opt"))
            elif k in ("c1", "c2"): st[k] = c_predict(models[k][0], r, v, act(i, j), models[k][1])
            r, v = st[k]; tm = VA[j] & SEC
            roll[k][n, h] = np.median(np.abs(fill(r, v) - SC[j])[tm])
        if n == len(starts) // 2 and h == H - 1:
            example = (s0, j, {k: st[k] for k in roll})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for k in ["a", "b", "b_slam", "c1", "c2"]:
    axs[0].plot(np.arange(1, H + 1), np.median(roll[k], 0), color=COL[k], lw=2, ls="--" if k == "b_slam" else "-", marker="o", ms=4, label=LAB[k])
axs[0].set_xlabel("imagined steps ahead (1 step ~ 0.3 s, ~3.4 deg)"); axs[0].set_ylabel("median |error| (m)")
axs[0].set_title(f"imagination: feed each model its own prediction ({len(starts)} test starts)", fontsize=9); axs[0].legend(fontsize=7.5)
s0, j, st = example
unwrapped(axs[1], SC[j], VA[j], color=INK, marker="o", ms=3, lw=0, label=f"true scan at step {H}")
unwrapped(axs[1], SC[s0], VA[s0], color=COL["a"], lw=1, label="start scan (= model a)")
for k in ["b", "c1", "c2"]:
    r, v = st[k]; unwrapped(axs[1], np.where(v, r, np.nan), v, color=COL[k], lw=1.4, label=LAB[k] + f" after {H} steps")
axs[1].set_xlim(-70, 140); axs[1].set_xlabel("bearing (deg)"); axs[1].set_ylabel("range (m)")
axs[1].set_title(f"example: start #{s0}, {H} imagined steps (gaps in b = surfaces it has never seen)", fontsize=9); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_imagination.png"), dpi=130); plt.close(fig)
RESULTS["rollout_median_err_by_step"] = {k: np.median(roll[k], 0).round(4).tolist() for k in roll}

# fig5: anomaly (fake 0.3 m box, front face 0.8 m away, random visible bearing)
rng = np.random.default_rng(0)
vis_idx = np.where(SEC)[0]
inner = vis_idx[(DEGS[vis_idx] > -50) & (DEGS[vis_idx] < 120)]


def inject(r, v, psi, dist=0.8, half=0.15):
    d = np.arctan2(np.sin(ANG - psi), np.cos(ANG - psi))
    hit = (np.abs(d) < np.pi / 2) & (np.abs(dist * np.tan(d)) <= half) & SEC
    rb = dist / np.cos(d)
    r2 = np.where(hit & (~v | (rb < r)), rb, r); v2 = v | hit
    return r2, v2, hit


THR = 0.30
scores = {k: {"clean": [], "box": []} for k in ["a", "b", "c2", "b_known", "c2_known"]}
ex5 = None
for n, (i, j) in enumerate(te):
    P = all_preds(i, j, models)
    psi = ANG[rng.choice(inner)]
    rbox, vbox, hit = inject(SC[j], VA[j], psi)
    known = P["b"][1]          # bins the geometric model could actually raycast (it has seen that surface)
    for k in scores:
        r, v = P[k.replace("_known", "")]; f = fill(r, v)
        for tag, (rt, vt) in {"clean": (SC[j], VA[j]), "box": (rbox, vbox)}.items():
            use = vt & SEC & (known if k.endswith("_known") else True)
            e = np.abs(f - rt)[use]
            scores[k][tag].append(int((e > THR).sum()))
    if ex5 is None and n >= len(te) // 3 and hit.sum() >= 5 and (np.abs(rbox - SC[j]) > 0.3).sum() >= 5:
        ex5 = (i, j, psi, rbox, vbox, P)
det = {}
for k in scores:
    cl, bx = np.array(scores[k]["clean"]), np.array(scores[k]["box"])
    thr = np.percentile(cl, 95)
    det[k] = dict(threshold_bins=float(thr), detect_rate=float((bx > thr).mean()), false_alarm=float((cl > thr).mean()),
                  clean_median=float(np.median(cl)), box_median=float(np.median(bx)))
RESULTS["anomaly"] = det
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
i, j, psi, rbox, vbox, P = ex5
unwrapped(axs[0], rbox, vbox, color="#e34948", marker="o", ms=3, lw=0, label="observed next scan WITH fake box")
unwrapped(axs[0], SC[j], VA[j], color=INK, marker="o", ms=2, lw=0, label="real next scan")
for k in ["b", "c2"]:
    r, v = P[k]; unwrapped(axs[0], fill(r, v), SEC, color=COL[k], lw=1.3, label=LAB[k] + " prediction")
axs[0].set_xlim(-70, 140); axs[0].set_xlabel("bearing (deg)"); axs[0].set_ylabel("range (m)"); axs[0].legend(fontsize=7)
axs[0].set_title(f"test #{i}->{j}: 0.3 m box placed 0.8 m away at {np.degrees(psi) if np.degrees(psi)<180 else np.degrees(psi)-360:+.0f} deg", fontsize=9)
for k in ["b", "c2"]:
    r, v = P[k]; e = np.abs(fill(r, v) - rbox); e[~(vbox & SEC)] = np.nan
    axs[1].plot(DEGS[ORD], e[ORD], color=COL[k], lw=1.3, label=LAB[k])
axs[1].axhline(THR, color=INK2, ls=":", lw=1); axs[1].text(-68, THR + 0.05, f"{THR} m", fontsize=8, color=INK2)
axs[1].set_xlim(-70, 140); axs[1].set_xlabel("bearing (deg)"); axs[1].set_ylabel("|prediction - observation| (m)")
axs[1].set_title("surprise per bin: the box shows up as a spike", fontsize=9); axs[1].legend(fontsize=7)
k = "b_known"
bins = np.arange(0, max(max(scores[k]["box"]), max(scores[k]["clean"])) + 2) - 0.5
axs[2].hist(scores[k]["clean"], bins=bins, color=COL["a"], alpha=0.8, label="normal next scans")
axs[2].hist(scores[k]["box"], bins=bins, color="#e34948", alpha=0.6, label="with fake box")
axs[2].axvline(det[k]["threshold_bins"] + 0.5, color=INK, ls="--", lw=1)
axs[2].set_xlabel(f"score = # bins with error > {THR} m (only bins b has seen)"); axs[2].set_ylabel("# test transitions")
axs[2].set_title(f"b, known bins only: catches {det[k]['detect_rate']*100:.0f}% of boxes at {det[k]['false_alarm']*100:.0f}% false alarms\n(all bins: b {det['b']['detect_rate']*100:.0f}%, c2 {det['c2']['detect_rate']*100:.0f}%, a {det['a']['detect_rate']*100:.0f}%)", fontsize=9)
axs[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_anomaly.png"), dpi=130); plt.close(fig)

RESULTS["meta"] = LOG | {"runtime_s": round(time.time() - t0, 1)}
json.dump(RESULTS, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(RESULTS, indent=1))
