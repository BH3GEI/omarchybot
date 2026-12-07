"""Glue between dora-yolo, dora-object-to-pose and dora-rerun; publishes the LLM-facing JSON summary.

Inputs
  depth  orbbec/depth   uint16 mm, aligned to the colour image (metadata seq, t_cap, focal, resolution, fx..cy)
  bbox   yolo/bbox      dora-yolo struct {bbox: [x0,y0,x1,y1,...] float, conf: [...], labels: [...]} (metadata passes
                        through from the image, so seq/t_cap identify the frame the boxes belong to)
  pose   to_pose/pose   dora-object-to-pose float32, 6 per box [x,y,z,r,p,yaw] (encoding xyzrpy)
Outputs
  depth_sync  the depth frame YOLO actually saw (same seq), sent just before boxes2d -> to_pose (to_pose only caches the
              latest depth; without this the boxes would be projected on a depth frame ~1 detector latency newer)
  boxes2d     Int64 flat [x0,y0,x1,y1]*n -> to_pose (its input format; dora-yolo's struct is silently ignored by it)
  objects     ONE compact JSON string per detector frame (perceive.py spirit), e.g.
              {"bot":"B","camera":"wrist_rgbd","t":..,"seq":..,"size":[848,480],"objects":[{"label":"cup","score":0.71,
               "bbox":[x0,y0,x1,y1],"center_px":[u,v],"xyz_cam_m":[x,y,z],"size_m":[w,h]}],"ms":{"det":..,"e2e":..},"fps":..}
              xyz_cam_m: wrist camera frame, x right, y down, z forward (same as perceive.py), from dora-object-to-pose.
  boxes3d     rerun Boxes3D (center_half_size, same camera frame) ; depth_viz  half-res depth + pinhole for rerun
Env: CONF_MIN=0.35  MAX_OBJ=8  VIZ_EVERY=5 (depth_viz every n depth frames)  BOT=B
"""
import os, json, time, collections
import numpy as np, pyarrow as pa
from dora import Node

CONF_MIN = float(os.environ.get('CONF_MIN', '0.35'))
MAX_OBJ = int(os.environ.get('MAX_OBJ', '8'))
VIZ_EVERY = int(os.environ.get('VIZ_EVERY', '5'))
BOT = os.environ.get('BOT', 'B')


def to_cam(p):
    """dora-object-to-pose output with CAMERA_PITCH=pi -> camera frame (x right, y down, z fwd).
    to_pose maps a pixel to x=(v-cy)z/fy, y=(u-cx)z/fx, then new=(sin*z+cos*x, -y, cos*z-sin*x); at pitch pi that is
    (-y_down, -x_right, -z). Its near-surface filter keeps new_z > (mean+min)/2, i.e. drops the far background tail
    (at the default pitch 2.47 rad, tuned for a tilted head camera, it keeps an arbitrary half of the points)."""
    return [-p[1], -p[0], -p[2]]


def main():
    node = Node()
    depths = collections.OrderedDict()  # seq -> (array, metadata)
    pending = {}                        # seq -> dict(dets, meta, t_bbox)
    fps_t = collections.deque(maxlen=20)
    ndepth = 0
    for ev in node:
        if ev['type'] == 'STOP':
            break
        if ev['type'] != 'INPUT':
            continue
        eid, meta, val = ev['id'], ev['metadata'], ev['value']
        if eid == 'depth':
            ndepth += 1
            depths[meta['seq']] = (val, meta)
            while len(depths) > 12:
                depths.popitem(last=False)
            if ndepth % VIZ_EVERY == 0:
                w, h = meta['width'], meta['height']
                d = val.to_numpy().reshape(h, w)[::2, ::2]
                node.send_output('depth_viz', pa.array(np.ascontiguousarray(d).ravel()), {
                    'primitive': 'depth', 'width': w // 2, 'height': h // 2,
                    'focal': [meta['fx'] / 2, meta['fy'] / 2], 'principal_point': [meta['cx'] / 2, meta['cy'] / 2],
                    'camera_position': [0.0, 0.0, 0.0], 'camera_orientation': [0.0, 0.0, 0.0, 1.0]})
        elif eid == 'bbox':
            t_bbox = time.time()
            r = val[0].as_py() if len(val) else {'bbox': [], 'conf': [], 'labels': []}
            b = np.asarray(r['bbox'], float).reshape(-1, 4)
            dets = [dict(label=l, score=round(float(c), 3), bbox=[int(round(v)) for v in bb])
                    for bb, c, l in zip(b, r['conf'], r['labels']) if c >= CONF_MIN]
            dets = sorted(dets, key=lambda d: -d['score'])[:MAX_OBJ]
            seq = meta.get('seq')
            fps_t.append(t_bbox)
            if seq in depths and dets:
                dv, dm = depths[seq]
                node.send_output('depth_sync', dv, {k: dm[k] for k in ('width', 'height', 'focal', 'resolution', 'seq')})
                pending[seq] = dict(dets=dets, meta=meta, t_bbox=t_bbox, K=dm)
                node.send_output('boxes2d', pa.array(np.array([d['bbox'] for d in dets], np.int64).ravel()), {'seq': seq})
                for s in [s for s in pending if s < seq - 30]:
                    pending.pop(s)
            else:
                notes = [] if not dets else ['no depth frame for this image (dropped)']
                publish(node, BOT, meta, dets, None, t_bbox, fps_t, notes)
        elif eid == 'pose':
            p = pending.pop(meta.get('seq'), None)
            if p is None:
                continue
            poses = np.asarray(val.to_numpy(), float).reshape(-1, 6)
            publish(node, BOT, p['meta'], p['dets'], (poses, p['K']), p['t_bbox'], fps_t, [])


def publish(node, bot, meta, dets, poses, t_bbox, fps_t, notes):
    W, H, t_cap = meta.get('width'), meta.get('height'), meta.get('t_cap', t_bbox)
    objs = []
    for d in dets:
        x0, y0, x1, y1 = d['bbox']
        objs.append(dict(label=d['label'], score=d['score'], bbox=d['bbox'], center_px=[(x0 + x1) // 2, (y0 + y1) // 2]))
    if poses is not None:
        P, K = poses
        # to_pose drops boxes with no valid depth (filter_map) -> match each pose back to the box it reprojects into
        free = set(range(len(objs)))
        for p in P:
            x, y, z = to_cam(p)
            if z <= 0:
                continue
            u, v = K['fx'] * x / z + K['cx'], K['fy'] * y / z + K['cy']
            cand = [i for i in free if objs[i]['bbox'][0] - 4 <= u <= objs[i]['bbox'][2] + 4 and objs[i]['bbox'][1] - 4 <= v <= objs[i]['bbox'][3] + 4]
            if not cand:
                continue
            i = min(cand, key=lambda i: (objs[i]['center_px'][0] - u) ** 2 + (objs[i]['center_px'][1] - v) ** 2)
            free.discard(i)
            o = objs[i]; x0, y0, x1, y1 = o['bbox']
            o['xyz_cam_m'] = [round(x, 3), round(y, 3), round(z, 3)]
            o['size_m'] = [round((x1 - x0) * z / K['fx'], 3), round((y1 - y0) * z / K['fy'], 3)]
        notes += [f"no depth for {objs[i]['label']}" for i in sorted(free)]
    now = time.time()
    fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 and fps_t[-1] > fps_t[0] else None
    out = dict(bot=bot, camera='wrist_rgbd', t=round(t_cap, 3), seq=meta.get('seq'), size=[W, H], objects=objs,
               ms=dict(det=int((t_bbox - t_cap) * 1000), e2e=int((now - t_cap) * 1000)))
    if fps:
        out['fps'] = round(fps, 1)
    if notes:
        out['notes'] = notes[:6]
    node.send_output('objects', pa.array([json.dumps(out, separators=(',', ':'))]), {'primitive': 'text'})
    with3d = [o for o in objs if 'xyz_cam_m' in o]
    c, hs = [], []
    for o in with3d:
        c += o['xyz_cam_m']; s = o['size_m']; hs += [s[0] / 2, s[1] / 2, min(s) / 2]
    node.send_output('boxes3d', pa.array([{'bbox': [float(v) for v in centers_half(c, hs)],
                                           'labels': [f"{o['label']} {o['xyz_cam_m'][2]:.2f}m" for o in with3d]}]),
                     {'primitive': 'boxes3d', 'format': 'center_half_size'})


def centers_half(c, hs):
    """interleave per box: cx,cy,cz,hx,hy,hz"""
    out = []
    for i in range(len(c) // 3):
        out += c[3 * i:3 * i + 3] + hs[3 * i:3 * i + 3]
    return out


if __name__ == '__main__':
    main()
