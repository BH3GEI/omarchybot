"""Orbbec Gemini 335 (B wrist) -> continuous, depth-aligned RGB-D stream for dora.

Derived from dora-hub `dora-pyorbbecksdk` 0.5.0 (node-hub/dora-pyorbbecksdk/dora_pyorbbecksdk/main.py), which does not
work on this unit as published (measured / known on B):
  - it asks for 640x480 RGB colour: on the Gemini 335 + 20T that stream is a constant grey image (YUYV is fine);
  - depth is not aligned to colour and no intrinsics are sent, so dora-object-to-pose would project the wrong pixels;
  - it blocks up to 100 ms per tick in wait_for_frames and JPEG-encodes every frame (CPU on a 3-core bot).
Here: YUYV colour + SDK software depth->colour alignment (hardware D2C yields no frames on this unit), a capture
thread that always holds the newest frame set (no per-capture warm-up: the stream stays open), raw rgb8 + uint16 mm.

Outputs (every tick that has a new frame):
  image      rgb8 HxWx3 flat uint8   meta: encoding=rgb8,width,height,seq,t_cap (unix s, host time at frame arrival)
  depth      uint16 mm HxW flat (aligned to image) meta: width,height,seq,t_cap, focal=[fx,fy] resolution=[cx,cy] (ints,
             the dora-object-to-pose convention), fx,fy,cx,cy (floats)
  image_jpeg JPEG of image every VIZ_EVERY ticks (for rerun / remote viewers)  meta: encoding=jpeg,primitive=image
Env: COLOR_SIZE=848x480  FPS=30  GAIN=4 (colour gain; device default 16 over-exposes)  EXPOSURE (manual, else auto)
     DEPTH_FILTERS=0|1 (SDK recommended post filters, default 0: CPU)  VIZ_EVERY=3  JPEG_QUALITY=80
"""
import os, sys, time, threading
import numpy as np, pyarrow as pa, cv2
from dora import Node
import pyorbbecsdk as ob

W, H = map(int, os.environ.get('COLOR_SIZE', '848x480').lower().split('x'))
FPS = int(os.environ.get('FPS', '30'))
VIZ_EVERY = int(os.environ.get('VIZ_EVERY', '3'))
JPEG_Q = int(os.environ.get('JPEG_QUALITY', '80'))


def profile(pipe, sensor, w, h, fmt, fps):
    pl = pipe.get_stream_profile_list(sensor)
    try:
        return pl.get_video_stream_profile(w, h, fmt, fps)
    except Exception as e:  # noqa: BLE001
        print(f'[orbbec] {w}x{h} {fmt} {fps} unavailable ({e}); default profile', flush=True)
        return pl.get_default_video_stream_profile()


def open_camera():
    devs = ob.Context().query_devices()
    if devs.get_count() == 0:
        raise RuntimeError('no Orbbec device')
    dev = devs.get_device_by_index(int(os.environ.get('DEVICE_INDEX', '0')))
    pipe, cfg = ob.Pipeline(dev), ob.Config()
    dp = profile(pipe, ob.OBSensorType.DEPTH_SENSOR, W, H, ob.OBFormat.Y16, FPS)
    cp = profile(pipe, ob.OBSensorType.COLOR_SENSOR, W, H, ob.OBFormat.YUYV, FPS)
    cfg.enable_stream(dp); cfg.enable_stream(cp)
    cfg.set_align_mode(ob.OBAlignMode.SW_MODE)
    # exposure/gain must be set before start (ignored while streaming on this firmware)
    try:
        if os.environ.get('EXPOSURE'):
            dev.set_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, False)
            dev.set_int_property(ob.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, int(os.environ['EXPOSURE']))
        else:
            dev.set_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, True)
        dev.set_int_property(ob.OBPropertyID.OB_PROP_COLOR_GAIN_INT, int(os.environ.get('GAIN', '4')))
    except Exception as e:  # noqa: BLE001
        print(f'[orbbec] exposure/gain setup failed: {e}', flush=True)
    pipe.start(cfg)
    try:
        pipe.enable_frame_sync()
    except Exception:  # noqa: BLE001
        pass
    filters = None
    if os.environ.get('DEPTH_FILTERS', '0') == '1':
        filters = dev.get_sensor(ob.OBSensorType.DEPTH_SENSOR).get_recommended_filters()
    ci = cp.get_intrinsic() if hasattr(cp, 'get_intrinsic') else cp.get_intrinsics()
    K = dict(fx=float(ci.fx), fy=float(ci.fy), cx=float(ci.cx), cy=float(ci.cy))
    print(f'[orbbec] colour {cp.get_width()}x{cp.get_height()} {cp.get_format()} depth {dp.get_width()}x{dp.get_height()} K={K}', flush=True)
    return pipe, filters, K


def buf(frame, dtype):
    """frame payload as a flat array of dtype (pyorbbecsdk 1.3 returns a possibly non-contiguous uint8 ndarray)"""
    raw = frame.get_data()
    if isinstance(raw, np.ndarray):
        return np.ascontiguousarray(raw).reshape(-1).view(dtype)
    return np.frombuffer(raw, dtype)


class Grabber(threading.Thread):
    """keeps only the newest complete, aligned frame set"""
    def __init__(self, pipe, filters):
        super().__init__(daemon=True)
        self.pipe, self.filters, self.lock, self.latest, self.seq, self.err, self.run_ = pipe, filters, threading.Lock(), None, 0, None, True
        self.n, self.t0 = 0, time.time()

    def run(self):
        try:
            while self.run_:
                fs = self.pipe.wait_for_frames(200)
                if fs is None:
                    continue
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if c is None or d is None:
                    continue
                t = time.time()
                if self.filters is not None:
                    for i in range(self.filters.get_count()):
                        f = self.filters.get_filter(i)
                        if f and f.is_enabled():
                            d = f.process(d).as_depth_frame()
                h, w = c.get_height(), c.get_width()
                yuyv = buf(c, np.uint8).reshape(h, w, 2)
                rgb = cv2.cvtColor(yuyv, cv2.COLOR_YUV2RGB_YUY2)
                dh, dw = d.get_height(), d.get_width()
                dep = buf(d, np.uint16).reshape(dh, dw)
                scale = float(d.get_depth_scale())  # raw units -> mm
                dep = dep.copy() if scale == 1.0 else np.clip(dep.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
                with self.lock:
                    self.seq += 1; self.n += 1
                    self.latest = (self.seq, t, rgb, dep)
        except Exception as e:  # noqa: BLE001
            self.err = e


def main():
    pipe, filters, K = open_camera()
    g = Grabber(pipe, filters); g.start()
    node, sent, tick = Node(), 0, 0
    last_log = time.time()
    try:
        for ev in node:
            if ev['type'] == 'STOP':
                break
            if ev['type'] != 'INPUT':
                continue
            if g.err:
                raise RuntimeError(f'orbbec capture failed: {g.err}')
            with g.lock:
                cur = g.latest
            if cur is None or cur[0] == sent:
                continue
            seq, t, rgb, dep = cur; sent = seq; tick += 1
            h, w = rgb.shape[:2]; dh, dw = dep.shape
            if (dw, dh) != (w, h):  # alignment should make these equal; refuse silently-wrong geometry
                raise RuntimeError(f'depth {dw}x{dh} not aligned to colour {w}x{h}')
            node.send_output('image', pa.array(rgb.ravel()), {'encoding': 'rgb8', 'width': w, 'height': h, 'seq': seq, 't_cap': t})
            node.send_output('depth', pa.array(dep.ravel()), {'width': w, 'height': h, 'seq': seq, 't_cap': t,
                             'focal': [int(round(K['fx'])), int(round(K['fy']))], 'resolution': [int(round(K['cx'])), int(round(K['cy']))],
                             'fx': K['fx'], 'fy': K['fy'], 'cx': K['cx'], 'cy': K['cy']})
            if tick % VIZ_EVERY == 0:
                ok, jpg = cv2.imencode('.jpg', rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                if ok:
                    node.send_output('image_jpeg', pa.array(jpg.ravel()), {'encoding': 'jpeg', 'primitive': 'image', 'width': w, 'height': h, 'seq': seq})
            if time.time() - last_log > 10:
                dt = time.time() - g.t0
                print(f'[orbbec] device fps {g.n / dt:.1f}, published {tick} ticks', flush=True)
                g.n, g.t0, last_log = 0, time.time(), time.time()
    finally:
        g.run_ = False; g.join(1)
        pipe.stop()


if __name__ == '__main__':
    main()
