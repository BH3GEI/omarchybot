"""Segment video encoder: camera frames -> H.264 fragmented MP4 per recorder segment.

Replaces dora-hub `video-encoder` (PNG per frame, then one ffmpeg run per episode: ~40 GB/h of PNG
scratch at 640x480@30 and a long encode burst; pinned to dora-rs 0.3.5) with the same idea done
streaming: frames are encoded as they arrive (PyAV/libx264, in a worker thread, bounded queue that
drops oldest instead of back-pressuring the dataflow).

Inputs: any image input id (JPEG bytes like dora-control camera/image, or raw bgr8/rgb8 with
width/height metadata) -> <seg>/<id>.mp4 + <seg>/<id>.frames.csv (frame,t_ns,pts_ms; line-flushed).
`segment`: JSON from recorder.py; files rotate whenever the segment changes.
Fragmented MP4 (empty_moov+frag_keyframe) stays decodable if the process dies mid-segment.
"""
import json, os, queue, threading, time
from fractions import Fraction
import av, cv2, numpy as np
from dora import Node

FPS = int(os.getenv('FPS', '30'))
CRF = os.getenv('CRF', '28')
PRESET = os.getenv('PRESET', 'veryfast')
GOP = os.getenv('GOP', str(FPS))
THREADS = os.getenv('THREADS', '2')
QMAX = int(os.getenv('QUEUE', '60'))


class Stream:
    def __init__(self, path, w, h):
        self.c = av.open(path + '.mp4', 'w', format='mp4',
                         options={'movflags': 'frag_keyframe+empty_moov+default_base_moof'})
        self.s = self.c.add_stream('libx264', rate=FPS,
                                   options={'crf': CRF, 'preset': PRESET, 'g': GOP, 'threads': THREADS})
        self.s.width, self.s.height, self.s.pix_fmt = w, h, 'yuv420p'
        self.s.codec_context.time_base = Fraction(1, 1000)
        self.s.time_base = Fraction(1, 1000)
        self.idx = open(path + '.frames.csv', 'w'); self.idx.write('frame,t_ns,pts_ms\n')
        self.n = 0; self.t0 = None; self.last_pts = -1

    def add(self, bgr, t_ns):
        if self.t0 is None: self.t0 = t_ns
        pts = max((t_ns - self.t0) // 1_000_000, self.last_pts + 1); self.last_pts = pts
        f = av.VideoFrame.from_ndarray(bgr, format='bgr24'); f.pts = pts; f.time_base = Fraction(1, 1000)
        for p in self.s.encode(f): self.c.mux(p)
        self.idx.write(f'{self.n},{t_ns},{pts}\n'); self.idx.flush(); self.n += 1

    def close(self):
        for p in self.s.encode(): self.c.mux(p)
        self.c.close(); self.idx.close()


def decode(value, md):
    b = value.to_numpy()
    enc = (md or {}).get('encoding', '')
    if enc in ('bgr8', 'rgb8') and 'width' in md:
        im = b.reshape(int(md['height']), int(md['width']), 3)
        return im[..., ::-1].copy() if enc == 'rgb8' else im
    return cv2.imdecode(b, cv2.IMREAD_COLOR)  # JPEG/PNG bytes (dora-control camera/image)


def worker(q, stats):
    seg = None; streams = {}
    while True:
        item = q.get()
        if item is None: break
        a, b, c = item
        if c['_seg'] is None: stats['no_segment'] += 1; continue
        if c['_seg'] != seg:  # recorder rotated the segment: close files, reopen lazily in the new dir
            for s in streams.values(): s.close()
            streams = {}; seg = c['_seg']
        try:
            im = decode(b, c)
            if im is None: stats['bad'] += 1; continue
            if a not in streams:
                streams[a] = Stream(os.path.join(seg, a), im.shape[1] // 2 * 2, im.shape[0] // 2 * 2)
            s = streams[a]
            if im.shape[1] != s.s.width or im.shape[0] != s.s.height: im = cv2.resize(im, (s.s.width, s.s.height))
            s.add(im, c['_t_ns']); stats['frames'] += 1
        except Exception as e:
            stats['bad'] += 1; print('encode error', a, e, flush=True)
    for s in streams.values(): s.close()


def main():
    node = Node(); q = queue.Queue(QMAX); stats = {'frames': 0, 'dropped': 0, 'bad': 0, 'no_segment': 0}
    th = threading.Thread(target=worker, args=(q, stats), daemon=True); th.start()
    last_seg = None; t_print = time.time()
    try:
        for event in node:
            if event['type'] == 'STOP': break
            if event['type'] != 'INPUT': continue
            if event['id'] == 'segment':
                d = json.loads(event['value'].to_numpy().tobytes())['dir']
                last_seg = d
                continue
            md = dict(event.get('metadata') or {}); md['_t_ns'] = time.time_ns(); md['_seg'] = last_seg
            item = (event['id'], event['value'], md)
            try: q.put_nowait(item)
            except queue.Full:
                try: q.get_nowait(); stats['dropped'] += 1
                except queue.Empty: pass
                q.put_nowait(item)
            if time.time() - t_print > 60: print('video', stats, 'queue', q.qsize(), flush=True); t_print = time.time()
    finally:
        while True:
            try: q.put_nowait(None); break
            except queue.Full: q.get_nowait()
        th.join(timeout=20); print('video final', stats, flush=True)


if __name__ == '__main__': main()
