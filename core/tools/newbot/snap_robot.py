"""Runs ON the robot: grab one wrist frame from the streamer + the current servo state, write one compact npz to stdout."""
import sys,io,json,time,urllib.request,numpy as np,cv2
for i in range(5):
    try:
        z=np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:8890/snap.npz',timeout=10).read()));break
    except Exception:time.sleep(2)
st=open('/tmp/newbot_state.json').read()
b=io.BytesIO()
np.savez(b,color_jpg=np.frombuffer(cv2.imencode('.jpg',z['color_bgr'],[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes(),np.uint8),
         depth_png=np.frombuffer(cv2.imencode('.png',z['depth_mm'])[1].tobytes(),np.uint8),intrinsics=z['intrinsics'],t=z['t'],state=np.array(st))
sys.stdout.buffer.write(b.getvalue())
