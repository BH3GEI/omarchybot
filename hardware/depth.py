"""B-only Gemini 335 RGB-D snapshot -> evidence/B-depth-latest.{jpg,json,npy}; point lookup in camera frame."""
import json,sys
import numpy as np
from pathlib import Path
from remote import remote
CAPTURE="""import sys,json,cv2,numpy as np
sys.path.insert(0,'/home/HwHiAiUser/octos-deploy/octos-dora-bridge/bridge')
from octos_camera.orbbec_gemini335 import Gemini335Camera
cam=Gemini335Camera(color_size=(848,480),fps=30,warmup_frames=45)
try:
 f=cam.read(timeout_ms=8000)
 cv2.imwrite('/tmp/codex-depth-rgb.jpg',f.color_bgr);np.save('/tmp/codex-depth-mm.npy',f.depth_m*1000)
 info=vars(f.intrinsics);info['valid_fraction']=float(np.count_nonzero(f.depth_m)/f.depth_m.size)
 open('/tmp/codex-depth-info.json','w').write(json.dumps(info));print('RESULT',json.dumps(info))
finally:cam.close()
"""
def capture():
    r=remote('B','OCTOS_CAMERA_COLOR_FORMAT=BGR OCTOS_CAMERA_OUTPUT_COLOR_FIX=swap_rb OCTOS_CAMERA_GAIN=4 /home/HwHiAiUser/.venvs/orbbec-cam/bin/python -',CAPTURE.encode(),timeout=35)
    if r.returncode:raise RuntimeError(r.stderr.decode()[-800:])
    for src,dst in [('codex-depth-rgb.jpg','B-depth-latest.jpg'),('codex-depth-info.json','B-depth-latest.json'),('codex-depth-mm.npy','B-depth-latest.npy')]:
        Path('evidence/'+dst).write_bytes(remote('B','cat /tmp/'+src).stdout)
    return json.loads(Path('evidence/B-depth-latest.json').read_text())
def point(u,v,r=4):
    D=np.load('evidence/B-depth-latest.npy');i=json.loads(Path('evidence/B-depth-latest.json').read_text())
    q=D[v-r:v+r+1,u-r:u+r+1];q=q[(q>0)&np.isfinite(q)]
    if not len(q):return None
    z=float(np.median(q))/1000
    return [round((u-i['cx'])*z/i['fx'],3),round((v-i['cy'])*z/i['fy'],3),round(z,3)]
if __name__=='__main__':
    if sys.argv[1:]:print(point(int(sys.argv[1]),int(sys.argv[2])))
    else:print(capture())
