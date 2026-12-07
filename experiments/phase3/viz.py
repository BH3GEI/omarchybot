"""Draw the keypoint net's heatmaps and keypoints on the first-look wrist frame (diagnostics; GT drawn in green).
  sim/.venv/bin/python phase3/viz.py <theta.npy> <seed> [linear|mlp] [out.jpg]"""
import sys,warnings;warnings.filterwarnings('ignore')
from pathlib import Path;sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,cv2,kp as K,episode as E
from env import SimEnv;from geom import Model;from motion import Motion
th=np.load(sys.argv[1]);seed=int(sys.argv[2]);kind=sys.argv[3] if len(sys.argv)>3 else 'linear'
out=sys.argv[4] if len(sys.argv)>4 else f'out/viz_{seed}.jpg'
net=K.LinearKeypointNet(th) if kind=='linear' else K.KeypointNet(th)
env=SimEnv('valve',seed,'random');m=Model();mo=Motion(env,m);mo.lease(90);look,d=E.look_pose(seed,True);mo.look(look,d)
f=env.frame();F,uv,P=K.features(f,m);L=net.heat(F);L=L-L.max(0);p=np.exp(L);p/=p.sum(0);k=net(f,m)
gt=E.project_true(env.tw,np.array(E.gt_keypoints_world(env.tw)))
img=f.rgb.copy()//2
for j,col in ((0,(255,60,60)),(1,(60,160,255))):
    w=p[:,j]/p[:,j].max()
    for (u,v),a in zip(uv,w):
        if a>0.05:img[v:v+4,u:u+4]=np.clip(img[v:v+4,u:u+4]+np.array(col)*a,0,255)
    cv2.circle(img,tuple(int(x) for x in k['uv'][j]),9,col,2);cv2.circle(img,tuple(int(x) for x in gt[j]),5,(0,255,0),2)
print('kp uv',k['uv'].round(0).tolist(),'gt',gt.round(0).tolist(),'neff',k['neff'].round(1).tolist(),'P3',k['P3'].round(3).tolist())
cv2.imwrite(out,img[...,::-1])
