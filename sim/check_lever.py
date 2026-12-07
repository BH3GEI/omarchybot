"""Perception check on the twin: real valve_bot.lever() on a twin RGB-D frame vs ground-truth lever pose."""
import os,sys,json,urllib.request;sys.path.insert(0,'../core')
os.environ.setdefault('DORA_SIM','http://127.0.0.1:8877');os.environ.setdefault('VALVE_OUT',os.path.join(os.path.dirname(__file__),'out','valve'))
os.makedirs(os.environ['VALVE_OUT'],exist_ok=True)
import numpy as np,valve_bot as vb
def truth():return json.load(urllib.request.urlopen(vb.U+'sim/truth'))
def lever_truth(t):
    root=np.array(t['bodies']['valve_lever']['arm']);th=np.radians(t.get('valve_deg',0))
    return root+np.array([-np.cos(th),0,np.sin(th)])*0.032   # lever centre (6.4 cm lever)
if __name__=='__main__':
    cam=vb.Cam();img,D,i,r=cam.read('check')
    L=vb.lever(img,D,i,r);t=truth();gt=lever_truth(t)
    if not L or 'ctr' not in L:print('lever not seen',L);sys.exit(1)
    e=np.array(L['ctr'])-gt
    print('perceived ctr',L['ctr'],'truth',gt.round(4).tolist(),'err mm',(e*1000).round(1).tolist(),'|e| %.1f mm'%(np.linalg.norm(e)*1000),'error mode',t['error'])
