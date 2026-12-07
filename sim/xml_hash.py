"""xml_hash.py OUT.json : md5 of the twin xml of suite_valve (suite v1 code path) for train 0-199 and held-out 1000-1199,
plus the SuiteEnv start state (qpos, joint error delta, wrist frame md5 for a few seeds). Run on two commits and diff the json."""
import sys,json,hashlib;sys.path[:0]=['harness','../sim','.']
import numpy as np
import twin
from evalsuite import scenes
from evalsuite.envwrap import SuiteEnv
h=lambda b:hashlib.md5(b).hexdigest()
out={'xml':{s:h(twin.build('suite_valve',s).replace(str(twin.HERE),'SIM').encode()) for s in list(range(200))+list(range(1000,1200))}}
st={}
for s in (0,1,1000,1001):
    e=SuiteEnv('suite_valve',s,'random');f=e.frame()
    st[s]=dict(qpos=h(e.tw.d.qpos.tobytes()),delta=e.tw.delta.tolist(),rgb=h(f.rgb.tobytes()),depth=h(f.depth.tobytes()),truth=e.truth()['valve_deg'])
    e.tw.render.close();e.tw.render=None
out['start']=st;json.dump(out,open(sys.argv[1],'w'),indent=1)
print('xml all-hash',h(json.dumps(out['xml'],sort_keys=True).encode()),'start',h(json.dumps(st,sort_keys=True).encode()))
