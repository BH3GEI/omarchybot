import sys,warnings;sys.path.insert(0,'harness');warnings.filterwarnings('ignore')
import numpy as np,env,calibrate
e,h,segs,planes,plan,lev=calibrate.setup(int(sys.argv[1]),'random')
print('target',plan['target'],'planes',planes)
for g in segs:print(g['id'],g['kind'],g.get('parent'),g['color'],g['rgb'],'n',g['n'],'ext',g['ext_cm'],'ctr',np.round(g['ctr'],3).tolist(),'top',g['top_cm'])
t=e.truth();print({k:v['arm'] for k,v in t['bodies'].items()})
