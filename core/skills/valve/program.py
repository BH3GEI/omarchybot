"""Runs ON robot B (orbbec venv python, needs ~/valve-skill/valve_bot.py): valve turn = perceive -> bias -> replay.
SKELETON until skills/valve/demo.jsonl exists (see README.md). argv: [speed] [--dry]
1. base approach so the lever sits near the demo's base.approach target (valve_approach.py, closed loop on depth)
2. wrist depth -> lever centre in the arm base frame now; bias = now - demo meta.object.ctr (z from the floor fit)
3. set the bias (capped by the controller), replay the demo through the safety path, look again to verify."""
import sys,os,json,time,uuid
sys.path.insert(0,os.path.expanduser('~/valve-skill'));sys.path.insert(0,os.path.expanduser('~/codex-dora-control-20261028'))
import numpy as np
from valve_bot import Cam,lever,go,log,api   # the valve agent's perception + gateway helpers
import demo
speed=float(sys.argv[1]) if len(sys.argv)>1 and not sys.argv[1].startswith('--') else 0.5
head,_=demo.load(os.path.expanduser('~/codex-dora-control-20261028/demos/valve.jsonl'))
ref=np.array(head['meta']['object']['ctr'])
cam=Cam()
try:
    img,D,i,r=cam.read('program-look');L=lever(img,D,i,r)
    if not L or 'ctr' not in L:raise SystemExit(f'lever not seen: {L}')
    b=np.array(L['ctr'])-ref;b[2]=0.0   # lever on the floor: lateral offset only; height comes from the demo
    log('lever now',np.round(L['ctr'],3).tolist(),'demo',ref.round(3).tolist(),'bias',b.round(3).tolist())
    if np.linalg.norm(b)>demo.MAX_BIAS:raise SystemExit('offset beyond the bias cap: run the base approach first (valve_approach.py)')
    if '--dry' in sys.argv:raise SystemExit(0)
    go({'kind':'bias','xyz':[float(x) for x in b]},'bias')
    import uuid
    c={'id':uuid.uuid4().hex,'kind':'traj','demo':'valve','speed':speed};api(c)   # a replay outlasts go()'s 8 s wait
    while True:
        s=api();res=s['results'].get(c['id']);l=s.get('last_command') or {}
        if l.get('id')==c['id'] and l.get('status')=='rejected':raise SystemExit('replay rejected: '+l['error'])
        if res and res['status']!='running':break
        time.sleep(0.2)
    tr=s.get('traj') or {}
    log('replay',tr.get('status'),tr.get('error'))
    img,D,i,r=cam.read('program-after');L2=lever(img,D,i,r);log('lever after',L2 and {k:v for k,v in L2.items() if k!='P'})
finally:cam.close()
