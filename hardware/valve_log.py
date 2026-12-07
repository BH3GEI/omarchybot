"""Runs ON B in the background: polls the loopback gateway at ~20 Hz and appends compact records (joints, TCP from
controller geometry, gripper, wheels, active command, lease) to argv[1] (jsonl) until argv[2] seconds elapse."""
import json,sys,time,urllib.request,os
sys.path.insert(0,os.path.expanduser('~/codex-dora-control-20261028'))
import kin
A=kin.Arm(kin.CAL['B']);out=open(sys.argv[1],'a');end=time.time()+float(sys.argv[2])
while time.time()<end:
    t0=time.time()
    try:
        s=json.load(urllib.request.urlopen('http://127.0.0.1:8877/',timeout=1));r={k:v['pos'] for k,v in s['hardware']['joints'].items()}
        v=A.view(r);a=s.get('active') or {}
        out.write(json.dumps({'t':round(t0,3),'hw_t':s['hardware']['time'],'joints':r,'tcp':v['tcp'],'pitch':v['pitch'],
            'wheels':s['hardware']['wheel_speed'],'active':{k:a.get(k) for k in ('id','kind','targets','velocity')} if a else None,
            'lease_s':s.get('lease_s'),'posture':s.get('posture'),'fault':s.get('fault')})+'\n');out.flush()
    except Exception as e:out.write(json.dumps({'t':round(t0,3),'err':str(e)[:200]})+'\n')
    time.sleep(max(0,0.05-(time.time()-t0)))
