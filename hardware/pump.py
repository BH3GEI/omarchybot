"""Runs ON the robot: fast gripper pump via loopback gateway. argv: deep hold cycles dur"""
import json,sys,time,uuid,urllib.request
U='http://127.0.0.1:8877/'
def api(c=None):return json.load(urllib.request.urlopen(urllib.request.Request(U,data=json.dumps(c).encode() if c else None,headers={'Content-Type':'application/json'}),timeout=2))
def go(t,d):
    c={'id':uuid.uuid4().hex,'kind':'joints','targets':{'6':t},'duration':d};api(c)
    while True:
        s=api();r=s['results'].get(c['id']);l=s.get('last_command') or {}
        if l.get('id')==c['id'] and l.get('status')=='rejected':return 'REJ '+l['error']
        if r and r['status']!='running':return s['hardware']['joints']['6']['pos']
        time.sleep(.02)
deep,hold,n,d=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])
for i in range(n):print(i,'in',go(deep,d),'back',go(hold,d),flush=True)
