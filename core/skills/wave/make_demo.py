"""Runs ON the robot (gosim python): create the 'wave' demo by an agent-driven motion that the controller records
(kind record). Every move is an ordinary joints command through the gateway + safety gate. argv: [name] [bot]
Path stays folded (reach <= 0.11 m < kin.R_EXT): rest -> left-front -> right-front (gripper half-closed) -> rest."""
import json,sys,time,uuid,urllib.request
U='http://127.0.0.1:8877/'
def api(c=None):return json.load(urllib.request.urlopen(urllib.request.Request(U,data=json.dumps(c).encode() if c else None,headers={'Content-Type':'application/json'}),timeout=3))
def go(kind,label,**kw):
    c={'id':uuid.uuid4().hex,'kind':kind,**kw};api(c)
    while True:
        s=api();r=s['results'].get(c['id']);l=s.get('last_command') or {}
        if l.get('id')==c['id'] and l.get('status')=='rejected':raise SystemExit(label+' REJECTED '+l['error'])
        if r and r['status']!='running':print(label,r,s['arm']['tcp'],flush=True);return s
        time.sleep(.02)
name=sys.argv[1] if len(sys.argv)>1 else 'wave'
REST={'A':{'1':2101,'2':1550,'3':3024,'4':1477,'5':2174,'6':2996}}   # folded rest poses (measured)
s=api();bot=sys.argv[2] if len(sys.argv)>2 else 'A';rest=REST[bot]
go('joints','to rest',targets={k:rest[k] for k in '12346'},duration=2.0)
L={'1':rest['1']+250,'2':rest['2']+150,'3':rest['3']-225,'4':rest['4']+25}
M={'1':rest['1'],'2':rest['2']+150,'3':rest['3']-225,'4':rest['4']+25,'6':2650}
R={'1':rest['1']-250,'2':rest['2']+150,'3':rest['3']-225,'4':rest['4']+25,'6':2650}
go('record','record start',action='start',name=name,meta={'task':'wave','how':'agent-driven joints commands (skills/wave/make_demo.py)','rest':rest})
try:
    go('joints','left-front',targets=L,duration=1.8)
    go('joints','centre, grip half',targets=M,duration=1.6)
    go('joints','right-front',targets=R,duration=1.6)
    go('joints','back to rest',targets={k:rest[k] for k in '12346'},duration=2.0)
finally:print(go('record','record stop',action='stop')['recording'])
