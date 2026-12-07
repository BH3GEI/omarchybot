"""Runs ON the robot: grip, lift clear, back off, dance. Every step goes through the loopback gateway."""
import json,time,uuid,urllib.request
U='http://127.0.0.1:8877/'
def api(c=None):return json.load(urllib.request.urlopen(urllib.request.Request(U,data=json.dumps(c).encode() if c else None,headers={'Content-Type':'application/json'}),timeout=2))
def pos():return {k:v['pos'] for k,v in api()['hardware']['joints'].items()}
def go(c,label):
    c=dict(c,id=uuid.uuid4().hex);api(c)
    while True:
        s=api();r=s['results'].get(c['id']);l=s.get('last_command') or {}
        if l.get('id')==c['id'] and l.get('status')=='rejected':raise SystemExit(label+' REJECTED '+l['error'])
        if r and r['status']!='running':print(label,r['status'],{k:v['pos'] for k,v in s['hardware']['joints'].items()},flush=True);return
        time.sleep(.02)
def J(d,t,label,**rel):
    p=pos();go({'kind':'joints','targets':{k:p[k]+v for k,v in rel.items()},'duration':t},label)
def V(v,t,label):go({'kind':'velocity','velocity':v,'duration':t},label)

import sys
def small():
    go({'kind':'joints','targets':{'6':2060},'duration':.4},'grip')
    J(0,1.5,'lift',**{'2':-300,'3':150})
    J(0,1.5,'lift2',**{'2':-250,'3':100})
    V([-.04,0,0],2.5,'back off')
    for i in range(4):
        V([0,0,.3],.8,f'twist L{i}')
        J(0,.5,f'roll+{i}',**{'5':250,'4':-120})
        V([0,0,-.3],.8,f'twist R{i}')
        J(0,.5,f'roll-{i}',**{'5':-250,'4':120})
    V([0,0,.3],.4,'face front')
def big():
    V([-.06,0,0],2,'back off')
    for i in range(3):
        J(0,.6,f'wave up{i}',**{'2':-200,'4':-300,'5':380})
        V([0,0,.3],1.5,f'twist L{i}')
        J(0,.6,f'wave down{i}',**{'2':200,'4':300,'5':-380})
        V([0,0,-.3],1.5,f'twist R{i}')
    V([0,.08,0],1,'slide L');J(0,.6,'flick',**{'5':380})
    V([0,-.08,0],2,'slide R');J(0,.6,'flick back',**{'5':-380})
    V([0,.08,0],1,'slide home')
    for i in range(3):V([0,0,.3],3,f'spin{i}');J(0,.5,f'spin wave{i}',**{'4':(-250 if i%2==0 else 250)})
    V([0,0,.3],2.94,'spin home')
{'small':small,'big':big}[sys.argv[1] if len(sys.argv)>1 else 'small']()
