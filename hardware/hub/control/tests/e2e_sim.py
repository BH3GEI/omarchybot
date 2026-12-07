"""End-to-end check against the RUNNING hubctl-sim dataflow (loopback hardware) on a bot:
MCP over HTTP -> dora-mcp-server -> tools -> controller(fake hw); e-stop via a fake evdev FIFO; watchdog via a
dynamic `script` node killed mid-motion. Run on the bot from ~/hub-control:
  ~/.venvs/hub-control/bin/python tests/e2e_sim.py [http://127.0.0.1:8808/mcp]"""
import json,os,sys,time,struct,subprocess,signal,urllib.request,urllib.error
URL=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8808/mcp'
FIFO=os.path.expanduser('~/hub-control/fake-kbd.fifo')
ok=True;n=0
def rpc(method,params=None,headers=None,raw=None,notify=False):
    global n;n+=1
    body=raw if raw is not None else json.dumps({'jsonrpc':'2.0',**({} if notify else {'id':n}),'method':method,**({'params':params} if params is not None else {})}).encode()
    h={'Content-Type':'application/json','Accept':'application/json, text/event-stream',**(headers or {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(URL,data=body,headers=h),timeout=70) as r:
            b=r.read();return r.status,(json.loads(b) if b else None)
    except urllib.error.HTTPError as e:return e.code,e.read().decode()
def call(name,**args):
    t=time.monotonic();c,r=rpc('tools/call',{'name':name,'arguments':args});dt=time.monotonic()-t
    res=r['result'];txt=res['content'][0]['text']
    try:v=json.loads(txt)
    except ValueError:v=txt
    return res,v,dt
def check(label,cond,info=''):
    global ok;ok&=bool(cond);print(('PASS ' if cond else 'FAIL ')+label+('  '+str(info)[:300] if info else ''),flush=True)
def key(code,value=1):
    with open(FIFO,'wb') as f:f.write(struct.pack('llHHi',0,0,1,code,value)+struct.pack('llHHi',0,0,0,0,0))

c,r=rpc('initialize',{'protocolVersion':'2025-06-18','capabilities':{},'clientInfo':{'name':'e2e','version':'0'}})
check('initialize',c==200 and r['result']['serverInfo']['name']=='dora-bot',r['result'].get('protocolVersion'))
check('notification -> 202',rpc('notifications/initialized',notify=True)[0]==202)
c,r=rpc('tools/list');names=[t['name'] for t in r['result']['tools']]
check('tools/list',set(names)>={'state','fk','goto','joints','base_velocity','gripper','stop','camera_snapshot'},names)
check('unknown method -> JSON-RPC error, server alive',rpc('resources/list')[1].get('error',{}).get('code')==-32601)
check('browser Origin refused (403)',rpc('tools/list',headers={'Origin':'http://evil.example'})[0]==403)
check('text/plain refused (415)',rpc('tools/list',headers={'Content-Type':'text/plain'})[0]==415)
try:urllib.request.urlopen(URL,timeout=5);g=200
except urllib.error.HTTPError as e:g=e.code
check('GET -> 405',g==405,g)

res,s,dt=call('state');check('state',not res['isError'] and s['tcp'] is not None,{'tcp':s['tcp'],'estop':s['estop'],'dt':round(dt,3)})
res,v,dt=call('fk');check('fk','tcp' in v,v)
res,v,dt=call('goto',x=0.25,y=0.0,z=0.0);check('goto into floor keep-out refused',res['isError'] and 'keep-out' in str(v),v)
res,v,dt=call('joints',delta={'4':500},duration=3);check('joints 500-tick step refused by controller',v['status']=='rejected' and 'step' in v['error'],v)
gx=0.25 if s['tcp'][0]>0.26 else 0.27   # not where the arm already is (re-runs)
res,v,dt=call('goto',x=gx,y=0.0,z=0.13);check('goto %.2f,0,0.13'%gx,isinstance(v,dict) and v.get('done'),{'segs':len(v.get('segments',[])),'tcp':v['segments'][-1]['tcp'],'dt':round(dt,2)})
res,v,dt=call('base_velocity',vx=0.3,duration=1);check('base 0.3 m/s refused',v['status']=='rejected' and 'velocity limit' in v['error'],v)
res,v,dt=call('base_velocity',vx=0.05,duration=0.6);check('base 0.05 m/s 0.6 s',v['status']=='done' and not any(v['wheels_after'].values()),{**v,'dt':round(dt,2)})
res,v,dt=call('gripper',action='open');check('gripper open',v['status'] in('done','rejected'),v)
res,v,dt=call('camera_snapshot');check('camera_snapshot',not res['isError'] and os.path.exists(v['path']) and res['content'][1]['type']=='image',{k:v[k] for k in('path','purple_blob','brightness')})

# stop pre-empts a running motion (call issued from a second thread while base_velocity 3 s is in flight)
import threading
out={}
th=threading.Thread(target=lambda:out.setdefault('m',call('base_velocity',vx=0.05,duration=3)));th.start();time.sleep(0.8)
t=time.monotonic();res,v,dt=call('stop');th.join()
check('stop pre-empts running base_velocity',out['m'][0]['isError'] and 'cancelled' in out['m'][0]['content'][0]['text'],{'stop_rtt_s':round(dt,3),'job':out['m'][1]})
res,s,_=call('state');check('wheels zero after stop',not any(s['wheels'].values()),s['wheels'])

# e-stop from the (fake) keyboard: latch -> motion refused -> stop still fine -> 'r','r' releases
th=threading.Thread(target=lambda:out.__setitem__('e',call('base_velocity',vx=0.05,duration=3)));th.start();time.sleep(0.6)
t=time.monotonic();key(1);th.join();lat=time.monotonic()-t
check('Esc on keyboard cancels running motion',out['e'][0]['isError'] or out['e'][1].get('status')=='cancelled',{'latency_to_reply_s':round(lat,3),'job':out['e'][1]})
res,s,_=call('state');check('e-stop latched',s['estop']['latched'] and not any(s['wheels'].values()),s['estop'])
res,v,_=call('base_velocity',vx=0.05,duration=0.5);check('motion refused while latched',v['status']=='rejected' and 'e-stop' in v['error'],v)
res,v,_=call('stop');check('stop allowed while latched',not res['isError'])
key(19);time.sleep(0.2);key(19);time.sleep(0.3)
res,s,_=call('state');check('released by r r',not s['estop']['latched'],s['estop'])

# watchdog: a dynamic `script` node starts a 3 s drive and is SIGKILLed after 0.5 s
code="import sys;sys.path.insert(0,'.');from hub_client import Robot;r=Robot();print('attached',flush=True);r.go({'kind':'velocity','velocity':[0.05,0,0],'duration':3})"
p=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,text=True)
check('dynamic node attached',p.stdout.readline().strip()=='attached')
time.sleep(0.8);res,s,_=call('state');moving=any(s['wheels'].values())
os.kill(p.pid,signal.SIGKILL);t=time.monotonic()
while time.monotonic()-t<3:
    res,s,_=call('state')
    if isinstance(s,str):print('state error:',s);break
    if not any(s['wheels'].values()):break
check('watchdog stops base after script dies',isinstance(s,dict) and moving and not any(s['wheels'].values()) and time.monotonic()-t<1.5,
      {'moving_before_kill':moving,'stopped_after_s':round(time.monotonic()-t,2),'events':s['watchdog_events'][-1:] if isinstance(s,dict) else s})
res,s,_=call('state');check('MCP still responsive at the end',isinstance(s,dict),s if isinstance(s,str) else '')
print('ALL PASS' if ok else 'SOME FAILED');sys.exit(0 if ok else 1)
