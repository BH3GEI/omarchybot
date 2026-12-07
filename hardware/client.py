"""Agent client: one SSH transport per request; only loopback robot API exposed."""
import json,uuid,time,os,concurrent.futures
from pathlib import Path
from remote import remote
from deploy import DEST,PORTS
PYTHON='/home/HwHiAiUser/.conda/envs/gosim/bin/python'
SIM=os.environ.get('DORA_SIM')   # e.g. http://127.0.0.1:8877 -> talk to the MuJoCo twin (sim/server.py), no SSH
def _sim(payload=None,path='/'):
    import urllib.request
    r=urllib.request.urlopen(urllib.request.Request(SIM.rstrip('/')+path,data=json.dumps(payload).encode() if payload else None,headers={'Content-Type':'application/json'}),timeout=10)
    return r.read()
def api(bot,payload=None,path='/'):
    if SIM:return json.loads(_sim(payload,path))
    code="import urllib.request,sys; print(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8877"+path+"', data="+repr(json.dumps(payload).encode() if payload else None)+", headers={'Content-Type':'application/json'}),timeout=4).read().decode())"
    import shlex
    r=remote(bot,PYTHON+' -c '+shlex.quote(code),timeout=15)
    if r.returncode:raise RuntimeError(bot+': '+r.stderr.decode()[-1500:])
    return json.loads(r.stdout)
def start(bot,seconds=180):
    arm,base=PORTS[bot]
    import shlex
    code="import subprocess,os;os.chdir(os.path.expanduser('~/"+DEST+"'));env=os.environ.copy();env.update(ARM_PORT='/dev/serial/by-id/usb-1a86_USB_Single_Serial_"+arm+"-if00',BASE_PORT='/dev/serial/by-id/usb-1a86_USB_Single_Serial_"+base+"-if00');p=subprocess.Popen(['/home/HwHiAiUser/.conda/envs/adora/bin/dora','run','--stop-after','"+str(seconds)+"s','flow.yml'],stdin=subprocess.DEVNULL,stdout=open('run.log','a'),stderr=subprocess.STDOUT,env=env,start_new_session=True);print(p.pid)"
    r=remote(bot,PYTHON+' -c '+shlex.quote(code));return r.stdout.decode()

def command(bot,kind,**kw):
    payload={'id':uuid.uuid4().hex,'kind':kind,**kw}
    api(bot,payload)
    end=time.monotonic()+12
    while time.monotonic()<end:
        s=api(bot);result=s['results'].get(payload['id'])
        if result and result['status']!='running':return {'command':payload,'result':result,'state':s}
        last=s.get('last_command') or {}
        if last.get('id')==payload['id'] and last.get('status')=='rejected':raise RuntimeError(str(last))
    raise TimeoutError(payload['id'])

def camera(bot,filename):
    if SIM:Path(filename).write_bytes(_sim(None,'/camera'));return
    r=remote(bot,'curl --fail --max-time 5 -s http://127.0.0.1:8877/camera')
    if r.returncode:raise RuntimeError('camera unavailable '+bot)
    Path(filename).write_bytes(r.stdout)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='start':print(list(concurrent.futures.ThreadPoolExecutor().map(start,['A','B'])))
    elif sys.argv[1]=='state':
        for bot in ['A','B']:print(bot,json.dumps(api(bot)))
