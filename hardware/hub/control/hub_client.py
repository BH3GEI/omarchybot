"""On-robot scripts as dora dynamic nodes (replaces the loopback HTTP gateway for pump.py / dance.py style code).
    from hub_client import Robot
    r=Robot()                      # attaches as dynamic node `script` of the running hub-control dataflow
    r.go({'kind':'joints','targets':{'6':2100},'duration':.4})   -> {'status':'done'} or raises Rejected
    r.joints()                     # current raw joint positions
Commands go to the controller input `command_script` and pass the same core/kin gates as every other source.
While waiting, the client sends `alive` heartbeats; if the script dies or hangs, the controller watchdog
stops the active motion after WATCHDOG_S (0.6 s). Env: DORA_DAEMON_LOCAL_LISTEN_PORT (ctl.sh exports it)."""
import json,time,uuid
import pyarrow as pa
from dora import Node
class Rejected(RuntimeError):pass
class Robot:
    def __init__(self,node_id='script'):
        self.node=Node(node_id=node_id);self.s=None;self.t=0
        while self.s is None:self._pump(0.1)
    def _pump(self,timeout):
        if time.monotonic()-self.t>=0.1:self.node.send_output('alive',pa.array([1],type=pa.uint8()));self.t=time.monotonic()
        ev=self.node.next(timeout=timeout)
        if ev and ev['type']=='INPUT' and ev['id']=='state':self.s=json.loads(ev['value'].to_numpy().tobytes())
        return ev
    def state(self):self._pump(0.05);return self.s
    def joints(self):return {k:v['pos'] for k,v in self.state()['hardware']['joints'].items()}
    def go(self,cmd,timeout=None):
        c=dict(cmd,id=uuid.uuid4().hex,_received=time.monotonic())
        self.node.send_output('command',pa.array([json.dumps(c)]))
        end=time.monotonic()+(timeout or float(c.get('duration',0))+3)
        while time.monotonic()<end:
            self._pump(0.05);s=self.s
            if c['id'] in (s.get('rejects') or {}):raise Rejected(s['rejects'][c['id']])
            r=(s.get('results') or {}).get(c['id'])
            if r and r['status']!='running':return r
        self.node.send_output('command',pa.array([json.dumps({'id':uuid.uuid4().hex,'kind':'stop'})]))
        raise TimeoutError(c['id'])
