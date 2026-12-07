"""Safety shell around core.Controller (unchanged): several named command sources, a per-source liveness
watchdog and a latched e-stop. Pure (clock injected); controller.py is the dora node around it.

Sources: a dora input `command_<src>` carries commands, `alive_<src>` carries heartbeats. Any event on
either counts as the source being alive. A source that never sent a heartbeat (e.g. the legacy HTTP gateway)
is only watched for its input closing.
Watchdog: while a command from <src> is active, <src> silent > WATCHDOG_S (heartbeat sources) or its input closed ->
controller.stop(): wheels to 0, held arm joints goal := present position (= hold). Commands are already
<= 3 s (core.py), so this only shortens a motion whose issuer died.
E-stop: latch(source) stops immediately and rejects every command except 'stop' until release(); the
posture auto-retract (core.posture_tick) is suspended while latched and its hold timer restarts on release.
Every accepted motion still goes through Controller.submit -> kin.Arm.check / hardware.validate_joints."""
import time

WATCHDOG_S=0.6

class Supervisor:
    def __init__(self,controller,clock=time.monotonic,watchdog_s=WATCHDOG_S,estop_required=False,estop_timeout_s=1.0):
        self.c=controller;self.clock=clock;self.watchdog_s=watchdog_s
        self.seen={};self.closed=set();self.hb=set();self.latched=None;self.events=[];self.rejects={}
        self.estop_required=estop_required;self.estop_timeout_s=estop_timeout_s;self.estop_seen=None;self.estop_info={}
        self.last_command=None
    # ---- inputs
    def heard(self,src,alive=False):
        self.seen[src]=self.clock();self.closed.discard(src)
        if alive:self.hb.add(src)
    def source_closed(self,src):self.closed.add(src);self.check_watchdog()
    def submit(self,c,src):
        """Returns the controller result dict; raises ValueError/RuntimeError like Controller.submit."""
        self.heard(src)
        c=dict(c);c['_src']=src
        try:
            if c.get('kind')!='stop':
                if self.latched:raise ValueError('e-stop latched by %s; release on the robot (keyboard r r, or estop_cli.py release)'%self.latched)
                if self.estop_required and not self.estop_alive():raise ValueError('e-stop device link down (ESTOP_REQUIRED)')
            r=self.c.submit(c)
            self.last_command={'id':c.get('id'),'src':src,**r}
            return r
        except Exception as e:
            self.last_command={'id':c.get('id'),'src':src,'status':'rejected','error':str(e)}
            if isinstance(c.get('id'),str):
                self.rejects[c['id']]=str(e)
                while len(self.rejects)>50:self.rejects.pop(next(iter(self.rejects)))
            raise
    def estop(self,msg):
        """msg: {'latched': bool, 'source': str, 'devices': {...}} from estop.py (sent on change + as heartbeat)."""
        self.estop_seen=self.clock();self.estop_info={k:v for k,v in msg.items() if k!='latched'}
        if msg.get('latched'):
            if not self.latched:self.latch(msg.get('source') or 'estop')
        elif self.latched and not self.latched.startswith('link'):self.release(msg.get('source') or 'estop')
    def estop_alive(self):return self.estop_seen is not None and self.clock()-self.estop_seen<=self.estop_timeout_s
    def latch(self,why):
        self.latched=why;self._stop('estop: '+why);self.events.append((self.clock(),'latch',why))
    def release(self,why):
        self.events.append((self.clock(),'release',why));self.latched=None
        self.c.last_submit=self.clock()   # posture: restart the HOLD_S countdown instead of retracting at once
    # ---- periodic
    def tick(self):
        if self.estop_required and not self.estop_alive() and not self.latched:self.latch('link lost: no e-stop heartbeat')
        if self.estop_required and self.latched and self.latched.startswith('link') and self.estop_alive():self.release('link restored')
        self.check_watchdog()
        if self.latched:return            # no deadline work is pending (stopped on latch); no posture motion
        self.c.tick()
    def check_watchdog(self):
        a=self.c.active
        if not a or a.get('kind')=='retract':return
        src=a.get('_src')
        if src is None:return
        silent=self.clock()-self.seen.get(src,-1e9)
        if src in self.closed or (src in self.hb and silent>self.watchdog_s):
            why='watchdog: source %s %s'%(src,'closed' if src in self.closed else 'silent %.2fs'%silent)
            self._stop(why);self.events.append((self.clock(),'watchdog',why))
    def _stop(self,why):
        a=self.c.active
        self.c.stop('cancelled')
        if a:self.c.results[a['id']]={'status':'cancelled','reason':why}
    def snapshot(self):
        now=self.clock()
        return {**self.c.snapshot(),'estop':{'latched':self.latched,'required':self.estop_required,
                'age':None if self.estop_seen is None else round(now-self.estop_seen,2),**self.estop_info},
                'sources':{s:{'age':round(now-t,2),'closed':s in self.closed,'heartbeat':s in self.hb} for s,t in self.seen.items()},
                'rejects':dict(self.rejects),'last_command':self.last_command,
                'events':[(round(t,2),k,w) for t,k,w in self.events[-10:]]}
