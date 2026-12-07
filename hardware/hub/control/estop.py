"""E-stop source node: physical input devices on the robot -> latched e-stop for the controller.
Independent of the LLM, MCP and SSH: reads Linux evdev devices directly (no X/desktop needed).

Trigger (latch):  keyboard Esc / Space / Pause, any touchscreen touch, any mouse button (mice only if listed explicitly).
Release:          keyboard `r` twice within 2 s, or `estop_cli.py release` (dynamic node `estop-cli`, input `cli`).
Devices: ESTOP_DEVICES = comma list of event-device paths (FIFOs work too, for tests), default 'auto' =
/dev/input/by-id/*event-kbd and *-event-if00 (keyboards, touchscreens; mice are left out so desktop use does not stop the robot). Unreadable devices (EACCES: user not in
group `input`) are reported in every message and retried every 5 s, so hot-plugged/permitted devices join later.
Output `estop`: JSON {'latched','source','devices':{path: 'ok'|error}} on every change and at the tick rate
(heartbeat, so the controller can require a live e-stop link with ESTOP_REQUIRED=1)."""
import os,sys,glob,json,struct,time,threading,queue

EV_KEY=1
STOP_KEYS={1:'Esc',57:'Space',119:'Pause'}
BTN_TOUCH=330;MOUSE_BTNS=set(range(0x110,0x118))
KEY_R=19
FMT='llHHi';SIZE=struct.calcsize(FMT)   # struct input_event on 64-bit Linux: 24 bytes

def classify(code,value):
    """-> 'stop:<name>' | 'r' | None for one EV_KEY event (value 1 = press)."""
    if value!=1:return None
    if code in STOP_KEYS:return 'stop:key '+STOP_KEYS[code]
    if code==BTN_TOUCH:return 'stop:touch'
    if code in MOUSE_BTNS:return 'stop:mouse button'
    if code==KEY_R:return 'r'
    return None

class Latch:
    def __init__(self,clock=time.monotonic):self.clock=clock;self.latched=False;self.source=None;self.r=[]
    def feed(self,what,dev=''):
        """returns True when the latch changed"""
        if what is None:return False
        if what.startswith('stop:'):
            if self.latched:return False
            self.latched=True;self.source=what[5:]+(' @'+os.path.basename(dev) if dev else '');return True
        if what=='r' and self.latched:
            now=self.clock();self.r=[t for t in self.r if now-t<2]+[now]
            if len(self.r)>=2:self.latched=False;self.source='released by keyboard r r';self.r=[];return True
        if what=='release' and self.latched:self.latched=False;self.source='released by '+dev;return True
        return False

def devices():
    v=os.environ.get('ESTOP_DEVICES','auto')
    if v!='auto':return [p for p in v.split(',') if p]
    pats=['*event-kbd','*-event-if00']
    return sorted({p for pat in pats for p in glob.glob('/dev/input/by-id/'+pat)})

class Reader(threading.Thread):
    def __init__(self,path,q,status):
        super().__init__(daemon=True);self.path=path;self.q=q;self.status=status
    def run(self):
        while True:
            try:
                self.status.setdefault(self.path,'opening')
                fd=os.open(self.path,os.O_RDONLY)
                self.status[self.path]='ok'
                buf=b''
                while True:
                    b=os.read(fd,SIZE*64)
                    if not b:break                      # FIFO writer closed / device gone
                    buf+=b
                    while len(buf)>=SIZE:
                        _,_,typ,code,value=struct.unpack(FMT,buf[:SIZE]);buf=buf[SIZE:]
                        if typ==EV_KEY:
                            w=classify(code,value)
                            if w:self.q.put((w,self.path))
                os.close(fd);self.status[self.path]='closed (reopening)';time.sleep(0.05);continue   # FIFO: next writer
            except OSError as e:
                self.status[self.path]='%s (%s)'%(e.strerror,'add user to group input' if e.errno==13 else 'retry 5 s')
            time.sleep(5)

def main():
    from dora import Node
    import pyarrow as pa
    node=Node();q=queue.Queue();status={};started=set();latch=Latch();last_scan=0
    def emit():node.send_output('estop',pa.array([json.dumps({'latched':latch.latched,'source':latch.source,'devices':dict(status)})]))
    for ev in node:
        if ev['type']=='STOP':break
        if time.monotonic()-last_scan>5:
            last_scan=time.monotonic()
            for p in devices():
                if p not in started:started.add(p);Reader(p,q,status).start()
        if ev['type']=='INPUT' and ev['id']=='cli':
            cmd=''.join(x for x in ev['value'].to_pylist() if x).strip()
            q.put(('stop:cli' if cmd=='stop' else 'release','cli'))
        changed=False
        while not q.empty():
            w,dev=q.get_nowait();ch=latch.feed(w,dev)
            if ch:print('estop',latch.latched,latch.source,flush=True)
            changed|=ch
            if ch:emit()    # every transition is sent, not only the final one
        if not changed:emit()   # heartbeat
if __name__=='__main__':main()
