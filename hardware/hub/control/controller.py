"""Dora controller node (hub-control): runtime.py + several command sources + watchdog + latched e-stop.
Owns the serial ports (HW=real) or a loopback FakeHardware (HW=fake). Inputs:
  tick                 timer (drives deadlines, posture, watchdog)
  command_<src>        JSON command from source <src> (uint8 bytes or utf8 string)
  alive_<src>          heartbeat of source <src>
  estop                JSON {'latched':bool,'source':..} from estop.py
Outputs: state (JSON bytes, 5 Hz and right after every command / result change)."""
import json,time,os,sys,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent
for p in (HERE,HERE.parents[1]):   # bot: core.py etc. copied next to this file; repo: dora-control/
    if (p/'core.py').exists():sys.path.insert(0,str(p));break
from core import Controller
import kin
from supervisor import Supervisor
STATE_HZ=float(os.environ.get('STATE_HZ','30'))

def decode(v):
    import pyarrow as pa
    if pa.types.is_string(v.type) or pa.types.is_large_string(v.type):return json.loads(''.join(x for x in v.to_pylist() if x))
    return json.loads(v.to_numpy().tobytes())

def make_hw():
    if os.environ.get('HW','real')=='fake':
        from fakehw import FakeHardware
        return FakeHardware(os.environ.get('BOT','B'))
    from hardware import Hardware
    return Hardware(os.environ['ARM_PORT'],os.environ['BASE_PORT'])

def main():
    from dora import Node
    import pyarrow as pa
    hw=None;controller=None;sup=None
    signal.signal(signal.SIGTERM,lambda *a:(_ for _ in ()).throw(KeyboardInterrupt()))
    events_path=os.environ.get('EVENTS','events.jsonl')
    try:
        node=Node();hw=make_hw();ranges=hw.ranges();arm=kin.Arm(ranges,bot=os.environ.get("BOT"));controller=Controller(hw,arm=arm)
        controller.demo_dir=os.environ.get("DEMO_DIR","demos")   # traj/teach/record files (core.py)
        sup=Supervisor(controller,watchdog_s=float(os.environ.get('WATCHDOG_S','0.6')),
                       estop_required=os.environ.get('ESTOP_REQUIRED','0')=='1')
        last=0;last_full=0;state=None;prev=None
        for event in node:
            if event['type']=='STOP':break
            eid=event.get('id') or ''
            urgent=False
            if event['type']=='INPUT':
                if eid.startswith('command'):
                    src=eid.partition('_')[2] or 'default'
                    try:c=decode(event['value'])
                    except Exception as e:c={'id':None,'kind':'?','_bad':str(e)}
                    if isinstance(c,dict):
                        try:sup.submit(c,src)
                        except Exception:pass   # recorded in sup.last_command / rejects
                    urgent=True
                elif eid.startswith('alive'):sup.heard(eid.partition('_')[2] or 'default',alive=True)
                elif eid=='estop':
                    was=sup.latched;sup.estop(decode(event['value']));urgent=was!=sup.latched
            elif event['type']=='INPUT_CLOSED' and (eid.startswith('command') or eid.startswith('alive')):
                sup.source_closed(eid.partition('_')[2] or 'default');urgent=True
            sup.tick()
            sig=(controller.active and controller.active['id'],len(controller.results),sup.latched,controller.fault)
            now=time.monotonic()
            # same cadence as runtime.py: positions at STATE_HZ, full bus read every 0.2 s; plus at once on any change
            if urgent or sig!=prev or now-last>=1/STATE_HZ:
                full=urgent or sig!=prev or state is None or now-last_full>=0.2;prev=sig;last=now
                if full:state=hw.state();last_full=now
                else:
                    pos=hw.positions();state=dict(state,time=time.time(),joints={k:dict(state['joints'][k],pos=pos[k]) for k in state['joints']})
                view={'ready':True,'bot':os.environ.get('BOT'),**sup.snapshot(),'hardware':state,'ranges':ranges,
                      'arm':arm.view({k:v['pos'] for k,v in state['joints'].items()})}
                node.send_output('state',pa.array(list(json.dumps(view).encode()),type=pa.uint8()))
                if full and events_path:
                    with open(events_path,'a') as f:f.write(json.dumps({k:v for k,v in view.items() if k!='results'})+'\n')
    finally:
        if controller:controller.stop('cancelled')
        if hw:hw.close()
if __name__=='__main__':main()
