"""Dora controller: command input -> exclusive serial owner -> state output."""
import json,time,os,signal
from core import Controller
import kin
STATE_HZ=30   # state messages/s (positions only between the 5 Hz full reads)

def main():
    from hardware import Hardware
    from dora import Node
    import pyarrow as pa
    hw=None;controller=None
    signal.signal(signal.SIGTERM,lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        node=Node();hw=Hardware(os.environ['ARM_PORT'],os.environ['BASE_PORT']);arm=kin.Arm(hw.ranges());controller=Controller(hw,arm=arm)
        last=0;last_full=0;state=None;last_command=None
        for event in node:
            controller.tick()
            if event['type']=='STOP':break
            if event['type']!='INPUT':continue
            if event['id']=='command':
                c=json.loads(event['value'].to_numpy().tobytes())
                try:last_command={'id':c.get('id'),**controller.submit(c)}
                except Exception as e:last_command={'id':c.get('id'),'status':'rejected','error':str(e)}
            controller.tick()
            now=time.monotonic()
            if now-last>=1/STATE_HZ:   # joint positions fresh at ~30 Hz (demo recording); full bus state every 0.2 s
                full=now-last_full>=0.2;last=now if now-last>0.1 else last+1/STATE_HZ   # fixed grid: 20 ms ticks average 30 Hz
                if full:state=hw.state();last_full=now
                else:
                    pos=hw.positions();state=dict(state,time=time.time(),joints={k:dict(state['joints'][k],pos=pos[k]) for k in state['joints']})
                view={'ready':True,**controller.snapshot(),'hardware':state,'last_command':last_command,'arm':arm.view({k:v['pos'] for k,v in state['joints'].items()})}
                node.send_output('state',pa.array(list(json.dumps(view).encode()),type=pa.uint8()))
                if full:
                    with open('events.jsonl','a') as f:f.write(json.dumps(view)+'\n')   # log stays 5 Hz
    finally:
        if controller:controller.stop('cancelled')
        if hw:hw.close()
if __name__=='__main__':main()
