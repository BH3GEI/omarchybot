"""Control a running recorder.py over loopback UDP (fire-and-forget; see events.jsonl for the effect).
  ctl.py episode [--task "pick the duck"]   close current episode, start a new one
  ctl.py end [--status done|aborted]       close current episode (recording pauses until `episode`)
  ctl.py label failure|correction|success|<any> [--note ..] [--ago S] [--span S]
                                           label the last --span seconds ending --ago seconds ago
  ctl.py mark llm_wait start|stop [--note ..]  explicit span, e.g. from the agent harness around LLM calls
  ctl.py task "new task text"
"""
import argparse, json, os, socket, time
p = argparse.ArgumentParser(); p.add_argument('op'); p.add_argument('args', nargs='*')
p.add_argument('--task'); p.add_argument('--status', default='done'); p.add_argument('--note')
p.add_argument('--ago', type=float, default=0); p.add_argument('--span', type=float, default=0)
p.add_argument('--port', type=int, default=int(os.getenv('CTL_PORT', '8899')))
a = p.parse_args(); now = time.time_ns()
m = {'op': a.op}
if a.op == 'episode': m['task'] = a.task
elif a.op == 'end': m['status'] = a.status
elif a.op == 'label':
    t1 = now - int(a.ago * 1e9); m.update(label=a.args[0], note=a.note, t1_ns=t1, t0_ns=t1 - int(a.span * 1e9))
elif a.op == 'mark': m.update(kind=a.args[0], state=a.args[1], note=a.note)
elif a.op == 'task': m['task'] = a.args[0]
socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(json.dumps(m).encode(), ('127.0.0.1', a.port))
print('sent', m)
