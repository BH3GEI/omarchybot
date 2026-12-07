"""Loopback HTTP <-> Dora command/state/image adapter. Never opens hardware."""
import json,time,threading,queue
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
commands=queue.Queue(8)
view={'ready':False}
frame=None
frame_time=0
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def reply(self,code,value):
        b=json.dumps(value,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/camera':
            if frame is None or time.monotonic()-frame_time>2:return self.reply(503,{'error':'camera stale'})
            b=frame;self.send_response(200);self.send_header('Content-Type','image/jpeg');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
        else:self.reply(200,view)
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=4096:raise ValueError('body size')
            self.connection.settimeout(2)
            c=json.loads(self.rfile.read(n))
            if not isinstance(c,dict):raise ValueError('object required')
            if not isinstance(c.get('id'),str):raise ValueError('id required')
            c['_received']=time.monotonic()
            if not view.get('ready') or time.time()-view['hardware']['time']>1:raise ValueError('controller not ready/stale')
            commands.put_nowait(c)
            self.reply(202,{'id':c['id'],'status':'queued'})
        except Exception as e:self.reply(400,{'error':str(e)})
def main():
    global view,frame,frame_time
    from dora import Node
    import pyarrow as pa
    node=Node();server=ThreadingHTTPServer(('127.0.0.1',8877),Handler);server.daemon_threads=True
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        for event in node:
            if event['type']=='STOP':break
            if event['type']!='INPUT':continue
            eid=event['id']
            if eid=='state':view=json.loads(event['value'].to_numpy().tobytes())
            elif eid=='image':frame=event['value'].to_numpy().tobytes();frame_time=time.monotonic()
            try:
                c=commands.get_nowait();node.send_output('command',pa.array(list(json.dumps(c).encode()),type=pa.uint8()))
            except queue.Empty:pass
    finally:server.shutdown()
if __name__=='__main__':main()
