"""Static file server with HTTP Range support (iOS Safari will not play / seek MP4 without it; http.server has none).
  python3 serve.py DIR PORT"""
import os,sys,re,base64,hmac
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler

# Optional HTTP basic auth for every request (the page is reachable from outside through frp):
# VIZ_AUTH_FILE (default ~/dora/viz_auth) holds one line "user:password"; no file = no auth (LAN use).
_AF=os.path.expanduser(os.environ.get('VIZ_AUTH_FILE','~/dora/viz_auth'))
AUTH=('Basic '+base64.b64encode(open(_AF).read().strip().encode()).decode()) if os.path.isfile(_AF) else None

class H(SimpleHTTPRequestHandler):
    def parse_request(s):
        if not super().parse_request():return False
        if AUTH is None or hmac.compare_digest(s.headers.get('Authorization',''),AUTH):return True
        s.send_response(401);s.send_header('WWW-Authenticate','Basic realm="dora-viz", charset="UTF-8"');s.send_header('Content-Length','0')
        s.end_headers();return False
    def end_headers(s):
        s.send_header('Accept-Ranges','bytes');s.send_header('Cache-Control','no-cache');super().end_headers()
    def send_head(s):
        rng=s.headers.get('Range');path=s.translate_path(s.path)
        if not rng or not os.path.isfile(path):return super().send_head()
        m=re.match(r'bytes=(\d*)-(\d*)',rng);size=os.path.getsize(path)
        if not m:return super().send_head()
        a,b=m.groups()
        if a=='':start=max(0,size-int(b));end=size-1
        else:start=int(a);end=min(size-1,int(b)) if b else size-1
        if start>=size:
            s.send_response(416);s.send_header('Content-Range',f'bytes */{size}');s.end_headers();return None
        f=open(path,'rb');f.seek(start);s._left=end-start+1
        s.send_response(206);s.send_header('Content-Type',s.guess_type(path));s.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        s.send_header('Content-Length',str(s._left));s.end_headers();return f
    def copyfile(s,src,dst):
        left=getattr(s,'_left',None)
        if left is None:return super().copyfile(src,dst)
        while left>0:
            b=src.read(min(65536,left))
            if not b:break
            dst.write(b);left-=len(b)
        s._left=None
    def log_message(s,fmt,*a):
        if '__log__' in s.path:sys.stderr.write(s.path+'\n');sys.stderr.flush()   # probe pages report through this

if __name__=='__main__':
    os.chdir(sys.argv[1]);ThreadingHTTPServer(('0.0.0.0',int(sys.argv[2])),H).serve_forever()
