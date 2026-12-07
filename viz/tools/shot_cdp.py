"""Real-time screenshots with headless Chrome over the DevTools protocol (virtual-time --screenshot leaves <video> black).
  ~/dora/vizvenv/bin/python viz/tools/shot_cdp.py BASE_URL OUTDIR   (on a mini)"""
import sys,json,time,subprocess,urllib.request,base64,os,signal
import websocket
base,out=sys.argv[1],sys.argv[2];os.makedirs(out,exist_ok=True)
C='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';PORT=9337
prof=os.path.abspath('viz/out/chrome-cdp')
pr=subprocess.Popen([C,'--headless=new','--no-first-run','--hide-scrollbars','--mute-audio','--autoplay-policy=no-user-gesture-required',
    f'--user-data-dir={prof}',f'--remote-debugging-port={PORT}','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
try:
    for _ in range(50):
        try:tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json'));break
        except Exception:time.sleep(0.2)
    ws=websocket.create_connection([t for t in tabs if t['type']=='page'][0]['webSocketDebuggerUrl'],suppress_origin=True);n=[0]
    def call(m,**p):
        n[0]+=1;ws.send(json.dumps(dict(id=n[0],method=m,params=p)))
        while True:
            r=json.loads(ws.recv())
            if r.get('id')==n[0]:return r.get('result')
    SHOTS=[('replay-desktop',1440,1300,1,False,'#replay/retry-1001@96'),('replay-mobile',390,844,2,True,'#replay/retry-1014@150'),
           ('replay-wm-desktop',1440,1300,1,False,'#replay/wm-1004@25'),('board-desktop',1440,1600,1,False,'#board'),('board-mobile',390,844,2,True,'#board')]
    for name,w,h,dpr,mob,frag in SHOTS:
        call('Emulation.setDeviceMetricsOverride',width=w,height=h,deviceScaleFactor=dpr,mobile=mob)
        call('Page.navigate',url='about:blank');time.sleep(0.3)
        call('Page.navigate',url=base+'/'+frag);time.sleep(6)
        full=mob
        if full:
            hh=call('Runtime.evaluate',expression='document.documentElement.scrollHeight',returnByValue=True)['result']['value']
            call('Emulation.setDeviceMetricsOverride',width=w,height=min(int(hh),3000),deviceScaleFactor=dpr,mobile=mob);time.sleep(1.5)
        ww=call('Runtime.evaluate',expression='document.documentElement.scrollWidth',returnByValue=True)['result']['value']
        d=call('Page.captureScreenshot',format='png')['data'];open(f'{out}/{name}.png','wb').write(base64.b64decode(d))
        print(name,'ok scrollWidth',ww,flush=True)
finally:
    os.killpg(pr.pid,signal.SIGTERM)
