"""Screenshots of the twin-clip trial viewer (:8791): an episode with the normal video, then with 显示碰撞体 on
(checks the switch keeps the time). Basic auth from ~/dora/viz_auth is sent as a header (never printed).
  ~/dora/vizvenv/bin/python viz/tools/clipshot.py BASE_URL OUTDIR EP@T ...     (on a mini)"""
import sys,json,time,subprocess,urllib.request,base64,os,signal
import websocket
base,out=sys.argv[1],sys.argv[2];os.makedirs(out,exist_ok=True)
C='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';PORT=9338
prof=os.path.abspath('viz/out/chrome-cdp2')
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
    ev=lambda x:call('Runtime.evaluate',expression=x,returnByValue=True,awaitPromise=True)['result'].get('value')
    af=os.path.expanduser('~/dora/viz_auth')
    call('Network.enable')
    if os.path.isfile(af):call('Network.setExtraHTTPHeaders',headers={'Authorization':'Basic '+base64.b64encode(open(af).read().strip().encode()).decode()})
    call('Emulation.setDeviceMetricsOverride',width=1440,height=1300,deviceScaleFactor=1,mobile=False)
    for spec in sys.argv[3:]:
        ep,t=spec.split('@');call('Page.navigate',url='about:blank');time.sleep(0.3)
        call('Page.navigate',url=f'{base}/#replay/{ep}@{t}');time.sleep(7)
        info=ev("JSON.stringify({col:!document.querySelector('#colbox').hidden,src:document.querySelector('video').currentSrc.split('/').slice(-2).join('/'),t:document.querySelector('video').currentTime})")
        open(f'{out}/{ep}_a.png','wb').write(base64.b64decode(call('Page.captureScreenshot',format='png')['data']));print(ep,'normal',info,flush=True)
        ev("(()=>{const c=document.querySelector('#showcol');c.checked=true;c.dispatchEvent(new Event('change'));})()");time.sleep(5)
        info=ev("JSON.stringify({src:document.querySelector('video').currentSrc.split('/').slice(-2).join('/'),t:document.querySelector('video').currentTime})")
        open(f'{out}/{ep}_col.png','wb').write(base64.b64decode(call('Page.captureScreenshot',format='png')['data']));print(ep,'col',info,flush=True)
        ev("(()=>{const c=document.querySelector('#showcol');c.checked=false;c.dispatchEvent(new Event('change'));})()");time.sleep(1)
finally:
    os.killpg(pr.pid,signal.SIGTERM)
