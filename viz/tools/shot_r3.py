"""Round-2/3 screenshots (shot names r3-*) (real-time headless Chrome over CDP, on a mini), including a live "在线运行":
  ~/dora/vizvenv/bin/python viz/tools/shot_play.py BASE_URL OUTDIR '<job json>'
Posts the job, shoots the play page while it runs and again when it is done, plus the board cards and two replays.
Prints page JS exceptions / console errors (there is no other JS check: node is not usable on the MBP)."""
import sys,json,time,subprocess,urllib.request,base64,os,signal
import websocket
base,out,jobj=sys.argv[1],sys.argv[2],sys.argv[3];os.makedirs(out,exist_ok=True)
C='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';PORT=9338
prof=os.path.abspath('viz/out/chrome-cdp2')
def api(path,data=None):
    rq=urllib.request.Request(base+'/'+path,data=data,headers={'Content-Type':'application/json'} if data else {})
    return json.load(urllib.request.urlopen(rq))
pr=subprocess.Popen([C,'--headless=new','--no-first-run','--hide-scrollbars','--mute-audio','--autoplay-policy=no-user-gesture-required',
    f'--user-data-dir={prof}',f'--remote-debugging-port={PORT}','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
errs=[]
try:
    for _ in range(50):
        try:tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json'));break
        except Exception:time.sleep(0.2)
    ws=websocket.create_connection([t for t in tabs if t['type']=='page'][0]['webSocketDebuggerUrl'],suppress_origin=True);n=[0]
    def call(m,**p):
        n[0]+=1;ws.send(json.dumps(dict(id=n[0],method=m,params=p)))
        while True:
            r=json.loads(ws.recv())
            if r.get('method')=='Runtime.exceptionThrown':errs.append(r['params']['exceptionDetails'].get('exception',{}).get('description') or str(r['params']))
            if r.get('method')=='Runtime.consoleAPICalled' and r['params']['type']=='error':errs.append(str(r['params']['args'])[:300])
            if r.get('id')==n[0]:return r.get('result')
    call('Runtime.enable')
    def shot(name,w,h,dpr,mob,frag,wait=6,full=True):
        call('Emulation.setDeviceMetricsOverride',width=w,height=h,deviceScaleFactor=dpr,mobile=mob)
        call('Page.navigate',url='about:blank');time.sleep(0.3)
        call('Page.navigate',url=base+'/'+frag);time.sleep(wait)
        if full:
            hh=call('Runtime.evaluate',expression='document.documentElement.scrollHeight',returnByValue=True)['result']['value']
            call('Emulation.setDeviceMetricsOverride',width=w,height=min(int(hh),3200),deviceScaleFactor=dpr,mobile=mob);time.sleep(1.5)
        ww=call('Runtime.evaluate',expression='document.documentElement.scrollWidth',returnByValue=True)['result']['value']
        d=call('Page.captureScreenshot',format='png')['data'];open(f'{out}/{name}.png','wb').write(base64.b64decode(d))
        print(name,'scrollWidth',ww,'errors so far',len(errs),flush=True)
    j=api('api/play',jobj.encode())['job'];jid=j['id'];print('job',jid,flush=True)
    for _ in range(450):   # wait until it is running and past the survey
        r=api(f'api/play/{jid}?from=0')
        if r['job']['status']=='running' and r['n']>=8 and r['live'] and r['live']['t']>=float(os.environ.get('SHOT_T','60')):break
        if r['job']['status'] in('error','cancelled'):raise SystemExit(r['job'])
        time.sleep(2)
    shot('r3-play-running-mobile',390,844,2,True,f'#play/{jid}',wait=4)
    shot('r3-board-mobile',390,844,2,True,'#board')
    shot('r3-replay-cup_push-mobile',390,844,2,True,'#replay/cup_push-retry-1004@150',wait=8)
    shot('r3-replay-door_push-desktop',1440,1300,1,False,'#replay/door_push-memory-1000@60',full=False)
    for _ in range(400):
        r=api(f'api/play/{jid}?from=0')
        if r['job']['status']!='running' and r['job']['status']!='queued':break
        time.sleep(5)
    print('job end',r['job']['status'],r['job'].get('result'),r['job'].get('error'),flush=True)
    shot('r3-play-done-mobile',390,844,2,True,f'#play/{jid}',wait=6)
    shot('r3-play-done-desktop',1440,1100,1,False,f'#play/{jid}',wait=6,full=False)
finally:
    os.killpg(pr.pid,signal.SIGTERM)
    print('JS errors:',len(errs));[print(' ',e[:400]) for e in errs]
