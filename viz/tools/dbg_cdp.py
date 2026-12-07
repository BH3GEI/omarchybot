import sys,json,time,subprocess,urllib.request,os,signal,websocket
C='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';PORT=9339
pr=subprocess.Popen([C,'--headless=new','--no-first-run',f'--user-data-dir={os.path.abspath("viz/out/chrome-dbg")}',f'--remote-debugging-port={PORT}','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
try:
    for _ in range(50):
        try:tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json'));break
        except Exception:time.sleep(0.2)
    ws=websocket.create_connection([t for t in tabs if t['type']=='page'][0]['webSocketDebuggerUrl'],suppress_origin=True);n=[0]
    def call(m,**p):
        n[0]+=1;ws.send(json.dumps(dict(id=n[0],method=m,params=p)))
        while True:
            r=json.loads(ws.recv())
            if r.get('method','').startswith('Runtime.e') or r.get('method')=='Runtime.consoleAPICalled':print('EV',str(r)[:400])
            if r.get('id')==n[0]:return r.get('result')
    call('Runtime.enable');call('Page.navigate',url=sys.argv[1]);time.sleep(5)
    for ex in sys.argv[2:]:print(ex,'=>',call('Runtime.evaluate',expression=ex,returnByValue=True))
finally:os.killpg(pr.pid,signal.SIGTERM)
