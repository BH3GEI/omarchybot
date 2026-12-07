import json, os, sys, time, base64, urllib.request, uuid
BASE="https://api.atlas.worldlabs.ai/api/v2"
KEY=__import__('os').environ['WLT_API_KEY']
def req(method, path, body=None, idem=True, tries=6):
    h={"WLT-Api-Key":KEY,"Content-Type":"application/json"}
    if method=="POST" and idem: h["Idempotency-Key"]=str(uuid.uuid4())
    for k in range(tries):
        try: return _req(method,path,body,h)
        except urllib.error.HTTPError as e:
            if e.code<500 and e.code!=408: raise
            time.sleep(5*(k+1))
        except (urllib.error.URLError, OSError) as e:
            print("retry",k,e,file=sys.stderr); time.sleep(5*(k+1))
    return _req(method,path,body,h)
def _req(method,path,body,h):
    data=json.dumps(body).encode() if body is not None else None
    r=urllib.request.Request(BASE+path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return json.load(f)
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:2000], file=sys.stderr); raise
def upload(path):
    b=base64.b64encode(open(path,'rb').read()).decode()
    return req("POST","/assets",{"asset":{"displayName":os.path.basename(path),"base64":b}})
def task(name, body): return req("POST", f"/tasks:{name}", body)
def op(i): return req("GET", f"/operations/{i}")
def wait(i, every=10, limit=3600):
    t0=time.time()
    while True:
        o=op(i)
        if o.get("done"): return o
        if time.time()-t0>limit: return o
        time.sleep(every)
def dl(url, out):
    urllib.request.urlretrieve(url, out); return out
