import wl, json, time, urllib.request
ctx=json.load(open('../out/lab_ctx.json'))
g=json.load(open('../out/lab_gen_op.json'))['response']['frames']
pf=ctx+[{"imageAsset":{"assetId":f['imageAsset']['assetId']},"depth":{"depthAsset":{"assetId":f['depth']['depthAsset']['assetId']}},"camera":f['camera']} for f in g]
t0=time.time(); o=wl.task("posedImages2Splats", {"posedFrames":pf}); print("refine op",o['id'],flush=True)
open('../out/lab_refine_opid','w').write(o['id'])
r=wl.wait(o["id"],20,3600); print("refine secs",round(time.time()-t0), r["metadata"].get("state"), r.get("error"),flush=True)
json.dump(r, open('../out/lab_refine_op.json','w'), indent=1)
rs=r['response']['refinedSplats']; print({k:v['assetId'] for k,v in rs.items()},flush=True)
big=max(rs, key=lambda k:int(k)); small=min(rs, key=lambda k:int(k))
t0=time.time(); o=wl.task("splats2Mesh", {"splatAsset":{"assetId":rs[big]['assetId']},"targetFaces":300000,"colliderBoxes":{"targetBoxes":300}}); print("mesh op",o['id'],flush=True)
m=wl.wait(o["id"],10,1800); print("mesh secs",round(time.time()-t0), m.get("error"),flush=True)
json.dump(m, open('../out/lab_mesh_op.json','w'), indent=1)
def get(u,p):
    for k in range(6):
        try: urllib.request.urlretrieve(u,p); return
        except Exception: time.sleep(5)
get(m['response']['mesh']['url'],'../out/lab_mesh.glb')
if m['response'].get('colliderBoxes'): get(m['response']['colliderBoxes']['url'],'../out/lab_colliders.glb')
get(rs[small]['url'],f'../out/lab_refined_{small}.spz')
print("downloads done",flush=True)
