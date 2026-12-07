"""Minimal WALL-API connectivity test on the twin.
render: build tabletop scene, put the arm in a look-down pose, save head/wrist JPEG + tcp pose -> out/wall/
call:   send them to Wall-X as embodiment 'franka' (raw SO-101 frame and a scaled frame), save responses + latency.
Key comes from env WALLX_API_KEY (never written to disk)."""
import sys,json,os,time,pathlib
OUT=pathlib.Path('out/wall');OUT.mkdir(parents=True,exist_ok=True)
def render():
    import numpy as np,mujoco
    sys.path.insert(0,'sim');sys.path.insert(0,'.');import twin,kin
    from server import Twin
    from PIL import Image
    t=Twin('tabletop',1000,error='none');m,d=t.m,t.d
    raw={k:int(round(t.q2raw(k,d.qpos[t.qadr[int(k)-1]]))) for k in t.servo}
    b=m.body('base_link').id;Rb=d.xmat[b].reshape(3,3)
    mug=[i for i in range(m.nbody) if 'mug' in m.body(i).name][0]
    pm=Rb.T@(d.xpos[mug]-d.xpos[b]);print('mug in base_link',pm.round(3))
    tgt=None
    for back in (0.06,0.09,0.12):
        for dz in (0.10,0.14,0.18):
            x=pm+np.array([-back,0,dz]);x[2]=max(x[2],0.06)
            try:tgt=t.arm.ik(x,raw,pitch=1.0);break
            except ValueError as e:err=e
        if tgt:break
    print('ik',x.round(3),tgt or err)
    raw={**raw,**(tgt or {})}
    for k,v in raw.items():
        q=t.raw2q(k,v);d.qpos[t.qadr[int(k)-1]]=q;d.ctrl[t.aid[int(k)-1]]=q
    for _ in range(300):mujoco.mj_step(m,d)
    for cam in ('head','wrist'):
        rgb,_,_=t.images(cam);Image.fromarray(rgb).save(OUT/f'{cam}.jpg',quality=90)
    s=m.site('tcp').id
    p=Rb.T@(d.site_xpos[s]-d.xpos[b]);R=Rb.T@d.site_xmat[s].reshape(3,3)
    rpy=[float(np.arctan2(R[2,1],R[2,2])),float(-np.arcsin(R[2,0])),float(np.arctan2(R[1,0],R[0,0]))]
    st=dict(position=p.tolist(),rotation_rpy=rpy,gripper=0.0,mug=pm.tolist(),raw=raw)
    (OUT/'state.json').write_text(json.dumps(st,indent=1));print(json.dumps(st))
def call():
    import msgpack,msgpack_numpy,websockets.sync.client,numpy as np
    msgpack_numpy.patch();st=json.loads((OUT/'state.json').read_text())
    img={'front':(OUT/'head.jpg').read_bytes(),'right_wrist':(OUT/'wrist.jpg').read_bytes()}
    p=np.array(st['position'])
    variants={'raw':p,'scaled':np.array([0.30,0,0.05])+2.0*p}   # scaled: rough SO-101 -> Franka workspace guess
    res={}
    t0=time.time()
    with websockets.sync.client.connect('wss://maas-api.x2robot.com/v1/vla/wallx',additional_headers={'Authorization':'Bearer '+os.environ['WALLX_API_KEY']},max_size=None,open_timeout=30) as ws:
        hs=ws.response.headers if hasattr(ws,'response') else {}
        meta=msgpack.unpackb(ws.recv());print('connect s',round(time.time()-t0,2),'metadata',{k:(v if len(str(v))<200 else str(v)[:200]) for k,v in meta.items()} if isinstance(meta,dict) else meta)
        print('X-Request-ID',hs.get('X-Request-ID') if hs else None)
        for name,pos in variants.items():
            for rep in range(2):
                pl={'embodiment':'franka','instruction':'pick up the black mug','observation':{'images':img,'state':{'right_ee':dict(position=pos.tolist(),rotation_rpy=st['rotation_rpy'],gripper=0.0)}}}
                t=time.time();ws.send(msgpack.packb(pl));r=msgpack.unpackb(ws.recv());dt=time.time()-t
                if isinstance(r,dict) and 'error' in r:print(name,rep,'ERROR',r['error'],round(dt,2));res[f'{name}{rep}']=dict(error=r['error'],s=dt);continue
                a=r['actions']['right_ee'];P=np.array(a['position']);G=np.array(a['gripper']);Rr=np.array(a['rotation_rpy'])
                extra={k:v for k,v in r.items() if k!='actions'}
                print(name,rep,'s',round(dt,2),'shape',P.shape,'p0',P[0].round(3),'p_last',P[-1].round(3),'disp_m',round(float(np.linalg.norm(P[-1]-pos)),3),'grip',G.min().round(2),G.max().round(2),'extra',extra)
                res[f'{name}{rep}']=dict(s=dt,sent_pos=pos.tolist(),position=P.tolist(),rotation_rpy=Rr.tolist(),gripper=G.tolist(),extra={k:str(v) for k,v in extra.items()})
    (OUT/'responses.json').write_text(json.dumps(res,indent=1))
{'render':render,'call':call}[sys.argv[1]]()
