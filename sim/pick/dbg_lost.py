import sys,json;sys.path.insert(0,'harness');sys.path.insert(0,'.')
import numpy as np
sys.argv=['x','/dev/null',sys.argv[1],'0']
exec(open('sim/pick/pick_bench.py').read().split('for seed in seeds')[0])
for seed in seeds:
    env,h,segs,plan,ref,lines=setup(seed)
    t=env.truth();print('seed',seed,'block truth',np.round(t['bodies']['block']['world'],3),'arm',np.round(t['bodies']['block'].get('arm',[0,0,0]),3))
    print('ref',ref['id'],np.round(ref['ctr'],3),ref['ext_cm'],ref['color'],ref['n'])
    for g in segs:print('  seg',g['id'],g['kind'],g['color'],np.round(g['ctr'],3),g['ext_cm'],g['n'],g.get('floor_z'))
    try:
        h.sk.mo.look(ref['ctr'],0.24)
    except Exception as e:print('look fail',e);continue
    f=env.frame();import perception as pc;ss,info=pc.segment(f,h.sk.m);print('after look planes',info)
    for g in ss:print('  seg2',g['id'],g['kind'],g['color'],np.round(g['ctr'],3),g['ext_cm'],g['n'])
    print('match',pc.match(ss,ref,0.07) is not None)
    from PIL import Image;Image.fromarray(f.rgb).save(f'sim/out/pick/look_{seed}.png')
