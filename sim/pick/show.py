import json,sys
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l);e=r['err'] or {};v=r['variant']
        print(r['seed'],v['approach'],v.get('base_dx'),'OK' if r['ok'] else '--',e.get('what'),e.get('stage'),(e.get('detail') or '')[:70],'moved',r['moved_mm'],'z',r['z_mm'],'dz',r['dzone_mm'])
