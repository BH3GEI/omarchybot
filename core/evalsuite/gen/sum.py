import sys,json
for f in sys.argv[1:]:
    r=json.load(open(f));print(f,'solved',sum(x['ok'] for x in r),'/',len(r))
    for x in r:print('  ',x['seed'],x['ok'],x.get('attempts'),x.get('axis'),x.get('info'),[e[:170] if e else e for e in x.get('errs',[])],x.get('wall_s'))
