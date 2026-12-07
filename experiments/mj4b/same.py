"""same.py REF NEW : row-by-row identity on the (task,path,seed) both have; ignores timing and the new pen field."""
import sys,json
IGN={'wall_s','wm_s','llm_s','rt','stall_s','eq_s','pen','critic_s','marks','pipe','move_frac'}
L=lambda f:{(r['task'],r['path'],r['seed']):r for r in map(json.loads,open(f))}
A,B=L(sys.argv[1]),L(sys.argv[2]);ks=sorted(set(A)&set(B));bad=0
for k in ks:
    d=[f for f in set(A[k])|set(B[k]) if f not in IGN and A[k].get(f)!=B[k].get(f)]
    if d:bad+=1;print('DIFF',k,{f:(A[k].get(f),B[k].get(f)) for f in d})
print(f'{len(ks)-bad}/{len(ks)} identical')
