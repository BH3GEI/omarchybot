"""fig.py : figures from mj4b_results/table_*.json (run where matplotlib exists).
fig_success.png  success per (task, path), four groups, value labels
fig_pen_speed.png  left: episodes with camera-case penetration > 5 mm (per task, 4.0.1 vs 4.0.1+spec+cam,cup); right: us per physics step"""
import json,glob
from pathlib import Path
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
C={'g317':'#257de0','g401':'#f47230','g401s':'#00b894','g401sc':'#f2a600'}
L={'g317':'3.17','g401':'4.0.1 spec off','g401s':'4.0.1 spec on','g401sc':'4.0.1 spec on + COLL cam,cup'}
R=[]
for f in sorted(glob.glob('mj4b_results/table_*.json')):R+=json.load(open(f))
# prefer the n=80 rows for valve when present
best={}
for r in R:
    k=(r['task'],r['path'],r['group'])
    if k not in best or r['n']>best[k]['n']:best[k]=r
rows=sorted({(t,p) for t,p,_ in best},key=lambda x:(x[0]!='valve_turn',x))
G=[g for g in C if any(k[2]==g for k in best)]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8,0.62*len(rows)+1.2));h=0.8/len(G)
for i,(t,p) in enumerate(rows):
    for j,g in enumerate(G):
        r=best.get((t,p,g))
        if not r:continue
        y=i+(j-(len(G)-1)/2)*h;v=100*r['ok']/r['n']
        ax.barh(y,v,height=h*0.85,color=C[g],label=L[g] if i==0 else None)
        ax.text(v+1,y,f"{r['ok']}/{r['n']}"+(f"  fp {r['false']}" if r['false'] else ''),va='center',fontsize=7,color='#333')
ax.set_yticks(range(len(rows)));ax.set_yticklabels([f'{t} / {p}' for t,p in rows]);ax.invert_yaxis()
ax.set_xlim(0,118);ax.set_xlabel('success %  (label: successes/n, fp = false claims)');ax.grid(axis='x',color='#e5e5e5');ax.set_axisbelow(True)
ax.legend(loc='lower right',fontsize=8,frameon=False);ax.set_title('Dora twin, --hard 0.6, heldout seeds from 1000, the compute host: MuJoCo 3.17 vs 4.0.1 ± speculative ± COLL',fontsize=9,loc='left')
fig.tight_layout();fig.savefig('mj4b_results/fig_success.png',dpi=160)

tasks=sorted({t for t,p in rows})
fig,(a1,a2)=plt.subplots(1,2,figsize=(9,3.6))
for j,g in enumerate(['g401','g401sc']):
    xs=[];vs=[]
    for i,t in enumerate(tasks):
        rr=[best[(t,p,g)] for tt,p in rows if tt==t and (t,p,g) in best]
        if not rr:continue
        v=max(r['housing_max'] for r in rr);xs.append(i+(j-0.5)*0.38);vs.append(v)
        a1.text(i+(j-0.5)*0.38,v+0.8,f'{v:.0f}' if v>=1 else f'{v:.1f}',ha='center',fontsize=7,color='#333')
    a1.bar(xs,vs,width=0.34,color=C[g],label=L[g])
a1.set_xticks(range(len(tasks)));a1.set_xticklabels([t.replace('_','\n') for t in tasks],fontsize=7)
a1.set_ylabel('max camera-case penetration, mm');a1.legend(fontsize=7,frameon=False);a1.grid(axis='y',color='#e5e5e5');a1.set_axisbelow(True)
a1.set_title('camera case (cam_box) into objects',fontsize=9,loc='left')
for j,g in enumerate(G):
    us=[best[k]['us_step'] for k in best if k[2]==g and best[k]['us_step']];us.sort();m=us[len(us)//2]
    a2.bar(j,m,color=C[g],width=0.6);a2.text(j,m+0.2,f'{m:.1f}',ha='center',fontsize=8,color='#333')
a2.set_xticks(range(len(G)));a2.set_xticklabels([L[g].replace(' + ','\n+ ').replace(' spec','\nspec') for g in G],fontsize=7)
a2.set_ylabel('µs per physics step (median of task medians)');a2.grid(axis='y',color='#e5e5e5');a2.set_axisbelow(True)
a2.set_title('step cost (wall time inside mj_step)',fontsize=9,loc='left')
fig.tight_layout();fig.savefig('mj4b_results/fig_pen_speed.png',dpi=160)
print('ok')
