"""Recorded episode (evalsuite/trace.py) + its render -> viz/site/ep/<id>/ (ep.json, video.mp4, img/).
  python3 viz/tools/build_episode.py TRACE_DIR VIDEO.mp4 ID "title" ["note"]
Pure text/JSON work (parses the harness log lines the recorder timestamped in sim time)."""
import sys,json,re,shutil,ast
from pathlib import Path
SITE=Path(__file__).resolve().parents[1]/'site'
sys.path.insert(0,str(Path(__file__).resolve().parent));import taskmeta as TMM

def parse_variant(s):
    try:return ast.literal_eval(s)
    except Exception:return s

def vtxt(v):
    if isinstance(v,dict):return f"{v.get('approach')} · 底盘前移 {v.get('base_dx',0)*100:+.0f} cm · 偏移 {v.get('offset',0):+.1f}"
    return str(v)

def classify(text,st):
    """one harness log line -> event dict (type, title, detail); st carries the attempt counter and robot-belief angle"""
    x=text.strip();E=lambda typ,title,detail='',**k:dict(type=typ,title=title,detail=detail,**k)
    if m:=re.match(r'survey: (\d+) segments in (\d+) views',x):return E('survey',f'巡视：{m[2]} 个视角，分割出 {m[1]} 个物体段','腕部相机看 4 个方向，按深度/颜色把场景切成段（右侧"机器人看到的"里有 Set-of-Mark 标注图）')
    if m:=re.match(r'memory hit: target (\S+) (.*)',x):
        pv=m[2].strip();return E('memory',f'记忆命中：目标段 #{m[1]}',('复用库里的计划，存储的方案：'+vtxt(parse_variant(pv))) if pv!='None' else '复用库里的计划（本路径不带存储方案，方案由下一步挑）')
    if m:=re.match(r'screened: (.*)',x):
        it=[(a,float(b)) for a,b in re.findall(r'(\w+[+-][\d.]+)=([\d.]+)',m[1])]
        return E('screen',f'IK 筛选：{len(it)} 个候选方案','对每个 接近方式 × 底盘前移 检查抓取点、转动弧线能否用逆运动学到达（1.00 = 全部可达）',items=[dict(name=a,score=b) for a,b in it])
    if m:=re.match(r'(imagined|widened): (.*)',x):
        it=[]
        for part in m[2].split('; '):
            if mm:=re.match(r'(\w+) base([+-][\d.]+) off([+-][\d.]+): p=([\d.]+) prog=([\d.]+) \((.*)\)',part):
                it.append(dict(name=f'{mm[1]} 前移{float(mm[2])*100:+.0f}cm 偏{mm[3]}',p=float(mm[4]),prog=float(mm[5]),modes=mm[6]))
        return E('imagine',('世界模型想象' if m[1]=='imagined' else '世界模型想象（放宽参数）')+f'：{len(it)} 个方案','每个方案在信念场景里用物理仿真 × 运动学误差粒子推演，p = 预测成功率，prog = 预测进度',items=it)
    if m:=re.match(r'ranked \(wm \+ experience\): (.*)',x):return E('rank','按想象 + 经验排序',m[1])
    if m:=re.match(r'agent plan \(([\d.]+) s\): (.*)',x):return E('llm',f'LLM 出计划（{m[1]} s）',m[2])
    if x.startswith('agent call failed'):return E('fail','LLM 调用失败',x)
    if m:=re.match(r'execute (\{.*\}) \(predicted (.*)\)',x):
        st['att']+=1;st['grasp']=0;v=parse_variant(m[1]);p=m[2]
        return E('execute',f'第 {st["att"]} 次尝试：执行方案',vtxt(v)+('' if p=='None' else f' · 世界模型预测成功率 {float(p):.2f}'),variant=v,predicted=None if p=='None' else float(p))
    if m:=re.match(r'grasp (\S+) g=\[(.*?)\] close=\[(.*?)\]',x):
        st['grasp']+=1;g=[float(a) for a in m[2].split(',')]
        return E('grasp',f'抓取 #{st["grasp"]}（{m[1]}）',f'目标抓取点（机器人坐标）x {g[0]*100:.1f}, y {g[1]*100:.1f}, z {g[2]*100:.1f} cm')
    if m:=re.match(r'servo @(\d+)cm (\d+): target shifted ([\d.]+) mm in the hand view \((\d+) pts\)(.*)',x):
        rej='rejected' in m[5];return E('servo',f'视觉伺服 @{m[1]} cm：杠杆偏移 {m[3]} mm'+('（拒绝）' if rej else ''),f'手眼视图里重新测杠杆位置（{m[4]} 个点）'+('；偏移太大/点太少，判为误测不跟' if rej else '，按偏移修正'),rejected=rej,shift_mm=float(m[3]))
    if m:=re.match(r'holding \(jaw (\d+)\)',x):return E('hold',f'夹住了（爪位置 {m[1]}）','爪没合到底 = 中间有东西')
    if m:=re.match(r'turned ([\d.]+)/([\d.]+) deg with grasp (\d+)',x):
        st['belief']=float(m[1]);return E('turn',f'转动：自己计数 {m[1]}° / {m[2]}°',f'棘轮式转，每抓一次转一档后松开再抓（第 {int(m[3])+1} 抓）',belief=float(m[1]),belief_kind='counted')
    if m:=re.match(r'look after grasp (\d+): estimated ([\d.]+) deg \(counted ([\d.]+)\)',x):
        return E('turn',f'看一眼：估计转了 {float(m[2]):.0f}°（指令累计 {m[3]}°）','DORA_TURN 转角估计器读腕部画面里的杠杆角度，棘轮按这个读数决定还要不要再抓',belief=float(m[2]),belief_kind='estimated')
    if m:=re.match(r'critic \(([\d.]+) s\): (.*)',x):
        it=[dict(name=f'{a} 前移{float(b)*100:+.0f}cm 偏{c}',score=float(q)) for a,b,c,q in re.findall(r'(\w+)\|([+-][\d.]+)\|([+-][\d.]+) ([\d.]+)',m[2])]
        return E('rank',f'学到的打分器排序（{m[1]} s）','打分器只看巡视分割 + IK 特征，给每个方案一个成功概率；retry 路径按它排尝试顺序',items=it)
    if m:=re.match(r're-grasp measured ([\d.]+) deg \(counted ([\d.]+)\)',x):return E('turn',f'再抓前实测 {m[1]}°（计数 {m[2]}°）','',belief=float(m[1]),belief_kind='measured')
    if m:=re.match(r're-grasp (.*) failed: (\w+)',x):return E('fail',f'再抓失败：{m[2]}',m[1])
    if m:=re.match(r'skill error (\{.*\})',x):
        d=parse_variant(m[1]);d=d if isinstance(d,dict) else {}
        return E('fail',f'技能失败：{d.get("what")}（阶段 {d.get("stage","?")}）',d.get('detail',''),what=d.get('what'))
    if m:=re.match(r'exception (.*)',x):return E('fail','异常',m[1])
    if m:=re.match(r'verify: (True|False) \((.*)\)',x):
        ev=m[2];ang=re.search(r'(?:turned|then estimated) (\d+) deg',ev);ok=m[1]=='True'
        return E('verify',f'自检：{"认为成功" if ok else "认为没成功"}'+(f'（看到杠杆转了 {ang[1]}°）' if ang else ''),'机器人只用自己的相机判断（不看真值）：'+ev,claim=ok,belief=float(ang[1]) if ang else None,belief_kind='verify')
    if m:=re.match(r'execution failure \((\w+)\): same plan on segment (\S+), next variant',x):
        return E('retry',f'重试决策：{m[1]} 是执行层失败',f'计划本身没错 → 重新巡视，把同一目标重新绑定到段 #{m[2]}，换下一个没试过的方案；不问 LLM')
    if x.startswith('imagination predicts execution trouble only'):return E('note','想象：所有方案都可能出执行问题，挑最有希望的',x)
    if x.startswith('re-bind failed'):return E('fail','重新绑定目标失败',x[:300])
    return E('note',x[:80],x)

def build(trace,video,eid,title,note='',dest=SITE,sub='ep',index='episodes.json',extra=None):
    trace=Path(trace);dest=Path(dest);out=dest/sub/eid
    if out.exists():shutil.rmtree(out)
    (out/'img').mkdir(parents=True)
    shutil.copy(video,out/'video.mp4')
    vc=Path(str(video)[:-4]+'_col.mp4')   # render.py's collision-view twin of the video (page switch 显示碰撞体)
    if vc.exists():shutil.copy(vc,out/'video_col.mp4')
    row=json.loads((trace/'row.json').read_text());ser=json.loads((trace/'series.json').read_text())
    st=dict(att=0,grasp=0,belief=None);ev=[];imgs=[];cmds=[]
    for l in (trace/'events.jsonl').read_text().splitlines():
        e=json.loads(l)
        if e['k']=='log':
            d=classify(e['text'],st);d.update(t=e['t'],w=e['w'],att=st['att'],raw=e['text'].strip());ev.append(d)
        elif e['k']=='img':
            shutil.copy(trace/e['f'],out/e['f']);imgs.append(dict(t=e['t'],tag=e['tag'],f=e['f']))
        elif e['k']=='cmd':
            c=dict(t=e['t'],c=e['cmd'])
            for k in ('duration','joints','pose','velocity'):
                if k in e:c[k]=e[k]
            cmds.append(c)
        elif e['k']=='truth':
            okd=row['ok'];tm=TMM.meta(row['task']);vd=(row.get('info') or {}).get(tm['key'])
            ev.append(dict(type='truth',t=e['t'],w=e['w'],att=st['att'],title=f"真值：{tm['lab'] if row['task']!='cup_push' else tm['blab']} {0 if vd is None else vd:.1f}{tm['unit']}（判据 {tm['crit']}）→ {'成功' if okd else '失败'}",
                           detail=('机器人说成功、真值说失败 = 误报（false claim）' if row['claim'] and not okd else '评测只在回合结束后读一次孪生真值打分'),raw=''))
    T=ser['t'][-1] if ser['t'] else 0
    ep=dict(id=eid,title=title,note=note,base=f'{sub}/{eid}/',**(extra or {}),row=row,duration=T,events=ev,imgs=imgs,cmds=cmds,
            series=dict(t=ser['t'][::5],valve=ser['valve'][::5],prog=ser.get('prog',ser['valve'])[::5]),prog=TMM.meta(row['task']),fps=10,col=(out/'video_col.mp4').exists())
    (out/'ep.json').write_text(json.dumps(ep,ensure_ascii=False,default=float))
    idx=dest/index;L=json.loads(idx.read_text()) if idx.exists() else []
    L=[x for x in L if x['id']!=eid]+[dict(id=eid,title=title,note=note,base=f'{sub}/{eid}/',**(extra or {}),task=row['task'],path=row['path'],seed=row['seed'],ok=row['ok'],claim=row['claim'],
            deg=row['info'].get(TMM.meta(row['task'])['key']),failure=row.get('failure'),n_attempts=row['n_attempts'],sim_s=row['sim_s'])]
    idx.write_text(json.dumps(L,ensure_ascii=False,indent=1))
    print(eid,len(ev),'events',len(imgs),'imgs',len(cmds),'cmds',T,'s')
    return ep

if __name__=='__main__':build(*sys.argv[1:])
