// Dora twin viewer: episode replay (video synced to the decision timeline by sim time) + scoreboard. No dependencies.
'use strict';
const $=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt=(x,d=1)=>x==null||Number.isNaN(x)?'–':(Math.abs(x)<0.5*10**-d?0:+x).toFixed(d);
const pct=x=>x==null?'–':Math.round(x*100)+'%';
const FAILNAME={partial_turn:'转不够',no_turn:'没转动',false_claim:'误报','skill:dropped':'掉了','skill:unreachable':'够不着','skill:blocked':'受阻','skill:empty_grasp':'空抓',no_plan:'无计划',crash:'崩溃',timeout:'超时',step_limit:'指令超限',llm_error:'LLM 出错',ok:'成功',missed_zone:'没放进区域',no_pick:'没拿起',dropped:'掉了',unreachable:'够不着',collision:'碰撞',out_of_reach:'没到位',not_found:'没找到',still_held:'没松手',knocked:'碰倒',wrong_target:'目标错',no_route:'无路线',miss:'没抓到',no_press:'没按动',no_pull:'没拉动',partial_pull:'拉得不够',partial_press:'没按到底',partial_open:'开得不够',no_push:'没推动',toppled:'杯子倒了',missed_base:'没落在底座上',fell_off:'滑下来了'};
const fname=f=>FAILNAME[f]?`${FAILNAME[f]}`:f;
const ICON={survey:'👁',memory:'🧠',screen:'📐',imagine:'💭',rank:'⚖',llm:'🤖',execute:'▶',grasp:'✋',servo:'◎',hold:'✊',turn:'↻',fail:'✗',verify:'🔍',retry:'↺',truth:'★',note:'·'};
const MARKC={execute:'#f0efec',fail:'var(--critical)',retry:'var(--warning)',verify:'var(--series-2)',truth:'var(--good)'};
const MARKN={execute:'开始一次尝试',fail:'失败',retry:'重试决策',verify:'自检',truth:'真值打分'};

// ------------------------------------------------------------------------------------------------ routing
function route(){
  const h=(location.hash||'#replay').slice(1).split('/');
  const v=['board','play'].includes(h[0])?h[0]:'replay';
  for(const k of ['replay','board','play']){$('#'+k).hidden=v!==k;$('#tab-'+k).classList.toggle('on',v===k);}
  if(v!=='play')stopPlay();
  if(v==='replay'){const [id,at]=(h[1]||'').split('@');openEpisode(id).then(()=>{if(at)seek(+at)});}
  else{ if(!$('#vid').paused)$('#vid').pause(); if(v==='board')loadBoard(); else openPlay(h[1]);}
}
window.addEventListener('hashchange',route);

// ------------------------------------------------------------------------------------------------ replay
let EPS=null,EP=null,curId=null;
const vid=$('#vid');
async function openEpisode(id){
  if(!EPS||id&&!EPS.find(e=>e.id===id)){await loadEps();renderEpList();}
  id=id||EPS[0].id;
  if(id===curId)return;curId=id;lastImg={};
  document.querySelectorAll('.epc').forEach(e=>e.classList.toggle('on',e.dataset.id===id));
  const meta=EPS.find(e=>e.id===id)||{};EP=await (await fetch(epBase(meta)+'ep.json')).json();EP.base=epBase(meta);
  $('#colbox').hidden=!EP.col;if(!EP.col)$('#showcol').checked=false;
  vid.src=EP.base+($('#showcol').checked?'video_col.mp4':'video.mp4');vid.playbackRate=speed;
  renderEpInfo();renderTimeline();drawMarks();drawAngle();lastIdx=-2;update(0);
}
const epBase=e=>e.base||`ep/${e.id}/`;
async function loadEps(){
  const a=await (await fetch('episodes.json')).json();let b=[];
  try{const r=await fetch('play/index.json',{cache:'no-store'});if(r.ok)b=(await r.json()).map(e=>Object.assign({},e,{base:'play/'+epBase(e)}));}catch(e){}
  EPS=[...a,...b.reverse()];
}
function renderEpList(){
  $('#eplist').innerHTML=EPS.map(e=>`<div class="epc" data-id="${e.id}"><b>${e.play?'<span class="pl">在线运行</span> ':''}${esc(e.title)}</b>
    <span class="badge ${e.ok?'good':'bad'}">${e.task&&e.task!=='valve_turn'?e.task+' · ':''}${degTxt(e.task,e.deg)}</span><span class="badge ${e.claim&&!e.ok?'warn':e.claim?'good':'bad'}">自称${e.claim?'成功':'失败'}</span><span class="badge">${e.n_attempts} 次尝试</span></div>`).join('');
  document.querySelectorAll('.epc').forEach(el=>el.onclick=()=>{location.hash='#replay/'+el.dataset.id});
}
function renderEpInfo(){
  const r=EP.row,h=r.hard||{};
  const fc=r.claim&&!r.ok;
  const hv=[['摩擦',h.friction!=null?fmt(h.friction,2)+' N·m':null],['杠杆',h.lever?`${fmt(h.lever.len*100)} cm × ${fmt(h.lever.thick*1000)} mm`:null],
    ['位置偏移',h.reach?`x ${fmt(h.reach.dx*100)} y ${fmt(h.reach.dy*100)} z ${fmt(h.reach.dz*100)} cm`:null],['杂物',h.clutter?(h.clutter.n?`${h.clutter.n} 个`:'无'):null],
    ['关节零点误差倍数',h.joint!=null?fmt(h.joint,2):null],['相机噪声',h.camera?`丢点 ${pct(h.camera.drop)}, 像素噪声 ${fmt(h.camera.pix)}`:null]].filter(x=>x[1]);
  $('#epinfo').innerHTML=`<h1>${esc(EP.title)}</h1><div>${esc(EP.note)}</div>
   <div style="margin-top:6px"><span class="badge ${r.ok?'good':'bad'}">${esc(r.task!=='valve_turn'?r.task+' · ':'')}${degTxt(r.task,r.info[EP.prog?EP.prog.key:'valve_deg'])} ${r.ok?'成功':'失败'}</span>
   <span class="badge ${fc?'warn':r.claim?'good':'bad'}">机器人自称${r.claim?'成功':'失败'}${fc?' → 误报':''}</span>
   <span class="badge">路径 ${r.path}</span><span class="badge">种子 ${r.seed}</span><span class="badge">${r.n_attempts} 次尝试</span>
   <span class="badge">${r.cmds} 条指令</span><span class="badge">仿真 ${fmt(r.sim_s,0)} s</span><span class="badge">墙钟 ${fmt(r.wall_s,0)} s</span>
   ${r.wm_rollouts?`<span class="badge">想象 ${r.wm_rollouts} 次 rollout，${fmt(r.wm_s,0)} s</span>`:''}<span class="badge">LLM ${r.llm_calls} 次</span></div>
   <details><summary>本局难度抽样（${Object.keys(h).length?`suite v2，--hard ${EP.cfg?EP.cfg.level:0.6}`:'v1 场景，无难度轴'}）与重放说明</summary><div class="kv">${hv.map(([k,v])=>`<div><span style="color:var(--text-muted)">${k}</span> ${esc(v)}</div>`).join('')}</div>
   <div class="hint">${EP.play?esc(EP.note)+'。':'the compute host 上用同一 job 重跑并录制（DORA_TRACE），结果与 v2std-base 原记录逐项一致（真值角、指令数、仿真秒、日志全同）。'}视频时间 = 仿真时间；想象、IK 筛选只花墙钟、不花仿真时间，所以在视频里是瞬间。</div></details>`;
}
// 显示碰撞体: swap to the collision-view render of the same episode, keeping time and play state
$('#showcol').onchange=e=>{if(!EP||!EP.col)return;const t=vid.currentTime,pl=!vid.paused;
  vid.src=EP.base+(e.target.checked?'video_col.mp4':'video.mp4');vid.playbackRate=speed;
  vid.addEventListener('loadedmetadata',()=>{vid.currentTime=t;if(pl)vid.play();},{once:true});};
let showServo=false;$('#showservo').onchange=e=>{showServo=e.target.checked;renderTimeline();lastIdx=-2;update(vid.currentTime)};
function itemsHtml(e){
  if(e.type==='imagine')return `<div class="items">${e.items.map((x,i)=>`<div class="it ${i===0?'pick':''}"><span>${esc(x.name)} <span style="color:var(--text-muted)">${esc(x.modes)}</span></span><span class="bar" title="p"><i style="width:${x.p*100}%"></i></span><span>p ${fmt(x.p,2)}</span></div>`).join('')}</div>`;
  if(e.type==='rank'&&e.items)return `<div class="items">${e.items.map((x,i)=>`<div class="it ${i===0?'pick':''}"><span>${esc(x.name)}</span><span class="bar" title="打分"><i style="width:${x.score*100}%"></i></span><span>${fmt(x.score,2)}</span></div>`).join('')}</div>`;
  if(e.type==='screen')return `<div class="de">${e.items.map(x=>`${esc(x.name)}=${fmt(x.score,2)}`).join(' · ')}</div>`;
  return '';
}
function renderTimeline(){
  let html='',att=-1;
  EP.events.forEach((e,i)=>{
    if(e.type==='servo'&&!showServo&&!e.rejected)return;
    if(e.type==='execute'&&e.att!==att){att=e.att;}
    if(e.type==='execute')html+=`<li class="attsep" data-i="${i}"><span class="t">${fmt(e.t)}</span><span>第 ${e.att} 次尝试</span></li>`;
    html+=`<li data-i="${i}"><span class="t">${fmt(e.t)} s</span><div><div class="ti"><span class="ic">${ICON[e.type]||'·'}</span>${esc(e.title)}</div>${e.detail?`<div class="de">${esc(e.detail)}</div>`:''}${itemsHtml(e)}</div></li>`;
  });
  $('#timeline').innerHTML=html;
  document.querySelectorAll('#timeline li').forEach(li=>li.onclick=()=>{const e=EP.events[+li.dataset.i];seek(Math.max(0,e.t-1.5));});
}
function drawMarks(){
  const svg=$('#marks'),T=EP.duration;let s='';const used=new Set();
  EP.events.forEach(e=>{const c=MARKC[e.type];if(!c)return;used.add(e.type);
    const x=(e.t/T*100).toFixed(2);s+=`<rect x="${x}%" y="0" width="3" height="12" fill="${c}"><title>${esc(e.title)}</title></rect>`;});
  svg.innerHTML=s;
  $('#markleg').innerHTML=[...used].map(k=>`<span><span class="mk" style="background:${MARKC[k]}"></span>${MARKN[k]}</span>`).join('');
}
// angle chart
const TMJ={valve_turn:{lab:'阀门转角',u:'°',thr:70,lo:-5,hi:100,grid:[0,30,60,90],crit:'70° 判据'},door_push:{lab:'门打开角度',u:'°',thr:40,lo:-5,hi:110,grid:[0,40,80],crit:'40° 判据'},
 drawer_pull:{lab:'抽屉拉出',u:' cm',thr:8,lo:-1,hi:17,grid:[0,5,10,15],crit:'8 cm 判据'},button_press:{lab:'按钮按下',u:' mm',thr:10,lo:-1,hi:13,grid:[0,4,8,12],crit:'10 mm 判据'},
 cup_push:{lab:'杯子距目标区',pl:'杯子推进',u:' cm',thr:3.5,lo:-2,hi:20,grid:[0,5,10,15],crit:'进区域起点'},stack_blocks:{lab:'木块高出底座',u:' cm',thr:0.9,lo:-1,hi:9,grid:[0,3,6],crit:'0.9 cm 判据'}};
const tmj=t=>TMJ[t]||TMJ.valve_turn;
const degTxt=(t,v)=>`真值 ${t==='cup_push'?'距目标区 ':''}${fmt(v)}${tmj(t).u}`;
const KIND={verify:'自检读数',measured:'实测',counted:'自己计数（指令角）',estimated:'估计器读数'};
const AX={l:34,r:8,t:8,b:22};
function drawAngle(){
  const svg=$('#angle'),W=svg.clientWidth||600,H=svg.clientHeight||190,T=EP.duration;
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
  const M=tmj(EP.row.task),PV=EP.series.prog||EP.series.valve,u=M.u.trim();
  $('#ctitle').textContent=EP.row.task==='valve_turn'?'阀门转角：真值 vs 机器人自己以为的':`${M.pl||M.lab}（${EP.row.task}）：孪生真值`+(EP.events.some(e=>e.belief!=null)?' vs 机器人自己以为的':'');$('#critleg').textContent='成功判据 '+M.crit;
  const x=t=>AX.l+t/T*(W-AX.l-AX.r),y=d=>AX.t+(1-(Math.max(M.lo,Math.min(M.hi,d))-M.lo)/(M.hi-M.lo))*(H-AX.t-AX.b);
  let s='';
  for(const g of M.grid){s+=`<line x1="${AX.l}" x2="${W-AX.r}" y1="${y(g)}" y2="${y(g)}" stroke="#2c2c2a"/><text x="${AX.l-5}" y="${y(g)+4}" text-anchor="end" font-size="10" fill="#8f8e86">${g}${u}</text>`;}
  const step=T>300?60:30;for(let t=0;t<=T;t+=step)s+=`<text x="${x(t)}" y="${H-6}" text-anchor="middle" font-size="10" fill="#8f8e86">${t}s</text>`;
  s+=`<line x1="${AX.l}" x2="${W-AX.r}" y1="${y(M.thr)}" y2="${y(M.thr)}" stroke="#8f8e86" stroke-dasharray="4 3"/><text x="${AX.l+4}" y="${y(M.thr)+12}" font-size="10" fill="#8f8e86">${M.crit}</text>`;
  EP.events.filter(e=>e.type==='execute').forEach(e=>{s+=`<line x1="${x(e.t)}" x2="${x(e.t)}" y1="${AX.t}" y2="${H-AX.b}" stroke="#4a4a46"/><text x="${x(e.t)+3}" y="${AX.t+9}" font-size="10" fill="#c3c2b7">尝试 ${e.att}</text>`;});
  const S=EP.series;s+=`<path d="${S.t.map((t,i)=>(i?'L':'M')+x(t).toFixed(1)+','+y(PV[i]).toFixed(1)).join('')}" fill="none" stroke="var(--series-1)" stroke-width="2"/>`;
  // robot belief: counted steps joined per attempt, verify reading as a ring
  const hasEst=EP.events.some(e=>e.belief_kind==='estimated');
  const B=EP.events.filter(e=>e.belief!=null&&!(hasEst&&e.belief_kind==='counted'));
  for(const a of new Set(B.map(e=>e.att))){
    const pts=B.filter(e=>e.att===a&&e.belief_kind!=='verify');
    if(pts.length>1)s+=`<path d="${pts.map((e,i)=>(i?'L':'M')+x(e.t).toFixed(1)+','+y(e.belief).toFixed(1)).join('')}" fill="none" stroke="var(--series-2)" stroke-width="1.5" stroke-dasharray="1 0"/>`;
  }
  B.forEach(e=>{s+=e.belief_kind==='verify'?`<circle cx="${x(e.t)}" cy="${y(e.belief)}" r="6" fill="none" stroke="var(--series-2)" stroke-width="2"/>`:`<circle cx="${x(e.t)}" cy="${y(e.belief)}" r="4" fill="var(--series-2)" stroke="#1a1a19" stroke-width="2"/>`;});
  const last=EP.events.find(e=>e.type==='verify'&&e.claim&&!EP.row.ok);
  if(last)s+=`<text x="${x(last.t)-8}" y="${y(last.belief)-10}" text-anchor="end" font-size="11" fill="#f0efec">自检 ${last.belief}° vs 真值 ${fmt(EP.row.info.valve_deg)}°</text>`;
  s+=`<line id="cur" x1="0" x2="0" y1="${AX.t}" y2="${H-AX.b}" stroke="#f0efec" stroke-width="1"/>`;
  svg.innerHTML=s;svg._x=x;svg._W=W;
  const toT=ev=>{const r=svg.getBoundingClientRect();return Math.max(0,Math.min(T,(ev.clientX-r.left-AX.l)/(r.width-AX.l-AX.r)*T));};
  svg.onpointermove=ev=>{const t=toT(ev),i=Math.min(S.t.length-1,Math.round(t/(S.t[1]-S.t[0]||1)));
    const b=[...B].reverse().find(e=>e.t<=t);const tip=$('#tip');tip.style.display='block';
    tip.innerHTML=`${fmt(t)} s · ${M.pl||M.lab} <b>${fmt((S.prog||S.valve)[i])}${M.u}</b>${b?` · 机器人 ${b.belief}°（${KIND[b.belief_kind]||b.belief_kind}）`:''}`;
    const r=svg.getBoundingClientRect();tip.style.left=Math.min(r.width-tip.offsetWidth,Math.max(0,ev.clientX-r.left+10))+'px';tip.style.top='4px';
    if(ev.buttons)seek(t);};
  svg.onpointerleave=()=>{$('#tip').style.display='none'};
  svg.onpointerdown=ev=>{seek(toT(ev))};
}
window.addEventListener('resize',()=>{if(EP){drawAngle();update(vid.currentTime)}});
// player
let speed=4;const SPEEDS=[0.5,1,2,4,8,16];
$('#speeds').innerHTML=SPEEDS.map(s=>`<button class="btn sm" data-s="${s}">${s}×</button>`).join('');
document.querySelectorAll('#speeds .btn').forEach(b=>b.onclick=()=>{speed=+b.dataset.s;vid.playbackRate=speed;markSpeed()});
function markSpeed(){document.querySelectorAll('#speeds .btn').forEach(b=>b.classList.toggle('on',+b.dataset.s===speed))}markSpeed();
$('#playbtn').onclick=()=>{vid.paused?vid.play():vid.pause()};
vid.onplay=()=>{$('#playbtn').textContent='❚❚';vid.playbackRate=speed};vid.onpause=()=>{$('#playbtn').textContent='▶'};
vid.onloadedmetadata=()=>{vid.playbackRate=speed};
document.addEventListener('keydown',e=>{if($('#replay').hidden||e.target.tagName==='INPUT'&&e.target.type!=='range')return;
  if(e.code==='Space'){e.preventDefault();$('#playbtn').click()}else if(e.code==='ArrowRight')seek(vid.currentTime+5);else if(e.code==='ArrowLeft')seek(vid.currentTime-5);});
function seek(t){if(!EP)return;vid.currentTime=Math.max(0,Math.min(EP.duration,t));update(vid.currentTime);}
const sk=$('#seek');sk.oninput=()=>seek(sk.value/100*EP.duration);
let lastIdx=-2,lastImg={};
function update(t){
  if(!EP)return;const T=EP.duration;
  if(document.activeElement!==sk)sk.value=(t/T*100).toFixed(1);
  $('#clock').textContent=`${fmt(t)} / ${fmt(T,0)} s（仿真）`;
  const svg=$('#angle');if(svg._x){const c=svg.querySelector('#cur');const xx=svg._x(t);c.setAttribute('x1',xx);c.setAttribute('x2',xx);}
  // current event
  let idx=-1;for(let i=0;i<EP.events.length;i++){if(EP.events[i].t<=t+1e-6)idx=i;else break;}
  if(idx!==lastIdx){lastIdx=idx;
    document.querySelectorAll('#timeline li').forEach(li=>{const i=+li.dataset.i;li.classList.toggle('past',i<=idx);li.classList.remove('cur')});
    let cur=null;for(let i=idx;i>=0;i--){const li=$(`#timeline li[data-i="${i}"]:not(.attsep)`);if(li){cur=li;break;}}
    if(cur){cur.classList.add('cur');const tl=$('#timeline');const top=cur.offsetTop-tl.offsetTop;if(top<tl.scrollTop||top>tl.scrollTop+tl.clientHeight-60)tl.scrollTop=top-tl.clientHeight/3;}
    renderNow(idx,t);
  }
  // overlay: truth angle now + robot belief
  const S=EP.series,i=Math.min(S.t.length-1,Math.max(0,Math.round(t/(S.t[1]-S.t[0]||1))));
  const b=[...EP.events].reverse().find(e=>e.belief!=null&&e.t<=t);
  const ex=[...EP.events].reverse().find(e=>e.type==='execute'&&e.t<=t);
  $('#overlay').innerHTML=`${ex?`尝试 ${ex.att} · ${esc(ex.variant?.approach||'')} 前移 ${fmt((ex.variant?.base_dx||0)*100,0)} cm<br>`:'巡视 / 规划<br>'}${tmj(EP.row.task).pl||tmj(EP.row.task).lab} <b>${fmt((S.prog||S.valve)[i])}${tmj(EP.row.task).u}</b>${b?` · 机器人以为 ${b.belief}°`:''}`;
  // last images
  for(const tag of ['wrist','som']){let im=null;for(const x of EP.imgs){if(x.tag===tag&&x.t<=t+1e-6)im=x;}
    const f=im?EP.base+im.f:'';if(lastImg[tag]!==f){lastImg[tag]=f;$('#img-'+tag).src=f||'data:,';$('#img-'+tag+'-t').textContent=im?` · ${fmt(im.t)} s`:'';}}
}
function renderNow(idx,t){
  const ev=EP.events;const e=ev[idx];
  const ex=[...ev.slice(0,idx+1)].reverse().find(x=>x.type==='execute');
  let cmd=null;for(const c of EP.cmds){if(c.t<=t)cmd=c;else break;}
  const ctxt=cmd?`${cmd.c}${cmd.duration?` ${fmt(cmd.duration,2)} s`:''}${cmd.joints?' '+JSON.stringify(cmd.joints):''}${cmd.pose?' '+JSON.stringify(cmd.pose):''}${cmd.velocity?' '+JSON.stringify(cmd.velocity):''}`:'';
  $('#now').innerHTML=`<div class="att">${ex?`第 ${ex.att} 次尝试 · 方案 ${esc(ex.detail)}`:'开局：巡视与选计划'}</div>
   <div class="big">${e?`${ICON[e.type]||''} ${esc(e.title)}`:'开局'}</div><div class="sub">${e?esc(e.detail||''):'机器人先把腕部相机转向 4 个方向巡视场景'}</div>
   ${ctxt?`<div class="cmd">最近一条指令 @${fmt(cmd.t)} s：${esc(ctxt).slice(0,200)}</div>`:''}`;
}
(function loop(){if(EP&&!vid.paused)update(vid.currentTime);requestAnimationFrame(loop)})();

// ------------------------------------------------------------------------------------------------ board
let BOARD=null;
function lgam(n){let s=0;for(let i=2;i<=n;i++)s+=Math.log(i);return s}
function comb(n,k){return Math.exp(lgam(n)-lgam(k)-lgam(n-k))}
function mcnemar(b,c){const n=b+c;if(!n)return 1;let s=0;for(let i=0;i<=Math.min(b,c);i++)s+=comb(n,i)*Math.pow(.5,n);return Math.min(1,2*s)}
function wilson(k,n,z=1.96){if(!n)return[NaN,NaN];const p=k/n,d=1+z*z/n,c=(p+z*z/(2*n))/d,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return[Math.max(0,c-h),Math.min(1,c+h)]}
function newcombe(as,an,bs,bn){const[l1,u1]=wilson(as,an),[l2,u2]=wilson(bs,bn),p1=as/an,p2=bs/bn;return[p1-p2-Math.sqrt((p1-l1)**2+(u2-p2)**2),p1-p2+Math.sqrt((u1-p1)**2+(p2-l2)**2)]}
async function loadBoard(){
  if(BOARD)return;BOARD=await (await fetch('board.json')).json();
  if(!EPS)EPS=await (await fetch('episodes.json')).json();
  const tasks=[...new Set(BOARD.runs.flatMap(r=>Object.values(r.cells).map(c=>c.task)))];
  $('#taskf').innerHTML=tasks.map(t=>`<option ${t==='valve_turn'?'selected':''}>${t}</option>`).join('');
  $('#onlystd').onchange=()=>{renderTable();fillCmp()};$('#taskf').onchange=()=>{renderTable();fillCmp()};
  renderTable();fillCmp(true);
}
function runsShown(){const std=$('#onlystd').checked,task=$('#taskf').value;return BOARD.runs.filter(r=>(!std||r.standard)&&Object.values(r.cells).some(c=>c.task===task))}
function ciSvg(c){const W=150,x=v=>4+v*(W-8);const[l,u]=c.ci;const p=c.ok/c.n;
  return `<svg class="ci" viewBox="0 0 ${W} 18"><line x1="${x(0)}" x2="${x(1)}" y1="9" y2="9" stroke="#2c2c2a"/><line x1="${x(.5)}" x2="${x(.5)}" y1="5" y2="13" stroke="#383835"/>
   <line x1="${x(l)}" x2="${x(u)}" y1="9" y2="9" stroke="var(--series-1)" stroke-width="2" stroke-linecap="round"/><circle cx="${x(p)}" cy="9" r="4.5" fill="var(--series-1)" stroke="#1a1a19" stroke-width="2"/></svg>`}
function renderTable(){
  const task=$('#taskf').value,runs=runsShown();
  $('#boardhint').textContent=`${runs.length} 个实验（共 ${BOARD.runs.length} 个不同的结果文件，相同内容的副本已合并；数据生成于 ${BOARD.built}）。区间是 Wilson 95%；中线 = 50%。误报 = 机器人说成功、孪生真值说失败。`;
  let h=`<thead><tr><th>实验 / 版本</th><th>路径</th><th class="num">成功</th><th>成功率与 95% 区间</th><th class="num">误报</th><th class="num">平均真值</th><th class="num">尝试</th><th class="num">指令</th><th class="num">仿真 s</th><th class="num">墙钟 s</th><th class="num">LLM</th><th class="num">想象次数</th><th>失败原因</th></tr></thead><tbody>`;
  for(const r of runs){const cells=Object.values(r.cells).filter(c=>c.task===task);
    cells.forEach((c,i)=>{h+=`<tr class="${i?'':'run'}">${i?'':`<td rowspan="${cells.length}"><div class="rname">${esc(r.name)}</div><div class="rid">${esc(r.id)} · 种子 ${r.seeds[0]}–${r.seeds[1]}${r.hard?` · L${r.hard}`:''}${r.host?` · ${esc(r.host)}`:''}${r.aliases.length?` · ${r.aliases.length} 个副本`:''}</div></td>`}
      <td>${c.path}</td><td class="num">${c.ok}/${c.n}</td><td title="${pct(c.ok/c.n)} [${pct(c.ci[0])}, ${pct(c.ci[1])}]">${ciSvg(c)}<span class="rid">${pct(c.ok/c.n)} [${pct(c.ci[0])}–${pct(c.ci[1])}]</span></td>
      <td class="num">${c.false_claims}</td><td class="num">${c.deg!=null?fmt(c.deg)+tmj(task).u:'–'}</td><td class="num">${fmt(c.attempts,2)}</td><td class="num">${fmt(c.cmds,0)}</td><td class="num">${fmt(c.sim_s,0)}</td><td class="num">${fmt(c.wall_s,0)}</td><td class="num">${c.llm_calls}</td><td class="num">${fmt(c.wm_rollouts,1)}</td>
      <td><div class="fails">${Object.entries(c.failures).map(([k,v])=>`<span class="chip" title="${esc(k)}">${esc(fname(k))} ${v}</span>`).join('')}</div></td></tr>`;});
  }
  $('#tbl').innerHTML=h+'</tbody>';
  $('#cards').innerHTML=runs.map(r=>{const cells=Object.values(r.cells).filter(c=>c.task===task);
    return `<div class="rcard"><div class="rname">${esc(r.name)}</div><div class="rid">${esc(r.id)} · 种子 ${r.seeds[0]}–${r.seeds[1]}（${r.seeds[2]} 个）${r.hard?` · L${r.hard}`:''}${r.host?` · ${esc(r.host)}`:''}</div>
     ${cells.map(c=>`<div class="pcell"><div class="ph"><span class="pp">${c.path}</span><b>${c.ok}/${c.n}</b><span>${pct(c.ok/c.n)} [${pct(c.ci[0])}–${pct(c.ci[1])}]</span><span class="${c.false_claims?'fcw':''}">误报 ${c.false_claims}</span></div>${ciSvg(c)}
       <div class="pm">${tmj(task).lab} ${c.deg!=null?fmt(c.deg)+tmj(task).u:'–'} · 尝试 ${fmt(c.attempts,2)} · 指令 ${fmt(c.cmds,0)} · 仿真 ${fmt(c.sim_s,0)} s · 墙钟 ${fmt(c.wall_s,0)} s · LLM ${c.llm_calls} · 想象 ${fmt(c.wm_rollouts,1)}</div>
       <div class="fails">${Object.entries(c.failures).map(([k,v])=>`<span class="chip">${esc(fname(k))} ${v}</span>`).join('')}</div></div>`).join('')}</div>`}).join('');
}
function fillCmp(first){
  const task=$('#taskf').value,runs=runsShown();
  const opt=sel=>runs.map(r=>`<option value="${esc(r.id)}" ${r.id===sel?'selected':''}>${esc(r.name)} — ${esc(r.id)}</option>`).join('');
  const a0=first?(task==='valve_turn'?'base/evalsuite/out/v2std-base':(runs[0]||{}).id):$('#ca').value,b0=first?(task==='valve_turn'?'integ4/evalsuite/out/v2std-integ4':(runs[0]||{}).id):$('#cb').value;
  $('#ca').innerHTML=opt(a0);$('#cb').innerHTML=opt(b0);
  $('#ca').onchange=$('#cb').onchange=()=>fillPaths();fillPaths(first);
}
function fillPaths(first){
  const task=$('#taskf').value,A=BOARD.runs.find(r=>r.id===$('#ca').value),B=BOARD.runs.find(r=>r.id===$('#cb').value);
  if(!A||!B){$('#cmpout').innerHTML='';return}
  const ps=Object.values(A.cells).filter(c=>c.task===task&&B.cells[`${task}|${c.path}`]).map(c=>c.path);
  const keep=first?'retry':$('#cp').value;
  $('#cp').innerHTML=ps.map(p=>`<option ${p===keep?'selected':''}>${p}</option>`).join('');$('#cp').onchange=renderCmp;renderCmp();
}
function renderCmp(){
  const task=$('#taskf').value,p=$('#cp').value,A=BOARD.runs.find(r=>r.id===$('#ca').value),B=BOARD.runs.find(r=>r.id===$('#cb').value);
  if(!p){$('#cmpout').innerHTML='<p class="hint">这两个实验在这个任务上没有共同的路径。</p>';return}
  const a=A.cells[`${task}|${p}`],b=B.cells[`${task}|${p}`];const common=Object.keys(a.seeds).filter(s=>b.seeds[s]).sort((x,y)=>x-y);
  let bo=0,co=0,both=0,none=0;common.forEach(s=>{const x=a.seeds[s][0],y=b.seeds[s][0];if(x&&y)both++;else if(x)bo++;else if(y)co++;else none++;});
  const pv=mcnemar(bo,co),[l,u]=newcombe(b.ok,b.n,a.ok,a.n);
  const hasEp=(s)=>EPS&&EPS.find(e=>e.path===p&&e.seed==s);
  const cell=s=>{const x=a.seeds[s],y=b.seeds[s],k=x[0]&&y[0]?'both':x[0]?'a':y[0]?'b':'none',fc=(x[1]&&!x[0])||(y[1]&&!y[0]);const ep=hasEp(s);
    const tt=`种子 ${s}\nA：${x[0]?'成功':'失败'} ${fmt(x[2])}° ${x[3]?fname(x[3]):''}\nB：${y[0]?'成功':'失败'} ${fmt(y[2])}° ${y[3]?fname(y[3]):''}${ep?'\n（有回放，点开）':''}`;
    return `<div class="sd ${k} ${fc?'fc':''}" title="${esc(tt)}">${ep?`<a href="#replay/${ep.id}">${s%1000}▶</a>`:s%1000}</div>`};
  $('#cmpout').innerHTML=`<div class="cmpstats">
    <div class="stat"><div class="l">A 成功</div><div class="v">${a.ok}/${a.n}</div><div class="s">${pct(a.ok/a.n)} · 误报 ${a.false_claims}</div></div>
    <div class="stat"><div class="l">B 成功</div><div class="v">${b.ok}/${b.n}</div><div class="s">${pct(b.ok/b.n)} · 误报 ${b.false_claims}</div></div>
    <div class="stat"><div class="l">B − A（Newcombe 95%）</div><div class="v">${(b.ok/b.n-a.ok/a.n>=0?'+':'')+Math.round((b.ok/b.n-a.ok/a.n)*100)} 点</div><div class="s">[${Math.round(l*100)}, ${Math.round(u*100)}]</div></div>
    <div class="stat"><div class="l">配对 McNemar 精确 p（${common.length} 个共同种子）</div><div class="v">${pv<0.001?'<0.001':fmt(pv,3)}</div><div class="s">只 A 成 ${bo} · 只 B 成 ${co} · 都成 ${both} · 都败 ${none}</div></div>
    <div class="stat"><div class="l">平均尝试 / 墙钟 s</div><div class="v" style="font-size:15px">A ${fmt(a.attempts,2)} / ${fmt(a.wall_s,0)}</div><div class="s">B ${fmt(b.attempts,2)} / ${fmt(b.wall_s,0)}</div></div></div>
    <div class="legend"><span class="sd both" style="width:28px">&nbsp;</span>都成功<span class="sd a" style="width:28px">&nbsp;</span>只 A 成功<span class="sd b" style="width:28px">&nbsp;</span>只 B 成功<span class="sd none" style="width:28px">&nbsp;</span>都失败<span class="sd none fc" style="width:28px">&nbsp;</span>黄框 = 有误报 · 数字 = 种子 − 1000（悬停看细节）</div>
    <div class="seedgrid">${common.map(cell).join('')}</div>`;
}
// ------------------------------------------------------------------------------------------------ play (在线运行)
const PL={id:null,timer:null,listTimer:null,n:0,ev:[],job:null,servo:false,init:false,jobs:[]};
async function api(path,opt){const r=await fetch(path,Object.assign({cache:'no-store'},opt||{}));const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||('HTTP '+r.status));return j;}
function stopPlay(){clearTimeout(PL.timer);clearTimeout(PL.listTimer);PL.timer=PL.listTimer=null;}
const STATUS={queued:'排队中',running:'进行中',done:'完成',error:'出错',cancelled:'已取消'};
const cfgLabel=c=>`${c.task!=='valve_turn'?c.task+' · ':''}${c.path} · 种子 ${c.seed} · L${c.level}${c.turn==='off'?' · 转角估计关':''}${c.critic==='off'?' · 打分器关':c.critic==='on'?' · 打分器强开':''}`;
// the standard-eval run that holds the same configuration (same machine, same code => should be bit-identical)
const RID={base:'base/evalsuite/out/v2std-base',integ4:'integ4/evalsuite/out/v2std-integ4',gen:'taskgen/evalsuite/out/gen_c1'};
function stdRuns(c){
  if(+c.level!==0.6)return[];
  if(c.task!=='valve_turn')return [RID.gen];
  const T=c.turn!=='off',C=c.critic!=='off',Cd=c.critic==='default';
  if(T&&Cd)return [RID.integ4];                     // twin-v2 defaults
  if(!T&&c.critic==='off')return [RID.base,...(c.path==='retry'?['critic2/critic2_results/rep-retry-off']:[])];
  if(T&&c.critic==='off')return c.path==='wm'?['turn2/turn2_results/suite/v2std-stu-wm']:['turn2/turn2_results/suite/v2std-stu'];
  if(!T&&c.critic==='on')return c.path==='wm'?['critic2/critic2_results/v2std-critic-k3']:c.path==='retry'?['critic2/critic2_results/v2std-critic-retry','critic2/critic2_results/rep-retry-on']:[];
  return [];
}
function stdRecord(c){
  if(!BOARD)return null;
  for(const id of stdRuns(c)){const r=BOARD.runs.find(x=>x.id===id);const cell=r&&r.cells[`${c.task}|${c.path}`];const s=cell&&cell.seeds[String(c.seed)];
    if(s)return{run:r,ok:!!s[0],claim:!!s[1],deg:s[2],failure:s[3]};}
  return null;
}
const recTxt=(s,c)=>`${degTxt(c.task,s.deg)} ${s.ok?'成功':'失败'}${s.claim&&!s.ok?'（误报）':s.failure?'（'+fname(s.failure)+'）':''}`;
function formCfg(){return{task:$('#f-task').value,seed:+$('#f-seed').value,path:$('#f-path').value,level:+$('#f-level').value,turn:$('#f-turn').value,critic:$('#f-critic').value};}
function fixForm(){const gen=$('#f-task').value!=='valve_turn',p=$('#f-path');
  [...p.options].forEach(o=>{o.hidden=o.disabled=gen&&o.value==='wm'});if(gen&&p.value==='wm')p.value='retry';
  document.querySelectorAll('.f-valve').forEach(e=>e.hidden=gen);document.querySelectorAll('.f-gen').forEach(e=>e.hidden=!gen);}
function showStd(){fixForm();const c=formCfg(),s=stdRecord(c);
  $('#f-std').innerHTML=s?`标准评测里有这一局（${esc(s.run.name)}）：<b>${recTxt(s,c)}</b>。同机同代码，跑出来应该一模一样。`:
    (+c.level===0.6&&c.seed>=1000?'标准评测里没有这个组合的记录。':'不是 v2 标准条件（L0.6 + 留出种子 ≥1000），没有可对照的记录。');}
async function openPlay(id){
  if(!PL.init){PL.init=true;
    ['#f-task','#f-seed','#f-path','#f-level','#f-turn','#f-critic'].forEach(s=>$(s).addEventListener('input',showStd));
    $('#pl-servo').onchange=e=>{PL.servo=e.target.checked;renderLive(true)};
    $('#f-go').onclick=async()=>{$('#f-go').disabled=true;$('#f-msg').textContent='提交中…';
      try{const r=await api('api/play',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(formCfg())});
        $('#f-msg').textContent=`已加入：#${r.job.n}`;location.hash='#play/'+r.job.id;}
      catch(e){$('#f-msg').textContent='没开成：'+e.message}
      finally{$('#f-go').disabled=false}};
    try{if(!BOARD)BOARD=await (await fetch('board.json')).json();}catch(e){}
  }
  showStd();
  await refreshJobs();
  if(!id){const r=PL.jobs.find(j=>j.status==='running')||PL.jobs[0];id=r&&r.id;}
  if(id&&id!==PL.id){PL.id=id;PL.n=0;PL.ev=[];PL.job=null;$('#pl-tl').innerHTML='';$('#pl-live').src='data:,';$('#pl-wrist').src='data:,';$('#pl-live-t').textContent=$('#pl-wrist-t').textContent='';}
  renderJobList();clearTimeout(PL.timer);if(PL.id)pollJob();
}
async function refreshJobs(){
  clearTimeout(PL.listTimer);
  try{PL.jobs=(await api('api/play')).jobs;renderJobList();}catch(e){$('#joblist').innerHTML=`<li class="hint">读不到队列：${esc(e.message)}（这个页面需要 the compute host 上的 play 服务）</li>`;}
  if(!$('#play').hidden)PL.listTimer=setTimeout(refreshJobs,4000);
}
function renderJobList(){
  const q=PL.jobs.filter(j=>j.status==='queued').reverse();
  $('#joblist').innerHTML=PL.jobs.length?PL.jobs.map(j=>{const r=j.result;const pos=q.findIndex(x=>x.id===j.id);
    return `<li class="${j.id===PL.id?'on':''}" data-id="${j.id}"><div><b>#${j.n}</b> ${esc(cfgLabel(j.cfg))}</div>
      <div class="js"><span class="st ${j.status}">${STATUS[j.status]}${j.status==='queued'?` · 前面 ${pos} 局`:j.status==='running'?' · '+esc(j.stage):''}</span>
      ${r?`<span class="badge ${r.ok?'good':'bad'}">${fmt(r.deg)}${tmj(j.cfg.task).u}</span>${r.claim&&!r.ok?'<span class="badge warn">误报</span>':''}`:''}</div></li>`}).join(''):'<li class="hint">还没有开过局。</li>';
  document.querySelectorAll('#joblist li[data-id]').forEach(li=>li.onclick=()=>{location.hash='#play/'+li.dataset.id});
}
async function pollJob(){
  const id=PL.id;let r;
  try{r=await api(`api/play/${id}?from=${PL.n}`);}catch(e){$('#pl-head').innerHTML=`<p class="hint">${esc(e.message)}</p>`;return;}
  if(id!==PL.id)return;
  if(!PL.job){const c=r.job.cfg;$('#f-seed').value=c.seed;fixForm();$('#f-path').value=c.path;$('#f-level').value=String(c.level);$('#f-task').value=c.task||'valve_turn';$('#f-turn').value=c.turn==='student'?'default':c.turn;$('#f-critic').value=c.critic;showStd();}
  PL.job=r.job;if(r.events.length){PL.ev.push(...r.events);PL.n=r.n;renderLive(false,r.events);}
  if(r.live&&$('#pl-live').dataset.src!==r.live.src){$('#pl-live').dataset.src=r.live.src;$('#pl-live').src=r.live.src;$('#pl-live-t').textContent=` · 仿真 ${fmt(r.live.t)} s`;PL.simt=r.live.t;}
  const w=r.imgs&&r.imgs.wrist;if(w&&$('#pl-wrist').dataset.src!==w.src){$('#pl-wrist').dataset.src=w.src;$('#pl-wrist').src=w.src;$('#pl-wrist-t').textContent=` · ${fmt(w.t)} s`;}
  renderHead(r.now);
  const live=['queued','running'].includes(r.job.status);
  if(live&&!$('#play').hidden)PL.timer=setTimeout(pollJob,1500);
  else if(!live)refreshJobs();
}
function renderHead(now){
  const j=PL.job,c=j.cfg,r=j.result,s=stdRecord(c);
  const el=j.started?((j.ended||now)-j.started):0;
  let h=`<h1>#${j.n}　${esc(cfgLabel(c))}</h1><div class="plstat"><span class="st ${j.status}">${STATUS[j.status]}</span>`;
  if(j.status==='running')h+=` <span>${esc(j.stage)}</span>${PL.simt!=null?` · 仿真 ${fmt(PL.simt,0)} s`:''} · 墙钟 ${fmt(el,0)} s`;
  if(j.status==='queued')h+=` <span>前面还有 ${PL.jobs.filter(x=>x.status==='queued'&&x.n<j.n).length+PL.jobs.filter(x=>x.status==='running').length} 局</span>`;
  if(['queued','running'].includes(j.status))h+=` <button class="btn sm" id="pl-cancel">取消</button>`;
  h+='</div>';
  if(r){const fc=r.claim&&!r.ok;
    h+=`<div class="plres"><span class="badge ${r.ok?'good':'bad'}">${degTxt(c.task,r.deg)} ${r.ok?'成功':'失败'}</span><span class="badge ${fc?'warn':r.claim?'good':'bad'}">机器人自称${r.claim?'成功':'失败'}${fc?' → 误报':''}</span>
      <span class="badge">${r.n_attempts} 次尝试</span><span class="badge">${r.cmds} 条指令</span><span class="badge">仿真 ${fmt(r.sim_s,0)} s</span><span class="badge">墙钟 ${fmt(r.wall_s,0)} s</span>${r.wm_rollouts?`<span class="badge">想象 ${r.wm_rollouts} 次</span>`:''}
      ${j.status==='done'?` <a class="btn sm primary" href="#replay/${j.id}">看回放 ▶</a>`:''}</div>`;
    if(s)h+=`<div class="hint">标准评测记录（${esc(s.run.name)}）：${recTxt(s,c)} → 本局 ${fmt(r.deg)}${tmj(c.task).u}：<b class="${Math.abs(s.deg-r.deg)<0.05&&s.ok===r.ok?'same':'diff'}">${Math.abs(s.deg-r.deg)<0.05&&s.ok===r.ok?'一致':'不一致'}</b></div>`;}
  else if(s)h+=`<div class="hint">标准评测里这一局的记录：${recTxt(s,c)}（跑完会对照）</div>`;
  if(j.error)h+=`<div class="hint err">${esc(j.error)}</div>`;
  if(j.env)h+=`<details><summary>开关与 job</summary><div class="mono">${esc(Object.entries(j.env).map(([k,v])=>k+'='+v).join(' '))}<br>${esc(JSON.stringify(j.job))}</div></details>`;
  $('#pl-head').innerHTML=h;
  const b=$('#pl-cancel');if(b)b.onclick=async()=>{if(!confirm('取消这一局？'))return;try{await api(`api/play/${j.id}/cancel`,{method:'POST'});}catch(e){}refreshJobs();pollJob();};
}
function liveLi(e){
  if(e.type==='servo'&&!PL.servo&&!e.rejected)return '';
  return (e.type==='execute'?`<li class="attsep"><span class="t">${fmt(e.t)}</span><span>第 ${e.att} 次尝试</span></li>`:'')+
    `<li class="past"><span class="t">${fmt(e.t)} s</span><div><div class="ti"><span class="ic">${ICON[e.type]||'·'}</span>${esc(e.title)}</div>${e.detail?`<div class="de">${esc(e.detail)}</div>`:''}${itemsHtml(e)}</div></li>`;
}
function renderLive(all,fresh){
  const tl=$('#pl-tl'),atEnd=tl.scrollTop+tl.clientHeight>=tl.scrollHeight-40;
  if(all)tl.innerHTML=PL.ev.map(liveLi).join('');else tl.insertAdjacentHTML('beforeend',fresh.map(liveLi).join(''));
  if(!PL.ev.length)tl.innerHTML='<li><span></span><div class="de">等第一条决策…（开局要先加载场景、巡视，约 20 s 仿真）</div></li>';
  if(atEnd||all)tl.scrollTop=tl.scrollHeight;
}
route();
