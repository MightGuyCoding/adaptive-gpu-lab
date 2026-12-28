const el = id => document.getElementById(id)
const fmt = (n,d=2) => n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})
const sign = n => (n>0?'+':'')+fmt(n, Math.abs(n)>0 && Math.abs(n)<0.005 ? 4 : 2)+'%'
const relative = (n,b) => b>0 ? (n/b-1)*100 : null
const gain = (n,b) => b>0 ? sign(relative(n,b)) : '—'
const tone = x => x>0?'pos':x<0?'neg':''
const slots = [0,1,2]
const escapeText = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const modes = {hybrid:'Current hybrid',fine_cap1:'1 layer',fine_cap2:'2 layers',fine_cap4:'4 layers',fine_cap8:'8 layers',fine_cap16:'16 layers',fine_adaptive:'Adaptive sizing'}
let replay=null,settings=null,name='',timer=null,dirty=false
function table(headers,rows,selected=-1) {
  return '<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map((row,i)=>'<tr class="'+(i===selected?'active':'')+'">'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
function renderBenchmark(){
  const key=el('scope').value
  const bench=key==='overall'?saved.overall:saved.byRig[key]
  el('bench').innerHTML=table(['Policy','Tokens/s','vs hybrid','Moves','GB / run','Forced','Reversed layers','Over limit'],
    Object.entries(modes).map(([id,label])=>{
      const v=bench[id], g=v.vsHybrid.totalTokenGainPct
      return [label,fmt(v.rate.mean,3),id==='hybrid'?'—':'<b class="'+tone(g)+'">'+sign(g)+'</b>',fmt(v.moves.total,0),
        fmt(v.gb.perRun,1),fmt(v.forced.total,0),fmt(v.layers.reversalLayersTotal,0),fmt(v.capAndOverflow.overflowTotal,0)]
    }),6)
  const rows=[['Forced destination','forcedOverride'],['Move veto','voluntaryVeto'],['Prefetch','prefetch']]
  el('ablation').innerHTML=table(['Switch','Across all pairs','Enabled alone','Matched pairs'],rows.map(([label,field],i)=>{
    const ratio=saved.ablation[field].totalTokenRatioOnOverOff
    const single=bench[['abl_100','abl_010','abl_001'][i]]
    return [label,key==='overall'?sign(100*(ratio-1)):factorEffect(bench,i),sign(single.vsHybrid.totalTokenGainPct),
      fmt(single.n*4,0)]
  }))
}
function factorEffect(bench,bit) {
  let on=0,off=0
  for(const [key,b] of Object.entries(bench)) if(key.startsWith('abl_')) {
    if(key[4+bit]==='1')on+=b.tokens.total
    else off+=b.tokens.total
  }
  return gain(on,off)
}
function renderTotals(){
  const {base:b,candidate:c}=replay
  const stats=[
    ['Throughput change',gain(c.tokens,b.tokens),'vs current hybrid'],
    ['Tokens / second',fmt(c.rate,3),fmt(b.rate,3)+' baseline'],
    ['Data moved',fmt(c.gb,1)+' GB',gain(c.gb,b.gb)+' vs hybrid'],
    ['Forced moves',fmt(c.fallbacks.forced,0),b.fallbacks.forced+' baseline']
  ]
  el('metrics').innerHTML=stats.map(([h,value,hint])=>'<div><span>'+h+'</span><strong>'+value+'</strong><small>'+hint+'</small></div>').join('')
  el('candidateName').textContent=name
  const columns=['Policy','Tokens','Moves','Layers moved','GB','Overlap (s)','Blocked (s)','No fit (s)','Forced']
  el('totals').innerHTML=table(columns,[b,c].map((s,i)=>[i?escapeText(name):'Hybrid',fmt(s.tokens,1),s.movesStarted,s.layersMoved,fmt(s.gb,1),fmt(s.overlapSeconds),fmt(s.blockingSeconds),fmt(s.pauseSeconds),s.fallbacks.forced]),1)
}
function renderChart(){
  const top=Math.max(5,Math.ceil(Math.max(...replay.frames.flatMap(f=>[f.base.tokens,f.candidate.tokens]))/5)*5)
  const x=i=>42+i*690/59,y=v=>167-142*v/top
  const grid=[0,.25,.5,.75,1].map(q=>'<path d="M42 '+y(q*top)+'H732" stroke="#e1e9eb"/><text text-anchor="end" x="34" y="'+(y(q*top)+4)+'">'+Number((q*top).toFixed(2))+'</text>').join('')
  const axis=[1,10,20,30,40,50,60].map(t=>'<text text-anchor="middle" x="'+x(t-1)+'" y="188">'+t+'s</text>').join('')
  const lines=['base','candidate'].map((k,i)=>'<polyline fill="none" stroke="'+(i?'#00836a':'#717eac')+'" stroke-width="'+(i?2.5:3.5)+'" stroke-linejoin="round" points="'+replay.frames.map((f,j)=>x(j)+','+y(f[k].tokens)).join(' ')+'"/>').join('')
  el('chart').innerHTML='<svg role="img" aria-label="Decoded tokens each second, hybrid and challenger" viewBox="0 0 760 196">'+grid+axis+lines+
    '<path id="marker" stroke="#243d49" stroke-dasharray="3 3" stroke-width="1.5"/><text x="42" y="14">tokens / s</text></svg>'
}
function ownership(s){
  return '<div class="ownership">'+s.layers.map((v,i)=>v?'<span class="g'+i+'" style="width:'+100*v/64+'%;--n:'+v+'" title="Slot '+(i+1)+', '+v+' layers">'+(v>3?v:'')+'</span>':'').join('')+'</div>'
}
function describe(s){
  if(s.target)return 'Copying to '+s.target.join(' / ')+' · '+fmt(s.remaining)+' s left'
  if(s.moved)return (s.forced?'Forced':'Moved')+' · '+s.moved+' layers · '+fmt(s.gb,1)+' GB'
  if(s.reason==='paused')return 'Paused for memory'
  if(s.reason==='copying')return 'Copy completed'
  return 'Holding placement'
}
function renderTick(){
  if(!replay)return
  const t=+el('cursor').value,f=replay.frames[t-1]
  el('second').textContent=t+' / 60 s'
  el('marker').setAttribute('d','M'+(42+(t-1)*690/59)+' 22V168')
  el('slots').innerHTML=slots.map(i=>'<div><b><i class="dot g'+i+'"></i>'+escapeText(profiles[settings.cards[i]].name)+'</b><small>'+
    fmt(f.frame[i][0],0)+'% busy · '+fmt(f.frame[i][1],1)+' GB external</small><small>Capacity '+f.caps[i]+' layers</small></div>').join('')
  el('tracks').innerHTML=[f.base,f.candidate].map((s,i)=>'<div class="track"><div class="row spread"><strong>'+
    (i?escapeText(name):'Current hybrid')+' · '+s.layers.join(' / ')+'</strong><span>'+fmt(s.tokens)+' tokens/s · '+fmt(s.total,1)+' total</span></div>'+
    ownership(s)+'<small>'+describe(s)+(s.fallbacks.length?' · Blocking ('+s.fallbacks.map(escapeText).join(', ')+')':'')+
    (s.overlap>0?' · '+fmt(s.overlap)+' s overlapped':'')+'</small></div>').join('')
}
function stop(){
  if(timer!==null)clearInterval(timer)
  timer=null
  el('play').textContent='Play'
}
function seek(n){
  el('cursor').value=Math.max(1,Math.min(60,n))
  renderTick()
}
function step(){
  const t=Number(el('cursor').value)
  seek(t===60?1:t+1)
  if(t===59)stop()
}
function run(){
  stop()
  el('error').hidden=true
  try{
    const next={cards:slots.map(i=>el('gpu'+i).value),mode:el('mode').value,pattern:el('pattern').value,quant:Number(el('quant').value),
      seed:Number(el('seed').value),link:Number(el('link').value),contention:Number(el('contention').value),extraMs:Number(el('extraMs').value)}
    if(!el('seed').value || !el('extraMs').value || !el('seed').checkValidity() || !el('extraMs').checkValidity())
      throw Error('Use a positive whole-number seed and 0–100 extra milliseconds.')
    const result=replayFine(next)
    replay=result
    settings=next
    name=el('mode').selectedOptions[0].textContent
    renderTotals()
    renderChart()
    seek(60)
    el('run').textContent='Run comparison'
    dirty=false
    for(const id of ['play','step','export','cursor'])el(id).disabled=false
  }catch(e){
    el('error').textContent=e.message+(replay?' The previous replay is still shown.':'')
    el('error').hidden=false
  }
}
function preset(cards){
  slots.forEach(i=>{el('gpu'+i).value=cards[i]})
  run()
}
const choices=Object.entries(profiles).sort((a,b)=>a[1].name.localeCompare(b[1].name)).map(([id,d])=>
  '<option value="'+id+'">'+escapeText(d.name.replace(/\s+\d+\s*GB$/i,''))+' · '+d.vram_gb+' GB</option>').join('')
for(const i of slots)el('gpu'+i).innerHTML=choices
el('play').onclick=()=>{
  if(timer!==null){stop();return}
  if(+el('cursor').value===60)seek(1)
  el('play').textContent='Pause'
  timer=setInterval(step,450)
}
el('step').onclick=()=>{stop();step()}
el('cursor').oninput=()=>{stop();renderTick()}
el('chart').onclick=event=>{
  const box=el('chart').getBoundingClientRect()
  stop();seek(Math.round(((event.clientX-box.left)*760/box.width-42)*59/690)+1)
}
el('run').onclick=run
el('defaultRig').onclick=()=>preset(['3090','3060','3060'])
el('mixedRig').onclick=()=>preset(['3090','RX6800','A770'])
el('scope').onchange=renderBenchmark
el('export').onclick=()=>{
  if(!replay||dirty)return
  const url=URL.createObjectURL(new Blob([JSON.stringify({settings,replay},null,2)],{type:'application/json'}))
  const a=document.createElement('a');a.href=url;a.download='migration-'+settings.seed+'-'+settings.mode+'.json';a.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
for(const id of ['mode','pattern','seed','quant','gpu0','gpu1','gpu2','link','contention','extraMs'])el(id).oninput=()=>{
  stop();dirty=true;el('run').textContent='Apply changes';el('export').disabled=true
  el('error').textContent='Settings changed. Run the comparison to update the replay.'
  el('error').hidden=false
}
renderBenchmark()
preset(['3090','3060','3060'])
