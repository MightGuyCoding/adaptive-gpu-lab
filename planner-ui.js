// Calibration evidence shown beside builds: the weakest class among the cards in the build.
const evidenceRank={measured:0,sparse:1,alias:2,uncalibrated:3}
const evidenceLabel={measured:'measured',sparse:'sparse data',alias:'alias fit',uncalibrated:'uncalibrated'}
const evidenceNote={measured:'5 or more training measurements',sparse:'1 to 4 training measurements',alias:'inherits a sibling GPU fit',uncalibrated:'no benchmark fit; planner 55% default'}
function profileEvidence(id){return (data.profiles[id]&&data.profiles[id].cal_class)||'uncalibrated'}
function buildEvidence(cards){return cards.reduce((worst,k)=>evidenceRank[profileEvidence(k)]>evidenceRank[worst]?profileEvidence(k):worst,'measured')}
function evidenceTag(cls){return '<span class="ev ev-'+cls+'" title="'+evidenceNote[cls]+'">'+evidenceLabel[cls]+'</span>'}
// Software / platform caveats for a build: not part of the fitted speed model, but can reject a build before tok/s matters.
function buildAdvisories(cards,o,w,b){
  const out=[]
  const uniq=[...new Set(cards)]
  const ps=uniq.map(k=>({k,...data.profiles[k]}))
  if(uniq.length>1)out.push('Mixed GPU rates are experimental. The measured default split and the proposed layer placement can differ. Check the calibration report before comparing systems.')
  const old=ps.filter(p=>['Pascal','Volta'].includes(p.architecture))
  if(old.length)out.push('CUDA 12.4/12.9 build required for '+old.map(p=>p.k).join(', ')+' (Pascal/Volta sm_60/61/70 were dropped in CUDA 13).')
  const arc=ps.filter(p=>p.backend==='SYCL')
  if(arc.length)out.push('Intel Arc SYCL ('+arc.map(p=>p.k).join(', ')+') needs the oneAPI/Level Zero runtime; SYCL and Vulkan differ by up to about 50% on the same card.')
  const vega=ps.filter(p=>p.architecture==='Vega 20')
  if(vega.length)out.push('Vega 20 ('+vega.map(p=>p.k).join(', ')+') uses the Legacy ROCm label; driver support is version-dependent and its fit rests on one MI50-32 row plus an alias.')
  if(ps.some(p=>p.id==='MI210'))out.push('MI210 needs a ROCm/HIP stack on CDNA2; realistic mode blocks mixing it with other backends.')
  if(ps.some(p=>p.architecture==='Blackwell')&&ps.some(p=>['Ada','Ampere','Turing','Pascal','Volta'].includes(p.architecture)))
    out.push('Blackwell plus older CUDA cards: use a CUDA 12.8+ build; realistic mode blocks Blackwell with Pascal/Volta.')
  if(o.policy==='experimental'&&new Set(cards.map(k=>data.profiles[k].backend)).size>1)
    out.push('Mixed backends in experimental mode: cross-vendor link and staging costs are uncalibrated simulation only.')
  if(cards.some(k=>data.profiles[k].vram_gb<=8)&&o.context>=8192)
    out.push('8 GB or smaller cards at '+o.context+' context: KV cache plus reserve may not fit long prompts; the training reserve is an estimate, not an OOM guarantee.')
  if(w.reserve>defaults.reserve)out.push('Reserve '+w.reserve+' GB per GPU exceeds the training reserve; it only changes capacity, not measured speed.')
  if(b&&b.cpuLayers>0)out.push(b.cpuLayers+' layer(s) run on CPU RAM; CPU bandwidth (35 GB/s) and prefill (0.5 TFLOPS) are assumptions, not calibrated measurements.')
  return out
}
function openBench(){
  $('planner').hidden=true
  $('bench').hidden=false
  window.scrollTo(0,0)
}
function openPlanner(){
  $('bench').hidden=true
  $('planner').hidden=false
  window.scrollTo(0,0)
  if(!$('outcome').innerHTML)$('scenario').requestSubmit()
}
if(typeof window!=='undefined'){
  const form=$('scenario'), fields=form.elements
  function pair(...rows){
    return '<div class="fields">'+rows.map(([name,title,min,max])=>'<label>'+title+'<input required type="number" step="'+(['target','kwh','link','hours','reserve'].includes(name)?'any':'1')+'" name="'+name+'" min="'+min+'" max="'+max+'" value="'+defaults[name]+'"></label>').join('')+'</div>'
  }
  $('inputs').innerHTML=pair(['budget','Budget cap USD',0,999999],['platform','Platform USD',0,999999],
    ['frontier','Explore value ladder up to USD',100,8000],['prompt','Prompt tokens',1,131072],
    ['batch','Concurrent sequences (batch)',1,16],['slots','GPU slots',1,4],['ram','System RAM · GB',6,2048],
    ['target','Target tok/s',0.0001,100000],['link','Link GB/s',0.1,256])
  $('advanced').innerHTML=pair(['eff','GPU bandwidth %',1,100],['cpuBW','CPU GB/s',1,1000],['reserve','Reserve per GPU · GB',0,16],
    ['baseW','Base watts',0,5000],['watts','Watts per card',0,2000],['hours','Hours per day',0,24],['kwh','USD per kWh',0,10])
  function sync(){
    const media=!!models[fields.model.value].passes
    $('language').style.display=media?'none':'grid'
    fields.target.parentElement.firstChild.nodeValue=media?'Target jobs/s':'Target tok/s'
  }
  fields.model.onchange=()=>{sync();fields.target.value=models[fields.model.value].passes?0.01:5}
  form.onreset=()=>setTimeout(sync,0)
  let history=[],last,seq=0,task
  try{history=JSON.parse(localStorage.gpuTrials||'[]').filter(h=>h.o&&models[h.o.model]&&Array.isArray(h.cards)&&h.cards.every(k=>Object.hasOwn(data.profiles,k)))}catch{}
  const safe=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
  const table=(cols,rows)=>'<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
  function showPast(){
    $('past').innerHTML=table(['Workload','Budget','Winner','Rate'],history.slice(0,8).map((h,i)=>[
      '<button class="text" data-trial="'+i+'">'+safe(models[h.o.model].name)+'</button>',usd(+h.o.budget),safe(h.cards.join(' + ')||'No fit'),(+h.rate).toFixed(3)]))
    try{localStorage.gpuTrials=JSON.stringify(history)}catch{}
  }
  $('past').onclick=e=>{
    const h=history[e.target.dataset.trial]
    if(!h)return
    for(const k of Object.keys(defaults)){
      if(k==='offload')fields[k].checked=h.o[k]??defaults[k]
      else fields[k].value=h.o[k]??defaults[k]
    }
    sync();form.requestSubmit()
  }
  $('forget').onclick=()=>{history=[];showPast()}
  showPast()
  function selectBuild(i){
    const {o,w,r,snapshot}=last,b=r.leaders[i],lab=workstation(o,data.profiles,snapshot)
    const colors2=[...colors,'#677585']
    const names=['Adaptive','Proportional','Equal']
    const runs=['adaptive','capacity','equal'].map(s=>lab.evaluate(b.cards,s))
    const delta=runs[1]?100*(1-b.time/runs[1].time):0
    $('placement').innerHTML='<p class="muted">'+b.cards.join(' + ')+' · '+usd(b.cost)+' including platform</p><div class="strip">'+b.parts.map((p,j)=>'<i style="background:'+colors2[j]+';width:'+100*p.n/w.layers+'%"></i>').join('')+'</div>'+
      b.parts.map((p,j)=>'<div class="row"><span><i class="dot" style="--c:'+colors2[j]+'"></i>'+p.id+' · '+p.n+' layers'+(p.id==='CPU'?'':evidenceTag(profileEvidence(p.id)))+'</span><b>'+(p.n*w.per+(p.id==='CPU'?0:w.reserve)).toFixed(2)+' GB</b></div>').join('')+
      '<p class="notice">'+b.power+' W assumed · $'+b.monthly.toFixed(2)+'/month · '+b.linkMs.toFixed(3)+' ms in transfers per '+(w.passes===1?'token':'job')+
        (w.passes===1&&b.ppRate?' · prompt processing '+b.ppRate.toFixed(0)+' tok/s → '+b.ttftMs.toFixed(0)+' ms to first token at '+o.prompt+' prompt tokens':'')+'</p>'+
      table(['Strategy','Layers in card order + CPU','Time (ms)'],runs.map((x,j)=>[names[j],x?b.cards.map((k,t)=>x.parts.find(p=>p.index===t)?.n||0).join(' / ')+' + '+x.cpuLayers:'No fit',x?x.time.toFixed(2):'—']))+
      '<p class="note">'+(Math.abs(delta)<0.005?'Adaptive and proportional timings match.':'Adaptive time is '+Math.abs(delta).toFixed(2)+'% '+(delta>=0?'lower':'higher')+' than proportional.')+' The proportional split uses available layer capacity.</p>'+
      (()=>{const adv=buildAdvisories(b.cards,o,w,b);return adv.length?'<p class="note"><b>Compatibility notes:</b> '+adv.map(safe).join(' ')+'</p>':''})()
    for(const el of $('systems').querySelectorAll('button'))el.classList.toggle('selected',+el.dataset.pick===i)
  }
  $('systems').onclick=e=>{if(e.target.dataset.pick!==undefined)selectBuild(+e.target.dataset.pick)}
  const workerURL=URL.createObjectURL(new Blob([$('engine').textContent,$('planCode').textContent,
    ';onmessage=({data:x})=>{const lab=workstation(x.o,x.profiles,x.prices);const r=lab.search(x.seeds);r.curve=x.o.frontier>0?lab.curve(x.o.frontier):null;postMessage(r)}'],{type:'text/javascript'}))
  function run(){
    task?.terminate()
    const id=++seq,o={}
    for(const k in defaults)o[k]=k==='offload'?fields[k].checked:typeof defaults[k]==='number'?+fields[k].value:fields[k].value
    const w=workload(o),snapshot={...prices},unit=w.passes===1?'tok/s':'jobs/s'
    $('outcome').textContent='Testing affordable systems…'
    $('systems').innerHTML=$('placement').innerHTML=$('ladder').innerHTML=''
    $('export').disabled=true
    task=new Worker(workerURL)
    task.onerror=()=>{$('outcome').textContent='Simulation failed. Check browser worker support.'}
    task.onmessage=({data:r})=>{
      if(id!==seq)return
      task.terminate()
      last={o,w,r,snapshot}
      const b=r.leaders[0]
      const label=w.name+(w.passes===1?' · '+['Q4_K_M','Q5_K_M','Q8_0'][o.quant]+' · '+o.context+' tokens':'')
      $('outcome').innerHTML='<div class="cap">'+label+' · '+o.policy+'</div><h2 style="margin-top:8px">'+(b?(b.rate>=o.target?'Target met in simulation':'Below target')+' · '+b.cards.join(' + ')+' '+evidenceTag(buildEvidence(b.cards)):'No system fits')+'</h2>'+
        '<div class="stats">'+[['Best '+unit,b?b.rate.toFixed(3):'—'],['System cost',b?usd(b.cost):'—'],['Weights',w.weights+' GB'],['KV cache',w.cache.toFixed(2)+' GB']].map(([t,v])=>'<div class="stat"><small>'+t+'</small><b>'+v+'</b></div>').join('')+'</div>'+
        '<p class="notice">'+r.fit+' of '+r.tested+' systems fit · '+w.reserve+' GB reserved per GPU · '+r.reused+' past builds retested first. '+(r.first?'First target hit on trial '+r.first+'.':'No build reached '+o.target+' '+unit+' inside the budget.')+'</p><p class="muted">'+(b?'Fastest among the tested configurations under these assumptions.':'Try a higher budget cap, lower quantization or CPU offload.')+
        (b&&w.passes===1&&b.ppRate?' Prompt processing: about '+b.ppRate.toFixed(0)+' tok/s → '+b.ttftMs.toFixed(0)+' ms to first token at '+o.prompt+' prompt tokens.':'')+'</p>'
      if(b)$('outcome').innerHTML+='<pre style="white-space:pre-wrap;overflow-wrap:anywhere;margin:12px 0">'+safe(llamaCommand(b,o))+'</pre>'
      if(r.curve){
        const hit=r.curve.targetHit
        $('outcome').innerHTML+='<p class="notice"><b>Cheapest to reach '+o.target+' '+unit+':</b> '+(hit?hit.cards.join(' + ')+' at '+usd(hit.cost)+' → '+hit.rate.toFixed(2)+' '+unit+(hit.cost>o.budget?' (above the '+usd(o.budget)+' budget)':''):'none within '+usd(r.curve.limit))+'</p>'
        $('ladder').innerHTML=table(['Value ladder · cheapest build for each ≥5% gain','Evidence','USD','$ per '+unit,unit,'CPU layers'],
          r.curve.ladder.map(x=>[x.cards.join(' + '),evidenceTag(buildEvidence(x.cards)),usd(x.cost),usd(x.cost/x.rate),x.rate.toFixed(2),x.cpuLayers]))
      }
      if(b){
        $('systems').innerHTML=table(['Build · select to inspect','Evidence','USD','CPU layers',unit],r.leaders.map((x,i)=>['<button data-pick="'+i+'">'+x.cards.join(' + ')+'</button>',evidenceTag(buildEvidence(x.cards)),usd(x.cost),x.cpuLayers,x.rate.toFixed(3)]))
        selectBuild(0)
        $('export').disabled=false
      }
      history.unshift({o,cards:b?.cards||[],rate:b?.rate||0})
      history=history.slice(0,40)
      showPast()
    }
    task.postMessage({o,prices:snapshot,profiles:data.profiles,seeds:history.filter(h=>h.o.model===o.model).map(h=>h.cards)})
  }
  form.onsubmit=e=>{e.preventDefault();run()}
  $('export').onclick=()=>{
    const {o,r}=last
    const csv=['cards,evidence,system_usd,rate_per_s,pp_rate,ttft_ms,cpu_layers,monthly_usd,'+Object.keys(o).join(','),...r.leaders.map(x=>[x.cards.join(' + '),buildEvidence(x.cards),x.cost,x.rate,x.ppRate??'',x.ttftMs??'',x.cpuLayers,x.monthly,...Object.values(o)].join(','))].join('\n')
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='workstations.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
  }
}
