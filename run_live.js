const fs=require('node:fs')
const scripts=[...fs.readFileSync('Layer Search.html','utf8').matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(x=>x[1])
const {profiles}=JSON.parse(scripts[1].match(/const bundle=(.*)/)[1])
const {liveRig,liveFrame,livePolicies}=new Function(scripts[0]+'\n'+fs.readFileSync('live_engine.js','utf8')+
  ';return {liveRig,liveFrame,livePolicies}')()
function trial(rig,scenario,seed=1,seconds=90){
  const session=rig.session(),trace=[]
  for(let t=0;t<seconds;t++)trace.push(session.tick(liveFrame(scenario,t,rig.options.cards.length,seed)))
  return {scenario,seed,seconds,stats:session.summary(),trace}
}
if(require.main===module){
  const rig=liveRig(profiles), runs=[]
  const detail=['scenario,seed,second,policy,load_pct,occupied_gb,limits,layers,decision,layers_moved,bus_gb,copy_setup_s,waiting_s,decision_s,tokens,total']
  function save(run,group,details){
    const {scenario,seed,seconds,stats,trace}=run
    runs.push({group,scenario,seed,seconds,stats})
    if(details)for(const t of trace)for(const k of livePolicies){
      const x=t[k]
      detail.push([scenario,seed,t.second,k,t.frame.map(a=>a[0]).join('/'),t.frame.map(a=>a[1]).join('/'),
        t.caps.join('/'),x.layers.join('/'),x.reason,x.moved,x.gb,x.blocked,x.wait,x.check,x.tokens,x.total].join(','))
    }
  }
  for(const name of ['steady','sustained','bursts','pressure','combined'])save(trial(rig,name),'preset',true)
  for(const link of [3,6,12,24]){
    const lab=link===12?rig:liveRig(profiles,{link})
    for(let seed=1;seed<=50;seed++)save(trial(lab,'random',seed),'link'+link,false)
  }
  for(let seed=101;seed<=200;seed++)save(trial(rig,'variable',seed),'variable',false)
  const mixed=liveRig(profiles,{cards:['3090','RX6800','A770']})
  for(let seed=101;seed<=200;seed++)save(trial(mixed,'variable',seed),'mixed',false)
  const groups={}
  for(const group of ['steady','sustained','bursts','pressure','combined','link3','link6','link12','link24','variable','mixed']){
    const rows=runs.filter(r=>(r.group==='preset'?r.scenario:r.group)===group)
    const rates=Object.fromEntries(livePolicies.map(k=>[k,rows.reduce((sum,r)=>sum+r.stats[k].rate,0)/rows.length]))
    const gain=100*(rates.live/rates.repair-1)
    const wins=rows.filter(r=>r.stats.live.tokens>r.stats.repair.tokens).length
    groups[group]={rates,gain,wins,n:rows.length}
    console.log(group,...Object.values(rates).map(x=>x.toFixed(3)),gain.toFixed(2)+'%',wins+'/'+rows.length)
  }
  fs.writeFileSync('live_results.json',JSON.stringify({options:rig.options,mixedOptions:mixed.options,groups,runs},null,2))
  fs.writeFileSync('live_trace.csv',detail.join('\n')+'\n')
}
module.exports={trial,liveRig,liveFrame,livePolicies,profiles}
