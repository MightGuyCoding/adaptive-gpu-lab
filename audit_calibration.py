"""Independent train-only audit of the current bundle. Does not rewrite the lab or database."""
import csv
import json
import subprocess
from pathlib import Path

import calibrate as c

ROOT = Path(__file__).parent
REPLAY = """
const fs=require('fs')
const scripts=[...fs.readFileSync('GPU Lab.html','utf8').matchAll(/<script[^>]*>([^]*?)<\\/script>/g)].map(m=>m[1])
const {workstation,defaults,models}=new Function(scripts[0]+scripts[2]+';return {workstation,defaults,models}')()
const {profiles}=JSON.parse(scripts[1].match(/const data=(.*), \\$=/)[1])
const prices=Object.fromEntries(Object.entries(profiles).map(([k,d])=>[k,d.usd]))
const {extra,records,params,reserve}=JSON.parse(fs.readFileSync(0,'utf8'))
Object.assign(models,extra)
const raw={},trained={}
for(const [k,d] of Object.entries(profiles)){
  raw[k]={...d,cal_r:null,cal_overhead_ms:0}
  const p=params[k]
  trained[k]={...d,cal_r:p.r,cal_overhead_ms:p.overhead_ms}
}
function run(rec,p,headroom,strategy){
  const o={...defaults,model:rec.model_key,quant:0,context:rec.context,policy:'experimental',
           offload:false,reserve:headroom,batch:1,eff:55}
  const saved=models[o.model]
  models[o.model]={...saved,gb:[rec.weights_gb]}
  if(rec.kv_mb!=null)models[o.model].kvMb=rec.kv_mb
  const b=workstation(o,p,prices).evaluate(rec.cards,strategy==='adaptive'?strategy:rec.shares||strategy)
  models[o.model]=saved
  return b?{rate:b.rate,split:b.parts.map(d=>d.id+' x'+d.n).join(' / ')}:null
}
const tests=records.map(r=>({
  baseline:run(r,raw,reserve,'capacity'),
  fitted:run(r,trained,reserve,'capacity'),
  deployed:run(r,profiles,defaults.reserve,'adaptive')
}))
const lab=workstation({...defaults,budget:1000},profiles,prices)
const budget=lab.search()
console.log(JSON.stringify({tests,best:budget.leaders[0],stretch:budget.stretch}))
"""


def audit():
    records, extra = c.build_records()
    profiles = c.load_profiles()
    train = [x for x in records if x['split'] == 'train']
    test = [x for x in records if x['split'] != 'train']
    reserve, tight, _ = c.learn_capacity(train, profiles)
    params = c.fit(c.run_simulator(train, extra, reserve=reserve), train, profiles)
    payload = dict(records=test, extra=extra, reserve=reserve,
                   params={k:c.device_params(params,k) for k in profiles})
    result = json.loads(subprocess.run(['node','-e',REPLAY],cwd=ROOT,input=json.dumps(payload),
                         capture_output=True,text=True,check=True).stdout)
    with (ROOT/'calibration.csv').open(encoding='utf-8-sig') as f:
        reported = {x['id']: x for x in csv.DictReader(f)}
    out = []
    for rec, predictions in zip(test,result['tests'],strict=True):
        row = {k:rec[k] for k in ('id','split','device','model','quant','context','measured')}
        row['reported_overhead'] = reported[rec['id']]['overhead']
        for key, pred in predictions.items():
            row[key] = pred['rate'] if pred else None
            row[key+'_layers'] = pred['split'] if pred else ''
            row[key+'_ape'] = abs(c.percent(pred['rate'], rec['measured'])) if pred else None
        assert bool(row['baseline']) == bool(row['fitted'])
        ref=reported[rec['id']]
        for key,field in [('baseline','baseline'),('fitted','overhead'),('deployed','adaptive')]:
            predicted=row[key]
            assert bool(ref[field]) == (predicted is not None), rec['id']
            if predicted is not None:
                assert abs(predicted-float(ref[field])) < .002, (rec['id'],key,predicted,ref[field])
        assert row['fitted_layers']==ref['replay_layers'] and row['deployed_layers']==ref['adaptive_layers']
        out.append(row)
    with (ROOT/'audit_results.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    lines=['# Calibration review','',f'{len(train)} training rows and {len(test)} evaluation rows. '
           f'Training alone selects {reserve} GB per GPU ({tight["id"]}). '
           'Only feasible cases contribute to timing errors. Failed fits remain visible in the denominator.',
           '', '| Evaluation | Fit / rows | Original median error | Refit median error | Refit P90 |',
           '|---|---:|---:|---:|---:|']
    for key in sorted({x['split'] for x in out}):
        group=[x for x in out if x['split']==key]
        ok=[x for x in group if x['fitted']]
        def stat(col):
            return c.summarize(ok,[x[col] for x in ok])
        a,b=stat('baseline'),stat('fitted')
        def pct(v):
            return f'{v:.2f}%' if v is not None else 'n/a'
        lines.append(f'| {key} | {len(ok)} / {len(group)} | {pct(a.get("mdape_pct"))} | '
                     f'{pct(b.get("mdape_pct"))} | {pct(b.get("p90_ape_pct",b.get("p90_pct")))} |')
    lines+=['','## Placement checks','',
            'The baseline uses 55% bandwidth. The refit uses per-card efficiency and overhead from training only. '
            'Both use capacity-proportional layers as a proxy for default layer splitting. '
            'The deployed column replays the current HTML planner using its own adaptive allocation and default reserve. '
            'All timings are decode tokens/s. Reported layer counts exclude output tensors.',
            '', '| Row | Hardware | Measured | Baseline | Refit | Deployed | Refit placement | Deployed placement |',
            '|---|---|---:|---:|---:|---:|---|---|']
    for x in out:
        if '+' in x['device'] or not x['fitted']:
            nums=' | '.join(f'{x[k]:.2f}' if x[k] else 'No fit' for k in ('measured','baseline','fitted','deployed'))
            lines.append(f"| {x['id']} | {x['device']} | {nums} | {x['fitted_layers']} | {x['deployed_layers']} |")
    lines+=['','## Why the mixed-pair result changes','',
            'The [original test](https://github.com/ggml-org/llama.cpp/issues/27137) measured 7.88 tokens/s on tg128. '
            'The previous lab report froze the 55% baseline placement (5 RTX 3060 layers and 59 Arc A770 layers) '
            'when applying the overhead correction. This gives 9.27 tokens/s, or 17.7% error. The previous planner '
            'reorders the cards by calibrated speed and assigns 43 and 21 layers, yielding 13.95 tokens/s. '
            'The corrected proportional replay estimates 11.51 tokens/s. The new adaptive proposal estimates 13.77 tokens/s with the training-only reserve. None of these predictions tests a measured adaptive split.',
            '', '## Budget check','',
            'Using the bundled 4,096-token assumptions with a $1,000 total cap and $350 platform allowance:',
            '']
    for key in ('best','stretch'):
        x=result[key]
        if x:
            lines.append(f"- {key.title()} | {' + '.join(x['cards'])} | ${x['cost']} | {x['rate']:.2f} tokens/s | {x['cpuLayers']} CPU layers")
    lines+=['', 'The [P40 and V100 results](https://store.agilesoftware.pl/en/blog/multi-gpu-llm-split) '
            'are short tg128 measurements. The longer-context budget estimates and triple-P100 build remain unverified.',
            '', '## Interpretation','',
            'The deployed reserve now uses only training examples. Fit checks on successful runs alone cannot validate out-of-memory prediction. '
            'The corpus has no matched failure controls. Cold start, CPU spill, concurrency and kernel tuning are outside this audit.',
            '', 'The mixed benchmark used Vulkan with the default split. The published buffer sizes come from a different build of the same issue. '
            'Neither allocation here is guaranteed to reproduce it. One observation cannot establish a scheduler advantage.',
            '', 'This reuses the existing evaluation partitions. It tests the fitting procedure, not an untouched external dataset. '
            'Multiple depths and builds on the same devices are correlated. See [sources](benchmarks/SOURCES.md) '
            'and [per-row results](audit_results.csv). Data includes Local LLM Advisor (CC BY 4.0) and gavinbrow P100 benchmarks (CC BY 4.0).']
    (ROOT/'CALIBRATION_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[:13]))
    for k in ('best','stretch'):
        x=result[k]
        print(k, (x['cards'],x['cost'],x['rate'],x['cpuLayers']) if x else None)


if __name__=='__main__':
    audit()
