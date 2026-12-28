"""Reveal reference measurements only after the search has produced a snapshot."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def compare():
    snapshot=json.loads((ROOT/'layer_predictions.json').read_text(encoding='utf8'))
    if snapshot['csvHash']!=digest('layer_distributions.csv'):
        raise ValueError('Prediction table changed. Rerun node run_layers.js.')
    r=next(x for x in snapshot['results'] if x['name']=='three-card')
    if (r['cards']!=['3090','3060','3060'] or r['settings']['model']!='32'
            or r['settings']['quant']!=2 or r['settings']['context']!=64):
        raise ValueError('Reference comparison requires the original hardware and workload.')
    with (ROOT/'benchmarks/mixed_exploratory.csv').open(encoding='utf8') as f:
        rows={x['role']:x for x in csv.DictReader(f) if x['rig']=='CUDA-3090-3060-3060'}
    shares=list(map(float,rows['test']['shares'].split('/')))
    # Nearest whole-layer approximation, not the real device allocation.
    exact=[r['layers']*s/sum(shares) for s in shares]
    proxy=[int(x) for x in exact]
    order=sorted(range(len(proxy)),key=lambda i:exact[i]-proxy[i],reverse=True)
    for i in order[:r['layers']-sum(proxy)]:
        proxy[i]+=1
    base=float(rows['fit']['tg128'])
    observed=float(rows['test']['tg128'])
    gain=100*(observed/base-1)
    return dict(snapshot=digest('layer_predictions.json'),source=rows['test']['url'],
                reference_ratio=rows['test']['shares'],approx_layers=proxy,
                reference_default=base,reference_custom=observed,observed_gain=gain,
                predicted_gain=r['all']['gain'],difference_pp=r['all']['gain']-gain,
                matches_proxy=r['all']['best']['layers']==proxy,
                adaptive_matches_proxy=r['all']['walk']['best']['layers']==proxy)


if __name__=='__main__':
    report=json.dumps(compare(),indent=2)
    (ROOT/'layer_comparison.json').write_text(report+'\n',encoding='utf8')
    print(report)
