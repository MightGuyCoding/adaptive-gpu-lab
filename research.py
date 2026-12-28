"""Repeatable planner sweep. Requires Python 3.10+ and Node.js."""
import csv
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
JS = """
const fs=require('fs')
const scripts=[...fs.readFileSync('GPU Lab.html','utf8').matchAll(/<script[^>]*>([^]*?)<\\/script>/g)].map(m=>m[1])
const {workstation,defaults}=new Function(scripts[0]+scripts[2]+';return {workstation,defaults}')()
const {profiles}=JSON.parse(scripts[1].match(/const data=(.*), \\$=/)[1])
const prices=Object.fromEntries(Object.entries(profiles).map(([k,d])=>[k,d.usd]))
const {batch,seeds}=JSON.parse(fs.readFileSync(0,'utf8'))
const out=batch.map(options=>{
  const o={...defaults,...options},lab=workstation(o,profiles,prices)
  const r=lab.search(), winner=r.leaders[0]
  const history=seeds.filter(x=>x.model===o.model&&x.quant===o.quant&&x.policy===o.policy).map(x=>x.cards)
  const replay=lab.search(history,true)
  const baseline=s=>winner?lab.evaluate(winner.cards,s)?.rate:null
  return {o,cards:winner?.cards||[],tested:r.tested,fit:r.fit,first:r.first,
    cost:winner?.cost,rate:winner?.rate,monthly:winner?.monthly,cpu:winner?.cpuLayers,
    stretchCost:r.stretch?.cost,stretchCards:r.stretch?.cards.join(' + '),stretchRate:r.stretch?.rate,
    equal:baseline('equal'),proportional:baseline('capacity'),reused:replay.tested,
    replayRate:replay.leaders[0]?.rate,historyFirst:replay.first,weights:lab.w.weights,kv:lab.w.cache}
})
console.log(JSON.stringify(out))
"""


def run(db, phase, batch, version):
    seeds = [json.loads(row[0]) for row in db.execute(
        "select result from trials where version=? and phase='train' order by rowid desc", (version,))]
    records = [dict(row["o"], cards=row["cards"]) for row in seeds]
    result = subprocess.run(["node", "-e", JS], cwd=ROOT, check=True, capture_output=True,
                            text=True, input=json.dumps(dict(batch=batch, seeds=records)))
    rows = json.loads(result.stdout)
    results = [json.dumps(row) for row in rows]
    existing = [r[0] for r in db.execute(
        "select result from trials where version=? and phase=? order by rowid", (version, phase))]
    if existing != results:
        db.execute("delete from trials where version=? and phase=?", (version, phase))
        db.executemany("insert into trials(version, phase, result) values(?,?,?)",
                       [(version, phase, result) for result in results])
        db.commit()
        db.execute("vacuum")
    return rows


def main():
    version = hashlib.sha256((ROOT / "GPU Lab.html").read_bytes()).hexdigest()
    with sqlite3.connect(ROOT / "research.sqlite") as db:
        db.execute("""create table if not exists trials(
            version text, phase text, result text)""")
        cases = [dict(model=m, quant=q, policy=p) for m in ("70","32","14","7")
                 for q in range(3) for p in ("realistic","experimental","theoretical")]
        train = run(db, "train", cases, version)
        holdout = run(db, "holdout", [dict(c, context=8192) for c in cases], version)
        extra = run(db, "sensitivity", [dict(platform=p,eff=e,offload=a)
                    for p in (250,343,350,450) for e in (35,55,75) for a in (True,False)]
                    + [dict(model=m,target=0.01) for m in ("image","video")], version)
    flat = []
    for phase, rows in [('train', train), ('holdout', holdout), ('sensitivity',extra)]:
        for row in rows:
            flat.append(dict(phase=phase, **row.pop('o'), **row))
            flat[-1]['cards'] = ' + '.join(row['cards'])
    with (ROOT / "research.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in flat for k in x)))
        writer.writeheader()
        writer.writerows(flat)
    print('Default',train[0])
    print('Held out',holdout[0])
    valid=[r for r in holdout if r.get('rate')]
    print('Reused winner matched best rate',sum(r.get('replayRate')==r['rate'] for r in valid),'of',len(valid))
    print('First cached candidate met target',sum(r['historyFirst']==1 for r in valid),'of',len(valid))


if __name__ == "__main__":
    main()
