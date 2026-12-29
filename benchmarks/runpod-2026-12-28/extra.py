from stress import *
import torch,gc
exe=binary()
os.environ['LD_LIBRARY_PATH']=str(exe.parent)+':'+os.environ.get('LD_LIBRARY_PATH','')
unit=1024**2
for q,layers in [(4,20),(4,22),(4,24),(3,99),(3,26),(3,24)]:
    file=model(7,q)
    size=torch.cuda.mem_get_info()[0]//unit-4096
    buf=torch.empty(size*unit,dtype=torch.uint8,device='cuda:0')
    row=dict(n=7,layers=layers,cap=4,depth=0,cache='f16',q=q,extra=[],free_mib=int(query('memory.free').splitlines()[0]))
    try:
        data=bench(exe,file,layers,0,'f16',ngen=24,reps=2)
        row.update(raw=data,tps=float(data['avg_ts']),sd=float(data['stddev_ts']))
    except Exception as e:row['error']=str(e)[-300:]
    with open('extra.jsonl','a') as f:f.write(json.dumps(row)+'\n')
    print(q,layers,row.get('tps','failed'),flush=True)
    del buf
    gc.collect()
    torch.cuda.empty_cache()
