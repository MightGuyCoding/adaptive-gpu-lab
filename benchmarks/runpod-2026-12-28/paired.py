from stress import *
exe=binary()
os.environ['LD_LIBRARY_PATH']=str(exe.parent)+':'+os.environ.get('LD_LIBRARY_PATH','')
for n,opts in [(14,['-dev','CUDA0']),(14,['-sm','tensor','-ts','1/1']),(32,['-sm','tensor','-ts','1/1']),(32,['-sm','layer','-ts','1/1'])]:
    f=model(n)
    row=dict(n=n,layers=99,cap=0,depth=0,cache='f16',q=4,extra=opts,free_mib=int(query('memory.free').splitlines()[0]))
    try:
        data=bench(exe,f,99,0,'f16',extra=opts)
        row.update(raw=data,tps=float(data['avg_ts']),sd=float(data['stddev_ts']))
    except Exception as e:row['error']=str(e)[-300:]
    with open('extra.jsonl','a') as stream:stream.write(json.dumps(row)+'\n')
    print(n,opts,row.get('tps',row.get('error')),flush=True)
