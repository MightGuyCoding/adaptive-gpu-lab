from stress import *
import shutil
name="Qwen2.5-72B-Instruct-Q4_K_M.gguf"
url="https://huggingface.co/bartowski/Qwen2.5-72B-Instruct-GGUF/resolve/d43fd973131bce821f41e2df3c78c6fe15c5627a/"+name
size=47415715488
digest="e4c8fad16946be8cf0bbf67eb8f4e18fc7415a5a6d2854b4cda453edb4082545"
def part(i):
    start=i*size//24
    end=(i+1)*size//24
    cmd=['curl','-fLsS','--range',f'{start}-{end-1}','--max-time','360','--retry','1',url]
    for attempt in range(2):
        offset=start
        with sp.Popen(cmd,stdout=sp.PIPE) as proc,open(name+'.part','r+b') as out:
            out.seek(offset)
            for chunk in iter(lambda:proc.stdout.read(1048576),b''):
                if offset+len(chunk)>end:
                    proc.kill()
                    raise ValueError('unexpected Content-Range')
                out.write(chunk)
                offset+=len(chunk)
        if proc.returncode==0 and offset==end:
            log('received',i)
            return
    raise IOError(i)
if not Path(name).exists():
    assert shutil.disk_usage('.').free>size+1000000000
    with open(name+'.part','wb') as f:f.truncate(size)
    with cf.ThreadPoolExecutor(6) as pool:list(pool.map(part,range(24)))
    Path(name+'.part').rename(name)
fetch(url,name,digest)
exe=binary()
for layers,opts in [(22,['-dev','CUDA0']),(44,['-sm','layer','-ts','1/1'])]:
    row=dict(n=72,layers=layers,cap=0,depth=0,cache='f16',q=4,extra=opts,free_mib=int(query('memory.free').splitlines()[0]))
    try:
        data=bench(exe,name,layers,0,'f16',ngen=16,reps=2,extra=opts)
        row.update(raw=data,tps=float(data['avg_ts']),sd=float(data['stddev_ts']))
    except Exception as e:row['error']=str(e)[-300:]
    with open('large.jsonl','a') as stream:stream.write(json.dumps(row)+'\n')
    print(layers,row.get('tps',row.get('error')),flush=True)
