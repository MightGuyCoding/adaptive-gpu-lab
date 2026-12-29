import csv,io,json,os,subprocess as sp,time,sys,hashlib,concurrent.futures as cf
from pathlib import Path

def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def run(cmd,timeout=240):
    p=sp.run(list(map(str,cmd)),capture_output=True,text=True,errors='replace',timeout=timeout)
    if p.returncode:raise RuntimeError((p.stderr or p.stdout)[-500:])
    return p.stdout
def fetch(url,file,digest):
    file=Path(file)
    if not file.exists():
        run(['curl','-fLsS','--retry','2','--connect-timeout','15','--max-time','500',url,'-o',str(file)+'.part'],1100)
        Path(str(file)+'.part').rename(file)
    h=hashlib.sha256()
    with file.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    if h.hexdigest()!=digest:raise RuntimeError('hash mismatch '+str(file))
    log('verified',file)
def model(n,q=4):
    for l in Path('hashes.txt').read_text().splitlines():
        a,file,rev,digest,_=l.split()
        if a==str(n) and f'Q{q}_' in file:
            fetch(f'https://huggingface.co/bartowski/Qwen2.5-{n}B-Instruct-GGUF/resolve/{rev}/{file}',file,digest)
            return file
    raise ValueError(n)
def binary():
    file='llama-b13523-bin-ubuntu-cuda-12.8-x64.tar.gz'
    fetch('https://github.com/ggml-org/llama.cpp/releases/download/b13523/'+file,file,'98a2bfd4c596848d59043d00c4c3777364280d1cb53dc1531d4d943890f0cb75')
    run(['tar','xf',file])
    exe=Path('llama-b13523/llama-bench').resolve()
    os.environ['LD_LIBRARY_PATH']=str(exe.parent)+':'+os.environ.get('LD_LIBRARY_PATH','')
    devices=run([exe,'--list-devices'])
    log('devices',devices[:500])
    if 'CUDA0' not in devices:raise RuntimeError('CUDA device missing')
    return exe
def query(fields):
    return run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits']).strip()
def kernel():
    arch=query('compute_cap').splitlines()[0].replace('.','')
    for s in ['gemv_q4_0','gemv_q4_k']:
        run(['nvcc','-O3','-arch=sm_'+arch,s+'.cu','-o',s],360)
        out=run(['./'+s,'runpod'],300)
        Path(s+'.csv').write_text(out)
        log(s,len(out.splitlines())-1,'rows')
def bench(exe,file,layers,depth,cache,ngen=64,reps=3,extra=()):
    threads=int(os.getenv('BENCH_THREADS','12' if 'dual' in sys.argv else '6'))
    if layers!=99 and 'dual' not in sys.argv:
        ngen,reps=24,2
    cmd=[exe,'-t',threads,'-m',file,'-p',0,'-n',ngen,'-ngl',layers,'-fa',1,'-d',depth,'-ctk',cache,'-ctv',cache,'-r',reps,'-o','csv',*extra]
    rows=list(csv.DictReader(io.StringIO(run(cmd,180))))
    if len(rows)!=1 or float(rows[0]['avg_ts'])<=0:raise RuntimeError('invalid benchmark output')
    return rows[0]
def suite(dual=False):
    log(query('name,memory.total,driver_version'))
    pool=cf.ThreadPoolExecutor(4)
    exe=pool.submit(binary)
    models={(n,q):pool.submit(model,n,q) for n,q in ([(7,4),(14,4),(32,4),(14,3)] if not dual else [(14,4),(32,4)])}
    exe=exe.result()
    import torch,gc
    unit=1024**2
    def case(n,layers,cap=0,depth=0,cache='f16',q=4,extra=()):
        row=dict(n=n,layers=layers,cap=cap,depth=depth,cache=cache,q=q,extra=extra)
        buf=None
        try:
            file=models[n,q].result()
            if cap:
                free=torch.cuda.mem_get_info()[0]//unit
                size=max(0,free-1024*cap)
                buf=torch.empty(size*unit,dtype=torch.uint8,device='cuda:0')
            row['free_mib']=int(query('memory.free').splitlines()[0])
            data=bench(exe,file,layers,depth,cache,extra=extra)
            if 'CUDA' not in data['backends'].upper():raise ValueError('not CUDA')
            row['tps']=float(data['avg_ts'])
            row['sd']=float(data['stddev_ts'])
            row['raw']=data
        except Exception as e:row['error']=str(e)[-300:]
        finally:
            del buf
            gc.collect()
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
        with open('runs.jsonl','a') as f:f.write(json.dumps(row)+'\n')
        log(n,q,layers,cap,depth,cache,extra,row.get('tps',row.get('error')))
    if dual:
        for n in [14,32]:
            for opts in [('-dev','CUDA0'),('-sm','layer'),('-sm','layer','-ts','2/1'),('-sm','row')]:
                case(n,99 if n==14 or opts[0]!='-dev' else 44,extra=opts)
        return
    for layers,cap in [(99,0),(99,8),(99,6),(99,4),(20,4),(16,4),(12,4)]:case(7,layers,cap)
    for cache in ['f16','q8_0','q4_0']:case(7,99,6,8192,cache)
    for layers,cap in [(99,0),(99,12),(99,8),(38,8),(32,8),(24,6),(14,4)]:case(14,layers,cap)
    for cap in [0,8]:case(14,99,cap,q=3)
    for cache in ['f16','q8_0','q4_0']:case(14,99,12,8192,cache)
    for layers,cap in [(46,0),(42,0),(36,12),(24,8),(16,6),(10,4)]:case(32,layers,cap)
if __name__=='__main__':
    if 'kernel' in sys.argv:kernel()
    else:suite('dual' in sys.argv)
