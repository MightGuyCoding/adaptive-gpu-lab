import torch, time, json, statistics
from pathlib import Path
# Two staging buffers for a sequence of host-resident fp16 linear layers.
torch.manual_seed(14)
width=4096
layers=[torch.randn((width,width),dtype=torch.float16,pin_memory=True) for _ in range(8)]
buf=[torch.empty_like(layers[0],device='cuda') for _ in range(2)]
copy=torch.cuda.Stream()
math=torch.cuda.current_stream()
rows=[]
for batch in (1,128,512):
    x=torch.randn((batch,width),device='cuda',dtype=torch.float16)
    def test(overlap):
        ops=[]
        start=time.perf_counter()
        for i,w in enumerate(layers):
            slot=buf[i%2]
            stream=copy if overlap else math
            if i>=2:stream.wait_event(ops[i-2][0])
            with torch.cuda.stream(stream):
                slot.copy_(w,non_blocking=True)
                ready=stream.record_event()
            math.wait_event(ready)
            out=x@slot
            ops.append((math.record_event(),out))
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*1000,ops
    ref=test(False)[1]
    other=test(True)[1]
    assert all(torch.equal(a[1],b[1]) for a,b in zip(ref,other))
    times={True:[],False:[]}
    for i in range(12):
        for overlap in ((False,True) if i%2==0 else (True,False)):
            times[overlap].append(test(overlap)[0])
    a,b=[statistics.median(times[k]) for k in (False,True)]
    rows.append(dict(batch=batch,blocking_ms=a,prefetch_ms=b,speedup=a/b,equal=True,raw=times))
    print(batch,a,b,a/b,flush=True)
Path('stream.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
