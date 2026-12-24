"""Isolated causal attention with different query-block heights. No model execution."""
import sys,os,time,statistics,math,random,hashlib,tempfile
from pathlib import Path
assert sys.argv[1] in ('host','device')
host=sys.argv[1]=='host'
if host:os.environ['VF13_HOST_BUILD']='1'
import adapter15 as a
import candidate_plugin as plugin
hq,hk,d=map(int,sys.argv[3:6]);height=int(sys.argv[2]);assert height in (32,64)
if not host:
    assert os.environ['VF_DEVICE_ID']=='1'
    locks=a.lock_device(1)
    import availability
    availability.admission_status(1)
from llm_engine import Engine,torch,OFFLINE,k,confirm_hardware,save
assert OFFLINE==host
if not host:
    torch.npu.set_device(0)
    confirm_hardware()
    torch.manual_seed(4192)
    torch.set_num_threads(4)
dest=Path(tempfile.mkdtemp(prefix=f'shape-{hq}-{hk}-{d}-'+str(height)+'-'+sys.argv[1]+'-',dir=a.X))
print('DIR',dest,flush=True)
def fingerprint(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def check_ref(saved,y,s,kv):
    for b in range(y.shape[0]):
        for h in range(hq):
            q=saved[0][b,:,h].double()
            key=saved[1][b,:kv,h//(hq//hk)].double()
            score=((q@key.T).half().double()*d**(-.5)).half().double()
            score.masked_fill_(torch.arange(kv)[None,:]>torch.arange(kv-s,kv)[:,None],-float('inf'))
            ref=(score.softmax(-1).half().double()@saved[2][b,:kv,h//(hq//hk)].double()).half()
            torch.testing.assert_close(y[b,:,h],ref,atol=.002,rtol=.002)
def case(b,s0,s,kv):
    cap=s0+128
    name=f'b{b}_s{s0}_'+('decode' if s==1 else 'prefill')+f'_{kv}'
    root=dest/name;root.mkdir()
    print('BEGIN',name,flush=True)
    def tensor(t,h):
        shape=(b,t,h,d)
        if host:return torch.empty(shape,dtype=torch.float16,device='meta')
        return torch.randn(shape).half().npu()
    q,key,v=tensor(s,hq),tensor(cap,hk),tensor(cap,hk)
    if not host:saved=[t.cpu()for t in (q,key,v)]
    rec={};arr={};launch={};buffers={}
    for p in 'AB':
        e=a.bind_case(Engine(root,p),dict(b=b,s=s0,g=128,model='falcon' if d==64 else 'llama'),'build' if host else 'qualification')
        e.phase='decode' if s==1 else 'prefill'
        e.start()
        if host:y=torch.empty_like(q)
        else:
            buf=torch.full((q.numel()+1024,),-88.,device='npu',dtype=torch.float16)
            y=buf[512:-512].view_as(q);y.fill_(float('nan'))
            buffers[p]=buf
        args=(q,key,v,y,b,s,hq,hk,d,cap,kv-s,kv,16,64,False)
        bm=16 if p=='A' else height
        args=(*args[:12],bm,*args[13:])
        e.launch(plugin.causal_attention,(b,hq,math.ceil(s/bm)),args)
        assert len(e.used)==len(e.fast)==len(e.compile_events)==1
        proof=e.audit()
        assert list(e.used.values())==list(proof)
        assert all(not x['guarded'] and x['flags']['vf-plan-candidate']=='staged'for x in proof.values())
        rec[p]=dict(proof=proof,events=e.compile_events,decisions=e.decisions,logical=e.logical)
        if host:continue
        torch.npu.synchronize()
        obj,indices,fn,record=next(iter(e.fast.values()))
        params=tuple(args[i] for i in indices)
        launch[p]=(lambda func=fn,params=params,owner=e:func(*params))
        assert torch.all(buf[:512]==-88) and torch.all(buf[-512:]==-88)
        arr[p]=y.cpu()
        assert torch.isfinite(arr[p]).all()
    assert rec['A']['logical'][0]['args'][:12]==rec['B']['logical'][0]['args'][:12]
    assert all(r['events'][0]['kernel']=='causal_attention'for r in rec.values())
    save(root/'build.json',rec)
    if host:return
    assert torch.equal(arr['A'],arr['B']),float((arr['A']-arr['B']).abs().max())
    check_ref(saved,arr['B'],s,kv)
    assert all(torch.equal(t.cpu(),ref)for t,ref in zip((q,key,v),saved))
    def bench(p,count):
        fn=launch[p]
        t0=torch.npu.Event(enable_timing=True);t1=torch.npu.Event(enable_timing=True)
        torch.npu.synchronize();t0.record()
        for _ in range(count):fn()
        t1.record();t1.synchronize()
        return t0.elapsed_time(t1)
    for p in 'AB':
        for _ in range(25):launch[p]()
    order=['AB','BA']*5;random.Random(808).shuffle(order)
    rounds=[]
    counts={p:max(1,math.ceil(8*110/bench(p,8))) for p in 'AB'}
    for pair in order:
        row={}
        for p in pair:
            chunks=[];dt=0.;total=0
            while dt<100:
                c=counts[p];ms=bench(p,c)
                assert math.isfinite(ms) and ms>0
                dt+=ms;total+=c;chunks.append(dict(ms=ms,calls=c))
                counts[p]=max(1,math.ceil(111*total/dt))
            row[p]=dict(chunks=chunks,us=1000*dt/total)
        rounds.append(row)
    for p,buf in buffers.items():
        assert torch.all(buf[:512]==-88) and torch.all(buf[-512:]==-88)
        assert torch.equal(buf[512:-512].cpu().view_as(arr[p]),arr[p])
    assert all(torch.equal(t.cpu(),ref)for t,ref in zip((q,key,v),saved))
    gain=statistics.geometric_mean(r['A']['us']/r['B']['us'] for r in rounds)
    save(root/'result.json',dict(rounds=rounds,order=order,inputs=list(map(fingerprint,saved)),
         outputs={p:fingerprint(t)for p,t in arr.items()},guards=True,fp64=True,exact=True,gain=gain))
    print('PASS',name,gain,flush=True)
with torch.inference_mode():
    for b,s0 in ((1,128),(1,511),(1,1024)):
        case(b,s0,s0,s0)
print('FINISHED',flush=True)
