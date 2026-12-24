"""VF015 width ablation. Initial model qualification is checked separately by the outer controller."""
from pathlib import Path
import sys,os,collections,math,json,time,gc,traceback,statistics as st,shutil
if not __debug__:raise RuntimeError('Assertions are required')
HERE=Path(__file__).resolve().parent
for k in ('VF015_RULE_DIR','VF015_MAIN','VF015_RULE_PINS','VF015_OUT'):
    assert Path(os.environ[k]).is_absolute(),k
RULE=Path(os.environ['VF015_RULE_DIR']).resolve(strict=True)
sys.path.insert(0,str(RULE))
import run_rule as rr
from rule_common import (PIN_FILE,PINS,PIN_HASH,admit,pointer,CheckedCache,original_request,original_qualification,
                         read,digest,norm,file_under,sha,filesystem)
from width_policy import choose
MAIN,PRIOR,OUT,get=rr.MAIN,rr.PRIOR,rr.OUT,rr.get
assert Path(rr.__file__).resolve()==RULE/'run_rule.py'
assert Path(sys.modules['width_policy'].__file__).resolve()==HERE/'width_policy.py'
assert PINS['schedule']['version']in ('vf015-service-2','vf015-service-3')
assert OUT!=HERE and RULE not in (OUT,*OUT.parents)and OUT not in (*MAIN.parents,*RULE.parents)
assert digest(HERE/'width_policy.py')=='f136ebb56059c8deee01da3007421757ba2626e23cafd9e1f8b75de8b4568227'
GUARD={'aten.empty.memory_format','aten.empty_like.default','aten.view.default'}
LIVE=(0,1,2,3,10,11)
def version():
    code={p.name:digest(p)for p in (HERE/'run_width.py',HERE/'run_width.sh',HERE/'width_policy.py',
                                   RULE/'run_rule.py',RULE/'rule_common.py')}
    code['pins']=sha(PIN_FILE.read_bytes().replace(b'\r\n',b'\n'))
    assert code['pins']==PIN_HASH
    return code
def admission(model,tags):
    checked=admit(get,model)
    assert len(checked['results'])==3
    assert len(tags)==len(set(tags)) and set(tags)<=checked['results'].keys()
    return checked,tags or list(checked['results'])
def save_native(jit,out,fn,obj,events):
    proof=jit.audit();a.eligible_proof(jit.out,proof)
    h=sha(obj.kernel);assert set(proof)=={h}and len(events)==1
    info=proof[h];ev=events[0]
    assert info['flags']['vf-plan-candidate']=='staged' and not info['guarded']
    assert ev['kernel']==info['kernel']=='causal_attention'and ev['object']==h
    assert ev['ns']==ev['end_ns']-ev['start_ns']>0
    assert ev['ctx']['source_sha256']==sha(fn.src.encode())
    report=jit.root/info['report'];data=read(report)
    cmdpath=Path(data['upper_compiler_command']);cmd=read(cmdpath)
    ctxpath=Path(cmd['submitted_launch_context']['path']);ctx=read(ctxpath)
    assert cmd['profile']=='B'and not cmd['trace_only']and data['returncode']==0 and data['object_exists']
    assert digest(ctxpath)==cmd['submitted_launch_context']['sha256']
    assert ctx['actual_frontend_cache_key']==ev['key']and ctx['grid']==list(ev['grid'])
    assert ctx['entrypoint']=='causal_attention'and ctx['runtime_value_scope']['kind']=='fixed_model_schedule'
    assert all(ctx['launch_signature'].get(k)==v for k,v in norm(ev['ctx']).items())
    native=out/'native'/h;native.mkdir(parents=True)
    for name,path in [('kernel.o',report.parent/'kernel.o'),('report.json',report),('command.json',cmdpath),
                      ('context.json',ctxpath),('original.mlir',report.parent/'original.mlir')]:
        shutil.copyfile(path,native/name)
    for name in ('features.json','features.json.artifact.json'):
        if (cmdpath/name).is_file():shutil.copyfile(cmdpath/name,native/name)
    assert digest(native/'kernel.o')==h
    cache,=a.cache_proof(jit.out,events,time.time())
    img=jit.out/cache['image'];cache_dir=out/'cache';cache_dir.mkdir(exist_ok=True)
    for k,name,source in [('binary','image.npubin',img),('metadata','metadata.json',img.with_suffix('.json')),
                           ('group','group.json',img.with_name('__grp__'+img.stem+'.json'))]:
        shutil.copyfile(source,cache_dir/name)
        assert digest(cache_dir/name)==cache[k]
    assert cache['binary']==h and read(cache_dir/'metadata.json')['enable_vf_fusion']
    core.save(out/'objects.json',proof);core.save(out/'compile.json',events)
    return proof,cache,ctx
def compile_width(out,q,real,right,attention_key):
    from candidate_plugin import causal_attention as fn
    assert Path(sys.modules['candidate_plugin'].__file__).resolve()==MAIN/'candidate_plugin.py'
    args=real['args'];b,s,hq,hk,d,cap=args[4:10]
    assert (q['b'],q['s'],q['s']+q['g'])==(b,s,cap)
    assert all(type(x)is int for x in args[4:14])and args[10:]==(0,s,16,64,False)
    assert all(t.dtype==core.torch.float16 for t in args[:4])
    assert real['grid']==attention_key[1]==(b,hq,math.ceil(s/16))
    decision=choose(b,s,hq,hk,d,cap);bm=decision['bm']
    assert bm in (16,32,64)and decision['bn']==64
    grid=(b,hq,math.ceil(s/bm))
    # Q,K,V come from the R preflight. The JIT launch never writes to R's output.
    new=(*args[:3],core.torch.empty_like(args[3]),*args[4:12],bm,64,False)
    assert list(fn.arg_names)==list(attention_key[0].arg_names)
    assert a.runtime_indices(fn)==a.runtime_indices(attention_key[0])==LIVE
    old=right.fast[attention_key]
    assert old[3]['kernel']=='causal_attention'and tuple(old[1])==LIVE
    assert old[3]['args']==[a.primitive(x)for x in args]
    # Engine.launch installs a fresh per-engine JIT cache. Restore B's handle even on a failed build.
    root=out/'jit';root.mkdir()
    jit=core.equip_case(core.Engine(root,'B'),q,'width-jit')
    previous=fn.cache
    assert previous is right.pools[fn]
    try:
        jit.start()
        with core.guard(jit):jit.launch(fn,grid,new)
        core.sync()
        assert fn.cache is jit.pools[fn]and fn.cache is not previous
    finally:fn.cache=previous
    assert right.fast[attention_key] is old and fn.cache is previous
    assert len(jit.fast)==len(jit.used)==len(jit.compile_events)==len(jit.decisions)==1
    assert set(jit.guard)<=GUARD
    entry,=jit.fast.values();obj,idx,launch,rec=entry
    assert obj is not old[0]and callable(launch)and tuple(idx)==LIVE
    assert rec['kernel']=='causal_attention'and tuple(rec['grid'])==grid
    assert rec['args']==[a.primitive(x)for x in new]and not rec['params']
    assert jit.decisions[0]['tag']=='staged'and jit.decisions[0]['kernel']=='causal_attention'
    proof,cache,ctx=save_native(jit,out,fn,obj,jit.compile_events)
    meta=dict(decision=decision,decision_input=[b,s,hq,hk,d,cap],cache=cache,context=ctx,jit_guard=jit.guard,
              jit_route=jit.decisions[0],jit_record=rec)
    return entry,meta,proof
def splice(keys,rule,right,new,cut,g,proof,proof_j):
    assert rule.fast.keys()==right.fast.keys()
    assert len(rule.logical)==len(rule.records)==len(right.records)==2*cut
    sources=[];counts=collections.Counter();changed=collections.Counter()
    fast=CheckedCache();bindings=[];physical=[]
    for i,(logical,r,b)in enumerate(zip(rule.logical,rule.records,right.records)):
        key=keys[id(r)]
        assert rule.fast[key][3]is r and right.fast[key][3]is b
        name=logical['kernel'];n=1 if i<cut else g-1
        if i>=cut:src,entry='R',rule.fast[key]
        elif name=='attention_kernel':src,entry='J',new
        elif name in ('vector_kernel','act_fwd'):src,entry='B',right.fast[key]
        else:
            # LM head and argmax can share the very same prefill/decode lookup key.
            # Keep R's exact handle where B provides the same code and launch.
            assert all(r[k]==b[k]for k in ('grid','kernel','params','args'))
            assert proof['A'][r['binary']]['text']==proof['B'][b['binary']]['text']
            src,entry='R',rule.fast[key]
        rec=entry[3];physical.append(rec);sources.append(src);counts[src]+=n
        if dict.__contains__(fast,key):
            assert entry is fast[key],('phase mismatch',name)
        else:
            assert tuple(entry[1])==tuple(rule.fast[key][1])==tuple(key[0].non_constexpr_indices)
            assert callable(entry[2])and sha(entry[0].kernel)==rec['binary']
            fast[key]=entry
            bindings.append(dict(logical=logical,source=src,live=list(entry[1]),rule=r,selected=b,candidate=rec))
        if src=='R':continue
        src_r='B'if name=='attention_kernel'else'A'
        t_r=proof[src_r][r['binary']]['text']
        t_c=(proof_j if src=='J'else proof['B'])[rec['binary']]['text']
        if t_r!=t_c or any(rec[k]!=r[k] for k in ('grid','kernel','params','args')):
            assert name in ('attention_kernel','vector_kernel','act_fwd')
            changed[name]+=n
    assert fast.keys()==rule.fast.keys()and sum(counts.values())==cut*g
    return fast,bindings,physical,sources,dict(counts),dict(changed)

def preflight(dst,q,tokens,original):
    # Capture exactly one live prefill invocation plus the very same HF reference used by A/B/R.
    # No hook remains installed during warm-up or timing.
    captured={}
    load=rr.load_or_check
    def capture(e,arm,tok,s,g,t,first,second):
        if arm!='R':return load(e,arm,tok,s,g,t,first,second)
        original_invoke=e.invoke
        def invoke(fn,grid,*args):
            if fn.__name__=='attention_kernel'and args[5]>1 and not captured:
                captured.update(args=args,grid=tuple(grid),t=t,first=first,second=second)
            return original_invoke(fn,grid,*args)
        e.invoke=invoke
        try:return load(e,arm,tok,s,g,t,first,second)
        finally:del e.invoke
    rr.load_or_check=capture
    try:eng,report=rr.preflight(dst,q,tokens,original)
    finally:rr.load_or_check=load
    rule,right=eng['R'],eng['B']
    assert captured and rule.invoke.__func__ is right.invoke.__func__
    saved=read(dst/'bindings.json');proof=saved['objects']
    s,g=q['s'],q['g'];cut=report['checks']['R']['cut']
    keys={id(v[3]):k for k,v in rule.fast.items()}
    assert len(keys)==len(rule.fast)
    key,=[k for k,v in rule.fast.items()if v[3]['kernel']=='causal_attention']
    assert rule.fast[key]is right.fast[key]
    cand=eng['C']=core.equip_case(core.Engine(dst,'C'),q,'width')
    entry,details,proof_j=compile_width(cand.out,q,captured,right,key)
    del captured['args']
    fast,bindings,expected,sources,counts,changed=splice(keys,rule,right,entry,cut,g,proof,proof_j)
    assert counts['J']==core.hf.config.num_hidden_layers
    assert sources[cut:]==['R']*cut
    details.update(bindings=bindings,trace_sources=sources)
    core.save(cand.out/'width.json',details)
    cand.fast=fast
    # Use the actual C role and install the same strict no-JIT behavior as R.
    cand.load_image=rr.forbid
    try:
        ck=load(cand,'C',tokens,s,g,captured['t'],captured['first'],captured['second'])
    finally:del cand.load_image
    assert ck['cut']==cut and cand.records==expected and cand.logical==rule.logical
    assert cand.records[cut:]==rule.records[cut:]
    assert not cand.compile_events and not cand.used and not cand.decisions and not (cand.out/'lowering').exists()
    assert cand.w is rule.w and cand.cos is rule.cos and cand.sin is rule.sin
    assert cand.cache and len({id(e.cache)for e in eng.values()})==4
    assert cand.launch.__func__ is rule.launch.__func__ and cand.invoke.__func__ is rule.invoke.__func__
    cand.fast=dict(cand.fast)
    assert type(cand.fast)is type(rule.fast)is dict
    for e in eng.values():e.reset(s+g)
    report['checks']['C']=ck
    report['rule_source_calls']=report.pop('source_calls')
    report['rule_changed_calls']=report.pop('changed_calls')
    report.update(bm=details['decision']['bm'],source_calls=counts,changed_calls=changed,
                  same_code_schedule=not changed)
    return eng,report
def preflight_files(dst):
    files=[dst/'bindings.json']
    for arm in 'ABRC':
        path=dst/arm
        files.append(path/'calls.json')
        if arm in 'AB':
            files.extend([path/'route.json',path/'load.json'])
            files.extend(path.glob('*.launch.json'))
    c=dst/'C'
    files.extend([c/'width.json',c/'compile.json',c/'objects.json'])
    files.extend((c/'jit'/'B').glob('*.launch.json'))
    files.extend(p for p in (c/'native').rglob('*') if p.is_file())
    files.extend(c/'cache'/n for n in ('metadata.json','group.json','image.npubin'))
    return {p.relative_to(dst).as_posix():digest(p)for p in sorted(files)}
def rc(order):
    return order.replace('A','R').replace('B','C')
def measure_one(tag,ids,approved,version_pin,versions,health):
    m=tag.split('_')[0];qptr=approved['qualification'][m]
    ptr,original,core.ready=original_request(get,tag,qptr)
    assert approved['results'][tag]==ptr
    rr.PINS_ATTEMPT=file_under(PRIOR,ptr['file']).parent
    core.folder=PRIOR/'build'/tag/core.ready['folder']
    q=core.ready['case'];b,s,g=q['b'],q['s'],q['g']
    prior=OUT/'results'/(tag+'.json')
    if prior.exists():
        prev,old=pointer(filesystem(OUT),'results/'+tag+'.json')
        assert old['status']=='PASS'and old['main_result']==ptr and old['main_qualification']==qptr
        assert old['code']==version_pin and old['case']==q and old['schema']=='vf015-width-1'
        assert preflight_files(file_under(OUT,prev['file']).parent)==old['preflight_files']
        print('ALREADY VERIFIED',tag);return
    dst=OUT/'attempts'/tag/str(time.time_ns());dst.mkdir(parents=True)
    host=ids[:b*s].view(b,s);tokens=host.npu()
    assert sha(host.numpy().tobytes())==original['input_sha']
    rec=dict(schema='vf015-width-1',case=q,roles={'R':'attention-rule','C':'prefill-width'},original_sha=PINS['archive'],
        main_result=ptr,main_qualification=qptr,main_build=PINS['ready'][tag],main_source=core.source,versions=versions,
        input_sha=original['input_sha'],code=version_pin,admission=health,device=1,pid=os.getpid(),
        status='PREFLIGHT',started=time.time(),warmup={'R':[],'C':[]},rounds=[])
    store=lambda:core.save(dst/'record.json',rec)
    store()
    try:
        core.check_lock()
        engines,report=preflight(dst,q,tokens,original)
        rec.update(report,status='WARMUP',preflight_files=preflight_files(dst))
        assert rec['expected_per_request']==sum(original['calls'].values())==sum(rec['source_calls'].values())
        pause=float(os.environ.get('VF015_PAUSE','0'));assert math.isfinite(pause)and pause>=0
        rec['pause']=pause;store()
        def run(arm):
            core.check_lock()
            if pause:time.sleep(pause)
            v=core.generate(engines[arm],tokens,s,g)
            assert v['calls']==rec['expected_per_request']
            return v
        old=JITFunction._do_compile;JITFunction._do_compile=rr.forbid
        try:
            for _ in range(3):
                for arm in rc(q['compile_order']):
                    v=run(arm);assert v['ids']==original['rounds'][0]['B']['ids']
                    rec['warmup'][arm].append(v['total'])
            rec['status']='TIMING';store()
            for i,order in enumerate(q['pairs']):
                seq=rc(order);pair={p:run(p)for p in seq}
                pair.update(order=seq,equal=pair['R']['ids']==pair['C']['ids']==original['rounds'][i]['B']['ids'])
                rec['rounds'].append(pair);store()
                assert pair['equal'],'R/C generation differs from matched main A/B record'
                print(tag,i,seq,rec['bm'],round(pair['R']['total'],4),round(pair['C']['total'],4),flush=True)
        finally:JITFunction._do_compile=old
        core.check_lock()
        assert core.torch.equal(tokens.cpu(),host)
        assert len(rec['rounds'])==10 and collections.Counter(r['order']for r in rec['rounds'])=={'RC':5,'CR':5}
        for p,e in engines.items():
            assert set(e.guard)<=GUARD and not (e.out/'lowering').exists()
            assert len(e.compile_events)==(0 if p in 'RC'else core.ready['arms'][p]['kernels'])
        assert version()==version_pin and a.provenance()==core.source
        assert preflight_files(dst)==rec['preflight_files'] and admit(get,m)==approved
        metrics={k:st.median(v['R'][k]/v['C'][k]for v in rec['rounds'])for k in ('total','prefill','ttft','decode')}
        rec.update(status='PASS',finished=time.time(),metrics=metrics,normalized_x=1. if rec['same_code_schedule']else metrics['total'],
                   guards={p:e.guard for p,e in engines.items()})
        store();core.save(prior,dict(file=(dst/'record.json').relative_to(OUT).as_posix(),sha256=digest(dst/'record.json')))
        print('PASS WIDTH',tag,metrics,flush=True)
    except Exception:
        rec.update(status='FAILED',error=traceback.format_exc());store();raise
def main(model,tags,admit_only):
    global core,a,JITFunction
    approved,tags=admission(model,tags)
    pin=version()
    if admit_only:
        print('MAIN PASS',model,tags,pin['pins']);return
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['TRITON_CACHE_DIR']=str(OUT/'tmp'/('start'+str(os.getpid())))
    sys.path.insert(0,str(MAIN))
    import measure as core
    import adapter15 as a
    from triton.runtime.jit import JITFunction
    rr.core,rr.a,rr.JITFunction=core,a,JITFunction
    assert Path(core.__file__).resolve()==MAIN/'measure.py' and core.X==OUT
    assert core.dev==1 and core.source==PINS['source']
    core.device_locks=a.lock_device(core.dev)
    core.lock_inos=[os.fstat(f.fileno()).st_ino for f in core.device_locks]
    health=core.admission_status(core.dev)
    core.check_lock();core.torch.set_num_threads(6)
    _,qual=original_qualification(get,model)
    with core.torch.inference_mode():
        core.torch.npu.set_device(0);core.confirm_hardware()
        ids,versions=rr.load_model(model,qual)
        for tag in tags:
            measure_one(tag,ids,approved,pin,versions,health)
            gc.collect();core.torch.npu.empty_cache()
if __name__=='__main__':
    args=sys.argv[1:];check=args[:1]==['--admit']
    if check:args=args[1:]
    assert args,'run_width.py [--admit] model [tag ...]'
    main(args[0],args[1:],check)
