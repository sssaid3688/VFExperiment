"""Separate, opt-in R/B measurement. No rewriting or adding results to the VF015 campaign."""
from rule_common import *
import sys,os,time,gc,traceback,struct
MAIN=Path(os.environ['VF015_MAIN']).resolve()
PRIOR=(MAIN/'runs').resolve()
OUT=Path(os.environ['VF015_OUT']).resolve()
assert MAIN not in (OUT,*OUT.parents) and PRIOR not in (OUT,*OUT.parents)
assert str(PINS['source']['schedule'])==digest(MAIN/'frozen_schedule.json')
for name,h in PINS['source'].items():
    if name not in ('schedule','config'):assert digest(MAIN/name)==h,name
get=filesystem(PRIOR)
def version():
    return {n:digest(D/n)for n in ('run_rule.py','rule_common.py','run_rule.sh')}|dict(pins=sha(PIN_FILE.read_bytes().replace(b'\r\n',b'\n')))
def get_events(root):
    return {str(p.relative_to(root)):digest(p)for p in sorted(root.rglob('*.json'))if p.is_file()}
def load_model(m,qual):
    torch=core.torch
    a.inputs_checked(m)
    path=core.MODELS[m];meta=read(core.I/m/'metadata.json')
    assert meta['config']==qual['config']==read(path/'config.json')
    for f in meta['checkpoint']['files']:assert digest(path/f['file'])==f['sha256']
    data=(core.I/m/'prompt.bin').read_bytes()
    assert sha(data)==meta['input_sha']
    ids=torch.tensor(struct.unpack('<32768q',data),dtype=torch.long)
    hf,info=core.AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,
             torch_dtype=torch.float16,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k)for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs'))
    assert norm(core.cfg)==qual['arms']
    versions=dict(torch=torch.__version__,triton=core.triton.__version__,transformers=core.transformers.__version__)
    assert norm(versions)==qual['versions']
    hf.eval();core.weights,core.co,core.si=core.prepare(hf);core.hf=hf.npu()
    assert ids.min()>=0 and ids.max()<hf.config.vocab_size
    return ids,versions
def forbid(*args,**kwargs):
    raise RuntimeError('Compilation is forbidden in the rule comparison')
def load_or_check(e,arm,tokens,s,g,t,ref0,ref1):
    e.start();e.trace=True;e.reset(s+g)
    old=JITFunction._do_compile
    # A/B only accept offline objects. R has no JIT loader and uses already loaded bindings.
    JITFunction._do_compile=(lambda *args:e.load_image(*args)) if arm!='R'else forbid
    try:
        with core.guard(e):
            y=e.forward(tokens);first=e.argmax(y);cut=len(e.records)
            z=e.forward(t,s);second=e.argmax(z)
    finally:JITFunction._do_compile=old
    core.sync()
    check=dict(cut=cut,prefill=core.check(y.cpu(),ref0,arm+' prefill'),decode=core.check(z.cpu(),ref1,arm+' decode'))
    assert core.torch.equal(first.cpu().view(-1),y.cpu().argmax(-1))
    assert core.torch.equal(second.cpu().view(-1),z.cpu().argmax(-1))
    assert len(e.records)==2*cut
    e.trace=False
    core.save(e.out/'calls.json',e.records)
    return check
def preflight(root,q,tokens,original):
    s,g=q['s'],q['g']
    engine={};checked={};proof={}
    ref=core.hf(input_ids=tokens,use_cache=True,logits_to_keep=1)
    t=ref.logits[:,-1,:].argmax(-1,keepdim=True)
    nxt=core.hf(input_ids=t,past_key_values=ref.past_key_values,use_cache=True,logits_to_keep=1)
    first=ref.logits[:,-1,:].cpu();second=nxt.logits[:,-1,:].cpu()
    assert all(core.torch.isfinite(x).all()for x in (first,second))
    del ref,nxt
    for p in 'AB':
        e=engine[p]=core.equip_case(core.Execution(root,p),q,'load')
        checked[p]=load_or_check(e,p,tokens,s,g,t,first,second)
        proof[p]=e.confirm()
        assert checked[p]['cut']==original['accuracy'][p]['cut']==core.ready['arms'][p]['cut']
        # Verify preflight dispatch against the actual original run as well as the compiled manifest.
        original_attempt=PINS_ATTEMPT/p
        assert norm(e.records)==read(original_attempt/(q['id']+'.json'))
        assert norm(e.decisions)==read(original_attempt/'route.json')
        prev=read(original_attempt/'load.json')
        assert len(prev)==len(e.compile_events)
        for src,now in zip(prev,e.compile_events):
            assert all(src[k]==norm(now[k])for k in ('kernel','grid','ctx','object','key'))
    left,right=engine['A'],engine['B']
    assert left.logical==right.logical
    # Keep A's verified launches but release the baseline KV tensors before allocating R.
    left.reset(s+g)
    expect,source,counts,changed=derive(left.logical,left.records,right.records,proof,checked['A']['cut'],g)
    fast,bindings=compose(engine)
    rule=engine['R']=core.equip_case(core.Engine(root,'R'),q,'rule')
    assert not rule.fast and not rule.used and not rule.compile_events
    rule.fast=fast
    checked['R']=load_or_check(rule,'R',tokens,s,g,t,first,second)
    assert rule.records==expect and rule.logical==left.logical
    assert not rule.compile_events and not rule.used and not rule.decisions
    assert rule.w is right.w is left.w and rule.cos is right.cos and rule.sin is right.sin
    addresses=lambda e:{v.data_ptr()for kv in e.cache.values()for v in kv}
    assert addresses(rule) and not addresses(rule)&(addresses(left)|addresses(right))
    assert len({id(e.cache)for e in engine.values()})==3
    assert all(ec['cut']==checked['A']['cut']for ec in checked.values())
    # Restore an ordinary dictionary. Both arms now take the exact Engine.launch fast path.
    rule.fast=dict(rule.fast)
    assert type(rule.fast)is type(right.fast)is dict
    assert rule.launch.__func__ is right.launch.__func__
    for key,binding in rule.fast.items():
        assert binding is left.fast[key]or binding is right.fast[key]
    assert not (rule.out/'lowering').exists()
    core.save(root/'bindings.json',dict(bindings=bindings,trace_sources=source,objects=proof,
             original_logical=left.logical,compiled_from=core.ready['arms'],cache=core.ready['cache']))
    # No argument tensor is captured in a binding. Drop the preflight KV allocations.
    for e in engine.values():e.reset(s+g)
    return engine,dict(checks=checked,source_calls=counts,changed_calls=changed,
        expected_per_request=sum(counts.values()),same_code_schedule=not changed,
        reference_logits_sha=[sha(v.contiguous().numpy().tobytes())for v in (first,second)])
def measure_one(tag,ids,approved,version_pin,versions,admission):
    global PINS_ATTEMPT
    m=tag.split('_')[0];qptr=approved['qualification'][m]
    p,original,core.ready=original_request(get,tag,qptr)
    assert approved['results'][tag]==p
    PINS_ATTEMPT=file_under(PRIOR,p['file']).parent
    core.folder=PRIOR/'build'/tag/core.ready['folder']
    q=core.ready['case'];b,s,g=q['b'],q['s'],q['g']
    prior_path=OUT/'results'/(tag+'.json')
    if prior_path.exists():
        _,old=pointer(filesystem(OUT),'results/'+tag+'.json')
        assert old['status']=='PASS' and old['main_result']==p and old['main_qualification']==qptr
        assert old['code']==version_pin and old['case']==q
        print('ALREADY VERIFIED',tag);return
    dst=OUT/'attempts'/tag/str(time.time_ns());dst.mkdir(parents=True)
    host=ids[:b*s].view(b,s);tokens=host.npu()
    assert sha(host.numpy().tobytes())==original['input_sha']
    record=dict(schema='vf015-rule-1',case=q,roles={'R':'attention-rule','B':'selected'},original_sha=PINS['archive'],
        main_result=p,main_qualification=qptr,main_build=PINS['ready'][tag],main_source=core.source,versions=versions,
        input_sha=original['input_sha'],code=version_pin,admission=admission,device=1,pid=os.getpid(),
        status='PREFLIGHT',started=time.time(),warmup={'R':[],'B':[]},rounds=[])
    store=lambda:core.save(dst/'record.json',record)
    store()
    try:
        engines,report=preflight(dst,q,tokens,original)
        record.update(report,status='WARMUP')
        files=get_events(dst);files.pop('record.json')
        record['preflight_files']=files;store()
        assert record['expected_per_request']==sum(original['calls'].values())
        pause=float(os.environ.get('VF015_PAUSE','0'));assert pause>=0
        record['pause']=pause
        def run(p):
            core.check_lock()
            if pause:time.sleep(pause)
            v=core.generate(engines[p],tokens,s,g)
            assert v['calls']==record['expected_per_request']
            return v
        old=JITFunction._do_compile;JITFunction._do_compile=forbid
        try:
            for _ in range(3):
                for p1 in q['compile_order'].replace('A','R'):
                    r=run(p1);assert r['ids']==original['rounds'][0]['B']['ids']
                    record['warmup'][p1].append(r['total'])
            record['status']='TIMING';store()
            for j,order in enumerate(q['pairs']):
                seq=order.replace('A','R')
                pair={k:run(k)for k in seq}
                pair.update(order=seq,equal=pair['R']['ids']==pair['B']['ids']==original['rounds'][j]['B']['ids'])
                record['rounds'].append(pair);store()
                assert pair['equal'],'generation differs from the matched main record'
                print(tag,j,seq,round(pair['R']['total'],4),round(pair['B']['total'],4),flush=True)
        finally:JITFunction._do_compile=old
        assert core.torch.equal(tokens.cpu(),host)
        assert len(record['rounds'])==10 and collections.Counter(x['order']for x in record['rounds'])=={'RB':5,'BR':5}
        for p1,e in engines.items():
            assert set(e.guard)<={'aten.empty.memory_format','aten.empty_like.default','aten.view.default'}
            assert not (e.out/'lowering').exists()
            assert len(e.compile_events)==(0 if p1=='R'else core.ready['arms'][p1]['kernels'])
        assert version()==version_pin and a.provenance()==core.source
        assert all(digest(dst/k)==h for k,h in files.items())
        assert admit(get,m)==approved
        result={k:st.median(v['R'][k]/v['B'][k]for v in record['rounds'])for k in ('total','prefill','ttft','decode')}
        record.update(status='PASS',finished=time.time(),metrics=result,normalized_x=1. if record['same_code_schedule']else result['total'],
            guards={k:e.guard for k,e in engines.items()})
        store();core.save(prior_path,dict(file=str((dst/'record.json').relative_to(OUT)),sha256=digest(dst/'record.json')))
        print('PASS RULE',tag,result,flush=True)
    except Exception:
        record.update(status='FAILED',error=traceback.format_exc());store();raise
def main(model):
    global core,a,JITFunction
    assert model in PINS['schedule']['models']
    approved=admit(get,model)
    version_pin=version()
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['TRITON_CACHE_DIR']=str(OUT/'tmp'/('start'+str(os.getpid())))
    sys.path.insert(0,str(MAIN))
    import measure as core
    import adapter15 as a
    from triton.runtime.jit import JITFunction
    assert Path(core.__file__).resolve()==MAIN/'measure.py'and core.X==OUT
    assert core.dev==1 and core.source==PINS['source']
    core.device_locks=a.lock_device(core.dev)
    core.lock_inos=[os.fstat(f.fileno()).st_ino for f in core.device_locks]
    admission=core.admission_status(core.dev)
    core.check_lock();core.torch.set_num_threads(6)
    _,qual=original_qualification(get,model)
    with core.torch.inference_mode():
        core.torch.npu.set_device(0);core.confirm_hardware()
        ids,versions=load_model(model,qual)
        for tag in approved['results']:
            measure_one(tag,ids,approved,version_pin,versions,admission)
            gc.collect();core.torch.npu.empty_cache()
if __name__=='__main__':
    assert len(sys.argv)==2,'pass one campaign model key'
    main(sys.argv[1])
