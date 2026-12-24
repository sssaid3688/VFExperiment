"""Paired D/C remeasurement of five short prompts only. No inferred data for other coordinates."""
import collections,json,math,os,shutil,statistics as st,sys,time,traceback
from pathlib import Path,PurePosixPath
import run_width as w
from rule_common import read,digest,sha,norm,pointer,filesystem,file_under
if not __debug__:raise RuntimeError('Assertions required')
HERE=Path(__file__).resolve().parent
assert HERE==w.HERE and w.PINS['schedule']['version']=='vf015-service-2'
WIDTH=Path(os.environ['VF015_WIDTH_OUT']).resolve()
assert Path(os.environ['VF015_WIDTH_OUT']).is_absolute()
assert WIDTH not in (w.OUT,*w.OUT.parents) and w.OUT not in WIDTH.parents
MODELS=('mistral','deepseek','yi','llama','olmo')
METRICS=('total','prefill','ttft','decode')
def tag_for(model):
    assert model in MODELS
    return model+'_b1_s128_g32'
def version():
    return dict(w.version(),**{n:digest(HERE/n)for n in ('static64.py','static64.sh')})
def dc(order):return order.replace('A','D').replace('B','C')
def receipt(tag,approved,fetch):
    model=tag.split('_')[0]
    assert tag==tag_for(model)
    qptr=approved['qualification'][model]
    main,orig,build=w.original_request(w.get,tag,qptr)
    p,r=pointer(fetch,'results/'+tag+'.json')
    assert approved['results'][tag]==main and r['main_result']==main and r['main_qualification']==qptr
    assert r['schema']=='vf015-width-1' and r['status']=='PASS'and r['device']==1
    assert r['roles']=={'R':'attention-rule','C':'prefill-width'} and r['bm']==32
    assert r['case']==build['case']and r['main_build']==w.PINS['ready'][tag]
    assert r['code']==w.version()and r['main_source']==build['source']==w.PINS['source']
    assert r['original_sha']==w.PINS['archive']and r['input_sha']==orig['input_sha']
    q=r['case'];assert (q['b'],q['s'],q['g'])==(1,128,32)
    cut=build['arms']['A']['cut'];count=cut*32
    assert r['expected_per_request']==count==sum(r['source_calls'].values())==sum(orig['calls'].values())
    assert r['admission']['locks']==2 and not r['admission']['conflicts']and len(r['reference_logits_sha'])==2
    assert [x['order']for x in r['rounds']]==[w.rc(s)for s in q['pairs']]
    assert collections.Counter(x['order']for x in r['rounds'])=={'RC':5,'CR':5}
    for arm in 'ABRC':
        assert set(r['guards'][arm])<=w.GUARD and r['checks'][arm]['cut']==cut
        for stage in ('prefill','decode'):
            x=r['checks'][arm][stage]
            assert x['pass_gate']and 0<=x['relative']<=.01 and x['cosine']>=.999
    for arm in 'RC':assert len(r['warmup'][arm])==3 and min(r['warmup'][arm])>0
    last=0
    for row,baseline in zip(r['rounds'],orig['rounds']):
        assert row['equal']and row['C']['ids']==row['R']['ids']==baseline['A']['ids']==baseline['B']['ids']
        for arm in row['order']:
            v=row[arm];assert v['calls']==count
            a,b,c,d=(v[k+'_ns'] for k in ('start','pre','first','end'))
            assert last<a<b<=c<d
            for k,ns in zip(METRICS,(d-a,b-a,c-a,d-c)):assert math.isclose(v[k],ns/1e6)
            last=d
    for k in METRICS:assert math.isclose(r['metrics'][k],st.median(x['R'][k]/x['C'][k]for x in r['rounds']))
    root=PurePosixPath(p['file']).parent
    assert root.parent==PurePosixPath('attempts')/tag and root.name.isdigit()
    def member(name):
        data=fetch(str(root/name))
        assert sha(data)==r['preflight_files'][name]
        return data
    for name in r['preflight_files']:member(name)
    prior={k:json.loads(member(k)) for k in ('bindings.json','A/calls.json','B/calls.json','R/calls.json',
        'C/calls.json','C/compile.json','C/objects.json','C/width.json')}
    details=prior['C/width.json'];h=details['jit_record']['binary']
    assert sha(member('C/native/'+h+'/kernel.o'))==sha(member('C/cache/image.npubin'))==h
    assert details['decision']==w.choose(*details['decision_input'])and details['decision']['bm']==32
    assert details['jit_record']['args'][10:]==[0,128,32,64,False]
    assert all(len(prior[k+'/calls.json'])==cut*2 for k in 'ABRC')
    assert prior['C/calls.json'][cut:]==prior['R/calls.json'][cut:]
    return p,r,orig,build,prior
def preserve(out):
    # The original command is a file. The feature records live beside it.
    h,=read(out/'objects.json')
    dest=out/'native'/h
    report=read(dest/'report.json')
    command=Path(report['upper_compiler_command']).resolve(strict=True)
    assert command.parent.parent==(out/'jit/B/compiler').resolve()
    assert digest(command)==digest(dest/'command.json')==report['upper_compiler_command_sha256']
    for name in ('compiler_input.mlir','launch_context.json','features.json.mlir','features.json',
                 'features.json.artifact.json','result.json'):
        src=file_under(command.parent,name);dst=dest/name
        if dst.exists():assert digest(dst)==digest(src)
        else:shutil.copyfile(src,dst)
        assert digest(dst)==digest(src)
    f=read(dest/'features.json');a=read(dest/'features.json.artifact.json');plan=a['plan']
    assert report['semantic_retention_gate']and read(dest/'result.json')['returncode']==a['returncode']==0
    assert not a['failure']and not a['identity_failure'] and a['feature_artifacts_bound']
    assert plan['id']=='staged'and plan['resource_gate']and plan['features']==f['features']
    assert digest(dest/'launch_context.json')==digest(dest/'context.json')==f['launch_context_sha256']
    assert digest(dest/'compiler_input.mlir')==read(dest/'context.json')['compiler_input_sha256']
    assert digest(dest/'features.json.mlir')==f['low_level_ir_sha256']
    assert plan['executed_binary_sha256']==plan['executable_code_sha256']==a['object_sha256']==h==digest(dest/'kernel.o')
    return h
def collected(dst):
    files=w.preflight_files(dst)
    p=dst/'D'
    more=[p/name for name in ('width.json','objects.json','compile.json','calls.json',
                            'cache/image.npubin','cache/group.json','cache/metadata.json')]
    more.extend((p/'jit/B').glob('*.launch.json'))
    more.extend(x for x in (p/'native').rglob('*')if x.is_file())
    files.update({f.relative_to(dst).as_posix():digest(f)for f in more})
    return files
def verify_replay(dst,old,prior,report):
    for name in ('reference_logits_sha','expected_per_request','checks','source_calls','rule_source_calls',
                 'rule_changed_calls','changed_calls','same_code_schedule','bm'):
        assert report[name]==old[name],('R/C replay',name)
    for name in ('bindings.json','A/calls.json','B/calls.json','R/calls.json'):
        assert read(dst/name)==prior[name],name
    before=prior['C/width.json'];now=read(dst/'C/width.json')
    for name in ('decision','decision_input','jit_route','trace_sources'):
        assert before[name]==now[name],name
    h0=before['jit_record']['binary'];h1=now['jit_record']['binary']
    prev=prior['C/objects.json'][h0];current=read(dst/'C/objects.json')[h1]
    # Preserve both full ELF hashes. Code, launch parameters and compiler options must coincide.
    for k in ('text','compiler','flags','kernel','guarded','contractions','vf'):
        assert prev[k]==current[k],k
    e0,=prior['C/compile.json'];e1,=read(dst/'C/compile.json')
    assert all(e0[k]==e1[k]for k in ('kernel','key','grid','ctx'))
    x=prior['C/calls.json'];y=read(dst/'C/calls.json')
    assert len(x)==len(y)
    for a,b in zip(x,y):
        if a['kernel']=='causal_attention':
            assert a['binary']==h0 and b['binary']==h1
            assert all(a[k]==b[k]for k in ('kernel','grid','args','params'))
        else:assert a==b
    return dict(prior_binary=h0,current_binary=h1,identical_binary=h0==h1,text=current['text'])

def preflight(dst,q,tokens,orig,old,prior):
    # Keep the exact first R invocation captured by the original width preflight.
    core=w.core;held={};compile_width=w.compile_width
    def hold(out,case,real,right,key):
        assert not held
        held.update(real=dict(real),key=key)
        return compile_width(out,case,real,right,key)
    w.compile_width=hold
    try:eng,report=w.preflight(dst,q,tokens,orig)
    finally:w.compile_width=compile_width
    replay=verify_replay(dst,old,prior,report)
    h_c=preserve(dst/'C')
    real=held['real'];key=held['key'];rule,c=eng['R'],eng['C'];cut=report['checks']['C']['cut']
    d=eng['D']=core.equip_case(core.Engine(dst,'D'),q,'static64')
    # Only D overrides the analytical width selection. All launch construction and cache isolation is shared.
    choose=w.choose
    def fixed(*x):
        assert list(x)==prior['C/width.json']['decision_input']and choose(*x)['bm']==32
        return dict(bm=64,bn=64,fixed=True)
    w.choose=fixed
    try:entry,details,obj=compile_width(d.out,q,real,eng['B'],key)
    finally:w.choose=choose
    del real['args']
    h_d=preserve(d.out)
    assert h_c==replay['current_binary']and h_d==entry[3]['binary']
    keys={id(v[3]):k for k,v in rule.fast.items()}
    fast,bindings,expected,sources,counts,_=w.splice(keys,rule,eng['B'],entry,cut,q['g'],prior['bindings.json']['objects'],obj)
    assert counts==report['source_calls']and sources==prior['C/width.json']['trace_sources']
    assert all(fast[k]is c.fast[k]for k in fast if k!=key)
    assert fast[key] is not c.fast[key]and fast[key][1]==c.fast[key][1]
    details.update(bindings=bindings,trace_sources=sources)
    core.save(d.out/'width.json',details)
    d.fast=fast;d.load_image=w.rr.forbid
    try:ck=w.rr.load_or_check(d,'D',tokens,q['s'],q['g'],real['t'],real['first'],real['second'])
    finally:del d.load_image
    assert d.records==expected and d.logical==c.logical==rule.logical and ck['cut']==cut
    assert d.records[cut:]==c.records[cut:]==rule.records[cut:]
    assert d.w is c.w and d.cos is c.cos and d.sin is c.sin and d.cache and d.cache is not c.cache
    assert not(d.compile_events or d.used or d.decisions)
    changes=0
    for i,(x,y)in enumerate(zip(d.records,c.records)):
        if x['kernel']!='causal_attention':
            assert x==y
            continue
        assert i<cut and x['kernel']==y['kernel'] and x['params']==y['params']
        assert x['args'][:12]==y['args'][:12] and x['args'][12:]==[64,64,False] and y['args'][12:]==[32,64,False]
        assert x['grid'][:2]==y['grid'][:2]and x['grid'][2]==2 and y['grid'][2]==4
        assert (x['binary'],y['binary'])==(h_d,h_c)
        changes+=1
    assert changes==counts['J']==core.hf.config.num_hidden_layers
    d.fast=dict(d.fast)
    assert type(c.fast)is type(d.fast)is dict and d.launch.__func__ is c.launch.__func__
    assert d.invoke.__func__ is c.invoke.__func__
    for e in eng.values():e.reset(q['s']+q['g'])
    report['checks']['D']=ck
    report.update(width_changed_calls=report['changed_calls'],changed_calls={'attention_kernel':changes},
                  bm={'D':64,'C':32},same_code_schedule=False,replay=replay)
    return eng,report
def measure_one(tag,ids,approved,pin,versions,health):
    # w.main owns all hardware checks, locks, checkpoint verification and model setup.
    core=w.core;model=tag.split('_')[0];fetch=filesystem(WIDTH)
    ptr,old,orig,core.ready,prior=receipt(tag,approved,fetch)
    assert versions==old['versions']and pin==w.version()
    w.rr.PINS_ATTEMPT=file_under(w.PRIOR,old['main_result']['file']).parent
    core.folder=w.PRIOR/'build'/tag/core.ready['folder']
    q=old['case'];s,g=q['s'],q['g']
    result=w.OUT/'results'/(tag+'.json')
    if result.exists():
        p,r=pointer(filesystem(w.OUT),'results/'+tag+'.json')
        assert r['status']=='PASS'and r['schema']=='vf015-static64-1'and r['case']==q
        assert r['width_result']==ptr and r['code']==version()and len(r['rounds'])==10
        assert collected(file_under(w.OUT,p['file']).parent)==r['preflight_files']
        print('ALREADY VERIFIED',tag);return
    host=ids[:s].view(1,s);tokens=host.npu()
    assert sha(host.numpy().tobytes())==old['input_sha']
    dst=w.OUT/'attempts'/tag/str(time.time_ns());dst.mkdir(parents=True)
    record={k:old[k]for k in ('case','main_result','main_qualification','main_build','main_source',
                                'input_sha','original_sha','versions','device')}
    record.update(schema='vf015-static64-1',roles={'D':'fixed-64','C':'prefill-width'},code=version(),width_result=ptr,
                  started=time.time(),status='PREFLIGHT',warmup={'D':[],'C':[]},rounds=[],admission=health,pid=os.getpid())
    store=lambda:core.save(dst/'record.json',record)
    store()
    try:
        core.check_lock()
        engines,report=preflight(dst,q,tokens,orig,old,prior)
        pause=float(os.environ.get('VF015_PAUSE',old['pause']))
        assert math.isfinite(pause) and pause>=0 and pause==old['pause']
        record.update(report,preflight_files=collected(dst),pause=pause,status='WARMUP')
        store()
        def run(arm):
            core.check_lock()
            if pause:time.sleep(pause)
            v=core.generate(engines[arm],tokens,s,g)
            assert v['calls']==old['expected_per_request']
            return v
        do=w.JITFunction._do_compile;w.JITFunction._do_compile=w.rr.forbid
        try:
            for _ in range(3):
                for arm in dc(q['compile_order']):
                    x=run(arm);assert x['ids']==old['rounds'][0]['C']['ids']
                    record['warmup'][arm].append(x['total'])
            record['status']='TIMING';store()
            for i,order in enumerate(q['pairs']):
                seq=dc(order);pair={k:run(k)for k in seq}
                assert seq==old['rounds'][i]['order'].replace('R','D')
                pair.update(order=seq,equal=pair['D']['ids']==pair['C']['ids']==old['rounds'][i]['C']['ids']==orig['rounds'][i]['B']['ids'])
                record['rounds'].append(pair);store()
                assert pair['equal'],'D or C generated different tokens'
                print(tag,i,seq,pair['D']['total'],pair['C']['total'],flush=True)
        finally:w.JITFunction._do_compile=do
        core.check_lock()
        assert collections.Counter(x['order']for x in record['rounds'])=={'DC':5,'CD':5}
        assert core.torch.equal(tokens.cpu(),host)and collected(dst)==record['preflight_files']
        for p,e in engines.items():
            assert set(e.guard)<=w.GUARD and not(e.out/'lowering').exists()
            assert len(e.compile_events)==(core.ready['arms'][p]['kernels']if p in 'AB'else 0)
        assert version()==record['code']and w.a.provenance()==core.source
        assert w.admit(w.get,model)==approved and receipt(tag,approved,fetch)[0]==ptr
        metrics={k:st.median(x['D'][k]/x['C'][k]for x in record['rounds'])for k in METRICS}
        record.update(status='PASS',finished=time.time(),guards={p:e.guard for p,e in engines.items()},
                      metrics=metrics,normalized_x=metrics['total'])
        store();core.save(result,dict(file=(dst/'record.json').relative_to(w.OUT).as_posix(),sha256=digest(dst/'record.json')))
        print('PASS D/C',tag,metrics,flush=True)
    except Exception:
        record.update(status='FAILED',error=traceback.format_exc());store();raise
def main(args):
    check=args[:1]==['--admit']
    if check:args=args[1:]
    assert len(args)==1,'static64.py [--admit] model'
    model=args[0];tag=tag_for(model)
    approved,_=w.admission(model,[tag])
    ptr=receipt(tag,approved,filesystem(WIDTH))[0]
    print('R/C VERIFIED',tag,ptr['sha256'],flush=True)
    if check:return
    previous=w.measure_one
    w.measure_one=measure_one
    try:w.main(model,[tag],False)
    finally:w.measure_one=previous
if __name__=='__main__':main(sys.argv[1:])
