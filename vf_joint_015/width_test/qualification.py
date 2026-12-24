"""Independent R and C checks on the same reference windows; never reuse a prior qualification."""
from pathlib import Path
import sys,os,hashlib,time,traceback
HERE=Path(__file__).resolve().parent
MAIN=Path(os.environ['VF015_MAIN']).resolve()
sys.path.insert(0,str(MAIN))
import measure as core,adapter15 as a,candidate_plugin as plugin,width_policy
from math import ceil
D=core.X
assert core.dev==1 and D!=MAIN/'runs' and core.source['candidate_plugin.py']=='8293a2722dc3ce24cc0f2a639970dcec92558e0e58dcca0296486821fa638cfc'
assert core.source['schedule']=='2fa462cba807fc83d8092a83ea12cadf61468697ee987014302efc5d0e028c47'
assert __debug__ and Path(width_policy.__file__).resolve()==HERE/'width_policy.py'
old_select=plugin.select;old_router=a.specialize
def version():
    return {**a.provenance(),'width_policy.py':a.sha(HERE/'width_policy.py'),'qualification.py':a.sha(__file__)}
core.source=version()
def route(e,fn,grid,args):
    # The input gate, physical-launch record and ABI checks of the main experiment also apply here.
    role=e.p
    def select(k,g,t,ctx):
        name=k.__name__
        if name=='attention_kernel' and t[5]>1:
            b,s,hq,hk,d,cap=t[4:10]
            assert ctx['phase']=='prefill' and t[10:15]==(0,s,16,64,False)
            if role=='A':ev={'bm':16,'bn':64,'kind':'fixed causal'}
            else:ev=width_policy.choose(b,s,hq,hk,d,cap)
            bm=ev['bm']
            return dict(fn=plugin.causal_attention,grid=(b,hq,ceil(s/bm)),args=(*t[:12],bm,64,False),tag='causal',evidence=ev)
        if name=='attention_kernel':
            assert t[5]==1 and ctx['phase']=='decode'
            if t[6]>t[7]:
                return dict(fn=plugin.grouped_decode,grid=(t[4],t[7],ceil((t[6]//t[7])/16)),args=t,tag='group',
                    evidence={'kind':'same KV head'})
            return None
        if role=='B'and ctx['phase']=='prefill' and name in ('act_fwd','vector_kernel'):
            return old_select(k,g,t,ctx)
        return None
    try:
        plugin.select=select
        e.p='B'
        return old_router(e,fn,grid,args)
    finally:e.p=role;plugin.select=old_select
def main(model):
    assert model in a.SCHED['models']
    core.m=model
    a.inputs_checked(model)
    core.device_locks=a.lock_device(core.dev)
    core.lock_inos=[os.fstat(f.fileno()).st_ino for f in core.device_locks]
    core.admission=core.admission_status(core.dev)
    os.environ['TRITON_CACHE_DIR']=str(D/'tmp'/('qual'+str(os.getpid())))
    core.torch.set_num_threads(6)
    assert not (D/'qualification'/model/'pass.json').exists()
    a.specialize=route
    a.LABELS={'A':'R-fixed-attention','B':'C-width-model'}
    with core.torch.inference_mode():
        core.torch.npu.set_device(0);core.confirm_hardware()
        core.qualify_model()
    assert version()==core.source
    ptr=a.read(D/'qualification'/model/'pass.json')
    assert a.sha(D/ptr['file'])==ptr['sha256']
    q=a.read(D/ptr['file'])
    assert q['source']==core.source and q['roles']==a.LABELS and len(q['windows'])==32
    assert all(w['arms']['A']['logits_sha']==w['arms']['B']['logits_sha']for w in q['windows'])
    a.save(D/'verified'/(model+'.json'),dict(qualification=ptr,admission=core.admission))
    print('QUALIFIED',model,q['quality'],flush=True)
if __name__=='__main__':main(sys.argv[1])
