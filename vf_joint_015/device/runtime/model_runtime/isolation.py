"""Actual JIT key capture, isolated arms, and zero-extra-binder timed dispatch."""
import collections
import hashlib
import os
from pathlib import Path
from .common import digest,read,save,sha
from . import scope
from .native_proof import prove

VERSION='model-classified-isolation-v2'
_active=None
_receipts=collections.defaultdict(dict)
_compiled={}
_signatures={}
_mode='qualification'
_observer=None
_manifest=None


def set_mode(mode, observer=None, manifest=None):
    global _mode,_observer,_manifest
    if mode not in ('qualification','trace','warmup','timed'):raise ValueError('unknown runtime mode')
    _mode,_observer,_manifest=mode,observer,manifest


class Bucket(dict):
    def get(self,key,default=None):
        self.last_key=key
        value=super().get(key,default)
        if _mode=='timed' and value is default:
            raise RuntimeError('unexpected frontend key/JIT miss during timed generation')
        return value


def install():
    from triton.runtime.jit import JITFunction
    import inspect
    from .frontend_safety import install as install_frontend_safety
    install_frontend_safety()
    if sha(inspect.getfile(JITFunction))!='8f170a849331e9ce75b0d2d05e0bcd6ad2f9de838bfb277e823617982d672aad':
        raise RuntimeError('installed frontend cache-key implementation is not the reviewed source')
    if not hasattr(JITFunction,'_vf_model_true_run'):
        JITFunction._vf_model_true_run=JITFunction.run
        JITFunction._vf_model_true_compile=JITFunction._do_compile
    JITFunction.run=isolated_run;JITFunction._do_compile=compile_with_context
    return isolated_run


def compile_with_context(kernel,key,signature,device,backend,target,constants,options,attrs,warmup):
    from triton.runtime.jit import JITFunction
    from . import base_launch as base
    if _mode=='timed':raise RuntimeError('timed compilation prohibited')
    if _active is None or _active['kernel'] is not kernel:raise RuntimeError('missing actual model launch')
    args,kwargs,token=_active['args'],_active['kwargs'],_active['token']
    bound,*_=kernel.binder(*args,**{k:v for k,v in kwargs.items() if k not in ('grid','warmup')})
    context=base.assemble_context(kernel.__name__,signature,constants,bound,kwargs['grid'](bound),
        base.runtime_bindings(),hashlib.sha256(kernel.src.encode()).hexdigest())
    context['actual_frontend_cache_key']=key
    # The upstream launcher can coalesce its grid. Until the actual frontend
    # metadata was traced, the base helper's factor=1 is not a proof.
    context['coalesce_factor']=None
    context['runtime_value_scope']=scope.scope_for_compile(context,key,_manifest) if _manifest else {'kind':'dynamic_runtime','fixed_entry_argument_indices':[],'reason':'unqualified or P0-trace compilation'}
    from .mixed_guard import guard
    guard(kernel.src,context)
    context['model_phase']=_mode
    path=Path(token[1])/'launch_contexts'/(digest(context)+'.json');save(path,context)
    old=os.environ.get('VF_PLAN_CONTEXT_SOURCE');os.environ['VF_PLAN_CONTEXT_SOURCE']=str(path)
    _signatures[(token,id(kernel),key)]=(signature,constants,context['launch_signature']['source_sha256'])
    try:
        compiled=JITFunction._vf_model_true_compile(kernel,key,signature,device,backend,target,constants,options,attrs,warmup)
        safety=getattr(compiled.metadata,'vf_model_frontend_safety',None)
        from .frontend_safety import verify_metadata
        verify_metadata(safety)
        if safety.get('applied'):
            receipt=prove(compiled,token[0],Path(token[1]),read(os.environ['VF_STUDY_CONFIG']),_mode=='trace')
            _compiled[(token,id(compiled))]=receipt;_receipts[token[1]][receipt['path']]=receipt
        return compiled
    finally:
        if old is None:os.environ.pop('VF_PLAN_CONTEXT_SOURCE',None)
        else:os.environ['VF_PLAN_CONTEXT_SOURCE']=old


def isolated_run(kernel,*args,**kwargs):
    global _active
    from triton.runtime.jit import JITFunction
    arm=os.environ['VF_PROFILE'];out=os.environ['VF_CASE_DIR'];token=(arm,out)
    pools=getattr(kernel,'_vf_model_caches',None)
    if pools is None:kernel._vf_model_caches={};pools=kernel._vf_model_caches
    if token not in pools:pools[token]=collections.defaultdict(Bucket)
    kernel.cache=pools[token]
    os.environ['TRITON_CACHE_DIR']=str(Path(out)/'cache')
    if _mode=='timed':
        compiled=JITFunction._vf_model_true_run(kernel,*args,**kwargs)
        if compiled is not None and (token,id(compiled)) not in _compiled:
            raise RuntimeError('unproved compiled object encountered during timing')
        return compiled
    from . import base_launch as base
    wrapped=dict(kwargs);wrapped['grid']=base.GridOnce(kwargs['grid'])
    previous=_active;_active={'kernel':kernel,'args':args,'kwargs':wrapped,'token':token}
    try:compiled=JITFunction._vf_model_true_run(kernel,*args,**wrapped)
    finally:_active=previous
    if compiled is None:return None
    metadata={'coalesce_factor':int(getattr(compiled.metadata,'coalesce_factor',1) or 1),
              'coalesce_axis':int(getattr(compiled.metadata,'coalesce_axis',-1))}
    receipt=_compiled.get((token,id(compiled)))
    if receipt is None:
        config=read(os.environ['VF_STUDY_CONFIG'])
        receipt=prove(compiled,arm,Path(out),config,_mode=='trace')
        _compiled[(token,id(compiled))]=receipt;_receipts[out][receipt['path']]=receipt
    if _manifest is not None or _observer is not None:
        matching=[b.last_key for b in kernel.cache.values() if getattr(b,'last_key',None) is not None and b.get(b.last_key) is compiled]
        if len(matching)!=1:raise RuntimeError('ambiguous actual model cache key')
        key=matching[0];signature,constants,source=_signatures[(token,id(kernel),key)]
        if _manifest is not None:
            item=_manifest['contracts'].get(scope.identity(source,key))
            if item is None:raise RuntimeError('untraced actual frontend key')
            contract=read(item['path'])
            if metadata!=contract.get('frontend_launch_metadata'):
                raise RuntimeError('actual frontend launch metadata differs from P0 trace')
            if (not item['geometry_eligible'] or receipt.get('mixed_guard')) and receipt['binary_sha256']!=contract['p0_binary_sha256']:
                raise RuntimeError('unproved launch geometry did not deliver the exact P0 object')
    if _observer is not None:
        # The key comes from the installed JIT's actual dict.get operation.
        bound,*_=kernel.binder(*args,**{k:v for k,v in wrapped.items() if k not in ('grid','warmup')})
        context=base.assemble_context(kernel.__name__,signature,constants,bound,wrapped['grid'](bound),base.runtime_bindings(),source)
        scope.bind_frontend_metadata(context,metadata)
        safety=getattr(compiled.metadata,'vf_model_frontend_safety',{})
        if safety:
            from .frontend_safety import derived_context
            context=derived_context(context,safety)
        _observer.observe(key,context,receipt['binary_sha256'])
    return compiled


def proof(out):
    from protocol import ROOT
    items=list(_receipts[str(out)].values())
    if not items:raise RuntimeError('no actual model binary receipts')
    return {'version':VERSION,'receipts':items,'isolation_source_sha256':sha(ROOT/'jit_isolation.py')}
