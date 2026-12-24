"""Unchanged upstream case builders, frozen launch adapters, untimed guards."""
import hashlib
import json
import sys
from pathlib import Path
from protocol import ROOT,PROFILES
from launch_contract import override

def prepare(a,r,original_run):
    import torch
    sys.path.insert(0,str(ROOT/'runtime'))
    import a5_core_ops as core,a5_adapter_common as common,a5_basic_ops as basic,a5_pointwise_ops as points
    op={'rmsnorm_affine':'rms_norm','layernorm':'layer_norm'}.get(a.op,a.op)
    shape=[a.m,4096,a.n] if op=='embedding' else [a.m,a.n]
    core.shape_plan=lambda _:[shape]*100
    common.shape_plan=core.shape_plan;common.context.__globals__['shape_plan']=core.shape_plan
    basic.shape_plan=core.shape_plan;points.shape_plan=core.shape_plan
    core.configure_compile_options(enable_vf_fusion=PROFILES[a.profile]['enable_vf_fusion'],vf_fusion_mode='ub-aware-max-parallel',vf_merge_level=0)
    module=basic if op in basic.OPS else points if op in points.OPS else core
    case=module.build_case(op,'fp16',1,'npu:0')
    if op=='embedding':case['contract'].update(actual_storage_shape=shape,coordinate_shape=[a.m,a.n],unique_index_count=int(case['cpu_inputs']['indices'].unique().numel()))
    captured=[];binaries=[]
    from triton.runtime.jit import JITFunction
    def launch(kernel,*args,**kw):
        kw.update(override(a.op,a.m,a.n,int(case['contract'].get('actual_vector_cores',56)),kernel.__name__,kw))
        kw.update(PROFILES[a.profile]);captured.append((kernel,args,dict(kw)))
        compiled=original_run(kernel,*args,**kw);binaries.append(hashlib.sha256(compiled.kernel).hexdigest());return compiled
    JITFunction.run=launch
    for tensor in case['outputs'].values():
        value=float('nan') if tensor.is_floating_point() else torch.iinfo(tensor.dtype).min
        tensor.copy_(torch.full(tensor.shape,value,dtype=tensor.dtype,device='cpu'))
    case['fn']();torch.npu.synchronize()
    def check():
        for key,tensor in case['outputs'].items():
            tol=case.get('output_tolerances',{}).get(key,{})
            actual=tensor.cpu().double();assert torch.isfinite(actual).all(), 'OUTPUT_NONFINITE'
            torch.testing.assert_close(actual,case['refs'][key].double(),rtol=tol.get('rtol',case.get('rtol',.002)),atol=tol.get('atol',case.get('atol',.002)),check_dtype=False)
        for key,tensor in case['device_inputs'].items():assert torch.equal(tensor.cpu(),case['cpu_inputs'][key]), 'INPUT_MUTATED '+key
    check()
    frozen=list(captured)
    assert frozen and len(frozen)==len(binaries)
    from protected_buffers import protect
    guards=protect(case,frozen,binaries,original_run)
    def bench():
        for kernel,args,kw in frozen:original_run(kernel,*args,**kw)
    hashes={k:hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for k,t in case['cpu_inputs'].items()}
    for source in case['sources']:assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()==source['sha256']
    r.update(correctness=True,adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources=case['sources'],contract=case['contract'],actual_shape=shape,input_hashes=hashes,
        input_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
        output_sentinel_validation=guards,necessary_gm_bytes=case['useful_bytes'],algorithmic_extra_read_bytes=case['additional_bytes'],
        elements=a.m*a.n,launches=[dict(kernel=k.__name__,grid=list(kw['grid']),options={x:y for x,y in kw.items() if isinstance(y,(int,float,str,bool))}) for k,_,kw in frozen])
    return bench,check
