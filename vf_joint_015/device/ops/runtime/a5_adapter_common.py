"""Shared A5 adapter plumbing; imports remain standard-library-only."""
import json
from pathlib import Path
from a5_core_ops import _module,_sources,_OPTIONS
ROOT=Path(__file__).resolve().parent

def shape_plan(op):return json.loads((ROOT/'shape_plans.json').read_text())[op]

def context(op,dtype,index,device):
    if str(device)!='npu:0':raise ValueError('A5 device0 only')
    if not 0<=index<100:raise ValueError(index)
    import torch,torch_npu,triton
    torch.npu.set_device(0)
    table={'fp32':torch.float32,'fp16':torch.float16,'fp8_e4m3fn':torch.float8_e4m3fn,'fp8_e5m2':torch.float8_e5m2}
    if dtype not in table:raise NotImplementedError('Requested genuine dtype unavailable '+str(dtype))
    gen=torch.Generator(device='cpu').manual_seed(20261020+index)
    cores=int(triton.runtime.driver.active.utils.get_device_properties('npu')['num_vectorcore'])
    return torch,triton,table[dtype],shape_plan(op)[index],gen,cores,dict(_OPTIONS)

def quant_ref(value,dt):
    if 'float8' in str(dt):return value.to(dt).double()
    return value.double()

def result(op,dtype,index,shape,cpu,dev,outputs,refs,fn,useful,extra,contract,source_keys,
           rtol,atol,output_tolerances=None,math_refs=None):
    contract.update(operator=op,seed=20261020+index,
                    evidence_status='CPU source/shape-contract adapter only; device compile/correctness unverified.',
                    timed_scope='Only direct original Triton JIT launch(es); buffers/metadata preallocated.',
                    input_policy='Actual CPU FP32 seed20261020+index then requested storage dtype; operation-specific distribution and layouts disclosed.',
                    native_vendor_compute_fallback=False,optimization_claim='Source provider adaptation only; no blanket950PR dedicated tuning claim.')
    return dict(fn=fn,outputs=outputs,refs=refs,cpu_inputs=cpu,device_inputs=dev,
                useful_bytes=useful,additional_bytes=extra,shape=shape,contract=contract,
                sources=_sources(source_keys),rtol=rtol,atol=atol,
                output_tolerances=output_tolerances or {},math_refs=math_refs or {})
