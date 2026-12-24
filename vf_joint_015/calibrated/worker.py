"""One development coordinate and paired fixed and model-selected launches. No fitting."""
from pathlib import Path
import qc
qc.require(__debug__, 'do not disable numerical assertions')
import os,sys,fcntl,hashlib,collections,math,statistics,types,importlib.util
import time, re, json, random
J=Path(__file__).resolve().parent
sys.path.insert(0,str(J))
import cost,space
R=Path('@VF_STUDY_ROOT@');O=J/'ops'
sys.path[:0]=[str(R),str(O),str(O/'harness'),str(R/'sources/ops/utils')]
import protocol
from protocol import PROFILES,save
from model_runtime.common import read,sha,verify_bindings
from model_runtime.context import verify_prepared
verify_prepared()
protocol.ROOT=O
from model_runtime import base_launch as base
import expanded_extension,extension_prepare,launch_contract
from protected_buffers import protect
from event_timing import paired_graph_time
op=sys.argv[2];m,n=map(int,sys.argv[3:5]);dest=J/sys.argv[1]/(op+'_'+str(m)+'_'+str(n));dest.mkdir(parents=True)
plan=read(J/'plan.json')
ref=plan['cases'][dest.name]['ref']
case=read(J/'schedule.json')['cases'][dest.name]
job=dict(operator=op,shape=[m,n],dtype='float16',test='VF015-frozen-input')
save(dest/'job.json',job)
assert sys.argv[1]=='out' and plan['arms']==list(qc.ARMS)
dev=os.environ['VF_DEVICE_ID'];assert dev==os.environ['ASCEND_RT_VISIBLE_DEVICES']==case['device']
compiled_ms={}
assert os.environ['VF_STUDY_ROOT']==str(R)
lock=Path('@VF_LOCK_ROOT@/device{}.lock'.format(dev)).open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(VF_STANDALONE='development',TRITON_CACHE_DIR=str(dest/'cache'))
import torch,torch_npu,triton
import triton.backends.ascend.utils as au
from triton.backends import backends
from triton.runtime.jit import JITFunction
torch.set_num_threads(4);torch.npu.set_device(0)
def resolve():return str(J/'bin/bishengir-compile'),os.environ.copy()
au._get_npucompiler_path=resolve
for b in backends.values():
 if b.compiler.__module__=='ascend':b.compiler.add_stages.__globals__['_get_npucompiler_path']=resolve
orig=JITFunction.run
def core(a,r,run):
 src=R/'sources/ops/ops/kernels/silu/src/silu_triton.py' if op=='silu' else J/'softmax_triton.py'
 spec=importlib.util.spec_from_file_location('frozen_op',src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 cpu=torch.randn(m,n,generator=torch.Generator().manual_seed(20261207+m*10000+n+1000003)).half()
 x=cpu.npu();y=torch.full_like(x,float('nan'));grid=(mod.get_soc_info()['num_vectorcore'],1,1)
 z=cpu.double()
 if op=='silu':
  kernel=mod.silu_triton;args=(x,y,m*n);kw=dict(BLOCK_SIZE=4096,TASKS=triton.cdiv(m*n,4096));ref=z/(1+torch.exp(-z))
 else:
  kernel=mod.softmax_single_block if n<=1024 else mod.softmax_multi_block
  args=(x,n,y,n,m,n);kw=dict(BLOCK_ROWS=1,BLOCK_COLS=min(1024,n));ref=z.softmax(-1)
 kw.update(grid=grid,warmup=False,**PROFILES[a.profile])
 def bench():return run(kernel,*args,**kw)
 obj=bench();torch.npu.synchronize()
 def check():
  assert torch.equal(x.cpu(),cpu) and torch.isfinite(y.cpu()).all()
  torch.testing.assert_close(y.cpu().double(),ref,atol=.002,rtol=.002)
 check()
 case=dict(device_inputs={'x':x},cpu_inputs={'x':cpu},outputs={'y':y},refs={'y':ref})
 guards=protect(case,[(kernel,args,kw)],[hashlib.sha256(obj.kernel).hexdigest()],run)
 r.update(source_sha256=sha(src),input_sha256=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),launches=[dict(kernel=kernel.__name__,grid=grid,options=kw)],output_sentinel_validation=guards)
 return bench,check
result=dict(operator=op,shape=[m,n],status='PREP',arms={},diagnostic_only=True,device=dev)
def prepare(p):
 out=dest/p;out.mkdir();pools={};objs=set()
 cfg=read(R/'model_native_config.json')
 spec=specs[p];override=spec['override'];cfg['explicit_plan']=spec['plan']
 opts=qc.flags(spec['plan'])
 cfg.update(selection=p,experiment_role='VF015_fixed_operator',launch_value_policy='fixed_operator_case')
 contexts={}
 call_ms=[]
 cfg['output_root']=str(dest)
 alias='B' if opts['enable-vf-fusion']=='true' else 'A'
 compiler=cfg['arms']['B']['compiler']
 assert compiler['sha256']==qc.HASH and opts==plan['flags'][spec['plan']]
 config=dict(compiler=compiler,flags=opts)
 cfg['arms']={alias:config}
 cfg['managed_options']=sorted(set(cfg['managed_options'])|set(qc.flags('staged')))
 cfg['selector_sha256']=sha(J/'cost.py')
 local_config=out/'config.json'
 save(local_config,cfg)
 os.environ.update(VF_STUDY_CONFIG=str(local_config),VF_PROFILE=alias,VF_CASE_DIR=str(out),TRITON_CACHE_DIR=str(out/'cache'))
 def run(k,*args,**kw):
  kw.update(override)
  if 'grid' in override:kw['grid']=tuple(override['grid'])
  k.cache=pools.setdefault(k,collections.defaultdict(dict))
  if k not in recorded:
   wrapped=dict(kw);wrapped['grid']=base.GridOnce(kw['grid'])
   native=JITFunction._do_compile
   def compile_one(kernel,key,signature,device,backend,target,constants,options,attrs,warmup):
    bound,*_=kernel.binder(*args,**{a:b for a,b in kw.items() if a not in ('grid','warmup')})
    c=base.assemble_context(kernel.__name__,signature,constants,bound,wrapped['grid'](bound),base.runtime_bindings(),hashlib.sha256(kernel.src.encode()).hexdigest())
    c.update(actual_frontend_cache_key=key)
    # This process executes exactly one operator shape. Verify invariance at each cached call below.
    paths=[local_config,dest/'job.json',Path(base.__file__),J/'worker.py',J/'dispatch.py',J/'cost.py',J/'space.py',J/'schedule.json',
           J/'softmax_triton.py',Path(expanded_extension.__file__),Path(extension_prepare.__file__),
           Path(jit_isolation.__file__),Path(sys.modules['protected_buffers'].__file__),
           R/'sources/ops/ops/kernels/silu/src/silu_triton.py']
    bindings={str(x.resolve()):dict(path=str(x.resolve()),sha256=sha(x))for x in paths}
    fixed=[q['entry_argument_index']for q in c['runtime_abi_signature']if not q['type'].startswith('*')]
    contract=dict(schema='vf-fixed-operator-call-contract-v2',case=job,launch_signature=c['launch_signature'],
      scalar_arguments={str(i):c['scalar_arguments'][str(i)]for i in fixed},source_bindings=bindings,
      capture_guard_active=True,basis='per-arm cached launch validation of grid, argument scalars and tensor metadata',
      measurement_scope='one fixed operator, one launch signature')
    scope_file=out/'closure.json';save(scope_file,contract)
    bindings={**bindings,str(scope_file):dict(path=str(scope_file),sha256=sha(scope_file))}
    c['runtime_value_scope']=dict(kind='fixed_call_closure',fixed_entry_argument_indices=fixed,
      contract_path=str(scope_file),contract_sha256=sha(scope_file),source_bindings=bindings,capture_guard_active=True)
    contexts[k]=c
    f=out/(kernel.__name__+'.launch.json');save(f,c);os.environ['VF_PLAN_CONTEXT_SOURCE']=str(f)
    t0=time.perf_counter_ns()
    compiled=native(kernel,key,signature,device,backend,target,constants,options,attrs,warmup)
    call_ms.append((time.perf_counter_ns()-t0)/1e6)
    assert int(getattr(compiled.metadata,'coalesce_factor',1) or 1)==1
    return compiled
   JITFunction._do_compile=compile_one
   try:obj=orig(k,*args,**wrapped)
   finally:JITFunction._do_compile=native
   recorded[k]=obj;objs.add(hashlib.sha256(obj.kernel).hexdigest())
   return obj
  c=contexts[k];bound,*_=k.binder(*args,**{a:b for a,b in kw.items() if a not in ('grid','warmup')})
  wrapped=dict(kw);wrapped['grid']=base.GridOnce(kw['grid'])
  assert list(wrapped['grid'](bound))==c['grid']
  for item in c['runtime_abi_signature']:
   name=item['name']
   if item['type'].startswith('*'):
    actual=base.describe(bound[name]);wanted=c['launch_signature']['arguments'][name]
    # Sentinel passes intentionally use an aligned offset into a larger allocation.
    if isinstance(actual,dict) and actual.get('kind')=='tensor':
     assert actual['storage_offset'] in (wanted['storage_offset'],262144+wanted['storage_offset'])
     actual['storage_offset']=wanted['storage_offset']
    assert actual==wanted,(name,actual,wanted)
   else:
    assert base.scalar_abi_value(bound[name],item['type'])==c['scalar_arguments'][str(item['entry_argument_index'])]
  obj=orig(k,*args,**wrapped);assert obj is recorded[k];return obj
 recorded={};r={};a=types.SimpleNamespace(out=out,op=op,m=m,n=n,profile=alias)
 def audit_op(directory):
  assert directory==out
  ids={read(f)['object_sha256'] for f in directory.glob('lowering/calls/*/report.json') if read(f)['semantic_retention_gate']}
  assert objs and objs.issubset(ids)
  sel=read(out/'selection.json')
  assert objs=={sel['delivered']}
  return dict(executed=sorted(objs),diagnostic=True)
 import jit_isolation
 jit_isolation.proof=audit_op
 if op in ('silu','softmax'):bench,check=core(a,r,run)
 else:
  try:bench,check=expanded_extension.prepare(a,r,run,extension_prepare.prepare)
  finally:save(out/'checks.json',r)
 assert read(local_config)['arms'][alias]==config
 assert len(call_ms)==1
 sel=read(out/'selection.json')
 assert sel['model_sha256']==sha(J/'cost.py') and sel['policy']==p
 winner=sel['decision']['selected']
 assert sel['delivered']==sel['objects'][winner]['sha256']
 reports=[]
 native_ids=set()
 for f in out.glob('lowering/calls/*/report.json'):
  rep=read(f)
  cmdpath=Path(rep['upper_compiler_command'])
  role=cmdpath.parent.name
  assert role in sel['objects'] and cmdpath.resolve()==(out/'compiler'/role/'command.json').resolve()
  assert rep['object_sha256']==sel['objects'][role]['sha256'] and role not in native_ids
  native_ids.add(role)
  assert rep['semantic_retention_gate'] and sha(f.parent/'kernel.o')==rep['object_sha256']
  cmd=read(rep['upper_compiler_command'])
  assert cmd['binary']==compiler['path'] and cmd['profile']==alias
  rejected=qc.check_native(out,rep,cmd,role)
  assert rejected==bool(sel['objects'][role]['support_rejection'])
  assert sha(cmdpath.parent/'features.json')==sel['objects'][role]['feature_sha256']
  if role!=winner:continue
  r['support_fallback']=rejected
  assert cmd['sha256']==config['compiler']['sha256'] and cmd['enforced_options']==qc.flags(winner)
  ir=(f.parent/'original.mlir').read_text()
  import re
  reports.append(dict(binary=rep['object_sha256'],compiler=cmd['sha256'],flags=cmd['enforced_options'],vf_calls=len(re.findall(r'call @.*outlined_vf_',ir)),contractions=sum(int(x) for x in re.findall('vf_plan_contractions = ([0-9]+)',ir))))
 assert {a['binary'] for a in reports}==objs and objs
 r.update(native=reports,binaries=sorted(objs));result['arms'][p]=r
 assert native_ids==set(sel['objects'])
 r.update(selection=sel,jit_ms=call_ms[0])
 # The original builder still records its intended grid. Verify it, then audit the effective grid.
 qc.check_arm(r,winner,ref)
 import copy
 r['original_launches']=copy.deepcopy(r['launches'])
 expected=copy.deepcopy(ref)
 for key,value in override.items():
  if key=='grid':
   r['launches'][0]['grid']=value
   expected['grid']=value
   if key not in expected['options']:continue
  assert key in expected['options']
  expected['options'][key]=value
  r['launches'][0]['options'][key]=value
 qc.check_arm(r,winner,expected)
 context,=contexts.values()
 assert list(context['grid'])==base.canonical_grid(expected['grid'])
 for field,value in override.items():
  if field!='grid':assert context['launch_signature']['arguments'][field]==value
 r['layout']=spec['layout']
 r['effective_context']=context['launch_signature']
 r['override']=override
 save(dest/'result.json',result);print(op,p,'PASS',flush=True)
 def execute():
  if os.environ.get('VF_CASE_DIR')!=str(out):
   os.environ.update(VF_CASE_DIR=str(out),VF_PROFILE=alias,VF_STUDY_CONFIG=str(local_config),TRITON_CACHE_DIR=str(out/'cache'))
  return bench()
 return dict(bench=execute,check=check)


specs=space.variants(op,m,n,ref)
assert specs==case['specs']
records={};prepared={}
def register(p):
 prepared[p]=prepare(p);r=result['arms'][p]
 sel=r['selection'];name=sel['decision']['selected']
 o=sel['objects'][name]
 records[p]=dict(features=o['features'],layout=r['layout'],eligible=name!='p0' and o['verified'] and not r['support_fallback'])
for p in case['compile_order']:register(p)
assert not result['arms']['fixed']['support_fallback']
t0=time.perf_counter_ns()
decision=cost.select(records)
model=decision['model']
score_us=(time.perf_counter_ns()-t0)/1e3
assert not result['arms'][model]['support_fallback']
structure='structure' if 'structure' in specs else 'fixed'
assert not result['arms'][structure]['support_fallback']
same_tile=cost.select({k:v for k,v in records.items() if not specs[k]['override']})['model']
arms=dict(p0='p0',fixed='fixed',structure=structure,traffic=decision['traffic'],model=model,original_tile=same_tile)
# Freeze the model decision before building the chosen-geometry, no-VF control.
save(dest/'choice.json',dict(specs=specs,decision=decision,records=records,roles=arms,score_us=score_us))
if specs[model]['override']:
 specs['matched']={**specs[model],'plan':'p0'}
 register('matched')
 arms['matched']='matched'
else:arms['matched']='p0'
for left,right in [('fixed','p0'),(model,arms['matched'])]:
 x,y=[result['arms'][k] for k in [left,right]]
 assert launch_contract.clean_launches(x['launches'])==launch_contract.clean_launches(y['launches'])
 assert x['input_sha256']==y['input_sha256']
 assert x['selection']['common_ir_sha256']==y['selection']['common_ir_sha256']
names=list(prepared)
result.update(decision=decision,roles=arms,score_us=score_us,order=names)
save(dest/'before_timer.json',result)
with torch.npu.stream(torch.npu.Stream()):
 timing=paired_graph_time(torch,prepared,seed=case['seed'])
assert len(timing['schedule'])==10 and timing['calls_per_replay']==1000
for p in names:
 assert len(timing['rounds'][p])==10
 for x in timing['rounds'][p]:
  assert x['device_ms']>=100 and math.isclose(x['latency_us'],1000*x['device_ms']/x['iterations'])
ratios={k:statistics.geometric_mean(x['latency_us']/y['latency_us'] for x,y in zip(timing['rounds'][v],timing['rounds'][model])) for k,v in arms.items()}
result.update(status='PASS',timing=timing,raw_x=ratios['fixed'],ratios=ratios,selected=model)
save(dest/'result.json',result)
print(op,m,n,'PASS',model,ratios,flush=True)
