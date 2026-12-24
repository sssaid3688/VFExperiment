"""One development coordinate and eight guarded fixed-policy launches. No fitting."""
from pathlib import Path
import qc
qc.require(__debug__, 'do not disable numerical assertions')
import os,sys,fcntl,hashlib,collections,math,statistics,types,importlib.util
J=Path(__file__).resolve().parent;R=Path('@VF_STUDY_ROOT@');O=J/'ops'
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
assert sys.argv[1]=='out' and plan['arms']==list(qc.ARMS)
dev=os.environ['VF_DEVICE_ID'];assert dev==os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0'
lock=Path('@VF_LOCK_ROOT@/device0.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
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
 opts=qc.flags(p)
 alias='B' if opts['enable-vf-fusion']=='true' else 'A'
 compiler=cfg['arms']['B']['compiler']
 assert compiler['sha256']==qc.HASH and opts==plan['flags'][p]
 config=dict(compiler=compiler,flags=opts)
 cfg['arms']={alias:config}
 cfg['managed_options']=sorted(set(cfg['managed_options'])|set(qc.flags('staged')))
 cfg['experiment_role']='VF011_FIXED_STANDALONE_EXTENSION'
 local_config=out/'config.json'
 save(local_config,cfg)
 os.environ.update(VF_STUDY_CONFIG=str(local_config),VF_PROFILE=alias,VF_CASE_DIR=str(out),TRITON_CACHE_DIR=str(out/'cache'))
 def run(k,*args,**kw):
  k.cache=pools.setdefault(k,collections.defaultdict(dict))
  if k not in recorded:
   wrapped=dict(kw);wrapped['grid']=base.GridOnce(kw['grid'])
   native=JITFunction._do_compile
   def compile_one(kernel,key,signature,device,backend,target,constants,options,attrs,warmup):
    bound,*_=kernel.binder(*args,**{a:b for a,b in kw.items() if a not in ('grid','warmup')})
    c=base.assemble_context(kernel.__name__,signature,constants,bound,wrapped['grid'](bound),base.runtime_bindings(),hashlib.sha256(kernel.src.encode()).hexdigest())
    c.update(runtime_value_scope={'kind':'dynamic_runtime','fixed_entry_argument_indices':[],'reason':'standalone diagnostic; no specialization assumptions'},actual_frontend_cache_key=key)
    f=out/(kernel.__name__+'.launch.json');save(f,c);os.environ['VF_PLAN_CONTEXT_SOURCE']=str(f)
    return native(kernel,key,signature,device,backend,target,constants,options,attrs,warmup)
   JITFunction._do_compile=compile_one
   try:obj=orig(k,*args,**wrapped)
   finally:JITFunction._do_compile=native
   recorded[k]=obj;objs.add(hashlib.sha256(obj.kernel).hexdigest())
   return obj
  obj=orig(k,*args,**kw);assert obj is recorded[k];return obj
 recorded={};r={};a=types.SimpleNamespace(out=out,op=op,m=m,n=n,profile=alias)
 def audit_op(directory):
  assert directory==out
  ids={read(f)['object_sha256'] for f in directory.glob('lowering/calls/*/report.json') if read(f)['semantic_retention_gate']}
  assert ids==objs and ids
  return dict(executed=sorted(ids),diagnostic=True)
 import jit_isolation
 jit_isolation.proof=audit_op
 if op in ('silu','softmax'):bench,check=core(a,r,run)
 else:
  try:bench,check=expanded_extension.prepare(a,r,run,extension_prepare.prepare)
  finally:save(out/'checks.json',r)
 assert read(local_config)['arms'][alias]==config
 reports=[]
 for f in out.glob('lowering/calls/*/report.json'):
  rep=read(f)
  if rep.get('object_sha256') not in objs:continue
  assert rep['semantic_retention_gate'] and sha(f.parent/'kernel.o')==rep['object_sha256']
  cmd=read(rep['upper_compiler_command'])
  assert cmd['binary']==compiler['path'] and cmd['profile']==alias
  r['support_fallback']=qc.check_native(out,rep,cmd,p)
  assert cmd['sha256']==config['compiler']['sha256'] and cmd['enforced_options']==config['flags']
  ir=(f.parent/'original.mlir').read_text()
  import re
  reports.append(dict(binary=rep['object_sha256'],compiler=cmd['sha256'],flags=cmd['enforced_options'],vf_calls=len(re.findall(r'call @.*outlined_vf_',ir)),contractions=sum(int(x) for x in re.findall('vf_plan_contractions = ([0-9]+)',ir))))
 assert {a['binary'] for a in reports}==objs and objs
 r.update(native=reports,binaries=sorted(objs));result['arms'][p]=r
 qc.check_arm(r,p,ref)
 save(dest/'result.json',result);print(op,p,'PASS',flush=True)
 return dict(bench=bench,check=check)
prepared={p:prepare(p) for p in qc.ARMS}
for record in result['arms'].values():
 assert launch_contract.clean_launches(record['launches'])==launch_contract.clean_launches(result['arms']['p0']['launches'])
with torch.npu.stream(torch.npu.Stream()):
 timing=paired_graph_time(torch,prepared)
result.update(status='PASS',timing=timing,summary=qc.summarize(timing,result['arms']))
save(dest/'result.json',result)
print(op,m,n,'ALL_ARMS_PASS')
