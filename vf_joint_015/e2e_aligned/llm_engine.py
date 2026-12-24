from pathlib import Path
import os,sys,collections,hashlib,json,re,subprocess,time
D=Path(__file__).resolve().parent
F=D.parent/'@VF_011_NAME@'
R=Path(os.environ['VF_STUDY_ROOT'])
import torch,torch_npu,triton
import triton.backends.ascend.utils as au
from triton.backends import backends
from triton.runtime.jit import JITFunction
from model_runtime import base_launch as base
from protocol import save,PROFILES
from triton_guard import OnlyTriton
import llm_kernels as k
from model_runtime import frontend_safety,mixed_guard
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
read=lambda path:json.loads(Path(path).read_bytes())
import adapter15 as a15
cfg,guard_flags=a15.settings()
def resolve():return str(R/'bin/bishengir-compile'),os.environ.copy()
au._get_npucompiler_path=resolve
for backend in backends.values():
 if backend.compiler.__module__=='ascend':backend.compiler.add_stages.__globals__['_get_npucompiler_path']=resolve

frontend_safety.install()
OFFLINE=os.environ.get('VF13_HOST_BUILD')=='1'
target_info=read(a15.I/'target.json')
if OFFLINE:
 # Host-only JIT target from the previous actual 950PR launch. Runtime must recheck it.
 from triton.backends.compiler import GPUTarget
 from triton.runtime.driver import driver
 from triton.backends.ascend.driver import NPUUtils
 class BuildTarget:
  def get_current_target(self):return GPUTarget(**target_info['target'])
  def get_current_device(self):return 0
  def get_current_stream(self,device):return None
 driver.set_active(BuildTarget())
 NPUUtils.get_arch=lambda self:target_info['target']['arch']
 for group in ('frontend','cann'):
  for name,h in target_info['bindings'][group]['binding_files'].items():assert sha(name)==h
def confirm_hardware():
 from triton.runtime.driver import driver
 assert not OFFLINE and vars(driver.active.get_current_target())==target_info['target']
 assert base.runtime_bindings()==target_info['bindings']
def transfer(x):return x if OFFLINE else x.npu()

def bind(root,p):
 out=root/p;out.mkdir(exist_ok=True)
 os.environ.update(VF_PROFILE='B',VF_CASE_DIR=str(out),TRITON_CACHE_DIR=str(out/'cache'))
 return out
class Engine:
 def __init__(self,root,p):
  self.p=p;self.root=root;self.out=bind(root,p)
  self.compile_events=[];self.pools={};self.used={};self.records=[];self.logical=[];self.ops=[];self.guard={};self.fast={};self.trace=True;self.count=0;self.direct=False
 def start(self):
  bind(self.root,self.p);self.records=[];self.logical=[];self.ops=[]
 def launch(self,fn,grid,args,**params):
  grid=tuple(grid)+(1,)*(3-len(grid))
  self.count+=1
  if self.trace:
   self.logical.append(dict(kernel=fn.__name__,grid=list(grid),params=params,args=[a15.primitive(x)for x in args]))
  key0=(fn,grid,tuple(params.items()),tuple((i,t.dtype) if isinstance(t,torch.Tensor) else (i,None if fn.arg_names[i] in ('OFFSET','KV') else t) for i,t in enumerate(args)))
  if key0 in self.fast:
   obj,idx,launch,record=self.fast[key0]
   if self.trace:self.records.append(record)
   if not OFFLINE:launch(*(args[i] for i in idx))
   return
  assert self.trace,'unexpected new kernel in measurement'
  fn,grid,args=a15.specialize(self,fn,grid,args)
  fn.cache=self.pools.setdefault(fn,collections.defaultdict(dict))
  kw=dict(**params,**PROFILES['B'])
  native=JITFunction._do_compile
  def compile_one(kernel,key,signature,device,backend,target,constants,options,attrs,warmup):
   bound,*_=kernel.binder(*args,**kw)
   c=base.assemble_context(kernel.__name__,signature,constants,bound,grid,target_info['bindings'] if OFFLINE else base.runtime_bindings(),hashlib.sha256(kernel.src.encode()).hexdigest())
   c.update(runtime_value_scope={'kind':'fixed_model_schedule','fixed_entry_argument_indices':[],'reason':'same fixed grid and program at every reuse; changing OFFSET and KV explicitly excluded from constants'},actual_frontend_cache_key=key)
   mixed_guard.guard(kernel.src,c)
   path=self.out/(kernel.__name__+'_'+str(time.time_ns())+'.launch.json')
   save(path,c);os.environ['VF_PLAN_CONTEXT_SOURCE']=str(path)
   print(time.strftime('%T'),self.p,'compile',fn.__name__,params,grid)
   begin=time.perf_counter_ns()
   out=native(kernel,key,signature,device,backend,target,constants,options,attrs,warmup)
   end=time.perf_counter_ns()
   self.compile_events.append(dict(kernel=fn.__name__,grid=grid,object=hashlib.sha256(out.kernel).hexdigest(),start_ns=begin,end_ns=end,ns=end-begin,ctx=c['launch_signature'],key=key))
   return out
  JITFunction._do_compile=compile_one
  try:obj=fn.run(*args,grid=grid,warmup=OFFLINE,**kw)
  finally:JITFunction._do_compile=native
  if obj not in self.used:
   h=hashlib.sha256(obj.kernel).hexdigest()
   self.used[obj]=h
  self.records.append(dict(kernel=fn.__name__,grid=grid,params=params,args=[list(t.shape) if isinstance(t,torch.Tensor) else t for t in args],binary=self.used[obj]))
  idx=tuple(fn.non_constexpr_indices)
  assert len(args)==len(fn.arg_names) and not params
  self.fast[key0]=(obj,idx,None if OFFLINE else obj[grid],self.records[-1])
 def audit(self):
  ids=set(self.used.values());proof={}
  for f in self.out.glob('lowering/calls/*/report.json'):
   report=read(f);h=report.get('object_sha256')
   if h not in ids:continue
   assert report['semantic_retention_gate'] and sha(f.parent/'kernel.o')==h
   cmd=read(report['upper_compiler_command'])
   assert sha(report['upper_compiler_command'])==report['upper_compiler_command_sha256']
   assert cmd['sha256']==cfg[self.p]['compiler']['sha256'] and cmd['enforced_options'] in (cfg[self.p]['flags'],guard_flags)
   context=read(cmd['submitted_launch_context']['path']);guarded=context.get('model_frontend_safety',{}).get('applied',False)
   assert cmd['enforced_options']==(guard_flags if guarded else cfg[self.p]['flags'])
   ir=(f.parent/'original.mlir').read_text()
   text=subprocess.run(['readelf','-x','.text',f.parent/'kernel.o'],capture_output=True,check=True).stdout
   assert b'0x' in text and len(text)>100
   proof[h]=dict(guarded=guarded,kernel=context['entrypoint'],text=hashlib.sha256(text).hexdigest(),report=str(f.relative_to(self.root)),report_sha=sha(f),cmd_sha=sha(report['upper_compiler_command']),compiler=cmd['sha256'],flags=cmd['enforced_options'],vf=len(re.findall(r'call @.*outlined_vf_',ir)),contractions=sum(int(x)for x in re.findall('vf_plan_contractions = ([0-9]+)',ir)))
  assert set(proof)==ids and ids
  save(self.out/'objects.json',proof)
  return proof

 def invoke(self,fn,grid,*args):self.launch(fn,grid,args)
 def empty(self,shape,dtype=torch.float16):return torch.empty(shape,dtype=dtype,device='meta' if OFFLINE else 'npu:0')
 def linear(self,x,name):
  w=self.w[name+'.weight'];n=w.shape[1];d=w.shape[0];m=x.numel()//d
  assert x.shape[-1]==d
  y=self.empty((*x.shape[:-1],n));bias=self.w.get(name+'.bias')
  bm=16 if m<64 else 64;bn=64 if m<64 else 128
  self.invoke(k.linear_kernel,(triton.cdiv(m,bm),triton.cdiv(n,bn)),x,w,y,m,n,d,bm,bn,64,bias if bias is not None else w,bias is not None)
  return y
 def point(self,x,a,kind=0):
  n=x.shape[-1];y=torch.empty_like(x)
  self.invoke(k.vector_kernel,(x.numel()//n,triton.cdiv(n,256)),x,a,y,x.numel(),n,kind,256)
  return y
 def norm(self,x,name):
  if self.kind=='olmo':
   n=self.c.hidden_size
   y=torch.empty_like(x)
   self.invoke(k.ln_fwd,(x.numel()//n,),x,self.w['one'],self.w['zero'],y,n,1e-5,n)
   return y
  w=self.w[name+'.weight'];n=w.numel();m=x.numel()//n
  y=torch.empty_like(x)
  if self.kind in ('starcoder2','falcon','gpt_neox'):
   eps=self.c.layer_norm_eps if self.kind=='gpt_neox' else self.c.layer_norm_epsilon if self.kind=='falcon' else self.c.norm_epsilon
   self.invoke(k.ln_fwd,(m,),x,w,self.w[name+'.bias'],y,n,eps,n)
  else:self.invoke(k.rms_fwd,(m,),x,w,y,n,self.c.rms_norm_eps)
  return y
 def act(self,x):
  y=torch.empty_like(x);n=x.numel()
  self.invoke(k.act_fwd,(triton.cdiv(n,1024),),x,y,n,{'starcoder2':1,'falcon':2,'gpt_neox':2}.get(self.kind,0),1024)
  return y
 def reset(self,cap):
  self.cache={};self.cap=cap
 def forward(self,ids,offset=0,hidden=False):
  if self.trace:self.phase='decode' if offset else 'prefill'
  b,s=ids.shape;c=self.c;h=c.hidden_size;hq=c.num_attention_heads;hk=c.num_key_value_heads;d=c.head_dim if getattr(c,'head_dim',None) else h//hq
  assert offset+s<=self.cap and (h==hq*d or self.kind=='qwen3')
  x=self.empty((b,s,h))
  self.invoke(k.embed_kernel,(b*s,triton.cdiv(h,256)),ids,self.w['model.embed_tokens.weight'],x,b*s,h,256)
  for i in range(c.num_hidden_layers):
   a='model.layers.'+str(i)+'.';sa=a+'self_attn.';ml=a+'mlp.'
   u=self.norm(x,a+'input_layernorm')
   q=self.linear(u,sa+'q_proj');key=self.linear(u,sa+'k_proj');value=self.linear(u,sa+'v_proj')
   if self.kind=='olmo' and c.clip_qkv is not None:
    for tensor in (q,key,value):
     assert tensor.numel()%4096==0
     self.invoke(k.clamp_qkv,(tensor.numel()//4096,16),tensor,tensor.numel(),c.clip_qkv,256)
   if self.kind=='qwen3':
    q=self.norm(q,sa+'q_norm');key=self.norm(key,sa+'k_norm')
   qr=torch.empty_like(q);kr=torch.empty_like(key)
   rope=k.partial_rope if self.kind=='gpt_neox' else k.rope_kernel
   self.invoke(rope,(b*s*hq,),q,self.cos,self.sin,qr,s,hq,d,offset)
   self.invoke(rope,(b*s*hk,),key,self.cos,self.sin,kr,s,hk,d,offset)
   if i not in self.cache:self.cache[i]=(self.empty((b,self.cap,hk,d)),self.empty((b,self.cap,hk,d)))
   kc,vc=self.cache[i]
   self.invoke(k.cache_kernel,(b*s,triton.cdiv(hk*d,256)),kr,kc,b,s,hk,d,self.cap,offset,256)
   self.invoke(k.cache_kernel,(b*s,triton.cdiv(hk*d,256)),value,vc,b,s,hk,d,self.cap,offset,256)
   att=torch.empty_like(q)
   self.invoke(k.attention_kernel,(b,hq,triton.cdiv(s,16)),qr,kc,vc,att,b,s,hq,hk,d,self.cap,offset,offset+s,16,64,False)
   if self.kind in ('falcon','gpt_neox'):
    projected=self.linear(att,sa+'o_proj')
    if self.kind=='gpt_neox':u=self.norm(x,a+'post_attention_layernorm')
    y=self.linear(self.act(self.linear(u,ml+'dense_h_to_4h')),ml+'dense_4h_to_h')
    x=self.point(x,self.point(y,projected))
    continue
   x=self.point(x,self.linear(att,sa+'o_proj'))
   r=self.norm(x,a+'post_attention_layernorm')
   if self.kind=='starcoder2':
    down=self.linear(self.act(self.linear(r,ml+'c_fc')),ml+'c_proj')
   else:
    gate=self.linear(r,ml+'gate_proj');up=self.linear(r,ml+'up_proj')
    down=self.linear(self.point(self.act(gate),up,4),ml+'down_proj')
   x=self.point(x,down)
   if self.observe is not None:self.observe[i]=x
  x=self.norm(x,'model.norm')
  if hidden:return x
  last=self.empty((b,h))
  self.invoke(k.last_token_kernel,(b,triton.cdiv(h,256)),x,last,b,s,h,256)
  return self.linear(last,'lm_head')
 def argmax(self,x):
  b,n=x.shape;parts=triton.cdiv(n,512)
  val=self.empty((b,parts),torch.float32);idx=self.empty((b,parts),torch.int32)
  y=self.empty((b,1),torch.int64)
  self.invoke(k.argmax_part,(b,56),x,val,idx,n,parts,512)
  self.invoke(k.argmax_final,(b,),val,idx,y,parts,triton.next_power_of_2(parts))
  return y
def prepare(hf):
 c=hf.config;kind=c.model_type
 assert kind in ('mistral','phi3','llama','qwen3','starcoder2','falcon','gpt_neox','olmo')
 assert not getattr(c,'sliding_window',None) or c.sliding_window>=1280
 assert getattr(c,'max_position_embeddings',0)>=1280 and c.vocab_size*c.hidden_size<2**31
 assert not getattr(c,'use_sliding_window',False)
 if kind=='falcon':
  assert c.parallel_attn and not c.alibi and c.multi_query and not c.new_decoder_architecture and c.activation=='gelu'
  c.num_key_value_heads=1
 elif kind=='gpt_neox':
  assert c.use_parallel_residual and c.hidden_act=='gelu' and c.rotary_pct==.25 and c.hidden_size//c.num_attention_heads==128
  c.num_key_value_heads=c.num_attention_heads
 else:assert (c.hidden_act=='silu' or kind=='starcoder2' and c.hidden_act=='gelu_pytorch_tanh')
 w={}
 if kind=='olmo':
  w['one']=transfer(torch.ones(c.hidden_size,dtype=torch.float16))
  w['zero']=transfer(torch.zeros(c.hidden_size,dtype=torch.float16))
 for key,v in hf.state_dict().items():
  v=v.detach().half() if OFFLINE else v.detach().half().cpu()
  if kind=='gpt_neox':
   key=key.replace('gpt_neox.embed_in','model.embed_tokens').replace('gpt_neox.layers.','model.layers.').replace('gpt_neox.final_layer_norm.','model.norm.').replace('embed_out.','lm_head.').replace('.attention.dense.','.self_attn.o_proj.')
   if '.attention.query_key_value.' in key:
    qkv=v.reshape(c.num_attention_heads,3,128,*v.shape[1:])
    for i,name in enumerate('qkv'):
     t=qkv[:,i].reshape(c.hidden_size,*v.shape[1:])
     w[key.replace('.attention.query_key_value.','.self_attn.'+name+'_proj.')]=(t.T if t.ndim==2 else t).contiguous().npu()
    continue
  if kind=='falcon':
   key=key.replace('transformer.word_embeddings','model.embed_tokens').replace('transformer.h.','model.layers.').replace('transformer.ln_f.','model.norm.').replace('self_attention.dense.','self_attn.o_proj.').replace('self_attention.query_key_value.','self_attn.query_key_value.')
   if key.endswith('query_key_value.weight'):
    for name,t in zip(('q','k','v'),v.split([c.hidden_size,64,64],dim=0)):
     w[key.replace('query_key_value',name+'_proj')]=transfer(t.T.contiguous())
    continue
  if key=='model.embed_tokens.weight':w[key]=transfer(v)
  elif key.endswith('qkv_proj.weight'):
   for name,t in zip(('q','k','v'),v.chunk(3,0)):
    assert t.shape[0]==c.hidden_size
    w[key.replace('qkv_proj',name+'_proj')]=transfer(t.T.contiguous())
  elif key.endswith('gate_up_proj.weight'):
   for name,t in zip(('gate','up'),v.chunk(2,0)):w[key.replace('gate_up_proj',name+'_proj')]=transfer(t.T.contiguous())
  elif v.ndim==2:w[key]=transfer(v.T.contiguous())
  else:w[key]=transfer(v)
 assert 'lm_head.weight'in w and w['lm_head.weight'].shape[1]==c.vocab_size
 if OFFLINE:
  dim=c.hidden_size//c.num_attention_heads
  return w,torch.empty((1280,dim),device='meta',dtype=torch.half),torch.empty((1280,dim),device='meta',dtype=torch.half)
 # Precompute the native positional tables with the checkpoint's own RoPE scaling.
 co,si=(hf.transformer if kind=='falcon' else hf.gpt_neox if kind=='gpt_neox' else hf.model).rotary_emb(torch.empty((1,1,c.hidden_size),dtype=torch.float16),torch.arange(1280)[None,:])
 if kind=='gpt_neox':assert co.shape[-1]==32
 return w,co[0].contiguous().npu(),si[0].contiguous().npu()
