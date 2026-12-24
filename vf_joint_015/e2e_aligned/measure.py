"""On-device full causal generation. Do not permit timed compilation or implicit arithmetic fallbacks."""
import os,sys,collections,fcntl,math,traceback,statistics as st,gc,struct
from plan import *
from availability import admission_status,Busy
import adapter15 as a15
from llm_engine import Engine,OnlyTriton,torch,prepare,confirm_hardware,cfg,OFFLINE,triton
from transformers import AutoModelForCausalLM
import transformers
assert not OFFLINE and not os.environ.get('TRITON_ALWAYS_COMPILE')
dev=int(os.environ['VF_DEVICE_ID'])
assert str(dev)==os.environ['ASCEND_RT_VISIBLE_DEVICES']
source=a15.provenance()
def check_lock():
 assert all(not f.closed and os.fstat(f.fileno()).st_ino==ino for f,ino in zip(device_locks,lock_inos))
def equip_case(e,q,mode):
 return a15.bind_case(equip(e),q,mode)
def equip(e):
 e.w=weights;e.c=hf.config;e.kind=e.c.model_type;e.cos=co;e.sin=si;e.observe=None;e.reset(1280)
 return e
class Execution(Engine):
 def start(self):
  super().start()
  self.sub=a15.arm_folder(ready,self.p,folder)
  self.events=read(self.sub/'compile.json')
  self.images=a15.event_images(self.sub,self.events,ready['finish'])
  assert a15.cache_proof(self.sub,self.events,ready['finish'])==ready['cache'][self.p]
 def load_image(self,kernel,key,signature,device,backend,target,constants,options,attrs,warmup):
  from triton.compiler.compiler import CompiledKernel
  ix=len(self.compile_events);ev=self.events[ix];image=self.images[ix]
  ctx=read(os.environ['VF_PLAN_CONTEXT_SOURCE'])
  assert ctx['launch_signature']==ev['ctx'] and ctx['grid']==ev['grid'] and key==ev['key']
  assert not warmup and ctx['entrypoint']==kernel.__name__==ev['kernel']
  group=read(image.with_name('__grp__'+image.stem+'.json'))['child_paths']
  assert Path(group[image.name])==image and all(Path(f).parent==image.parent for f in group.values())
  metadata=read(image.with_suffix('.json'))
  assert metadata['target']==vars(target) and metadata['enable_vf_fusion']==True
  src=kernel.ASTSource(kernel,signature,constants,attrs)
  obj=CompiledKernel(src,group,metadata['hash'])
  assert hashlib.sha256(obj.kernel).hexdigest()==ev['object']
  kernel.cache[device][key]=obj
  return obj
 def confirm(self):
  sub=self.sub;proof=read(sub/'objects.json');summ=ready['arms'][self.p]
  for f,h in summ['hashes'].items():assert sha(sub/f)==h
  assert len(list(sub.glob('lowering/calls/*/report.json')))==summ['kernels']
  assert not (self.out/'lowering').exists(),'unexpected device recompilation'
  assert set(self.used.values())==set(proof)
  assert read(sub/'calls.json')==json.loads(json.dumps(self.records))
  ev=read(sub/'compile.json')
  assert len(ev)==len(self.compile_events)==summ['kernels']
  for a,b in zip(ev,self.compile_events):
   for k in ('kernel','grid','object','key','ctx'):
    assert a[k]==json.loads(json.dumps(b[k])),(self.p,k,a[k],b[k])
  a15.eligible_proof(sub,proof)
  assert hashlib.sha256(json.dumps(self.logical,sort_keys=True).encode()).hexdigest()==ready['logical_sha256']
  if (sub/'decisions.json').exists():
   a15.same_selection(read(sub/'decisions.json'),self.decisions)
  save(self.out/'route.json',self.decisions)
  save(self.out/'load.json',self.compile_events)
  return proof
def compare(y,r):
 a=y.float();t=r.float()
 assert torch.isfinite(a).all() and torch.isfinite(t).all(),'nonfinite'
 rel=float((a-t).norm()/t.norm());cos=float(torch.nn.functional.cosine_similarity(a,t,dim=-1).min())
 return dict(relative=rel,cosine=cos,pass_gate=rel<=.01 and cos>=.999)
sync=torch.npu.synchronize
def store():save(dest/'record.json',rec)
def check(y,z,role):
 v=compare(y,z)
 if not v['pass_gate']:raise ValueError((role,v))
 return v
def nll(x,labels):return float(torch.nn.functional.cross_entropy(x.view(-1,x.shape[-1]).double(),labels.view(-1),reduction='sum'))
def guard(e):return OnlyTriton(e.guard)
def evaluate_window(j):
 seq=ids[j*512:(j+1)*512]
 x=seq[:-1].view(1,-1).npu()
 target=hf(input_ids=x,use_cache=False).logits[0].cpu()
 assert torch.isfinite(target).all(),'FULL_WINDOW_REFERENCE_NONFINITE'
 row=dict(window=j,expected_nll=nll(target,seq[1:]),arms={})
 for p,e in eng.items():
  e.start();e.reset(512)
  with guard(e):hidden=e.forward(x,hidden=True)
  assert hidden.shape[:2]==(1,511)
  with guard(e):y=e.linear(hidden,'lm_head')
  y=y[0].cpu();assert y.shape==target.shape
  checks=[check(y[i:i+32],target[i:i+32],f'full_{p}_{j}_{i}') for i in range(0,511,32)]
  row['arms'][p]=dict(nll=nll(y,seq[1:]),full=checks,logits_sha=hashlib.sha256(y.numpy().tobytes()).hexdigest(),decode=[],sample_nll=0.)
  del y,hidden
 del target
 tokens=seq[:500].view(1,-1).npu()
 past=None;row['sample_expected']=0.
 for j0 in range(12):
  ref=hf(input_ids=tokens,past_key_values=past,use_cache=True,logits_to_keep=1)
  past=ref.past_key_values;expected=ref.logits[:,-1,:].cpu()
  label=seq[500+j0:501+j0];row['sample_expected']+=nll(expected,label)
  for p,e in eng.items():
   e.start()
   if not j0:e.reset(512)
   with guard(e):z=e.forward(tokens,0 if not j0 else 499+j0);choice=e.argmax(z)
   actual=z.cpu()
   assert torch.equal(choice.cpu().view(-1),actual.argmax(-1))
   v=check(actual,expected,f'KV_{p}_{j}_{j0}')
   u=row['arms'][p];u['decode'].append(v);u['sample_nll']+=nll(actual,label)
  tokens=label.view(1,1).npu()
 return row
def qualify():
 rec['windows']=[]
 for j in range(32):
  if j%4==0:check_lock()
  rec['active']='validation '+str(j);store()
  row=evaluate_window(j);rec['windows'].append(row)
  print(time.ctime(),'validation',j,[(p,round(max(u['relative']for u in a['full']+a['decode']),6),round(min(u['cosine']for u in a['full']+a['decode']),7))for p,a in row['arms'].items()])
  if not j:
   for e in eng.values():e.audit()
 rec['quality']={}
 for p in 'AB':
  a=math.exp(sum(r['arms'][p]['nll']-r['expected_nll'] for r in rec['windows'])/16352)
  b=math.exp(sum(r['arms'][p]['sample_nll']-r['sample_expected'] for r in rec['windows'])/384)
  rec['quality'][p]=dict(ppl_ratio=a,kv_ratio=b)
  assert abs(a-1)<=.01 and abs(b-1)<=.01
 store()
def preflight(b,s,tokens,case,g):
 ref=hf(input_ids=tokens,use_cache=True,logits_to_keep=1)
 t=ref.logits[:,-1,:].argmax(-1,keepdim=True)
 nxt=hf(input_ids=t,past_key_values=ref.past_key_values,use_cache=True,logits_to_keep=1)
 r=ref.logits[:,-1,:].cpu();r1=nxt.logits[:,-1,:].cpu()
 assert torch.isfinite(r).all() and torch.isfinite(r1).all()
 rows={};object_proof={}
 for p,e in eng.items():
  t0=time.perf_counter_ns()
  e.start();e.trace=True;e.reset(s+g)
  from triton.runtime.jit import JITFunction
  orig=JITFunction._do_compile
  def load(*args):return e.load_image(*args)
  JITFunction._do_compile=load
  try:
   with guard(e):
    y=e.forward(tokens);pick=e.argmax(y)
    cut=len(e.records)
    z=e.forward(t,s);pick2=e.argmax(z)
  finally:JITFunction._do_compile=orig
  sync();t1=time.perf_counter_ns()
  rows[p]=dict(dispatch_ns=t1-t0,prefill=check(y.cpu(),r,p+' prefill'),decode=check(z.cpu(),r1,p+' decode'),cut=cut)
  assert torch.equal(pick.cpu().view(-1),y.cpu().argmax(-1)) and torch.equal(pick2.cpu().view(-1),z.cpu().argmax(-1))
  save(e.out/(case+'.json'),e.records)
  e.trace=False;object_proof[p]=e.confirm()
 left,right=eng['A'].records,eng['B'].records
 assert rows['A']['cut']==rows['B']['cut'] and len(left)==len(right)==cut*2
 calls=collections.Counter();changed=collections.Counter();rerouted=collections.Counter()
 for i,(a,b1) in enumerate(zip(left,right)):
  assert eng['A'].logical[i]==eng['B'].logical[i]
  n=1 if i<cut else g-1
  calls[a['kernel']]+=n
  if any(a[k]!=b1[k] for k in ('kernel','args','grid','params')):rerouted[a['kernel']]+=n
  if object_proof['A'][a['binary']]['text']!=object_proof['B'][b1['binary']]['text']:changed[a['kernel']]+=n
 assert calls['attention_kernel']==hf.config.num_hidden_layers*g
 return dict(accuracy=rows,calls=dict(calls),changed=dict(changed),rerouted=dict(rerouted),same_executable_and_schedule=not changed and not rerouted)
def generate(e,tokens,s,g):
 e.reset(s+g);out=[];e.count=0
 sync();start=time.perf_counter_ns()
 with guard(e):y=e.forward(tokens)
 sync();pre=time.perf_counter_ns()
 with guard(e):pick=e.argmax(y)
 out.append(pick);sync();first=time.perf_counter_ns()
 for step in range(g-1):
  with guard(e):pick=e.argmax(e.forward(pick,s+step))
  out.append(pick)
 sync();end=time.perf_counter_ns()
 seq=torch.cat(out,dim=1).cpu()
 assert seq.shape==(tokens.shape[0],g) and seq.min()>=0 and seq.max()<hf.config.vocab_size
 return dict(start_ns=start,pre_ns=pre,first_ns=first,end_ns=end,total=(end-start)/1e6,prefill=(pre-start)/1e6,decode=(end-first)/1e6,ttft=(first-start)/1e6,calls=e.count,ids=seq.tolist())

def qualify_model():
 global hf,weights,co,si,ids,eng,dest,rec,metadata
 metadata=read(I/m/'metadata.json')
 path=MODELS[m]
 for f in metadata['checkpoint']['files']:assert sha(path/f['file'])==f['sha256']
 tokens=I/m/'prompt.bin'
 assert sha(tokens)==metadata['input_sha']
 ids=torch.tensor(struct.unpack('<32768q',tokens.read_bytes()),dtype=torch.long)
 assert metadata['config']==read(path/'config.json')
 for p in 'AB':assert sha(cfg[p]['compiler']['path'])==cfg[p]['compiler']['sha256']
 hf,info=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,attn_implementation='eager',output_loading_info=True)
 assert not any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs','unexpected_keys')),info
 hf.eval()
 weights,co,si=prepare(hf);hf=hf.npu()
 assert ids.min()>=0 and ids.max()<hf.config.vocab_size
 check_lock()
 dest=X/'qualification'/m/str(time.time_ns());dest.mkdir(parents=True)
 rec=dict(model=m,device=dev,config=metadata['config'],checked=sha(I/m/'metadata.json'),source=source,loaded=info,versions=dict(torch=torch.__version__,triton=triton.__version__,transformers=transformers.__version__),arms=cfg,start=time.time(),status='QUALIFYING')
 stamp=dest.parent/'pass.json'
 if stamp.exists():
  obj=read(stamp);original=X/obj['file'];assert sha(original)==obj['sha256']
  old=read(original)
  assert old['status']=='PASS' and all(old[k]==rec[k] for k in ('checked','arms','versions','config'))
  assert old['source']==source
  print('REUSED QUALIFICATION',m,obj);return
 check_case=dict(id='qualification_'+m,b=1,s=511,g=1,model=m)
 eng={p:equip_case(Engine(dest,p),check_case,'qualification')for p in 'AB'}
 qualify()
 rec.update(guards={p:e.guard for p,e in eng.items()},decisions={p:e.decisions for p,e in eng.items()},roles=a15.LABELS,status='PASS',finish=time.time())
 store()
 save(stamp,dict(file=str((dest/'record.json').relative_to(X)),sha256=sha(dest/'record.json')))
 eng={};gc.collect();torch.npu.empty_cache()
def case(q):
 global eng,dest,rec,ready,folder
 tag=q['id'];build=X/'build'/tag
 ready=read(build/'ready.json');folder=build/ready['folder']
 assert ready['case']==q and ready['source']==a15.provenance()==source and ready['roles']==a15.LABELS
 dest=X/'attempts'/tag/str(time.time_ns());dest.mkdir(parents=True)
 b,s,g=q['b'],q['s'],q['g']
 cpu=ids[:b*s].view(b,s);tokens=cpu.npu()
 inp=hashlib.sha256(cpu.numpy().tobytes()).hexdigest()
 assert inp==metadata['prompts'][f'b{b}_s{s}']
 eng={p:equip_case(Execution(dest,p),q,'load')for p in 'AB'}
 rec=dict(case=q,device=dev,pid=os.getpid(),input_sha=inp,source=source,build_sha=sha(build/'ready.json'),qualification=read(X/'qualification'/m/'pass.json'),start=time.time(),status='PREFLIGHT',health=[admission],roles=a15.LABELS,reference_reused=ready['reference_reused'],rounds=[])
 store()
 print(time.ctime(),'PREFLIGHT',tag)
 rec.update(preflight(b,s,tokens,tag,g))
 count=sum(rec['calls'].values())
 rec['status']='WARMUP';rec['warmup']={p:[]for p in 'AB'}
 rec['conditioning']=[]
 def run_conditioned(p,index):
  check_lock()
  pause=float(os.environ.get('VF015_PAUSE','0'))
  if pause>0:time.sleep(pause)
  rec['conditioning'].append(dict(arm=p,index=index,pause=pause))
  return generate(eng[p],tokens,s,g)
 store()
 for _ in range(3):
  for p in q['compile_order']:
   v=run_conditioned(p,_-3);assert v['calls']==count
   rec['warmup'][p].append(v['total'])
 check_lock();rec['status']='MEASURE';store()
 print(time.ctime(),'TIMING',tag)
 for j,order in enumerate(q['pairs']):
  pair={p:run_conditioned(p,j)for p in order}
  assert all(v['calls']==count for v in pair.values())
  pair.update(order=order,equal=pair['A']['ids']==pair['B']['ids'])
  rec['rounds'].append(pair)
  check_lock()
  store()
  print(time.strftime('%T'),tag,j,order,*[round(pair[p]['total'],3)for p in 'AB'],pair['equal'])
 assert torch.equal(tokens.cpu(),cpu)
 assert all(t['equal'] for t in rec['rounds']),'generated tokens differed'
 rec['metrics']={k:st.median(v['A'][k]/v['B'][k] for v in rec['rounds']) for k in ('total','prefill','decode','ttft')}
 rec.update(guards={p:e.guard for p,e in eng.items()},finish=time.time(),status='PASS')
 for p in 'AB':
  assert set(eng[p].guard)<={'aten.empty.memory_format','aten.empty_like.default','aten.view.default'}
  assert len(eng[p].compile_events)==ready['arms'][p]['kernels']
 assert a15.provenance()==source
 store()
 save(X/'results'/(tag+'.json'),dict(file=str((dest/'record.json').relative_to(X)),sha256=sha(dest/'record.json')))
 print(time.ctime(),'PASS',tag,rec['metrics'],flush=True)
 eng={};gc.collect();torch.npu.empty_cache()
if __name__=='__main__':
 assert len(sys.argv)>=3,'provide a model and one or more explicit request IDs'
 m=sys.argv[1]
 a15.inputs_checked(m)
 for sub in ('tmp','failed','results','attempts','qualification'):(X/sub).mkdir(exist_ok=True,parents=True)
 device_locks=a15.lock_device(dev);lock_inos=[os.fstat(f.fileno()).st_ino for f in device_locks]
 admission=admission_status(dev)
 os.environ['TRITON_CACHE_DIR']=str(X/'tmp'/('start'+str(dev)))
 torch.set_num_threads(6)
 with torch.inference_mode():
  dest=None;rec={};tag=m
  try:
   torch.npu.set_device(0);confirm_hardware()
   print('START',time.ctime(),m,dev,os.getpid())
   qualify_model()
   for tag in sys.argv[2:]:
    q=next(q for q in rows()if q['id']==tag and q['model']==m)
    previous=X/'results'/(tag+'.json')
    if previous.exists():
     t=read(previous)
     assert sha(X/t['file'])==t['sha256']
     old=read(X/t['file'])
     assert old['status']=='PASS' and old['source']==source and old['case']==q
     assert old['build_sha']==sha(X/'build'/tag/'ready.json')
     continue
    case(q)
  except Exception as err:
   print('ERROR',time.ctime(),tag,repr(err)[:1000]);traceback.print_exc()
   save(X/'failed'/('run_'+tag+'_'+str(time.time_ns())+'.json'),dict(device=dev,tag=tag,error=traceback.format_exc()[-5000:],dest=str(dest)))
   sys.exit(75 if isinstance(err,Busy)else 1)
