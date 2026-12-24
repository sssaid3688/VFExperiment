"""Cold host compilation and freezing of both VF-on schedules, no device execution."""
import os,sys,time,traceback,fcntl,hashlib
os.environ['VF13_HOST_BUILD']='1'
from adapter15 import *
from llm_engine import Engine,torch,prepare,cfg,OFFLINE
from transformers import AutoModelForCausalLM,AutoConfig
assert OFFLINE
templates={}
def setup(m):
 if m not in templates:
  c=AutoConfig.from_pretrained(MODELS[m],local_files_only=True,trust_remote_code=False)
  c._attn_implementation='eager'
  with torch.device('meta'):
   hf=AutoModelForCausalLM.from_config(c,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float16)
   w,co,si=prepare(hf)
   if m=='olmo':co,si=co.float(),si.float()
   templates[m]=(w,co,si,hf.config)
 return templates[m]
def use_old(q):
 key='build/'+q['id']+'/ready.json'
 f=X13/key
 if not f.exists():raise FileNotFoundError(f)
 assert sha(f)==ORIG['files'][key]
 old=read(f)
 assert old['case']==q
 sub=f.parent/old['folder']/'B'; arm=old['arms']['B']
 for n,h in arm['hashes'].items():assert sha(sub/n)==h
 eligible_proof(sub,read(sub/'objects.json'))
 return arm,sha(f),read(sub/'calls.json'),cache_proof(sub,read(sub/'compile.json'),old['finish'])
def compile_arm(q,folder,p):
 w,co,si,c=setup(q['model'])
 e=bind_case(Engine(folder,p),q,'build')
 e.w=w;e.c=c;e.kind=c.model_type;e.cos=co;e.sin=si;e.observe=None
 assert not (e.out/'cache').exists()
 e.start();e.reset(q['s']+q['g'])
 t=time.perf_counter_ns()
 first=e.argmax(e.forward(torch.empty((q['b'],q['s']),dtype=torch.long,device='meta')))
 cut=len(e.records);e.argmax(e.forward(first,q['s']))
 elapsed=time.perf_counter_ns()-t
 assert len(e.records)==2*cut==len(e.logical)
 ev=e.compile_events;proof=e.audit()
 assert len(ev)==len(e.used)==len(list(e.out.glob('lowering/calls/*/report.json')))
 assert all(a['object'] in proof for a in ev)
 eligible_proof(e.out,proof)
 for n,v in [('compile',ev),('calls',e.records),('logical',e.logical),('decisions',e.decisions)]:save(e.out/(n+'.json'),v)
 files=('compile.json','calls.json','objects.json','logical.json','decisions.json')
 arm=dict(cut=cut,kernels=len(ev),jit_ns=sum(t['ns']for t in ev),cold_pass_ns=elapsed,
          hashes={f:sha(e.out/f)for f in files})
 return arm,norm(e.logical),cache_proof(e.out,ev,time.time())
def one(q):
 inputs_checked(q['model'])
 dest=X/'build'/q['id'];dest.mkdir(exist_ok=True,parents=True)
 with (dest/'lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  f=dest/'ready.json'
  if f.exists():
   old=read(f);assert old['source']==provenance() and old['case']==q
   print('REUSE READY',q['id']);return
  folder=dest/str(time.time_ns());folder.mkdir()
  meta=dict(case=q,source=provenance(),roles=LABELS,start=time.time(),folder=folder.name,reference_reused=False,
            arms={},cache={},compiler=COMPILER)
  streams={}
  reuse=os.environ.get('VF015_REUSE','auto')
  assert reuse in ('auto','0','1')
  if reuse!='0':
   try:
    arm,ref,records,files=use_old(q)
   except (FileNotFoundError,AssertionError,KeyError,ValueError)as err:
    if reuse=='1':raise
    print('REBUILD reference, no verified prior cache',repr(err),flush=True)
    meta['prior_rejection']=repr(err)
   else:
    meta.update(reference_reused=True,reference_ready=ref)
    meta['arms']['A']=arm;meta['cache']['A']=files;streams['A']=manifest_logical(records)
  for p in q['compile_order']:
   if p in streams:continue
   print('COLD BUILD',q['id'],LABELS[p],flush=True)
   arm,streams[p],files=compile_arm(q,folder,p)
   meta['arms'][p]=arm;meta['cache'][p]=files
  assert meta['arms']['A']['cut']==meta['arms']['B']['cut']
  assert norm(streams['A'])==norm(streams['B']),'logical launch stream mismatch'
  meta['logical_sha256']=hashlib.sha256(json.dumps(streams['A'],sort_keys=True).encode()).hexdigest()
  assert not torch.npu.is_initialized() and meta['source']==provenance()
  meta['finish']=time.time();save(f,meta)
  print('READY',q['id'],meta['reference_reused'],flush=True)
if __name__=='__main__':
 requests=list(rows())
 assert requests==read(I/'manifest.json')
 assert len(sys.argv)>1,'provide one or more explicit case IDs'
 for ident in sys.argv[1:]:
  q=next(x for x in requests if x['id']==ident)
  try:one(q)
  except Exception:
   (X/'failed').mkdir(parents=True,exist_ok=True)
   save(X/'failed'/('build_'+ident+'_'+str(time.time_ns())+'.json'),dict(case=q,error=traceback.format_exc()))
   raise
