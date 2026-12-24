"""VF-015 binding and selection helpers. Called before timing, never in the hot path."""
from plan import *
import collections,fcntl,os,sys
from pathlib import Path
import importlib
if not __debug__:raise RuntimeError('Do not disable assertions in the measurement process')
LABELS={'A':'reference','B':'selected'}
ORIG=read(D/'frozen13.json')
assert sha(D/'frozen13.json')==FROZEN_INDEX
SCHEDULE=Path(os.environ['VF015_SCHEDULE']).resolve() if os.environ.get('VF015_SCHEDULE') else None
SCHED=read(SCHEDULE) if SCHEDULE else {}
assert isinstance(SCHED,dict)
COMPILER='dcac5693302ac45b01f78d9188ce8341ab90db2bb295b2d8535671cd0364530f'
def provenance():
 names=['llm_engine.py','llm_kernels.py','adapter15.py','triton_guard.py','measure.py','plan.py',
        'candidate_plugin.py','build015.py','env015.sh','availability.py','frozen13.json']
 out={f:sha(D/f)for f in names}
 out.update(schedule=sha(SCHEDULE)if SCHEDULE else '',config=sha(os.environ['VF_STUDY_CONFIG']))
 return out
def settings():
 data=read(os.environ['VF_STUDY_CONFIG'])['arms']
 assert data['B']['compiler']['sha256']==COMPILER
 assert sha(data['B']['compiler']['path'])==COMPILER
 assert data['B']['flags']==ORIG['B_flags'] and data['A']['flags']==ORIG['guard_flags']
 return {'A':data['B'],'B':data['B']},data['A']['flags']
def inputs_checked(model):
 for rel in ('target.json','manifest.json',model+'/prompt.bin',model+'/metadata.json'):
  assert sha(I/rel)==ORIG['files']['inputs/'+rel],rel
def arm_folder(ready,p,folder):
 if p=='A' and ready['reference_reused']:
  file=X13/'build'/ready['case']['id']/'ready.json'
  assert sha(file)==ready['reference_ready']==ORIG['files'][str(file.relative_to(X13)).replace(os.sep,'/')]
  old=read(file)
  assert old['case']==ready['case'] and old['arms']['B']==ready['arms']['A']
  return file.parent/old['folder']/'B'
 return folder/p
def event_images(sub,events,finish):
 paths=sorted((sub/'cache').glob('*/*.npubin'),key=lambda f:f.stat().st_mtime_ns)
 # Link event to emitted object, not to the index of an unrelated cache file.
 by=collections.defaultdict(list)
 for p in paths:
  if p.stat().st_mtime<=finish:by[(p.stem,sha(p))].append(p)
 pos=collections.Counter();out=[]
 for ev in events:
  key=(ev['kernel'],ev['object'])
  assert key in by and pos[key]<len(by[key]),('missing compiled image',sub,key)
  img=by[key][pos[key]]; pos[key]+=1
  group=read(img.with_name('__grp__'+img.stem+'.json'))['child_paths']
  assert Path(group[img.name])==img and all(Path(f).parent==img.parent and Path(f).is_file() for f in group.values())
  assert img.with_suffix('.json').name in group
  assert read(img.with_suffix('.json'))['enable_vf_fusion']
  out.append(img)
 return out
def cache_proof(sub,events,finish):
 images=event_images(sub,events,finish)
 return [dict(image=str(p.relative_to(sub)),binary=sha(p),metadata=sha(p.with_suffix('.json')),
              group=sha(p.with_name('__grp__'+p.stem+'.json')))for p in images]
def eligible_proof(sub,proof):
 for h,v in proof.items():
  assert v['compiler']==COMPILER and v['flags']==ORIG['guard_flags' if v['guarded']else 'B_flags']
  report=sub.parent/v['report']
  assert report.parent.parent.parent.parent==sub and sha(report)==v['report_sha']
  assert sha(report.parent/'kernel.o')==h and read(report)['semantic_retention_gate']
def primitive(x):
 return list(x.shape)if hasattr(x,'shape')else x
def runtime_indices(fn):
 # Before the first fn.run(), certain JIT versions have not created their binder.
 if getattr(fn,'non_constexpr_indices',None) is not None:return tuple(fn.non_constexpr_indices)
 if getattr(fn,'constexprs',None) is not None:return tuple(i for i in range(len(fn.arg_names))if i not in fn.constexprs)
 return tuple(i for i,p in enumerate(fn.params)if not p.is_constexpr)
def specialize(e,fn,grid,args):
 # This function runs ONLY when logical key lookup missed, before any timed launch.
 original=dict(kernel=fn.__name__,grid=list(grid),args=[primitive(x) for x in args])
 spec=None
 if e.p=='B':
  plugin=importlib.import_module('candidate_plugin')
  ctx=dict(case=dict(e.case),phase=e.phase,mode=e.mode,schedule=SCHED)
  spec=plugin.select(fn,grid,tuple(args),ctx)
 if spec is None:spec={}
 assert isinstance(spec,dict) and not set(spec)-{'fn','grid','args','tag','evidence'}
 new=spec.get('fn',fn); newargs=tuple(spec.get('args',args)); newgrid=tuple(spec.get('grid',grid))
 assert 1<=len(newgrid)<=3 and all(type(n)is int and n>0 for n in newgrid)
 newgrid+=(1,)*(3-len(newgrid))
 assert len(newargs)==len(new.arg_names)
 live=runtime_indices(fn)
 assert runtime_indices(new)==live,('ABI change',fn.__name__,new.__name__)
 for i in live:
  assert new.arg_names[i]==fn.arg_names[i],('argument names',i)
  if hasattr(args[i],'shape'):assert newargs[i] is args[i],('tensor change',i)
  else:assert type(newargs[i])==type(args[i]) and newargs[i]==args[i]
 for name in ('OFFSET','KV'):
  if name in fn.arg_names:
   i=fn.arg_names.index(name)
   assert new.arg_names[i]==name and i in live and newargs[i]==args[i]
 out=dict(phase=e.phase,original=original,tag=spec.get('tag','staged'),kernel=new.__name__,
          source=hashlib.sha256(new.src.encode()).hexdigest(),grid=list(newgrid),
          args=[primitive(x)for x in newargs],evidence=spec.get('evidence',{}))
 json.dumps(out,allow_nan=False)
 e.decisions.append(out)
 return new,newgrid,newargs
def bind_case(e,q,mode):
 e.case=dict(q);e.mode=mode;e.phase='prefill';e.decisions=[]
 return e
def _acquire(path,var):
 if os.environ.get(var):
  handle=os.fdopen(os.dup(int(os.environ[var])),'a')
  assert os.path.samestat(os.fstat(handle.fileno()),path.stat())
 else:handle=path.open('a')
 fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return handle
def lock_device(dev):
 # Hold both campaign locks for the entire process. Never call device status utilities.
 paths=[R/f'device{dev}.lock',Path('@VF_LOCK_ROOT@')/f'device{dev}.lock']
 handles=[]
 try:
  for path,var in zip(paths,('VF015_LOCK_FD','VF015_CAMPAIGN_LOCK_FD')):
   # The experiment paths may be two names for one inode. Share the open file description.
   if handles and os.path.samestat(path.stat(),os.fstat(handles[0].fileno())):
    handles.append(os.fdopen(os.dup(handles[0].fileno()),'a'))
   else:
    handles.append(_acquire(path,var))
 except Exception:
  for f in handles:f.close()
  raise
 return tuple(handles)
def manifest_logical(records):
 # Compare the original call stream on both sides even if physical kernels change.
 return [{k:v for k,v in x.items() if k!='binary'}for x in records]
def norm(x):return json.loads(json.dumps(x,allow_nan=False))
def same_selection(saved,actual):
 assert norm(saved)==norm(actual),'offline and device-side preflight selection differ'
