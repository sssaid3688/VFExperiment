"""Prespecified 6 x 5 x 5 x 4 complete-generation matrix."""
from pathlib import Path
import itertools,hashlib,json,random,time,os
D=Path(__file__).resolve().parent
X13=Path(os.environ.get('VF015_ROOT13','@VF_013_HOME@')).resolve()
I=X13/'inputs'
X=Path(os.environ.get('VF015_OUT',D/'runs')).resolve()
assert X!=X13 and X13 not in X.parents,'keep VF013 read-only'
FROZEN_INDEX='6a330e8c8994c1a010be6b49bb6b19dc518957a46e5e4d192cc4430db9d4dae9'
R=Path(os.environ.get('VF_STUDY_ROOT','@VF_STUDY_ROOT@'))
P=Path('@VF_WEIGHTS_ROOT@')
MODELS={'mistral':R/'checkpoints/mistral','deepseek':P/'deepseek-llm-7b-base','yi':R.parents[1]/'weights/Yi-1.5-6B','llama':P/'NousResearch_Llama-2-7b-hf','olmo':P/'OLMo-7B-0724-hf','falcon':P/'tiiuae_falcon-7b'}
grid=list(itertools.product((1,2,4,8,16),(64,128,256,512,1024),(32,64,128,256)))
assert len(set(grid))==100
def order(seed):
 rng=random.Random(seed)
 choices=['AB','BA']*5;rng.shuffle(choices);return choices
def key(m,b,s,g):return f'{m}_b{b}_s{s}_g{g}'
def rows():
 ordergrid=grid.copy();random.Random(20261216).shuffle(ordergrid)
 # Cover the two endpoints early on every model.
 first=[(1,128,128),(16,1024,256)]
 ordergrid=first+[k for k in ordergrid if k not in first]
 for i,(b,s,g) in enumerate(ordergrid):
  for j,m in enumerate(MODELS):
   yield dict(id=key(m,b,s,g),model=m,b=b,s=s,g=g,index=grid.index((b,s,g))+1,rank=i+1,compile_order='AB' if (i+j)%2==0 else 'BA',pairs=order(130000+i*6+j))
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb')as f:
  for a in iter(lambda:f.read(4<<20),b''):h.update(a)
 return h.hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def save(path,r):
 f=Path(path);f.parent.mkdir(exist_ok=True,parents=True)
 t=f.with_suffix('.tmp.'+str(os.getpid()))
 t.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));t.replace(f)
if os.environ.get('VF015_MODELS'):
 paths=read(os.environ['VF015_MODELS'])
 assert set(paths)<=set(MODELS)
 MODELS.update({k:Path(v).resolve()for k,v in paths.items()})
