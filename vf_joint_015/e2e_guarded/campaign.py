"""CPU-prebuild or on-device qualification and measurements. Separate explicit phases."""
import json,subprocess,sys,os,time
from pathlib import Path
D=Path(__file__).resolve().parent
s=D/'frozen_schedule.json'
cfg=json.loads(s.read_bytes())
phase=sys.argv[1];assert phase in ('build','measure')
out=Path(os.environ.get('VF015_OUT',D/'runs')).resolve()
out.mkdir(exist_ok=True,parents=True)
env=dict(os.environ,DEVICE='1',VF015_SCHEDULE=str(s),VF015_OUT=str(out),VF015_REUSE='auto')
jobs={m:[f'{m}_b{b}_s{k}_g{g}' for b,k,g in cfg['requests']]for m in cfg['models']}
bad=[]
for m,keys in jobs.items():
    if sys.argv[2:] and m not in sys.argv[2:]:continue
    args=['build015.py',*keys] if phase=='build' else ['measure.py',m,*keys]
    if phase=='measure':assert all((out/'build'/k/'ready.json').exists() for k in keys)
    name=out/(phase+'_'+m+'_'+str(time.time_ns())+'.log')
    with name.open('wb') as stream:
        print(time.ctime(),'START',m,name,flush=True)
        rc=subprocess.run(['bash','env015.sh',*args],cwd=D,env=env,stdout=stream,stderr=stream,stdin=subprocess.DEVNULL).returncode
    print(time.ctime(),'END',m,rc,flush=True)
    if rc:
        bad.append(m)
        if len(bad)>=2 or rc==75:break
print('FINAL',phase,bad,flush=True)
sys.exit(bool(bad))
