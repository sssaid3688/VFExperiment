"""Run the six independent accuracy checks once, with the current physical card lock."""
import os,time,json,subprocess,sys,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent
root=D.parent
V=D/'validation'
M=root/'llm3'
def running(p):
    try:return bool(Path('/proc',p.read_text().strip(),'cmdline').read_bytes())
    except (FileNotFoundError,ProcessLookupError):return False
def main():
    lock=(root/'phase.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    probe=root/'probe'
    while running(probe/'more.pid'):time.sleep(5)
    assert all('FINISHED'in (probe/p).read_text()for p in ('w32.log','w64.log'))
    assert (probe/'more.log').read_text().count('FINISHED')>=2
    assert 'ALL PASSED'in (root/'resume.log').read_text()
    env=dict(os.environ,VF015_MAIN=str(M),DEVICE='1',VF015_OUT=str(V),VF015_SCHEDULE=str(M/'frozen_schedule.json'))
    for model in json.loads((M/'frozen_schedule.json').read_bytes())['models']:
        if (V/'verified'/(model+'.json')).is_file():continue
        with (V/('measure_'+model+'_'+str(time.time_ns())+'.log')).open('xb')as stream:
            print(time.ctime(),'BEGIN',model,flush=True)
            rc=subprocess.run(['bash',str(M/'env015.sh'),str(D/'qualification.py'),model],cwd=D,stdin=subprocess.DEVNULL,
                              stdout=stream,stderr=stream,env=env).returncode
        print(time.ctime(),'END',model,rc,flush=True)
        if rc:return rc
    print('ALL QUALIFIED',time.ctime(),flush=True)
    return 0
if __name__=='__main__':sys.exit(main())
