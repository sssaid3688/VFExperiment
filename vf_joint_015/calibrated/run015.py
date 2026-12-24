"""Execute only the frozen paired pilot, in a new directory per run."""
from pathlib import Path
import hashlib,json,os,tempfile,sys,subprocess,shutil,argparse
D=Path(__file__).resolve().parent
R=Path('@VF_STUDY_ROOT@')
ref=D/'ref'
def check():
    for name,h in schedule['files'].items():
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h,name

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case',nargs='+')
    group.add_argument('--paired',action='store_true')
    a=parser.parse_args()
    assert __debug__
    schedule=json.loads((D/'schedule.json').read_text())
    check()
    keys=a.case or list(schedule['cases'])
    assert set(keys)<=schedule['cases'].keys() and len(set(keys))==len(keys)
    subprocess.run([sys.executable,'-B',str(ref/'execute.py')],cwd=ref,check=True)
    work=Path(tempfile.mkdtemp(prefix='paired-' if a.paired else 'probe-',dir=D))
    print('DIR',work,flush=True)
    for n in ['worker.py','dispatch.py','space.py','cost.py','schedule.json','run015.py']:
        shutil.copyfile(D/n,work/n)
    for n in ['plan.json','softmax_triton.py','qc.py']:
        shutil.copyfile(ref/n,work/n)
    (work/'dispatch.py').chmod(0o700)
    (work/'ops').symlink_to('@VF_OPS_ROOT@')
    (work/'bin').mkdir()
    (work/'bin/bishengir-compile').symlink_to('../dispatch.py')
    out=work/'out'
    out.mkdir()
    failures=[]
    for key in keys:
        job=schedule['cases'][key]
        print('BEGIN',key,flush=True)
        assert key=='_'.join(map(str,job['coordinate']))
        with (out/(key+'.log')).open('wb') as f:
            rc=subprocess.run(['bash',str(R/'env.sh'),str(work/'worker.py'),'out',*map(str,job['coordinate'])],
                cwd=work,env=dict(os.environ,VF_DEVICE_ID=job['device'],PYTHONDONTWRITEBYTECODE='1'),
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:
            failures.append(key)
            print('FAIL',key,rc,flush=True)
            if len(failures)>=8:break
        else:
            r=json.loads((out/key/'result.json').read_text())
            assert r['status']=='PASS'
            print('PASS',key,r['selected'],{k:round(x,4)for k,x in r['ratios'].items()},flush=True)
    check()
    (work/'outcome.json').write_text(json.dumps(dict(request=keys,failures=failures)))
    print('END',len(keys),'requested, failures',failures,flush=True)
    sys.exit(bool(failures))
