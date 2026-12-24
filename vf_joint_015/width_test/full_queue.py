"""Serial R/C test after every additional quality check has been accepted."""
import os,sys,time,subprocess,json,fcntl
from hashlib import sha256
from pathlib import Path
D=Path(__file__).resolve().parent
root=D.parent
V=D/'validation';out=D/'timed'
sha=lambda p:sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def check(m):
    p=read(V/'verified'/(m+'.json'))
    assert p['admission']['device']==1 and not p['admission']['conflicts']and p['admission']['locks']==2
    receipt=p['qualification']
    record=V/receipt['file']
    assert sha(record)==receipt['sha256']
    q=read(record)
    assert q['model']==m and len(q['windows'])==32 and q['status']=='PASS'
    assert all(w['arms']['A']['logits_sha']==w['arms']['B']['logits_sha']for w in q['windows'])
    for n in ('qualification.py','width_policy.py'):assert q['source'][n]==sha(D/n)
    assert q['source']['width_policy.py']=='f136ebb56059c8deee01da3007421757ba2626e23cafd9e1f8b75de8b4568227'
    for key in 'AB':
        assert all(abs(x-1)<=.01 for x in q['quality'][key].values())
        for w in q['windows']:
            group=w['arms'][key]
            assert len(group['full'])==16 and len(group['decode'])==12
            assert all(x['pass_gate'] and x['relative']<=.01 and x['cosine']>=.999 for x in group['full']+group['decode'])
def main():
    assert __debug__
    exclusive=(D/'width.lock').open('a');fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
    progress=Path('/proc')/(D/'checks.pid').read_text().strip()/'cmdline'
    while progress.is_file():
        try:
            if b'check_queue.py'not in progress.read_bytes():break
        except FileNotFoundError:break
        time.sleep(15)
    lock=(root/'phase.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert 'ALL QUALIFIED'in (D/'checks.log').read_text()
    cfg=read(root/'llm3'/'frozen_schedule.json')
    assert len(cfg['models'])==6
    for m in cfg['models']:check(m)
    assert len(list((V/'verified').glob('*.json')))==6
    probe=root/'probe'
    followup=probe/'mha32.log'
    if not followup.exists():
        with followup.open('xb') as stream:
            subprocess.run(['bash','env015.sh','probe_more.py','device','32','32','32','128'],cwd=probe,
                env=dict(os.environ,DEVICE='1'),stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,check=True)
    assert 'FINISHED' in followup.read_text() and followup.read_text().count('PASS ')==3
    out.mkdir(exist_ok=True)
    for m in cfg['models']:
        revision=3 if m=='falcon' else 2
        rules=root/('rule'+str(revision))
        pins,=rules.glob('pins_vf015-service-'+str(revision)+'_*.json')
        main=root/('llm'+str(revision))
        env=dict(os.environ,VF015_MAIN=str(main),VF015_RULE_DIR=str(rules),VF015_RULE_PINS=str(pins),VF015_WIDTH_OUT=str(out),VF015_PAUSE='0')
        print(time.ctime(),'BEGIN',m,flush=True)
        with (out/('measure_'+m+'_'+str(time.time_ns())+'.log')).open('xb')as stream:
            rc=subprocess.run(['bash',str(D/'run_width.sh'),m],env=env,cwd=D,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=stream).returncode
        print(time.ctime(),'END',m,rc,flush=True)
        if rc:return rc
        for b,s,g in cfg['requests']:
            tag=f'{m}_b{b}_s{s}_g{g}'
            p=read(out/'results'/(tag+'.json'))
            assert sha(out/p['file'])==p['sha256']
            r=read(out/p['file'])
            assert r['status']=='PASS' and r['case']['id']==tag and len(r['rounds'])==10 and all(x['equal'] for x in r['rounds'])
            print(tag,'CHECKED',r['metrics'],flush=True)
    print('ALL PASSED',time.ctime())
    return 0
if __name__=='__main__':sys.exit(main())
