"""Run the five non-identical fixed-64 counterfactuals after the paired R and C tests."""
import os,sys,time,subprocess,json,fcntl,hashlib
from pathlib import Path
from full_queue import check,read,sha,D,root
def main():
    if not __debug__:raise RuntimeError('Assertions required')
    wait=Path('/proc')/(D/'full.pid').read_text().strip()/'cmdline'
    while wait.is_file():
        try:
            if b'full_queue.py'not in wait.read_bytes():break
        except FileNotFoundError:break
        time.sleep(10)
    exclusive=(D/'width.lock').open('a')
    fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=(root/'phase.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert 'ALL PASSED'in (D/'full.log').read_text()
    cfg=read(root/'llm3'/'frozen_schedule.json')
    timed=D/'timed'
    assert len(list((timed/'results').glob('*.json')))==18
    tags=[]
    for model in cfg['models']:
        check(model)
        for b,s,g in cfg['requests']:
            tag=f'{model}_b{b}_s{s}_g{g}'
            p=read(timed/'results'/(tag+'.json'))
            rec=read(timed/p['file'])
            assert sha(timed/p['file'])==p['sha256'] and rec['case']['id']==tag and rec['status']=='PASS'
            assert len(rec['rounds'])==10 and all(x['equal']for x in rec['rounds'])
            if rec['bm']!=64:tags.append((model,tag))
    assert len(tags)==5 and {m for m,_ in tags}=={'mistral','deepseek','yi','llama','olmo'}
    out=D/'static64';out.mkdir(exist_ok=True)
    rules=root/'rule2'
    pins,=rules.glob('pins_vf015-service-2_*.json')
    env=dict(os.environ,VF015_MAIN=str(root/'llm2'),VF015_RULE_DIR=str(rules),VF015_RULE_PINS=str(pins),
             VF015_WIDTH_OUT=str(timed),VF015_STATIC_OUT=str(out),VF015_PAUSE='0')
    for model,tag in tags:
        assert tag==f'{model}_b1_s128_g32'
        print(time.ctime(),'BEGIN',model,flush=True)
        with (out/f'measure_{model}_{time.time_ns()}.log').open('xb')as stream:
            subprocess.run(['bash',str(D/'static64.sh'),model],env=env,cwd=D,stdin=subprocess.DEVNULL,
                            stdout=stream,stderr=stream,check=True)
        ptr=read(out/'results'/(tag+'.json'))
        assert sha(out/ptr['file'])==ptr['sha256']
        r=read(out/ptr['file'])
        assert r['status']=='PASS' and r['case']['id']==tag and len(r['rounds'])==10 and all(x['equal']for x in r['rounds'])
        print(tag,'CHECKED',r['metrics'],flush=True)
    print('ALL PASSED',time.ctime())
if __name__=='__main__':main()
