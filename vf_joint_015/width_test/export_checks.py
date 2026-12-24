"""Read-only export of the extra quality checks. Called in the remote width4 directory."""
import hashlib,json,tarfile,sys
from pathlib import Path
D=Path(__file__).resolve().parent
V=D/'validation';M=D.parent/'llm3'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(stem):
    target=D/(stem+'.tar.gz')
    assert target.parent==D and not target.exists()
    valid=sorted((V/'verified').glob('*.json'))
    assert valid
    with tarfile.open(target,'x:gz',compresslevel=3)as z:
        def add(x,k):
            assert not x.is_symlink() and x.is_file()
            z.add(x,k,recursive=False)
        for n in ('width_policy.py','qualification.py','check_queue.py','export_checks.py'):add(D/n,'source/'+n)
        for receipt in valid:
            model=receipt.stem
            assert model in read(M/'frozen_schedule.json')['models']
            q=read(receipt)['qualification']
            assert read(V/'qualification'/model/'pass.json')==q
            record=V/q['file']
            assert sha(record)==q['sha256'] and read(record)['status']=='PASS'
            add(receipt,'verified/'+receipt.name);add(record,q['file'])
            for arm in 'AB':
                index=record.parent/arm/'objects.json'
                add(index,model+'/'+arm+'/objects.json')
                for h,v in read(index).items():
                    root=record.parent/v['report']
                    assert sha(root)==v['report_sha']
                    cmd=Path(read(root)['upper_compiler_command'])
                    assert sha(cmd)==v['cmd_sha']
                    ctx=Path(read(cmd)['submitted_launch_context']['path'])
                    sub=model+'/'+arm+'/'+h+'/'
                    add(root,sub+'report.json');add(cmd,sub+'compiler.json');add(ctx,sub+'context.json')
                    add(root.parent/'kernel.o',sub+'kernel.o')
                    if v['kernel']in ('causal_attention','grouped_decode','attention_kernel','act_fwd','vector_kernel'):
                        add(root.parent/'original.mlir',sub+'original.mlir')
    Path(str(target)+'.sha256').write_text(sha(target)+'  '+target.name+'\n')
    print(target,len(valid),sha(target))
if __name__=='__main__':main(sys.argv[1])
