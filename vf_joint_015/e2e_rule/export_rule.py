"""Collect isolated R/B receipts only. No device access or dependency on the original campaign directory."""
import os,sys,tarfile
from rule_common import *
def export(root,name):
    assert root.is_dir()and name.parent==D and name.name.endswith('.tar.gz')
    side=Path(str(name)+'.sha256')
    assert not name.exists()and not side.exists()
    tmp=name.with_suffix('.partial')
    get=filesystem(root);files={}
    for point in sorted((root/'results').glob('*.json')):
        tag=point.stem
        key='results/'+point.name
        ptr,data=pointer(get,key)
        assert data['case']['id']==tag and data['status']=='PASS'and data['schema']=='vf015-rule-1'
        assert data['main_build']==PINS['ready'][tag]and data['code']['pins']==PIN_HASH
        assert data['original_sha']==PINS['archive']
        assert data['roles']=={'R':'attention-rule','B':'selected'}and len(data['rounds'])==10
        assert ptr['file'].startswith('attempts/'+tag+'/')
        files[key]=sha(get(key));files[ptr['file']]=ptr['sha256']
        for k,h in data['preflight_files'].items():
            assert not PurePosixPath(k).is_absolute()and '..'not in PurePosixPath(k).parts
            files[str(PurePosixPath(ptr['file']).parent/k)]=h
    assert files,'no completed R/B run'
    for p in sorted((root/'attempts').glob('*/*/record.json')):
        if read(p)['status']=='FAILED':files[p.relative_to(root).as_posix()]=digest(p)
    with tarfile.open(tmp,'x:gz',compresslevel=4)as z:
        for key,h in files.items():
            p=file_under(root,key);assert digest(p)==h
            z.add(p,arcname=key,recursive=False)
        for p in (PIN_FILE,D/'run_rule.sh',D/'run_rule.py',D/'rule_common.py'):
            z.add(p,arcname='source/'+p.name,recursive=False)
    tmp.rename(name)
    with side.open('x',encoding='utf8')as f:f.write(digest(name)+'  '+name.name+'\n')
    print(name,side.read_text('utf8').split()[0])
if __name__=='__main__':
    assert len(sys.argv)==3,'export_rule.py <isolated-output-dir> <new-name.tar.gz>'
    export(Path(sys.argv[1]).resolve(strict=True),(D/sys.argv[2]).resolve())
