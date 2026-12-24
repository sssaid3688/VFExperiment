"""Supplement the unmodified R/C manifests with separate original IR and feature proofs."""
from pathlib import Path
import sys, csv, tarfile, io, hashlib,json
if not __debug__: raise RuntimeError('Run without -O')
D=Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
NAMES=['command.json','compiler_input.mlir','launch_context.json','features.json.mlir',
       'features.json','features.json.artifact.json','result.json']
def collect(archive,output):
    from export_width import content,read_json
    assert output.parent==D and not output.exists()
    assert digest(archive.read_bytes())==Path(str(archive)+'.sha256').read_text().split()[0]
    with tarfile.open(archive) as arc,tarfile.open(output,'x:gz') as z:
        def get(name):return arc.extractfile(name).read()
        for key in sorted(k for k in arc.getnames() if k.startswith('results/')):
            ptr=read_json(get(key))
            assert ptr==read_json(content(D/'timed',key))
            rec=read_json(get(ptr['file']));tag=rec['case']['id']
            assert digest(get(ptr['file']))==ptr['sha256']
            folder=Path(ptr['file']).parent
            cmd,=[n for n in rec['preflight_files'] if n.startswith('C/native/') and n.endswith('/command.json')]
            report=read_json(get((folder/Path(cmd).parent/'report.json').as_posix()))
            parent=Path(report['upper_compiler_command']).resolve().parent
            assert parent.parent==(D/'timed'/folder/'C/jit/B/compiler').resolve()
            assert digest((parent/'command.json').read_bytes())==rec['preflight_files'][cmd]
            for n in NAMES:
                b=content(parent,n)
                info=tarfile.TarInfo(tag+'/'+n);info.size=len(b)
                z.addfile(info,io.BytesIO(b))
    Path(str(output)+'.sha256').write_text(digest(output.read_bytes())+'  '+output.name+'\n')
    print(output.name,output.stat().st_size)
def audit(archive,extra,folder):
    from audit_width import archived,read_json
    key,raw=archived(archive);fh,aux=archived(extra)
    folder=D/folder
    summary=read_json((folder/'summary.json').read_bytes())
    arch,=summary['width_archives']
    assert arch['sha256']==key
    with (folder/'cases.csv').open(encoding='utf-8') as f:cases=list(csv.DictReader(f))
    assert len(cases)==len(arch['completed'])==summary['measured']
    assert set(aux)=={r['id']+'/'+n for r in cases for n in NAMES}
    out=[]
    for c in cases:
        tag=c['id'];h=c['compiler_object']
        ptr=read_json(raw['results/'+tag+'.json'])
        assert c['width_sha']==ptr['sha256']==digest(raw[ptr['file']])
        base=ptr['file'][:-len('record.json')]+'C/native/'+h+'/'
        get=lambda n:aux[tag+'/'+n]
        read=lambda n:read_json(get(n))
        report=read_json(raw[base+'report.json'])
        assert digest(get('command.json'))==report['upper_compiler_command_sha256']
        assert get('command.json')==raw[base+'command.json'] and get('launch_context.json')==raw[base+'context.json']
        assert read('command.json')['sha256']=='dcac5693302ac45b01f78d9188ce8341ab90db2bb295b2d8535671cd0364530f'
        assert digest(get('compiler_input.mlir'))==read('launch_context.json')['compiler_input_sha256']
        a=read('features.json.artifact.json');f=read('features.json');p=a['plan']
        assert read('result.json')['returncode']==a['returncode']==0 and not a['failure'] and not a['identity_failure']
        assert p['executed_binary_sha256']==p['executable_code_sha256']==h==report['object_sha256']==digest(raw[base+'kernel.o'])==a['object_sha256']
        assert digest(get('launch_context.json'))==f['launch_context_sha256']
        assert digest(get('features.json.mlir'))==f['low_level_ir_sha256']
        assert p['id']=='staged' and p['resource_gate'] and a['feature_artifacts_bound'] and report['semantic_retention_gate']
        assert p['features']==f['features'] and len(p['features'])==16 and f['domain']['class']=='cube_vector'
        assert p['transform_count']==f['transform_count']
        out.append(dict(id=tag,bm=c['bm'],compiler_retention=report['semantic_retention_gate'],
            resource_gate=p['resource_gate'],plan_semantic_gate=p['semantic_gate'],plan_basis=p['semantic_gate_basis'],
            missing_features=sum(x is None for x in p['features'].values()),weighted=f['feature_evidence']['execution_weighted'],
            transform_count=p['transform_count'],ir_sha256=f['low_level_ir_sha256'],compiler_object=h,archive_sha256=fh))
    with (folder/'features.csv').open('w',encoding='utf8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=out[0],lineterminator='\n')
        w.writeheader();w.writerows(out)
    print(len(out),'IR receipts matched',sum(x['plan_semantic_gate'] for x in out),'compiler plan approvals')
if __name__=='__main__':
    mode,a,b,*more=sys.argv[1:]
    if mode=='collect':collect(Path(a).resolve(),Path(b).resolve())
    elif mode=='audit':audit(Path(a),Path(b),*more)
    else:raise ValueError(mode)
