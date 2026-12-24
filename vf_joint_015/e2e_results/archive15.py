"""Validate VF-015 build receipts, allowing partial host-only exports."""
import collections,hashlib,csv,io,json,math,re,statistics as st,tarfile,zipfile
from pathlib import Path,PurePosixPath as P
from selection import raw_text,digest,identity,routes
D=Path(__file__).resolve().parent
ROOT=D.parent
ORIG=ROOT.parent/'vf_joint_013/evidence13.zip'
HASH13='d7e51a6ef43c6f5985e85d8edfc3f61894c2ea6939c029de5f56b054cfb13a55'
COMPILER='dcac5693302ac45b01f78d9188ce8341ab90db2bb295b2d8535671cd0364530f'
ROLES={'A':'reference','B':'selected'}
def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for x in iter(lambda:f.read(2**22),b''):h.update(x)
    return h.hexdigest()
def sha_ok(s):return re.fullmatch(r'[0-9a-f]{64}',s) is not None
def close(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9)
def dump(folder,name,data):
    if not data:return
    with (folder/(name+'.csv')).open('w',encoding='utf-8',newline='')as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]));out.writeheader();out.writerows(data)
class Evidence:
    def __init__(self,tar):
        if not __debug__:raise RuntimeError('Validation needs assertions enabled')
        self.file=tar;self.hash=sha_file(tar)
        assert Path(str(tar)+'.sha256').read_text('utf-8-sig').split()[0]==self.hash
        self.files={}
        with tarfile.open(tar,'r|gz')as arc:
            for member in arc:
                if member.isdir():continue
                assert (member.isfile()or member.islnk())and not P(member.name).is_absolute()and '..'not in P(member.name).parts
                data=self.files[member.linkname] if member.islnk() else arc.extractfile(member).read()
                assert self.files.setdefault(member.name,data)==data
        assert sha_file(ORIG)==HASH13
        with zipfile.ZipFile(ORIG)as z:
            self.pins=json.loads(z.read('sha256.json'))
            self.cfg=json.loads(z.read('support/model_native_config.json'))['arms']
            self.inputs={x:json.loads(z.read(x))for x in z.namelist()if x.startswith('inputs/')and x.endswith('.json')}
        self.cases={v['id']:v for v in self.inputs['inputs/manifest.json']}
        self.freeze=self.json('source/frozen13.json')
        assert all(self.pins[k]==v for k,v in self.freeze['files'].items())
        assert self.freeze['guard_flags']==self.cfg['A']['flags']and self.freeze['B_flags']==self.cfg['B']['flags']
        assert self.cfg['B']['compiler']['sha256']==COMPILER
        self.schedule=self.json('source/frozen_schedule.json')
        self.expected=[f'{m}_b{b}_s{s}_g{g}'for m in self.schedule['models']for b,s,g in self.schedule['requests']]
        assert len(self.expected)==len(set(self.expected)) and set(self.expected)<=self.cases.keys()
        self.data=collections.defaultdict(list)
    def sha(self,k):return digest(self.files[k])
    def json(self,k):return json.loads(self.files[k])
    def source(self,obj):
        for k,h in obj.items():
            if k=='schedule':assert self.sha('source/frozen_schedule.json')==h
            elif k=='config':assert self.pins['support/model_native_config.json']==h
            else:assert self.sha('source/'+k)==h
        required={'measure.py','llm_engine.py','candidate_plugin.py','adapter15.py','triton_guard.py','build015.py','frozen13.json','schedule','config'}
        assert required<=obj.keys()
    def pointer(self,k):
        ptr=self.json(k)
        assert ptr['sha256']==self.sha(ptr['file'])
        return self.json(ptr['file']),ptr
    def cache(self,root,images,events):
        assert len(images)==len(events)
        verified=0
        for image,e in zip(images,events):
            path=P(image['image'])
            assert path.name==e['kernel']+'.npubin'and path.parts[0]=='cache'
            assert image['binary']==e['object'] and sha_ok(image['metadata'])and sha_ok(image['group'])
            md=root+str(path.with_suffix('.json')); group=root+str(path.with_name('__grp__'+path.stem+'.json'))
            if md in self.files or group in self.files:
                assert self.sha(md)==image['metadata']and self.sha(group)==image['group']
                files=self.json(group)['child_paths']
                assert files[path.name].endswith('/'+str(path))and files[path.stem+'.json'].endswith('/'+str(path.with_suffix('.json')))
                assert len({P(v).parent for v in files.values()})==1
                metadata=self.json(md)
                assert metadata['target']==self.inputs['inputs/target.json']['target'] and metadata['enable_vf_fusion']
                verified+=1
            if root+str(path)in self.files:assert self.sha(root+str(path))==e['object']
        return verified
    def proof(self,tag,arm,root,h,o,events):
        base=root+'native/'+h+'/'
        report=self.json(base+'report.json');cmd=self.json(base+'command.json');ctx=self.json(base+'context.json')
        assert o['compiler']==cmd['sha256']==ctx['compiler_executable_sha256']==COMPILER
        assert self.sha(base+'kernel.o')==h==report['object_sha256']
        body=raw_text(self.files[base+'kernel.o'])
        assert self.sha(base+'report.json')==o['report_sha'] and report['returncode']==0 and report['object_exists']
        assert report['semantic_retention_gate'] and self.sha(base+'command.json')==report['upper_compiler_command_sha256']==o['cmd_sha']
        assert self.sha(base+'context.json')==cmd['submitted_launch_context']['sha256']
        assert ctx['entrypoint']==o['kernel'] and cmd['profile']=='B'and not cmd['trace_only']
        assert o['guarded']==bool(ctx.get('model_frontend_safety',{}).get('applied',False))
        assert cmd['enforced_options']==o['flags']==self.cfg['A'if o['guarded']else 'B']['flags']
        assert o['guarded']or ctx['runtime_value_scope']['kind']=='fixed_model_schedule'
        matches=[v for v in events if v['object']==h]
        assert matches and any(v['key']==ctx['actual_frontend_cache_key']and v['grid']==ctx['grid']
                  and all(ctx['launch_signature'].get(k)==s for k,s in v['ctx'].items())for v in matches)
        count=weighted=semantic=unknown=''
        if base+'original.mlir'in self.files:
            assert self.sha(base+'original.mlir')==report['original_sha256']
            ir=self.files[base+'original.mlir']
            assert len(re.findall(rb'call @.*outlined_vf_',ir))==o['vf']
            assert sum(int(x)for x in re.findall(rb'vf_plan_contractions = ([0-9]+)',ir))==o['contractions']
        if base+'features.json'in self.files:
            f=self.json(base+'features.json');a=self.json(base+'features.json.artifact.json')
            p=a['plan'];assert a['returncode']==0 and not a['failure']and not a['identity_failure']
            assert a['feature_artifacts_bound']and p['resource_gate']
            assert p['id']==o['flags']['vf-plan-candidate']
            assert f['launch_context_sha256']==self.sha(base+'context.json')
            assert p['executed_binary_sha256']==a['object_sha256']==h and p['features']==f['features']
            assert f['entrypoint']==o['kernel'] and f['transform_count']==o['contractions']
            count=len(f['features']);weighted=f['feature_evidence']['execution_weighted']
            unknown=len(f['feature_evidence']['unknown_features']);semantic=p['semantic_gate']
        self.data['objects'].append(dict(id=tag,arm=arm,kernel=o['kernel'],sha256=h,text_sha256=body,plan=o['flags']['vf-plan-candidate'],
            guarded=o['guarded'],compile_events=len(matches),native_contexts_exported=1,vf=o['vf'],contractions=o['contractions'],
            feature_count=count,unknown_features=unknown,weighted=weighted,plan_semantic_gate=semantic,retention_gate=True))
        return body
    def build(self,tag):
        prefix='build/'+tag+'/';ready=self.json(prefix+'ready.json');q=self.cases[tag]
        assert ready['case']==q and ready['compiler']==COMPILER and ready['roles']==ROLES
        self.source(ready['source'])
        if ready['reference_reused']:
            assert ready['reference_ready']==self.pins[prefix+'ready.json']==self.sha(prefix+'original.json')
            old=self.json(prefix+'original.json')
            assert old['case']==q and old['arms']['B']==ready['arms']['A']
        profile={};all_events=cache_checked=native_objects=0
        cut=ready['arms']['A']['cut']
        for arm in 'AB':
            root=prefix+arm+'/';r=ready['arms'][arm]
            assert r['cut']==cut
            for name,h in r['hashes'].items():assert self.sha(root+name)==h
            calls=self.json(root+'calls.json');ev=self.json(root+'compile.json');objects=self.json(root+'objects.json')
            assert len(ev)==r['kernels'] and sum(t['ns']for t in ev)==r['jit_ns']
            assert all(t['end_ns']-t['start_ns']==t['ns']>0 for t in ev)
            assert {t['object'] for t in ev}==set(objects)=={t['binary']for t in calls}
            all_events+=len(ev);native_objects+=len(objects)
            cache_checked+=self.cache(root,ready['cache'][arm],ev)
            texts={h:self.proof(tag,arm,root,h,v,ev)for h,v in objects.items()}
            logical=self.json(root+'logical.json') if root+'logical.json'in self.files else [{k:v for k,v in a.items()if k!='binary'}for a in calls]
            assert digest(json.dumps(logical,sort_keys=True).encode())==ready['logical_sha256']
            decisions=self.json(root+'decisions.json') if root+'decisions.json'in self.files else None
            dmap=routes(logical,calls,decisions,cut,arm,self.schedule['menu'],ev)
            profile[arm]=dict(calls=calls,objects=objects,texts=texts,ev=ev,dmap=dmap,logical=logical,decisions=decisions)
        left=profile['A'];right=profile['B']
        assert left['logical']==right['logical']
        allcalls=collections.Counter();changed=collections.Counter();rerouted=collections.Counter()
        grouped=collections.Counter()
        for i,(a,b) in enumerate(zip(left['calls'],right['calls'])):
            ah,bh=a['binary'],b['binary']
            diff=left['texts'][ah]!=right['texts'][bh]
            assert diff==(left['objects'][ah]['text']!=right['objects'][bh]['text'])
            route=identity(a)!=identity(b);k=a['kernel']
            n=1 if i<cut else q['g']-1
            allcalls[k]+=n
            if diff:changed[k]+=n
            if route:rerouted[k]+=n
            d=right['dmap'][identity(a)]
            grouped[(d['phase'],k,b['kernel'],d['tag'],ah,bh,tuple(a['grid']),tuple(b['grid']),diff,route)]+=n
        for (phase,k,partner,plan,ah,bh,ga,gb,diff,route),n in grouped.items():
            self.data['routes'].append(dict(id=tag,phase=phase,reference=k,selected=partner,plan=plan,reference_object=ah,
                    selected_object=bh,reference_grid='x'.join(map(str,ga)),selected_grid='x'.join(map(str,gb)),
                    text_changed=diff,route_changed=route,calls=n))
        assert sum(allcalls.values())==cut*q['g']
        for d in right['dmap'].values():
            candidates=d['evidence'].get('menu',[])
            price=sorted(c['cost']for c in candidates)
            self.data['decisions'].append(dict(id=tag,phase=d['phase'],logical_kernel=d['original']['kernel'],
                 selected_kernel=d['kernel'],tag=d['tag'],candidates=len(candidates),
                 model_invoked=len(candidates)>1,minimum_estimate=price[0] if price else '',
                 runner_up_margin=price[1]-price[0] if len(price)>1 else '',
                 reference_grid='x'.join(map(str,d['original']['grid'])),selected_grid='x'.join(map(str,d['grid'])),
                 unchanged_launch=identity(d)==identity(d['original'])))
        guards=sum(int(o['guarded'])for a in profile.values()for o in a['objects'].values())
        record=dict(id=tag,model=q['model'],B=q['b'],S=q['s'],G=q['g'],reused=ready['reference_reused'],
            jit_reference_s=ready['arms']['A']['jit_ns']/1e9,jit_selected_s=ready['arms']['B']['jit_ns']/1e9,
            compile_events=all_events,cache_metadata_verified=cache_checked,native_receipts=native_objects,guarded_objects=guards,
            selected_specializations=len(right['dmap']),per_request=sum(allcalls.values()),changed_text=sum(changed.values()),
            changed_route=sum(rerouted.values()),same_code_schedule=not changed and not rerouted)
        self.data['builds'].append(record)
        return dict(ready=ready,profiles=profile,record=record,calls=dict(allcalls),changed=dict(changed),rerouted=dict(rerouted))
