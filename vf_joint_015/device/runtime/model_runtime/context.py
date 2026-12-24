"""Source/asset/release admission before importing torch or Triton."""
import os
from pathlib import Path
from .common import read,sha,verify_bindings
from .registry import cases,MODELS

ROOT=Path(__file__).resolve().parent.parent
_ACTIVE_BINDING=None


def source_hashes(root=ROOT):return dict(read(Path(root)/'candidate_manifest.json')['sources'])
def model_assets(model):return read(ROOT/'assets.json')['models'][model]
def pinned_checkpoint(model):return model_assets(model)['checkpoint_path']
def input_case(model,batch,prompt):
    found=[c for c in read(ROOT/'assets.json')['configurations'] if (c['model'],c['batch'],c['prompt'])==(model,batch,prompt)]
    if len(found)!=1:raise ValueError('model case outside frozen six-model matrix')
    return found[0]


def verify_prepared(root=ROOT):
    root=Path(root).resolve();m=read(root/'candidate_manifest.json')
    if m['workspace']!=str(root) or m['schema']!='vf-model-isolated-workspace-v2':raise ValueError('wrong model workspace')
    verify_bindings([{'path':str(root/name),'sha256':value} for name,value in m['sources'].items()])
    verify_bindings(m['external_files'])
    for name,target in m['links'].items():
        if str((root/name).resolve())!=target:raise ValueError('model dependency link changed')
    assets=read(root/'assets.json')
    if assets['schema']!='vf-extension-assets-v1' or set(assets['models'])!=set(MODELS):raise ValueError('six-model assets not prepared')
    expected={(c['model'],c['batch'],c['prompt'],128) for c in cases()}
    if {(c['model'],c['batch'],c['prompt'],c['generate']) for c in assets['configurations']}!=expected:raise ValueError('36-case model matrix changed')
    for model,entry in assets['models'].items():
        for item in entry['files']+[entry['source_manifest'],entry['prompt']]:
            p=Path(item['path']);st=p.stat()
            if st.st_size!=item['bytes']:raise ValueError('model asset size changed')
            if 'mtime_ns' in item and (st.st_mtime_ns,st.st_ino)!=(item['mtime_ns'],item['inode']):raise ValueError('model asset identity changed')
            if st.st_size<=16*1024**2 and sha(p)!=item['sha256']:raise ValueError('model metadata changed')
        if str((root/'checkpoints'/model).resolve())!=str(Path(entry['checkpoint_path']).resolve()):raise ValueError('checkpoint link changed')
    return {'manifest_sha256':sha(root/'candidate_manifest.json'),'assets_sha256':sha(root/'assets.json'),
            'compiler_identity':m['compiler_identity']}


def require_context(root=ROOT, mode=None):
    global _ACTIVE_BINDING
    root=Path(root);binding=verify_prepared(root)
    path=root/'model_device_release.json'
    if not path.is_file():raise ValueError('MODEL_DEVICE_RELEASE_ABSENT_OPERATORS_FIRST')
    release=read(path)
    if release['binding']!=binding:raise ValueError('model stage not released for these sources')
    if release.get('status')=='MODEL_FIXED_STAGED_MECHANISM_PILOT':
        from .pilot_policy import permit
        permit(release,binding,mode)
    elif release.get('status')=='MODEL_PREFLIGHT_TRACE_QUALIFICATION_ONLY':
        if mode not in ('gate','trace','qualify'):raise ValueError('operator-first preflight release prohibits model performance')
        if release.get('performance_admitted') is not False:raise ValueError('invalid preflight release')
    elif release.get('status')=='MODEL_PROFILE_VALIDATED_STAGED_RELEASE':
        verify_bindings([release['profile_gate'],release['protocol'],release['profile'],release['compiler']])
        gate=read(release['profile_gate']['path'])
        if gate['status']!='PASS_PROFILE_AND_MODEL_PREFLIGHT' or gate['profile']!=release['profile'] or gate['compiler']!=release['compiler']:
            raise ValueError('staged model profile/compiler gate changed')
        if mode=='paired':
            from .release_gates import operator_ready
            operator_ready(release['operator_terminal'],release)
        elif mode not in ('gate','trace','qualify'):raise ValueError('unsupported staged model operation')
    elif release.get('status')=='OPERATORS_COMPLETED_MODELS_RELEASED':
        verify_bindings([release['operator_stage']]);op=read(release['operator_stage']['path'])
        if not op.get('single_operator_stage_complete') or not op.get('all_failures_retained'):raise ValueError('operator stage not fully accounted')
    else:raise ValueError('model stage not released')
    if os.environ.get('VF_STUDY_ROOT')!=str(root) or os.environ.get('VF_STUDY_CONFIG')!=str(root/'model_native_config.json'):raise ValueError('wrong model runtime environment')
    if os.environ.get('VF_DEVICE_ID') not in ('0','1') or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!=os.environ['VF_DEVICE_ID']:raise ValueError('unapproved physical device mapping')
    if os.environ.get('VF_LOWER_BRIDGE')!='1' or os.environ.get('VF_LOWER_NATIVE'):raise ValueError('unqualified bridge path')
    for name in ('VF_COMPILER_EXTRA_JSON','VF_MODEL_OPTIONS','VF_EXTENSION_BLOCK','VF_SILU_BLOCK','VF_BLOCK_ROWS','VF_BLOCK_COLS'):
        if os.environ.get(name):raise ValueError('undeclared model option: '+name)
    _ACTIVE_BINDING=dict(binding,release_sha256=sha(path));return dict(_ACTIVE_BINDING)


def active_context():
    if _ACTIVE_BINDING is None:raise ValueError('model context not admitted before imports')
    return dict(_ACTIVE_BINDING)
