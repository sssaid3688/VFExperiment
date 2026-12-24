"""Bind cost features to the actual executed object before timing begins."""
import hashlib
import json
from pathlib import Path

DELIVERY_SCHEMA='vf-plan-delivery-capture-v2'


def descriptor(path):
    return {'path':str(path),'sha256':sha(path)}


def capture_delivery(folder):
    """Compiler proxy calls this before returning to Triton's temporary cleanup."""
    folder=Path(folder);paths=list(folder.glob('plans/compile-*/decision.json'))
    if not paths:return None  # Explicit development/P0 uses its original path.
    if len(paths)!=1:raise RuntimeError('ambiguous compiler production decision')
    path=paths[0];decision=json.loads(path.read_text())
    if decision.get('delivered') is not True:raise RuntimeError('production object was not delivered')
    original=Path(decision['output']);payload=original.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    if digest!=decision['output_sha256'] or digest!=decision['selected_object_sha256'] or sha(decision['selected_object'])!=digest:
        raise RuntimeError('compiler delivered a different object')
    target=folder/'delivered_kernel.o'
    with target.open('xb') as stream:stream.write(payload)
    receipt={'schema':DELIVERY_SCHEMA,'status':'PASS',
        'capture_phase':'compiler_return_before_frontend_temporary_cleanup',
        'decision':descriptor(path),'temporary_output_path':str(original),
        'selected_plan':decision['selected'],'selected_object':descriptor(decision['selected_object']),
        'delivered_binary':descriptor(target),'compiler_command':descriptor(folder/'command.json')}
    with (folder/'delivery.json').open('x') as stream:json.dump(receipt,stream,indent=2)
    return receipt


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def anchor_features(artifacts, binary_sha256):
    commands = [Path(item['path']) for item in artifacts
                if item['kind'] == 'compiler_provenance' and Path(item['path']).name == 'command.json']
    if len(commands) != 1:
        raise RuntimeError('ambiguous executed compiler command')
    folder = commands[0].parent
    if not (folder / 'features.json.artifact.json').is_file():
        return anchor_production(artifacts, binary_sha256, folder)
    paths = [('features.json', 'feature_evidence'),
             ('features.json.artifact.json', 'native_plan_receipt'),
             ('features.json.mlir', 'feature_low_level_ir'),
             ('launch_context.json', 'launch_context')]
    anchored = list(artifacts)
    for name, kind in paths:
        path = folder / name
        anchored.append({'path':str(path), 'sha256':sha(path), 'kind':kind})
    artifact = json.loads((folder / 'features.json.artifact.json').read_text())
    if artifact.get('object_sha256') != binary_sha256 or artifact.get('returncode') != 0:
        raise RuntimeError('features are not from the executed object')
    return anchored


def anchor_production(artifacts, binary_sha256, folder):
    """Select by the delivered object, independently of candidate compile order."""
    decisions=[]
    for path in folder.glob('plans/compile-*/decision.json'):
        record=json.loads(path.read_text())
        if record.get('delivered') is True and record.get('output_sha256') == binary_sha256:
            decisions.append((path,record))
    if len(decisions) != 1:
        raise RuntimeError('executed object lacks unique production decision')
    path,decision=decisions[0];root=path.parent
    selected=[item for item in decision['artifacts'] if item['id']==decision['selected']]
    if len(selected)!=1:
        raise RuntimeError('ambiguous selected candidate')
    selected=selected[0]
    if (selected.get('compiled') is not True or
        selected['object'] != decision['selected_object'] or
        selected['object_sha256'] != binary_sha256 or
        decision['selected_object_sha256'] != binary_sha256 or
        sha(selected['object']) != binary_sha256):
        raise RuntimeError('selected, delivered and executed objects differ')
    receipt_path=folder/'delivery.json';delivery=json.loads(receipt_path.read_text())
    if (delivery.get('schema')!=DELIVERY_SCHEMA or delivery.get('status')!='PASS' or
        delivery.get('capture_phase')!='compiler_return_before_frontend_temporary_cleanup' or
        delivery['decision']!=descriptor(path) or delivery['temporary_output_path']!=decision['output'] or
        delivery['selected_plan']!=decision['selected'] or
        delivery['selected_object']!=descriptor(selected['object']) or
        delivery['delivered_binary']['sha256']!=binary_sha256 or
        sha(delivery['delivered_binary']['path'])!=binary_sha256 or
        delivery['compiler_command']!=descriptor(folder/'command.json')):
        raise RuntimeError('durable delivery evidence differs from actual execution')
    paths=[(path,'production_decision'),(root/'request.json','production_request'),
           (root/'common.mlir','production_common_ir'),
           (receipt_path,'delivery_capture'),
           (Path(delivery['delivered_binary']['path']),'delivered_binary')]
    for item in decision['artifacts']:
        if not item.get('compiled'):continue
        obj=Path(item['object'])
        if sha(obj)!=item['object_sha256']:raise RuntimeError('candidate object changed')
        paths.append((obj,'candidate_binary'))
        feature=Path(item['feature_file'])
        for file,kind in [(feature,'candidate_features'),
                          (Path(str(feature)+'.mlir'),'candidate_low_level_ir'),
                          (obj.parent/'metadata.json','candidate_metadata')]:
            if file.is_file():paths.append((file,kind))
        if item.get('feature_artifacts_bound') and not all(p.is_file() for p in [feature,Path(str(feature)+'.mlir')]):
            raise RuntimeError('bound candidate features missing')
    command=json.loads((folder/'command.json').read_text())
    contexts=[arg.partition('=')[2] for arg in command['argv'] if arg.startswith('--vf-plan-launch-context=')]
    if len(contexts)!=1:raise RuntimeError('production command lacks unique submitted launch context')
    submitted=Path(contexts[0])
    if submitted.resolve()!=(folder/'launch_context.json').resolve():
        raise RuntimeError('submitted launch context is outside this compiler invocation')
    if command.get('submitted_launch_context')!=descriptor(submitted):
        raise RuntimeError('submitted launch context lacks matching pre-execution hash')
    context=json.loads(submitted.read_text())
    if (context.get('compiler_executable_sha256')!=command['sha256'] or
        context.get('compiler_input_sha256')!=sha(folder/'compiler_input.mlir')):
        raise RuntimeError('submitted launch context is not bound to this compiler/input')
    paths.append((submitted,'submitted_launch_context'))
    copied=root/'launch_context.json'
    if copied.is_file():
        # The native driver parses and reserializes JSON with LLVM's writer.
        # Retain both original byte hashes, but compare the complete values.
        if json.loads(copied.read_text())!=context:raise RuntimeError('production launch context copy differs from submitted context')
        paths.append((copied,'production_launch_context'))
    elif (str(decision['selected']).lower()!='p0' or
          any(item.get('feature_artifacts_bound') for item in decision['artifacts'])):
        raise RuntimeError('non-fallback production plan lacks bound launch context copy')
    # Early native validation can reject the context before copying it. This is
    # admissible only for genuine P0 delivery; submitted context is diagnostic,
    # never evidence that features or runtime scope were qualified.
    profiles=[arg.partition('=')[2] for arg in command['argv'] if arg.startswith('--vf-cost-profile=') and arg.partition('=')[2]]
    if len(profiles)>1:raise RuntimeError('ambiguous profile argument')
    if profiles and Path(profiles[0]).is_file():paths.append((Path(profiles[0]),'cost_profile'))
    anchored=list(artifacts);seen={str(Path(x['path']).resolve()) for x in anchored}
    for file,kind in paths:
        key=str(file.resolve())
        if key not in seen:
            anchored.append({'path':str(file),'sha256':sha(file),'kind':kind});seen.add(key)
    return anchored
