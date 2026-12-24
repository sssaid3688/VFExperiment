"""Shared model-only guard for scalar-indexed vector memory tile coalescing.

This is a conservative workaround for a reproduced backend failure, not a
claim that the original tile rewrite is mathematically wrong. It uses typed
initial MLIR SSA and never names kernels, models, widths or launch sizes.
Affected kernels receive a derived frontend identity and must use true P0.
The audited traversal covers direct SSA arithmetic/pointer chains; it does not
infer dependence through SCF block arguments, loop-carried values or calls.
"""
import copy,os,re
from pathlib import Path
from .common import read,save,sha,digest,verify_bindings

VERSION='model-scalar-index-tile-guard-v1'
_installed=False


def graph(module):
    ids={};nodes=[]
    def number(value):
        ident=value.id()
        if ident not in ids:ids[ident]=len(ids)
        return ids[ident]
    def visit(op):
        nodes.append({'op':op.get_name(),
            'inputs':[{'id':number(op.get_operand(i)),'type':str(op.get_operand(i).get_type())} for i in range(op.get_num_operands())],
            'outputs':[{'id':number(op.get_result(i)),'type':str(op.get_result(i).get_type())} for i in range(op.get_num_results())]})
    module.walk(visit)
    return nodes


def classify(nodes):
    seeds=set();tainted=set();loads=[]
    for index,node in enumerate(nodes):
        if (node['op']=='tt.load' and len(node['outputs'])==1 and node['inputs'] and
            re.fullmatch(r'i(8|16|32|64)',node['outputs'][0]['type']) and
            re.fullmatch(r'!tt.ptr<i(8|16|32|64)(, 1)?>',node['inputs'][0]['type'])):
            seeds.add(node['outputs'][0]['id']);loads.append(index)
    tainted.update(seeds)
    allowed={'tt.addptr','tt.splat','tt.broadcast','tt.expand_dims','arith.addi','arith.subi','arith.muli',
             'arith.divsi','arith.divui','arith.remsi','arith.remui','arith.extsi','arith.extui',
             'arith.trunci','arith.index_cast','arith.select','arith.andi','arith.ori','arith.shli','arith.shrsi','arith.shrui'}
    changed=True
    while changed:
        changed=False
        for node in nodes:
            if node['op'] in allowed and any(v['id'] in tainted for v in node['inputs']):
                for value in node['outputs']:
                    if value['id'] not in tainted:tainted.add(value['id']);changed=True
    sinks=[index for index,node in enumerate(nodes) if node['op'] in ('tt.load','tt.store') and node['inputs'] and
           node['inputs'][0]['id'] in tainted and node['inputs'][0]['type'].startswith('tensor<') and
           '!tt.ptr<' in node['inputs'][0]['type']]
    return {'applied':bool(sinks),'reason':'scalar_integer_gm_index_reaches_vector_memory_pointer' if sinks else 'no_scalar_index_vector_memory_path',
            'scalar_load_node_indices':loads,'vector_memory_node_indices':sinks,'typed_ssa_graph_sha256':digest(nodes)}


def derived_context(context,evidence):
    result=copy.deepcopy(context);result['model_frontend_safety']=evidence
    if evidence['applied']:
        front=result['frontend'];front['identity']+=':'+VERSION+':'+evidence['source']['sha256']
        front['binding_files'][evidence['source']['path']]=evidence['source']['sha256']
        result['runtime_value_scope']={'kind':'dynamic_runtime','fixed_entry_argument_indices':[],
            'reason':'common model frontend correctness workaround; affected kernel requires true P0'}
    return result


def artifact_directory(root,initial,parent):
    # Distinct real JIT keys/launch contracts can lower to identical initial
    # TTIR. Their provenance must not share a mutable native-context filename.
    return Path(root)/'frontend_safety'/digest({'initial':initial,'version':VERSION,
                                              'parent_launch_context':parent})


def write_ir(path,text):
    data=text.encode()
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('immutable frontend IR collision: '+str(path))
    else:
        with path.open('xb') as stream:stream.write(data)


def transform(stage,module,metadata):
    from triton._C.libtriton import ir
    initial=str(module);nodes=graph(module);decision=classify(nodes)
    original=Path(os.environ['VF_PLAN_CONTEXT_SOURCE'])
    parent={'path':str(original),'sha256':sha(original)}
    folder=artifact_directory(os.environ['VF_CASE_DIR'],initial,parent)
    folder.mkdir(parents=True,exist_ok=True)
    initial_path=folder/'initial.ttir';write_ir(initial_path,initial)
    seeded=initial
    if decision['applied']:
        if 'hacc.coalesce_factor' in initial:raise ValueError('guard input unexpectedly already coalesced')
        builder=ir.builder(module.context)
        module.set_attr('hacc.coalesce_factor',builder.get_int32_attr(1))
        module.set_attr('hacc.coalesce_axis',builder.get_int32_attr(-1))
        seeded=str(module)
    seeded_path=folder/'guarded.ttir';write_ir(seeded_path,seeded)
    lowered=stage(module,metadata);lowered_path=folder/'lowered.ttadapter';write_ir(lowered_path,str(lowered))
    if decision['applied'] and metadata.get('coalesce_factor')!=1:
        raise ValueError('another coalescing rewrite bypassed the model correctness guard')
    source={'path':str(Path(__file__).resolve()),'sha256':sha(__file__)}
    receipt={'schema':'vf-model-common-frontend-correctness-v2','version':VERSION,**decision,
        'source':source,'parent_launch_context':parent,'kernel_math_or_external_block_grid_changed':False,
        'basis':'typed initial-IR SSA, independent of kernel/model name',
        'final_backend_root_cause':'UNRESOLVED; bounded trigger workaround',
        'actual_frontend_launch_metadata':{k:metadata.get(k) for k in ('coalesce_factor','coalesce_axis')},
        'files':[{'path':str(p),'sha256':sha(p)} for p in (initial_path,seeded_path,lowered_path)]}
    path=folder/'receipt.json';save(path,receipt)
    evidence={'applied':decision['applied'],'reason':decision['reason'],'source':source,
              'receipt':{'path':str(path),'sha256':sha(path)}}
    metadata['vf_model_frontend_safety']=evidence
    if decision['applied']:
        context=derived_context(read(original),evidence)
        context['frontend_safety_parent_context']=parent
        target=folder/'native_launch_context.json';save(target,context)
        os.environ['VF_PLAN_CONTEXT_SOURCE']=str(target)
    return lowered


def install():
    global _installed
    if _installed:return
    from triton.backends import backends
    changed=[]
    for item in backends.values():
        klass=item.compiler
        if klass.__module__!='ascend':continue
        original=klass.add_stages
        def add_stages(self,stages,options,_original=original):
            _original(self,stages,options)
            if 'ttadapter' in stages:
                stage=stages['ttadapter'];stages['ttadapter']=lambda module,metadata:transform(stage,module,metadata)
        klass.add_stages=add_stages;changed.append(klass)
    if len(changed)!=1:raise ValueError('actual model Ascend backend not uniquely identified')
    _installed=True


def verify_metadata(evidence):
    if not isinstance(evidence,dict) or type(evidence.get('applied')) is not bool:
        raise ValueError('compiled object lacks common frontend guard receipt')
    verify_bindings([evidence['source'],evidence['receipt']]);receipt=read(evidence['receipt']['path']);verify_bindings(receipt['files'])
    if not receipt.get('parent_launch_context'):raise ValueError('frontend guard lacks original launch context binding')
    verify_bindings([receipt['parent_launch_context']])
    if (receipt['schema']!='vf-model-common-frontend-correctness-v2' or receipt['version']!=VERSION or
        receipt['applied']!=evidence['applied'] or receipt['source']!=evidence['source'] or
        evidence['source']!={'path':str(Path(__file__).resolve()),'sha256':sha(__file__)}):
        raise ValueError('frontend guard receipt or isolated source identity mismatch')
    return receipt


def verify_evidence(evidence,command,binary):
    receipt=verify_metadata(evidence)
    if evidence['applied']:
        folder=Path(command).parent;context=read(folder/'launch_context.json')
        if context.get('model_frontend_safety')!=evidence:raise ValueError('native compiler did not bind frontend guard')
        parent=context.get('frontend_safety_parent_context')
        if not parent or parent!=receipt['parent_launch_context']:raise ValueError('missing or mismatched original frontend context binding')
        verify_bindings([parent]);expected=derived_context(read(parent['path']),evidence)
        if any(context.get(key)!=expected[key] for key in ('frontend','runtime_value_scope','model_frontend_safety')):
            raise ValueError('native compiler frontend identity or forced P0 scope was changed')
        cmd=read(command)
        if cmd['enforced_options']['enable-vf-fusion']=='true':
            decisions=[read(p) for p in folder.glob('plans/compile-*/decision.json')]
            if len(decisions)!=1 or str(decisions[0]['selected']).lower()!='p0' or decisions[0]['output_sha256']!=binary:
                raise ValueError('guarded kernel did not deliver genuine native P0')
    return [dict(item,kind='frontend_correctness_guard') for item in [evidence['source'],evidence['receipt'],*receipt['files']]]
