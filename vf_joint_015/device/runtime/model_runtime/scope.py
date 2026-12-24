"""Contracts cover one exact fixed generation case, never arbitrary inputs.

Observed launch values are admissible only together with an audited immutable
generation graph, complete 128-step schedule and matching warmup replays.
"""
import copy
from pathlib import Path
from .common import digest, sha, save, read, verify_bindings

TRACE_SCHEMA = 'vf-model-fixed-schedule-trace-v2'
CONTRACT_SCHEMA = 'vf-fixed-model-schedule-contract-v2'


def bind_frontend_metadata(context, metadata):
    """Bind observed launcher coalescing, without changing the original launch."""
    factor, axis = metadata.get('coalesce_factor'), metadata.get('coalesce_axis')
    if type(factor) is not int or factor < 1 or type(axis) is not int or axis not in (-1, 0, 1, 2):
        raise ValueError('invalid actual frontend coalescing metadata')
    if factor > 1 and axis < 0: raise ValueError('coalesced launcher has no axis')
    actual = {'coalesce_factor': factor, 'coalesce_axis': axis}
    context['coalesce_factor'] = factor
    context['frontend_launch_metadata'] = actual
    context['launch_signature']['frontend_launch_metadata'] = actual
    return actual


def identity(source_sha256, frontend_key):
    if not isinstance(frontend_key, str):
        raise ValueError('actual installed Triton string cache key required')
    return digest({'source_sha256': source_sha256, 'frontend_key': frontend_key})


def stable_launch(context, varying_names):
    launch = copy.deepcopy(context['launch_signature'])
    launch.pop('physical_program_count', None)
    for name in varying_names: launch['arguments'].pop(name, None)
    return launch


class Trace:
    def __init__(self, case, profile, graph_audit, source_bindings):
        if profile not in ('A', 'B') or case['generate'] != 128:
            raise ValueError('fixed A/B 128-token generation only')
        if graph_audit.get('status') != 'PASS_FIXED_SOURCE_GRAPH_AUDIT':
            raise ValueError('finite observations alone do not prove source invariance')
        if graph_audit.get('token_value_control_flow') is not False:
            raise ValueError('token-dependent generation is outside this contract')
        self.case, self.profile = case, profile
        self.graph_audit, self.bindings = graph_audit, source_bindings
        self.keys, self.events, self.stages = {}, [], []
        self.stage_name = None

    def stage(self, kind, step, offset, **extra):
        event = {'kind': kind, 'step': step, 'offset': offset, **extra}
        self.stages.append(event); self.stage_name = event

    def observe(self, key, context, binary_sha256):
        if self.stage_name is None: raise ValueError('launch outside fixed generation stage')
        ident = identity(context['launch_signature']['source_sha256'], key)
        row = self.keys.setdefault(ident, {'frontend_key': key, 'first_context': context,
            'scalar_values': {}, 'grids': {}, 'launch_signatures': {}, 'calls': 0,
            'p0_binary_sha256': binary_sha256})
        if row['p0_binary_sha256'] != binary_sha256:
            raise ValueError('one cache key delivered different trace binaries')
        if context['runtime_abi_signature'] != row['first_context']['runtime_abi_signature']:
            raise ValueError('cache key changed ABI')
        for index, value in context['scalar_arguments'].items():
            row['scalar_values'].setdefault(index, {})[digest(value)] = value
        row['grids'][digest(context['logical_grid'])] = context['logical_grid']
        row['launch_signatures'][digest(context['launch_signature'])] = context['launch_signature']
        row['calls'] += 1
        self.events.append({'key': ident, 'stage': self.stage_name,
            'launch_sha256': digest(context['launch_signature']),
            'scalar_arguments': context['scalar_arguments'], 'grid': context['logical_grid']})

    def finish(self):
        if self.case.get('schedule') == 'validation32':
            expected=[]
            for window in range(32):
                expected.append({'kind':'validation_full_forward','step':window,'offset':0})
                for start in range(0,511,32):
                    expected.append({'kind':'validation_lm_head','step':window,'offset':start})
                expected.append({'kind':'validation_prefill','step':window,'offset':0})
                for step in range(12):
                    expected.append({'kind':'validation_argmax','step':window,'offset':step})
                    if step<11:expected.append({'kind':'validation_decode','step':window,'offset':500+step})
        else:
            expected = [{'kind': 'forward', 'step': 0, 'offset': 0},
                    {'kind': 'argmax', 'step': 0, 'offset': 0}]
            for j in range(127):
                expected += [{'kind': 'forward', 'step': j+1, 'offset': self.case['prompt']+j},
                         {'kind': 'argmax', 'step': j+1, 'offset': self.case['prompt']+j}]
        observed_stages=[]
        for event in self.events:
            if not observed_stages or observed_stages[-1]!=event['stage']:observed_stages.append(event['stage'])
        if self.stages != expected or observed_stages!=expected or any(not x['calls'] for x in self.keys.values()):
            raise ValueError('incomplete or changed fixed 128-token schedule')
        return {'schema': TRACE_SCHEMA, 'status': 'COMPLETE_P0_SCHEDULE_TRACE',
            'case': self.case, 'profile': self.profile, 'native_mode': 'forced_complete_P0_no_profile',
            'source_bindings': self.bindings, 'graph_audit': self.graph_audit,
            'stages': self.stages, 'keys': self.keys, 'events': self.events,
            'sequence_sha256': digest(self.events), 'performance_result': False,
            'scope': 'this frozen checkpoint/configuration/input and source graph only',
            'schedule_kind':self.case.get('schedule','generation128')}


def seal(trace_path, out):
    trace = read(trace_path)
    if trace.get('schema') != TRACE_SCHEMA or trace.get('status') != 'COMPLETE_P0_SCHEDULE_TRACE':
        raise ValueError('complete actual P0 generation trace required')
    verify_bindings(trace['source_bindings'])
    if digest(trace['events']) != trace['sequence_sha256']:
        raise ValueError('trace sequence changed')
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    bindings = dict(trace['source_bindings'])
    bindings[str(Path(trace_path).resolve())] = {'path': str(Path(trace_path).resolve()), 'sha256': sha(trace_path)}
    contracts = {}
    for key, row in trace['keys'].items():
        first = row['first_context']; fixed, varying = [], []
        for arg in first['runtime_abi_signature']:
            if arg['type'].startswith('*'): continue
            index = str(arg['entry_argument_index'])
            if len(row['scalar_values'][index]) == 1: fixed.append(int(index))
            else: varying.append(arg['name'])
        grid_fixed = len(row['grids']) == 1
        signatures = {digest(stable_launch({'launch_signature': value}, varying))
                      for value in row['launch_signatures'].values()}
        metadata = first.get('frontend_launch_metadata', {})
        coalescing_known = metadata.get('coalesce_factor') == 1
        reasons = []
        if not grid_fixed: reasons.append('changing_logical_grid')
        if len(signatures) != 1: reasons.append('changing_structural_launch_signature')
        if not coalescing_known: reasons.append('coalesced_or_unproved_physical_launch_geometry')
        if first.get('model_frontend_safety',{}).get('applied'):reasons.append('common_frontend_scalar_index_correctness_guard_requires_p0')
        record = {'schema': CONTRACT_SCHEMA, 'case': trace['case'], 'profile': trace['profile'],
            'cache_key': row['frontend_key'], 'cache_identity': key, 'call_count': row['calls'],
            'fixed_entry_argument_indices': fixed, 'varying_argument_names': varying,
            'scalar_arguments': {str(i): first['scalar_arguments'][str(i)] for i in fixed},
            'launch_signature': stable_launch(first, varying),
            'logical_grid': first['logical_grid'] if grid_fixed else None,
            'frontend_launch_metadata': metadata,
            'model_frontend_safety':first.get('model_frontend_safety'),
            'p0_binary_sha256': row['p0_binary_sha256'],
            'p0_required_reasons': reasons,
            'launch_geometry_fixed': grid_fixed,
            'structural_launch_signature_fixed': len(signatures) == 1,
            'source_bindings': bindings, 'trace_path': str(Path(trace_path).resolve()),
            'trace_sha256': sha(trace_path), 'trace_sequence_sha256': trace['sequence_sha256'],
            'source_graph_audit': trace['graph_audit'], 'warmup_replay_required': True,
            'capture_guard_active': True,
            'scope_limit': 'fixed 128-token case; no arbitrary-input or general-KV claim',
            'runtime_guard': 'exact complete trace replay before timing; no per-call hashing/binder during timing'}
        path = out/(key+'.json'); save(path, record)
        contracts[key] = {'path': str(path.resolve()), 'sha256': sha(path),
                          'geometry_eligible': not reasons,
                          'p0_required_reasons': reasons,
                          'frontend_launch_metadata': metadata,
                          'calls': row['calls']}
    manifest = {'schema': 'vf-model-scope-manifest-v2', 'case': trace['case'],
        'profile': trace['profile'], 'trace_path': str(Path(trace_path).resolve()),
        'trace_sha256': sha(trace_path), 'contracts': contracts, 'performance_admitted': False}
    save(out/'manifest.json', manifest)
    return manifest


def scope_for_compile(context, key, manifest):
    ident = identity(context['launch_signature']['source_sha256'], key)
    item = manifest['contracts'].get(ident)
    if item is None: raise ValueError('unknown model frontend cache key')
    verify_bindings([item]); contract = read(item['path']); verify_bindings(contract['source_bindings'])
    metadata = contract.get('frontend_launch_metadata')
    if metadata: bind_frontend_metadata(context, metadata)
    else: context['coalesce_factor'] = None
    if not item['geometry_eligible']:
        return {'kind': 'dynamic_runtime', 'fixed_entry_argument_indices': [],
                'reason': ';'.join(item.get('p0_required_reasons', ['unproved_launch_geometry'])),
                'contract_path': item['path'], 'contract_sha256': item['sha256'],
                'p0_binary_sha256': contract['p0_binary_sha256']}
    for index, value in contract['scalar_arguments'].items():
        if context['scalar_arguments'].get(index) != value:
            raise ValueError('fixed model scalar violated before compilation')
    if stable_launch(context, contract['varying_argument_names']) != contract['launch_signature']:
        raise ValueError('model structural launch contract violated')
    bindings = dict(contract['source_bindings']); bindings[item['path']] = {'path': item['path'], 'sha256': item['sha256']}
    return {'kind': 'fixed_model_schedule', 'fixed_entry_argument_indices': contract['fixed_entry_argument_indices'],
            'contract_path': item['path'], 'contract_sha256': item['sha256'],
            'source_bindings': bindings, 'capture_guard_active': True,
            'cache_key': key, 'trace_sequence_sha256': contract['trace_sequence_sha256']}


def require_paired_trace_p0_identity(a, b):
    """Compare actual A/B P0 objects for the same external schedule, not keys."""
    if a['case'] != b['case'] or a['stages'] != b['stages'] or len(a['events']) != len(b['events']):
        raise ValueError('A/B P0 trace schedules differ')
    checked = {}
    for left, right in zip(a['events'], b['events']):
        if any(left[k] != right[k] for k in ('stage', 'launch_sha256', 'scalar_arguments', 'grid')):
            raise ValueError('A/B P0 external launch changed')
        ar, br = a['keys'][left['key']], b['keys'][right['key']]
        if ar['p0_binary_sha256'] != br['p0_binary_sha256']:
            raise ValueError('B forced P0 object differs from actual A object')
        checked[right['key']] = {'a_key': left['key'], 'b_key': right['key'],
            'binary_sha256': ar['p0_binary_sha256'],
            'frontend_launch_metadata': br['first_context'].get('frontend_launch_metadata')}
    return {'status': 'PASS_ACTUAL_A_B_P0_BINARY_IDENTITY', 'keys': checked,
            'event_count': len(a['events']), 'performance_result': False}


def scope_coverage(trace,manifest):
    """Complete observed calls, separate from native admission or time share."""
    rows=[];groups={};total=sum(row['calls'] for row in trace['keys'].values())
    for key,row in trace['keys'].items():
        item=manifest['contracts'][key];launch=row['first_context']['launch_signature']
        name=launch.get('entrypoint','unknown')
        entry={'key':key,'entrypoint':name,'calls':row['calls'],'call_fraction':row['calls']/total,
            'frontend_launch_metadata':item['frontend_launch_metadata'],
            'scope_geometry_eligible':item['geometry_eligible'],'p0_required_reasons':item['p0_required_reasons'],
            'native_16_feature_countability':'NOT_YET_EVALUATED_WITH_FINAL_SCOPE',
            'affected_time_fraction':None,'source_sha256':launch['source_sha256']}
        rows.append(entry);group=groups.setdefault(name,{'calls':0,'scope_ineligible_calls':0,'factors':set()})
        group['calls']+=row['calls'];group['scope_ineligible_calls']+=row['calls'] if not item['geometry_eligible'] else 0
        group['factors'].add(item['frontend_launch_metadata'].get('coalesce_factor'))
    for group in groups.values():
        group['call_fraction']=group['calls']/total;group['factors']=sorted(group['factors'],key=lambda x: -1 if x is None else x)
    return {'schema':'vf-model-complete-scope-coverage-v2','case':trace['case'],'profile':trace['profile'],
        'complete_schedule':True,'total_kernel_calls':total,'keys':rows,'by_entrypoint':groups,
        'time_coverage':'UNKNOWN; call fractions cannot establish end-to-end speedup bounds',
        'performance_result':False}
