"""Quality controls for the isolated, fixed-policy VF-011 experiment."""
import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path

HASH = 'dcac5693302ac45b01f78d9188ce8341ab90db2bb295b2d8535671cd0364530f'
PLANS = ('p0', 'chain', 'pressure-split', 'reduce-pre', 'reduce-post', 'staged')
ARMS = (*PLANS, 'legacy-on', 'uncapped-off')
CAPS = ('hfusion-max-fused-elementwise-ops', 'hfusion-max-fused-ops-in-auto-vectorize-v2')
COMMON = {'enable-hfusion-compile':'true', 'enable-triton-kernel-compile':'true',
          'enable-auto-vectorize-v2':'true', 'enable-vf-merge-level':'0',
          'vf-fusion-mode':'ub-aware-max-parallel'}
FRONT = {'enable_vf_fusion', 'vf_fusion_mode', 'vf_merge_level', 'enable_auto_vectorize_v2'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def flags(name):
    require(name in ARMS, 'unknown plan')
    result = dict(COMMON)
    if name != 'uncapped-off':
        result.update(dict(zip(CAPS, ('1','0'))))
    result['enable-vf-fusion'] = 'false' if name in ('p0','uncapped-off') else 'true'
    result['vf-optimization-policy'] = 'classified-v2' if name in PLANS else 'off'
    if name in PLANS:
        result['vf-plan-candidate'] = name
    return result


def case_key(op, m, n):
    return f'{op}_{m}_{n}'


def comparable(arm):
    launch, = arm['launches']
    options = {k:v for k,v in launch['options'].items() if k not in FRONT}
    sources = [arm['source_sha256']] if 'source_sha256' in arm else [
        item['sha256'] for item in arm['sources']]
    # Freeze exactly the non-compiler portion of the archived launches.
    return json.loads(json.dumps(dict(input_sha256=arm['input_sha256'], sources=sources,
        shape=arm.get('actual_shape'), kernel=launch['kernel'], grid=launch['grid'],
        options=options, adapter_sha256=arm.get('adapter_sha256'))))


def check_native(out, report, command, name):
    command_path = Path(report['upper_compiler_command'])
    require(command_path.resolve().is_relative_to(out.resolve()) and
            digest(command_path) == report['upper_compiler_command_sha256'], 'unbound command')
    require(command['sha256'] == HASH and command['enforced_options'] == flags(name)
            and not command['trace_only'] and report['returncode'] == 0, 'compiler mismatch')
    argv = command['argv']
    for key in set(flags('staged')) | {'vf-cost-profile', 'vf-fusion-cost-profile'}:
        args = [a for a in argv if a.lstrip('-').split('=', 1)[0] == key]
        expected = ['--' + key + '=' + flags(name)[key]] if key in flags(name) else []
        require(args == expected, 'unexpected compiler option ' + key)
    require(not list(command_path.parent.glob('plans/compile-*/decision.json')),
            'automatic selection not allowed')
    support = command_path.parent / 'features.json.support.json'
    if support.exists():
        record = json.loads(support.read_bytes())
        require(name in PLANS[1:] and record['requested_candidate'] == name
                and record['p0_fallback'] and record['fallback_completed']
                and record['object_sha256'] == report['object_sha256'], 'invalid fallback')
        return True
    return False


def check_arm(row, name, ref):
    require(comparable(row) == ref, 'input, kernel, source or geometry changed')
    launch, = row['launches']
    opts = launch['options']
    require(opts['enable_vf_fusion'] is (flags(name)['enable-vf-fusion'] == 'true')
            and opts['vf_merge_level'] == 0 and opts['enable_auto_vectorize_v2']
            and opts['vf_fusion_mode'] == 'ub-aware-max-parallel', 'frontend options')
    if ref['adapter_sha256'] is not None:
        require(row['correctness'] is True, 'adapter correctness')
    check = row['output_sentinel_validation']
    require(check['status'] == 'PASS' and check['guard_elements'] == 262144
            and check['outputs'] and all(check[k] is True for k in
            ('all_outputs_written_and_finite', 'guarded', 'prefix_suffix_unchanged',
             'inputs_unchanged', 'pointer_aliases_preserved')), 'sentinels')
    rec, = row['native']
    require(rec['compiler'] == HASH and rec['flags'] == flags(name)
            and rec['contractions'] >= 0 and rec['vf_calls'] >= 0
            and re.fullmatch('[0-9a-f]{64}', rec['binary'])
            and check['exact_binary_sha256'] == row['binaries'] == [rec['binary']],
            'object receipt')
    if name == 'p0':
        require(rec['contractions'] == 0, 'P0 contracted')


def timing(t, names=ARMS):
    require(t['seed'] == 20261210 and t['warmup_calls'] == 25 and
            t['calls_per_replay'] == 1000 and t['graph_warmup_replays'] == 3
            and t['auto_dispatch_capture'] is False, 'timer protocol')
    rnd = random.Random(t['seed'])
    schedule = []
    for _ in range(10):
        order = list(names)
        rnd.shuffle(order)
        schedule.append(order)
    require(schedule == t['schedule'] and set(t['rounds']) == set(names), 'pair order')
    values = {}
    for name in names:
        rounds = t['rounds'][name]
        require(len(rounds) == 10, 'incomplete timing')
        values[name] = []
        for i, r in enumerate(rounds):
            chunks = r['chunks']
            require(r['round'] == i and r['calls_per_replay'] == 1000 and chunks
                    and all(isinstance(c['graph_replays'], int) and c['graph_replays'] > 0
                            and math.isfinite(c['device_ms']) and c['device_ms'] > 0
                            for c in chunks), 'chunk records')
            ms = sum(c['device_ms'] for c in chunks)
            calls = 1000 * sum(c['graph_replays'] for c in chunks)
            us = ms * 1000 / calls
            require(ms >= 100 and math.isclose(ms, r['device_ms'], rel_tol=1e-12)
                    and calls == r['iterations']
                    and math.isclose(us, r['latency_us'], rel_tol=1e-12), 'timing units')
            values[name].append(us)
    return values


def summarize(t, rows):
    lat = timing(t)
    result = {}
    for name in ARMS:
        binary, = rows[name]['binaries']
        same = rows[name]['binaries'] == rows['p0']['binaries']
        raw = statistics.geometric_mean(x/y for x, y in zip(lat['p0'], lat[name]))
        result[name] = dict(binary=binary, same_as_p0=same, raw=raw,
                            normalized=1.0 if same else raw,
                            support_fallback=rows[name]['support_fallback'],
                            identical_arms=[k for k in ARMS if k != name and
                                            rows[k]['binaries'] == [binary]])
    return result
