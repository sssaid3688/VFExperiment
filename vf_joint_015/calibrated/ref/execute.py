"""Run only on the original Linux machine after explicit choice of smoke or full."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import qc

HERE = Path(__file__).resolve().parent
ROOT = Path('@VF_STUDY_ROOT@')
OPS = Path('@VF_OPS_ROOT@')


def read(f):
    return json.loads(f.read_bytes())


def write(f, obj):
    with f.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)


def check():
    for name, sha in read(HERE/'files.json').items():
        qc.require(qc.digest(HERE/name) == sha, 'bundle changed ' + name)
    plan = read(HERE/'plan.json')
    qc.require(len(plan['cases']) == 84 and plan['arms'] == list(qc.ARMS), 'schedule changed')
    qc.require(plan['flags'] == {k: qc.flags(k) for k in qc.ARMS}, 'flags changed')
    for path, sha in plan['runtime'].items():
        qc.require(qc.digest(ROOT/path) == sha, 'runtime changed ' + path)
    for path, sha in plan['adapters'].items():
        qc.require(qc.digest(OPS/path) == sha, 'adapter changed ' + path)
    cfg = read(ROOT/'model_native_config.json')
    for item in cfg['bindings']:
        qc.require(qc.digest(item['path']) == item['sha256'], 'dependency ' + item['path'])
    qc.require(cfg['arms']['B']['compiler']['sha256'] == qc.HASH, 'compiler')
    return plan


def run(plan, mode):
    qc.require(sys.platform == 'linux' and sys.flags.optimize == 0, 'Linux without -O required')
    work = Path(tempfile.mkdtemp(prefix='vf011_fixed_', dir='/data2'))
    print('New output', work, flush=True)
    for f in ['worker.py', 'qc.py', 'softmax_triton.py', 'opproxy', 'plan.json', 'files.json']:
        shutil.copyfile(HERE/f, work/f)
    (work/'opproxy').chmod(0o700)
    (work/'ops').symlink_to(OPS, target_is_directory=True)
    (work/'bin').mkdir()
    (work/'bin/bishengir-compile').symlink_to('../opproxy')
    (work/'out').mkdir()
    cases = list(plan['cases'].items())
    if mode == 'smoke':
        cases = cases[:1]
    write(work/'schedule.json', dict(mode=mode, keys=[k for k, r in cases],
        device=0, fit=False, separate_from_original=True, compiler=qc.HASH,
        executor_sha256=qc.digest(__file__), bundle_sha256=qc.digest(HERE/'files.json')))
    env = dict(os.environ, VF_DEVICE_ID='0', PYTHONDONTWRITEBYTECODE='1')
    for name in ('VF_MODEL_TRACE_ONLY', 'VF_COMPILER_EXTRA_JSON', 'VF_MODEL_OPTIONS',
                 'VF_EXTENSION_BLOCK', 'VF_SILU_BLOCK', 'VF_BLOCK_ROWS', 'VF_BLOCK_COLS',
                 'PYTHONOPTIMIZE', 'VF_LOWER_NATIVE'):
        qc.require(not env.get(name), 'unexpected runtime variable ' + name)
    failed = 0
    for key, row in cases:
        op, m, n = row['coordinate']
        qc.require(qc.case_key(op, m, n) == key, 'case key')
        with (work/'out'/(key+'.log')).open('xb') as log:
            process = subprocess.run(['bash', str(ROOT/'env.sh'), str(work/'worker.py'),
                'out', op, str(m), str(n)], cwd=work, env=env, stdout=log, stderr=log)
        passed = False
        failure = ''
        try:
            qc.require(process.returncode == 0, 'worker failed')
            result = read(work/'out'/key/'result.json')
            qc.require(result['status'] == 'PASS' and result['operator'] == op
                       and result['shape'] == [m,n] and result['device'] == '0'
                       and set(result['arms']) == set(qc.ARMS), 'result mismatch')
            for name in qc.ARMS:
                qc.check_arm(result['arms'][name], name, row['ref'])
            qc.require(qc.summarize(result['timing'], result['arms']) == result['summary'],
                       'aggregate mismatch')
            passed = True
        except Exception as exc:
            failure = repr(exc)
            failed += 1
        with (work/'index.jsonl').open('a', encoding='utf-8') as fp:
            fp.write(json.dumps(dict(case=key, pass_all=passed, rc=process.returncode,
                                     failure=failure)) + '\n')
        print(key, 'PASS' if passed else 'FAIL ' + failure, flush=True)
        if not passed:
            # A first failure ends this session. Preserve all missing cases explicitly.
            break
    n_done = sum(1 for _ in (work/'index.jsonl').read_text().splitlines())
    write(work/'terminal.json', dict(planned=len(cases), completed=n_done, failed=failed,
         unattempted=[k for k,_ in cases[n_done:]], status='INCOMPLETE' if failed else 'COMPLETE'))
    return int(bool(failed))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', choices=('smoke','full'))
    args = p.parse_args()
    plan = check()
    if args.run is not None:
        raise SystemExit(run(plan, args.run))
    print('File checks passed. No device task started.')
