"""Fail-closed provenance utilities. No accelerator imports at module scope."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(data + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def verify_files(files):
    if not files:
        raise ValueError('EMPTY_SOURCE_BINDING')
    for item in files:
        if sha(item['path']) != item['sha256']:
            raise ValueError('SOURCE_CHANGED: ' + item['path'])


def positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('INVALID_POSITIVE_' + label)
    return value


def require_device(device):
    if device not in (0, 1):
        raise ValueError('ONLY_PHYSICAL_NPU0_OR_NPU1')
    if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != str(device):
        raise ValueError('VISIBLE_DEVICE_MISMATCH')
    if os.environ.get('VF_DEVICE_ID') != str(device):
        raise ValueError('PHYSICAL_DEVICE_MISMATCH')


def validate_rounds(rounds, minimum=10):
    if len(rounds) != minimum or {x['round'] for x in rounds} != set(range(minimum)):
        raise ValueError('INCOMPLETE_PAIRED_ROUNDS')
    for record in rounds:
        if positive(record['device_ms'], 'DEVICE_MS') < 100:
            raise ValueError('ROUND_SHORTER_THAN_100MS')
        positive(record['iterations'], 'ITERATIONS')
        positive(record['latency_us'], 'LATENCY')
        calculated = record['device_ms'] * 1000 / record['iterations']
        if not math.isclose(calculated, record['latency_us'], rel_tol=1e-9):
            raise ValueError('ROUND_LATENCY_MISMATCH')
