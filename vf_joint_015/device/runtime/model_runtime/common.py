"""CPU-only immutable records and source bindings."""
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def save(path, record):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError('immutable record collision: ' + str(path))
    path.write_bytes(data)


def binding(path):
    p = Path(path).resolve(); s = p.stat()
    return {'path': str(p), 'sha256': sha(p), 'bytes': s.st_size,
            'mtime_ns': s.st_mtime_ns, 'inode': s.st_ino}


def verify_bindings(records):
    for item in records.values() if isinstance(records, dict) else records:
        if sha(item['path']) != item['sha256']:
            raise ValueError('source binding changed: ' + item['path'])
