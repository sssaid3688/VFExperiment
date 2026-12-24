"""Recreate the pinned machine-facing source files in a separate private directory.

No device is accessed. Every file is checked before any output is written.
The path map is private to the original deployment and must stay outside Git.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
MARKER = re.compile(rb"@(VF_[A-Z0-9_]+)@")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("paths", type=Path, help="private JSON mapping from placeholder names to original strings")
    args.add_argument("--out", type=Path, help="new directory outside the repository, default is verify only")
    args.add_argument("--fixed-archive", type=Path, help="existing VF-011 frozen reference archive")
    opt = args.parse_args()
    repo = BASE.parent
    if opt.paths.resolve().is_relative_to(repo):
        args.error("keep the private path map outside the repository")
    if opt.out and (opt.out.exists() or opt.out.resolve().is_relative_to(repo)):
        args.error("choose a new output directory outside the repository")
    mapping = json.loads(opt.paths.read_bytes())
    manifest = json.loads((BASE / "source_hashes.json").read_bytes())
    payload = {}

    def expand(match):
        key = match[1].decode()
        value = mapping.get(key)
        if not isinstance(value, str) or not value:
            args.error("missing path value for " + key)
        return value.encode("utf-8")

    for name, digest in manifest.items():
        src = BASE / name
        if Path(name).is_absolute() or ".." in Path(name).parts or not src.resolve().is_relative_to(BASE):
            args.error("invalid manifest path")
        data = MARKER.sub(expand, src.read_bytes())
        if sha256(data).hexdigest() != digest:
            args.error("source or private path differs from the recorded version in " + name)
        payload[name] = data
    print(f"Verified {len(payload)} frozen source and configuration files")
    if opt.fixed_archive:
        archive = opt.fixed_archive.read_bytes()
        expected = json.loads(payload["calibrated/schedule.json"])["files"]["vf011_fixed.zip"]
        if sha256(archive).hexdigest() != expected:
            args.error("VF-011 reference archive mismatch")
        payload["calibrated/vf011_fixed.zip"] = archive
        print("Verified VF-011 reference archive")
    if opt.out:
        opt.out.mkdir(parents=True, mode=0o700)
        for name, data in payload.items():
            dest = opt.out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)
            if data.startswith(b"#!"):
                dest.chmod(0o700)
        print("Wrote verified harness to the private output directory")


if __name__ == "__main__":
    main()
