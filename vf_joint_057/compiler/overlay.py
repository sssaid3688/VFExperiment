"""Assemble the compiler delta from tracked sources, without modifying the checkout."""

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "vf_joint_015" / "compiler"
TARGET = "bishengir/lib/Dialect/HFusion/Transforms/"
MANIFEST = "15d4a97e0a6db3eee8f84be40f2c5cef9720b014a6fa7d8507df3b76a355362f"
NATIVE = {
    "PreVectorizationFusion.cpp": "70455107dc71b21be5ffbb20d381b3249c74646fd2a0df421e0e04f7b6b88761",
    "PlanCandidateFusion.inc": "baa48d88cdfa73f6bf88dc2847ce0ff19a78064268080c5a63260e0ce07631ff",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources(base=BASE):
    manifest = (base / "SHA256SUMS").read_bytes()
    if sha(manifest) != MANIFEST:
        raise ValueError("Unexpected VF-015 compiler source manifest")
    files = {}
    for row in manifest.decode().splitlines():
        expected, name = row.split("  ", 1)
        data = (base / name).read_bytes()
        if sha(data) != expected:
            raise ValueError(f"VF-015 source differs: {name}")
        files[name] = data
    # Preserve the original byte layout, including a trailing space inherited
    # from the base. The published source view omits trailing whitespace.
    pre = "PreVectorizationFusion.cpp"
    anchor = b"using namespace mlir;\n"
    headers = b'#include "llvm/Support/CommandLine.h"\n#include <algorithm>\n'
    files[TARGET + pre] = files[TARGET + pre].replace(anchor, headers + anchor, 1)
    plan = "PlanCandidateFusion.inc"
    files[TARGET + plan] = (HERE / plan).read_bytes()
    for name, expected in NATIVE.items():
        b = files[TARGET + name]
        if (
            sha(b) != expected
            or [l.rstrip() for l in b.splitlines()] != (HERE / name).read_bytes().splitlines()
        ):
            raise ValueError(f"Cannot reproduce the VF-057 compiler input: {name}")
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", help="New directory for the verified overlay")
    args = cli.parse_args()
    files = sources()
    print(f"Verified {len(files)} overlay files including both VF-057 HFusion inputs.")
    if args.output is None:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for name, data in sorted(files.items()):
        f = args.output / name
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("xb") as out:
            out.write(data)
        manifest.append(f"{sha(f.read_bytes())}  {name}")
    with (args.output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(manifest) + "\n")


if __name__ == "__main__":
    main()
