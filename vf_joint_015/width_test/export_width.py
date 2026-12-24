"""Package completed VF015 R/C generations and the evidence named in their manifests.
Usage: python -B export_width.py <result-root> <new-name.tar.gz> [--also <other-root>] [--partial]
Does not load any model, experiment module, or device library.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

HERE = Path(__file__).resolve().parent
RULE = Path(os.environ.get("VF015_RULE_DIR", HERE.parent/"e2e_rule")).resolve()
RULE_DIRS = list(dict.fromkeys([RULE, HERE.parent/"rule2", HERE.parent/"rule3",
                               RULE.parent/"rule2", RULE.parent/"rule3"]))
POLICY_HASH = "f136ebb56059c8deee01da3007421757ba2626e23cafd9e1f8b75de8b4568227"
if not __debug__:
    raise RuntimeError("Checks require Python without -O")

def sha(b):
    return hashlib.sha256(b).hexdigest()

def relative(s):
    p = PurePosixPath(s)
    assert s == p.as_posix() and s and not p.is_absolute() and ".." not in p.parts
    assert "\\" not in s and ":" not in s
    return s

def content(root, key):
    f=(root/relative(key)).resolve(strict=True)
    assert root in f.parents and f.is_file()
    return f.read_bytes()

def read_json(raw):
    def unique(pairs):
        d=dict(pairs)
        assert len(d)==len(pairs),"duplicate JSON key"
        return d
    return json.loads(raw,object_pairs_hook=unique)

def source_files():
    files={}
    rule_dir=next(d for d in RULE_DIRS if (d/"run_rule.py").is_file() and (d/"rule_common.py").is_file())
    for path in (HERE/"run_width.py",HERE/"run_width.sh",HERE/"width_policy.py",
                 rule_dir/"run_rule.py",rule_dir/"rule_common.py"):
        files["source/"+path.name]=path.read_bytes()
    assert sha(files["source/width_policy.py"])==POLICY_HASH
    return files

def pin_file(digest):
    assert re.fullmatch("[a-f0-9]{64}",digest)
    options=[p for d in RULE_DIRS for p in [d/"pins.json",*d.glob("pins_*_"+digest+".json")]]
    if os.environ.get("VF015_RULE_PINS"):
        options.insert(0,Path(os.environ["VF015_RULE_PINS"]))
    for f in options:
        if f.is_file() and sha(f.read_bytes().replace(b"\r\n",b"\n"))==digest:
            return f.read_bytes()
    raise FileNotFoundError("Missing matching rule manifest "+digest)

def collect(root,files,done):
    root=root.resolve(strict=True)
    assert root.is_dir()
    def take(k,h=None):
        v=content(root,k)
        if h is not None:assert sha(v)==h,k
        assert k not in files,k
        files[k]=v
        return v
    for path in sorted((root/"results").glob("*.json")):
        tag=path.stem
        p=read_json(take("results/"+path.name))
        rec=p["file"]
        assert re.fullmatch(r"attempts/"+re.escape(tag)+r"/[0-9]+/record\.json",rec)
        r=read_json(take(rec,p["sha256"]))
        assert r["status"]=="PASS" and r["case"]["id"]==tag and r["schema"]=="vf015-width-1"
        assert r["roles"]=={"R":"attention-rule","C":"prefill-width"} and len(r["rounds"])==10
        pin=r["code"]["pins"]
        manifest=pin_file(pin)
        assert files.setdefault("source/pins_"+pin+".json",manifest)==manifest
        pins=read_json(manifest)
        assert r["main_source"]==pins["source"] and r["input_sha"]==pins["inputs"][tag]
        assert r["main_build"]==pins["ready"][tag] and r["original_sha"]==pins["archive"]
        for k,h in r["code"].items():
            if k!="pins":assert sha(files["source/"+k])==h,k
        parent=PurePosixPath(rec).parent
        members=r["preflight_files"]
        assert {"bindings.json","A/calls.json","B/calls.json","R/calls.json","C/calls.json",
                "C/objects.json","C/compile.json","C/width.json"}<=members.keys()
        for k,h in members.items():
            take(str(parent/relative(k)),h)
        done.add(tag)
    failures=0
    for f in sorted((root/"attempts").glob("*/*/record.json")):
        key=f.relative_to(root).as_posix()
        if key in files:continue
        b=content(root,key)
        r=read_json(b)
        if r.get("status")=="FAILED":
            files[key]=b
            failures+=1
    return failures

def package(root,name,partial=False,also=()):
    name=name.resolve()
    assert name.parent==HERE and name.name.endswith(".tar.gz")
    side=Path(str(name)+".sha256")
    assert not name.exists() and not side.exists()
    files=source_files()
    done=set()
    failures=sum(collect(p,files,done) for p in [root,*also])
    assert done or partial and failures, "No finished full generation. Use --partial to archive a failure alone."
    tmp=Path(str(name)+".partial")
    with tarfile.open(tmp,"x:gz",compresslevel=5) as z:
        for k,b in sorted(files.items()):
            t=tarfile.TarInfo(relative(k))
            t.size=len(b)
            z.addfile(t,io.BytesIO(b))
    tmp.rename(name)
    h=sha(name.read_bytes())
    with side.open("x",encoding="utf8") as fp:
        fp.write(h+"  "+name.name+"\n")
    print(name,h,"complete",len(done),"failed",failures,"members",len(files))

if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("root",type=Path)
    cmd.add_argument("name",type=Path)
    cmd.add_argument("--partial",action="store_true")
    cmd.add_argument("--also",type=Path,action="append",default=[])
    opts=cmd.parse_args()
    package(opts.root,HERE/opts.name,opts.partial,opts.also)
