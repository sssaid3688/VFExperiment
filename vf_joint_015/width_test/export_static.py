"""Export independent D/C full generations. Does not import device or experiment code.
Usage in width_test: python -B export_static.py static64 static5.tar.gz [--partial]
"""
import argparse
import io
from pathlib import Path, PurePosixPath
import re
import tarfile
from export_width import HERE, content, pin_file, read_json, relative, sha, source_files

if not __debug__:
    raise RuntimeError("Evidence validation requires assertions enabled")
MODELS = ("mistral","deepseek","yi","llama","olmo")
TAGS = tuple(model+"_b1_s128_g32" for model in MODELS)
PIN = "ddac12be0137bf5c499d88b2b9fc473186d3d796f72a9cf84330005f7ce0f504"
NATIVE = ("compiler_input.mlir","launch_context.json","features.json.mlir","features.json",
          "features.json.artifact.json","result.json","command.json","context.json",
          "original.mlir","kernel.o","report.json")

def package(root,name,partial=False):
    root=root.resolve(strict=True)
    name=name.resolve()
    assert root.is_dir() and name.parent==HERE and name.name.endswith(".tar.gz")
    side=Path(str(name)+".sha256")
    assert not name.exists() and not side.exists()
    files=source_files()
    for key in ("static64.py","static64.sh"):
        files["source/"+key]=(HERE/key).read_bytes()
    manifest=pin_file(PIN)
    files["source/pins_"+PIN+".json"]=manifest
    pins=read_json(manifest)
    assert pins["schedule"]["version"]=="vf015-service-2"
    def take(key,h=None):
        v=content(root,key)
        if h is not None:assert sha(v)==h,key
        assert key not in files,key
        files[key]=v
        return v
    done=set()
    for source in sorted((root/"results").glob("*.json")):
        tag=source.stem
        assert tag in TAGS and tag not in done,tag
        p=read_json(take("results/"+source.name))
        key=p["file"]
        assert re.fullmatch(r"attempts/"+re.escape(tag)+r"/[0-9]+/record\.json",key)
        r=read_json(take(key,p["sha256"]))
        assert r["schema"]=="vf015-static64-1" and r["status"]=="PASS" and r["case"]["id"]==tag
        assert r["roles"]=={"D":"fixed-64","C":"prefill-width"} and r["bm"]=={"C":32,"D":64}
        assert r["width_result"]["file"].startswith("attempts/"+tag+"/")
        assert len(r["rounds"])==10 and all(v["equal"] for v in r["rounds"])
        assert r["code"]["pins"]==PIN
        assert r["main_source"]==pins["source"] and r["input_sha"]==pins["inputs"][tag]
        assert r["main_build"]==pins["ready"][tag] and r["original_sha"]==pins["archive"]
        for k,h in r["code"].items():
            if k!="pins":assert sha(files["source/"+k])==h,k
        folder=PurePosixPath(key).parent
        members=r["preflight_files"]
        assert {"bindings.json","A/calls.json","B/calls.json","R/calls.json"}<=members.keys()
        for k,h in members.items():take(str(folder/relative(k)),h)
        for arm in "CD":
            obj,=read_json(files[str(folder/arm/"objects.json")])
            keys={"calls.json","width.json","objects.json","compile.json",
                  "cache/image.npubin","cache/group.json","cache/metadata.json"}
            keys.update("native/"+obj+"/"+n for n in NATIVE)
            assert all(arm+"/"+k in members for k in keys)
            assert members[arm+"/cache/image.npubin"]==members[arm+"/native/"+obj+"/kernel.o"]==obj
        done.add(tag)
    failures=0
    for f in sorted((root/"attempts").glob("*/*/record.json")):
        k=f.relative_to(root).as_posix()
        if k in files:continue
        b=content(root,k)
        r=read_json(b)
        if r.get("status")=="FAILED":
            assert r["case"]["id"] in TAGS
            files[k]=b
            failures+=1
    if partial:assert done or failures,"No completed or failed attempt"
    else:assert done==set(TAGS),("Missing requests",sorted(set(TAGS)-done))
    tmp=Path(str(name)+".partial")
    with tarfile.open(tmp,"x:gz",compresslevel=5) as z:
        for k,b in sorted(files.items()):
            info=tarfile.TarInfo(relative(k))
            info.size=len(b)
            z.addfile(info,io.BytesIO(b))
    tmp.rename(name)
    h=sha(name.read_bytes())
    with side.open("x",encoding="utf8") as fp:
        fp.write(h+"  "+name.name+"\n")
    print(name,h,"completed",len(done),"failed",failures,"members",len(files))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("name",type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    package(args.root,HERE/args.name,args.partial)
