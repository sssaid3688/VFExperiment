"""Rebuild R/C launch choices and verify completed generations offline.
Use python -B audit_width.py <one-or-more-width-exports.tar.gz> [--require-all].
The 32-window qualification of the added arms is a separate experiment.
"""
import argparse
import ast
import collections
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics as st
import sys
import tarfile
from pathlib import Path, PurePosixPath
from functools import lru_cache

if not __debug__:raise RuntimeError("Run without -O")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RULE=ROOT/"e2e_rule"
sys.path.insert(0,str(ROOT/"e2e_results"))
from archive15 import Evidence,close,sha_file,sha_ok
from selection import identity
from audit15 import qualified_case,validate_generation,accuracy
from export_width import POLICY_HASH,relative,sha,read_json
assert sha_file(HERE/"width_policy.py")==POLICY_HASH
import width_policy
assert Path(width_policy.__file__).resolve()==HERE/"width_policy.py"

PIN={2:"ddac12be0137bf5c499d88b2b9fc473186d3d796f72a9cf84330005f7ce0f504",
     3:"36a1d104d720602fb8d201e4eb06b1e2cee9c1d997d573bb8472f0991a2ecc73"}
MAIN={2:ROOT/"guard15.tar.gz",3:ROOT/"aligned3.tar.gz"}
TIMES=("total","prefill","ttft","decode")
ALLOWED={"aten.empty.memory_format","aten.empty_like.default","aten.view.default"}

def only(items):
    x,=items
    return x

def archived(src):
    h=sha_file(src)
    assert h==Path(str(src)+".sha256").read_text("utf-8-sig").split()[0]
    items={}
    with tarfile.open(src,"r|gz") as z:
        for member in z:
            if member.isdir():continue
            k=relative(member.name)
            assert k not in items and member.isfile()
            items[k]=z.extractfile(member).read()
    return h,items

def codes(raw,rec,ver):
    sig=rec["code"]
    assert sig["pins"]==PIN[ver]
    assert sha(raw["source/pins_"+PIN[ver]+".json"].replace(b"\r\n",b"\n"))==PIN[ver]
    names={"run_width.py","run_width.sh","width_policy.py","run_rule.py","rule_common.py"}
    assert set(sig)==names|{"pins"}
    for n in names:
        f=(RULE if n in ("run_rule.py","rule_common.py") else HERE)/n
        assert sha(raw["source/"+n])==sha_file(f)==sig[n],n

@lru_cache(None)
def baseline(ver):
    pins=only(RULE.glob("pins_*_"+PIN[ver]+".json"))
    spec=importlib.util.spec_from_file_location("trusted_rule_"+str(ver),RULE/"rule_common.py")
    rule=importlib.util.module_from_spec(spec)
    prev=os.environ.get("VF015_RULE_PINS")
    try:
        os.environ["VF015_RULE_PINS"]=str(pins)
        spec.loader.exec_module(rule)
    finally:
        if prev is None:os.environ.pop("VF015_RULE_PINS",None)
        else:os.environ["VF015_RULE_PINS"]=prev
    z=Evidence(MAIN[ver])
    assert rule.PIN_HASH==PIN[ver] and z.schedule==rule.PINS["schedule"]
    assert set(z.expected)==set(rule.PINS["ready"])
    for tag in z.expected:
        assert z.sha("build/"+tag+"/ready.json")==rule.PINS["ready"][tag]
    signatures={}
    for k in ("source/llm_kernels.py","source/candidate_plugin.py"):
        for f in ast.parse(z.files[k]).body:
            if isinstance(f,ast.FunctionDef) and f.decorator_list:
                signatures[f.name]=[i for i,a in enumerate(f.args.args)
                                    if not (isinstance(a.annotation,ast.Attribute) and a.annotation.attr=="constexpr")]
    return z,rule,signatures

@lru_cache(None)
def request(tag):
    model=tag.split("_")[0]
    ver=3 if model=="falcon" else 2
    z,rule,abi=baseline(ver)
    qual,qp=z.pointer("qualification/"+model+"/pass.json")
    assert qual["model"]==model and qual["status"]=="PASS" and qual["source"]==rule.PINS["source"]
    ptr,orig,b=rule.original_request(z.files.__getitem__,tag,qp)
    plan=z.build(tag)
    qualified_case(z,tag,plan,(qual,qp))
    return ver,z,rule,abi,qual,qp,ptr,orig,b,plan

def typed_equal(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)

def replay(args):
    b,s,hq,hk,d,cap=args
    assert s>1 and s<=cap and d in (64,128) and hq%hk==0
    menu=[]
    for m in (16,32,64):
        q=(s+m-1)//m
        count=b*hq*q
        tiles=(s+63)//64
        scans=sum((min(s,i*m)+63)//64 for i in range(1,q+1))
        per=max(3*m*64*d/4096,(384*d+2048*m+4*m*d)/256,24*m)+125
        work=count*scans/q*per
        span=tiles*per
        waves=(count+27)//28
        cost=max(span,work/28)+.35*span*(waves-count/28)
        menu.append(dict(bm=m,blocks=q,tasks=count,per=per,tiles=tiles,repeats=scans,
                         work=work,span=span,waves=waves,cost=cost))
    out=dict(bm=min(menu,key=lambda r:r["cost"])["bm"],bn=64,menu=menu)
    assert out==width_policy.choose(*args)
    return out

def validate_old(z,rule,b,plan,ptr,pre):
    frozen=pre("bindings.json")
    assert frozen["compiled_from"]==b["arms"] and frozen["cache"]==b["cache"]
    logical=frozen["original_logical"]
    proof=frozen["objects"]
    p=plan["profiles"]
    for arm in "AB":
        old=p[arm]
        assert logical==old["logical"] and proof[arm]==old["objects"]
        assert pre(arm+"/calls.json")==old["calls"]
        events=pre(arm+"/load.json")
        assert len(events)==len(old["ev"])
        for x,y in zip(events,old["ev"]):
            assert all(typed_equal(x[k],y[k]) for k in ("kernel","grid","ctx","key","object"))
            assert x["ns"]==x["end_ns"]-x["start_ns"]>0
        main=str(PurePosixPath(ptr["file"]).parent)
        assert pre(arm+"/route.json")==z.json(main+"/"+arm+"/route.json")
    a=p["A"]["calls"]
    chosen=p["B"]["calls"]
    cut=b["arms"]["A"]["cut"]
    rule_calls,origins,counts,changed=rule.derive(logical,a,chosen,proof,cut,b["case"]["g"])
    assert frozen["trace_sources"]==origins and pre("R/calls.json")==rule_calls
    bind=frozen["bindings"]
    seen={}
    for i,v in enumerate(logical):seen.setdefault(identity(v),i)
    indices=list(seen.values())
    assert len(bind)==len(indices)
    for i,x in zip(indices,bind):
        assert x["source"]==origins[i] and x["rule"]==rule_calls[i] and x["logical"]==logical[i]["kernel"]
        assert x["reference"]==a[i] and x["selected"]==chosen[i] and x["logical_grid"]==logical[i]["grid"]
    return logical,rule_calls,origins,counts,changed,indices,bind

def check_abi(ctx,ir,call):
    g=call["grid"]
    a=call["args"]
    assert ctx["grid"]==ctx["logical_grid"]==g and ctx["entrypoint"]=="causal_attention"
    assert ctx["scalar_arguments"]=={str(i):v for i,v in enumerate([*a[10:12],*g],6)}
    abi=ctx["abi"]
    assert abi["prefix_roles"]==["sync_block_lock","workspace"] and abi["suffix_types"]==["i32"]*3
    assert abi["entry_argument_count"]==11
    assert ctx["runtime_abi_signature"]==abi["runtime_signature"]==[
        dict(entry_argument_index=i,name=name,type="*fp16" if i<6 else "i32")
        for i,name in enumerate(["Q","K","V","O","OFFSET","KV"],2)]
    entries=[line for line in ir.decode().splitlines() if "func.func @causal_attention" in line and "sync_block_lock" in line]
    assert entries
    for line in entries:
        assert re.findall(r"%arg(\d+): ([^, )]+)",line.split(") attributes")[0])==[
            (str(i),t) for i,t in enumerate(["memref<?xi8"]*2+["memref<?xf16"]*4+["i32"]*5)]
    return len(entries)

def jit_check(z,tag,plan,raw,folder,pre,w,call):
    evt=only(pre("C/compile.json"))
    h=call["binary"]
    entry=pre("C/objects.json")
    assert set(entry)=={h} and evt["object"]==h
    assert evt["kernel"]==entry[h]["kernel"]==call["kernel"]=="causal_attention"
    assert evt["ns"]==evt["end_ns"]-evt["start_ns"]>0
    assert evt["grid"]==call["grid"]
    provider=copy.copy(z)
    provider.files=raw
    provider.data=collections.defaultdict(list)
    body=provider.proof(tag,"C",folder+"C/",h,entry[h],[evt])
    checks=only(provider.data["objects"])
    base="C/native/"+h+"/"
    ctx=pre(base+"context.json")
    assert w["context"]==ctx
    ir=raw[folder+base+"original.mlir"]
    nentries=check_abi(ctx,ir,call)
    ev0=only(x for x in plan["profiles"]["B"]["ev"] if x["kernel"]=="causal_attention")
    orig=copy.deepcopy(ev0["ctx"])
    orig["grid"]=call["grid"]
    orig["arguments"]["BM"]=orig["constants"]["BM"]=call["args"][12]
    assert typed_equal(evt["ctx"],orig)
    assert all(typed_equal(ctx["launch_signature"][k],v) for k,v in orig.items())
    cache=w["cache"]
    image=PurePosixPath(relative(cache["image"]))
    assert image.parts[0]=="cache" and image.name=="causal_attention.npubin"
    assert sha(raw[folder+"C/cache/image.npubin"])==cache["binary"]==h
    for name in ("group","metadata"):
        assert sha(raw[folder+"C/cache/"+name+".json"])==cache[name]
    md=pre("C/cache/metadata.json")
    assert md["target"]==z.inputs["inputs/target.json"]["target"] and md["enable_vf_fusion"]
    children=pre("C/cache/group.json")["child_paths"]
    assert len({PurePosixPath(v).parent for v in children.values()})==1
    for k in (image,image.with_suffix(".json")):
        assert children[k.name].endswith("/"+str(k))
    return body,checks,evt,nentries

def check_launch_files(raw,folder,pre,names,arm,events):
    paths=[n for n in names if n.startswith(arm+"/") and n.endswith(".launch.json")]
    ctx=[pre(n) for n in paths]
    key=lambda a:json.dumps(a,sort_keys=True)
    expected=collections.Counter(key([e["kernel"],e["grid"],e["key"],e["ctx"]]) for e in events)
    got=collections.Counter(key([v["entrypoint"],v["grid"],v["actual_frontend_cache_key"],v["launch_signature"]]) for v in ctx)
    assert expected==got,arm
    return ctx

def reconstruct(logical,rulecalls,origins,plan,abi,cut,g,new,body):
    p=plan["profiles"]
    sources=[]
    counts=collections.Counter()
    changed=collections.Counter()
    text_changes=collections.Counter()
    route_changes=collections.Counter()
    out=[]
    for i,x in enumerate(logical):
        r=rulecalls[i]
        name=x["kernel"]
        b=p["B"]["calls"][i]
        src="R"
        if i<cut:
            if name=="attention_kernel":src="J"
            elif name in ("vector_kernel","act_fwd"):src="B"
            else:
                assert r==b
        c={"R":r,"J":new,"B":b}[src]
        assert not c["params"] and abi[name]==abi[c["kernel"]]
        assert len(x["args"])==len(c["args"])
        for j in abi[name]:assert typed_equal(x["args"][j],c["args"][j])
        mult=1 if i<cut else g-1
        counts[src]+=mult
        sources.append(src)
        out.append(c)
        before=p[origins[i]]["texts"][r["binary"]]
        after=body if src=="J" else p["B"]["texts"][c["binary"]] if src=="B" else before
        different=before!=after
        routed=any(r[k]!=c[k] for k in ("grid","kernel","args","params"))
        if different:text_changes[name]+=mult
        if routed:route_changes[name]+=mult
        if different or routed:
            assert i<cut and name in ("attention_kernel","vector_kernel","act_fwd")
            changed[name]+=mult
    assert out[cut:]==rulecalls[cut:] and sum(counts.values())==cut*g
    return out,sources,dict(counts),dict(changed),dict(text_changes),dict(route_changes)

def check_generation(r,q,orig,vocab,cut,event):
    assert set(r["checks"])==set(r["guards"])==set("ABRC")
    for p in "ABRC":
        assert set(r["guards"][p])<=ALLOWED and r["checks"][p]["cut"]==cut
        for stage in ("prefill","decode"):accuracy(r["checks"][p][stage])
    for p in "RC":
        assert len(r["warmup"][p])==3 and all(math.isfinite(x) and x>0 for x in r["warmup"][p])
    assert r["expected_per_request"]==cut*q["g"]==sum(orig["calls"].values())
    orders=[o.replace("A","R").replace("B","C") for o in q["pairs"]]
    assert [x["order"] for x in r["rounds"]]==orders and collections.Counter(orders)=={"RC":5,"CR":5}
    prev=event["end_ns"]
    rows=[]
    for i,pair in enumerate(r["rounds"]):
        x=dict(id=q["id"],index=i+1,order=pair["order"])
        for p in pair["order"]:
            v=pair[p]
            validate_generation(v,q["b"],q["g"],cut*q["g"],vocab)
            assert prev<v["start_ns"]
            prev=v["end_ns"]
        assert pair["equal"] and pair["R"]["ids"]==pair["C"]["ids"]==orig["rounds"][i]["B"]["ids"]
        for p in "RC":
            x.update({p+"_"+k+"_ms":pair[p][k] for k in TIMES})
            x.update({p+"_"+k+"_ns":pair[p][k+"_ns"] for k in ("start","pre","first","end")})
        x.update({k+"_x":pair["R"][k]/pair["C"][k] for k in TIMES})
        x["ids_sha256"]=sha(json.dumps(pair["R"]["ids"],separators=(",",":")).encode())
        rows.append(x)
    metrics={k:st.median(x[k+"_x"] for x in rows) for k in TIMES}
    assert all(close(v,r["metrics"][k]) for k,v in metrics.items())
    assert close(r["normalized_x"],1 if r["same_code_schedule"] else metrics["total"])
    return rows,metrics

def check_one(raw,tag,receipt):
    ver,z,rule,abi,qual,qp,ptr,orig,b,plan=request(tag)
    q=b["case"]
    point=read_json(raw[receipt])
    assert re.fullmatch("attempts/"+re.escape(tag)+r"/\d+/record\.json",point["file"])
    assert sha(raw[point["file"]])==point["sha256"]
    r=read_json(raw[point["file"]])
    assert r["schema"]=="vf015-width-1" and r["status"]=="PASS" and r["case"]==q
    assert r["device"]==1 and r["roles"]=={"R":"attention-rule","C":"prefill-width"}
    assert r["main_result"]==ptr and r["main_qualification"]==qp and r["versions"]==qual["versions"]
    assert r["main_source"]==rule.PINS["source"] and r["main_build"]==rule.PINS["ready"][tag]
    assert r["input_sha"]==rule.PINS["inputs"][tag] and r["original_sha"]==rule.PINS["archive"]
    assert r["started"]<r["finished"] and math.isfinite(r["pause"]) and r["pause"]>=0
    admission=r["admission"]
    assert admission["device"]==1 and admission["pid"]==r["pid"] and admission["locks"]==2 and not admission["conflicts"]
    assert len(r["reference_logits_sha"])==2 and all(sha_ok(x) for x in r["reference_logits_sha"])
    codes(raw,r,ver)
    folder=str(PurePosixPath(point["file"]).parent)+"/"
    names=r["preflight_files"]
    assert set(names)=={k[len(folder):] for k in raw if k.startswith(folder) and k!=point["file"]}
    for k,h in names.items():assert sha(raw[folder+relative(k)])==h,k
    def pre(k):
        assert k in names
        return read_json(raw[folder+k])
    assert all(k not in names for k in ("R/load.json","C/load.json","R/compile.json"))
    logical,rr,origins,counts,old_changes,indices,oldbind=validate_old(z,rule,b,plan,ptr,pre)
    assert r["rule_source_calls"]==counts and r["rule_changed_calls"]==old_changes
    for arm in "AB":
        check_launch_files(raw,folder,pre,names,arm,pre(arm+"/load.json"))
    cut=b["arms"]["A"]["cut"]
    att=next(x for x in rr[:cut] if x["kernel"]=="causal_attention")
    args=att["args"]
    model=q["model"]
    config=z.inputs["inputs/"+model+"/metadata.json"]["config"]
    w=pre("C/width.json")
    assert w["decision_input"]==args[4:10] and set(w["jit_guard"])<=ALLOWED
    assert args[4:6]==[q["b"],q["s"]] and args[9:]==[q["s"]+q["g"],0,q["s"],16,64,False]
    policy=replay(w["decision_input"])
    assert policy==w["decision"] and r["bm"]==policy["bm"]
    m=r["bm"]
    target=copy.deepcopy(att)
    target["grid"]=[q["b"],args[6],math.ceil(q["s"]/m)]
    target["args"][12]=m
    target["binary"]=only(pre("C/objects.json"))
    assert typed_equal(target,w["jit_record"])
    jt=w["jit_route"]
    assert jt["tag"]=="staged" and not jt["evidence"] and jt["phase"]=="prefill"
    assert identity(jt)==identity(jt["original"])==identity(target)
    body,checks,event,nentries=jit_check(z,tag,plan,raw,folder,pre,w,target)
    assert not checks["guarded"] and checks["plan"]=="staged" and checks["retention_gate"]
    assert event["ctx"]["source_sha256"]==jt["source"]
    live=only(check_launch_files(raw,folder,pre,names,"C/jit/B",[event]))
    for k in ("grid","entrypoint","runtime_abi_signature","scalar_arguments"):
        assert live[k]==w["context"][k]
    physical,sources,stat,changes,texts,routes=reconstruct(logical,rr,origins,plan,abi,cut,q["g"],target,body)
    assert stat["J"]==config["num_hidden_layers"]
    assert typed_equal(pre("C/calls.json"),physical) and w["trace_sources"]==sources
    assert r["source_calls"]==stat and r["changed_calls"]==changes and r["same_code_schedule"]==(not changes)
    assert len(w["bindings"])==len(indices)
    for i,old,x in zip(indices,oldbind,w["bindings"]):
        assert x["source"]==sources[i] and x["logical"]==logical[i] and x["rule"]==rr[i]
        assert x["selected"]==plan["profiles"]["B"]["calls"][i] and x["candidate"]==physical[i]
        assert x["live"]==old["live"]==abi[x["logical"]["kernel"]]
    pairs,med=check_generation(r,q,orig,config["vocab_size"],cut,event)
    menu={v["bm"]:v for v in policy["menu"]}
    summary=dict(id=tag,version=ver,model=model,B=q["b"],S=q["s"],G=q["g"],bm=m,head_dim=args[8],
        query_heads=args[6],kv_heads=args[7],calls=cut*q["g"],prefill_calls=cut,decode_calls=cut*(q["g"]-1),
        from_J=stat["J"],from_R=stat["R"],from_B=stat["B"],different=sum(changes.values()),
        diff_attention=changes.get("attention_kernel",0),diff_activation=changes.get("act_fwd",0),
        diff_vector=changes.get("vector_kernel",0),different_machine_code=sum(texts.values()),
        different_schedule=sum(routes.values()),decode_changes=0,jit_s=event["ns"]/1e9,
        static_prefill_attention_cost_ratio=menu[16]["cost"]/menu[m]["cost"],
        predicted_tasks=menu[m]["tasks"],baseline_tasks=menu[16]["tasks"],
        raw_x=med["total"],normalized_x=r["normalized_x"],drop_pct=100*(1-1/r["normalized_x"]),
        prefill_raw_x=med["prefill"],ttft_raw_x=med["ttft"],decode_raw_x=med["decode"],
        RC_x=st.median(x["total_x"] for x in pairs if x["order"]=="RC"),
        CR_x=st.median(x["total_x"] for x in pairs if x["order"]=="CR"),
        faster_pairs=sum(x["total_x"]>1 for x in pairs),
        equal_pairs=10,tokens_per_arm=10*q["b"]*q["g"],abi_entries=nentries,
        vf=checks["vf"],contractions=checks["contractions"],retention_gate=checks["retention_gate"],
        plan_semantic_gate=checks["plan_semantic_gate"],compiler_object=target["binary"],text_sha256=body,
        main_sha=ptr["sha256"],width_sha=point["sha256"])
    for arm in "RC":
        for k in TIMES:summary[arm+"_"+k+"_ms"]=st.median(x[arm+"_"+k+"_ms"] for x in pairs)
        for stage in ("prefill","decode"):
            for metric in ("cosine","relative"):
                summary[arm+"_"+stage+"_"+metric]=r["checks"][arm][stage][metric]
    return summary,pairs,[dict(id=tag,selected=x["bm"]==m,**x) for x in policy["menu"]]

def aggregate(cases):
    out=[]
    for group,fields in [("all",()),("model",("model",)),("shape",("B","S","G")),("width",("bm",))]:
        groups=collections.defaultdict(list)
        for x in cases:
            groups[tuple(x[k] for k in fields)].append(x)
        for key,g in sorted(groups.items()):
            stats={k:st.geometric_mean(x[k] for x in g) for k in (
                "raw_x","normalized_x","prefill_raw_x","ttft_raw_x","decode_raw_x","RC_x","CR_x")}
            out.append(dict(group=group,key="x".join(map(str,key)) or "all",cases=len(g),pairs=10*len(g),
                wins=sum(x["normalized_x"]>1 for x in g),faster_pairs=sum(x["faster_pairs"] for x in g),
                equal_pairs=sum(x["equal_pairs"] for x in g),tokens_per_arm=sum(x["tokens_per_arm"] for x in g),
                calls_per_pass=sum(x["calls"] for x in g),different_per_pass=sum(x["different"] for x in g),
                jit_s=sum(x["jit_s"] for x in g),drop_pct=100*(1-1/stats["normalized_x"]),**stats))
    return out

def audit(paths,require_all=False):
    results={}
    failures={}
    files=[]
    for p in paths:
        h,raw=archived(p)
        points=sorted(k for k in raw if k.startswith("results/") and k.endswith(".json"))
        completed=[]
        for receipt in points:
            tag=PurePosixPath(receipt).stem
            assert receipt=="results/"+tag+".json"
            val=check_one(raw,tag,receipt)
            assert results.setdefault(tag,val)==val,"conflicting receipts for "+tag
            completed.append(tag)
        for k,v in raw.items():
            if k.startswith("attempts/") and k.endswith("/record.json"):
                record=read_json(v)
                if record["status"]=="PASS":
                    assert read_json(raw["results/"+record["case"]["id"]+".json"])["file"]==k
                else:
                    assert record["status"]=="FAILED"
                    failures[sha(v)]=dict(id=record["case"]["id"],receipt=k,sha256=sha(v),
                        status=record["status"],completed_pairs=len(record.get("rounds",[])),
                        last_line=record.get("error","").strip().split("\n")[-1])
        files.append(dict(name=p.name,sha256=h,completed=completed))
    expected=baseline(2)[0].expected
    assert set(results)<=set(expected)
    assert results or failures,"No generation records to audit"
    cases=[];pairs=[];menus=[]
    for tag in expected:
        if tag not in results:continue
        x,y,w=results[tag]
        cases.append(x);pairs.extend(y);menus.extend(w)
    groups=aggregate(cases)
    report=dict(width_archives=files,main_archives={str(i):dict(name=MAIN[i].name,sha256=baseline(i)[0].hash,
        pins=PIN[i]) for i in sorted({r["version"] for r in cases})},
        measured=len(cases),pairs=len(pairs),planned=len(expected),failed_attempts=len(failures),
        missing=[k for k in expected if k not in results],complete=len(cases)==len(expected),
        total=groups[0] if groups else None)
    fingerprint=sha(json.dumps(report,sort_keys=True).encode())[:12]
    folder=HERE/("audit_width_"+fingerprint)
    folder.mkdir(exist_ok=True)
    for name,rows in (("cases",cases),("pairs",pairs),("groups",groups),("menu",menus),("failures",list(failures.values()))):
        if rows:
            with (folder/(name+".csv")).open("w",newline="",encoding="utf-8")as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    (folder/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(folder,"verified",len(cases),"of",len(expected),"attempts failed",len(failures),report["total"])
    if require_all:assert report["complete"],report["missing"]
    return report

def admission():
    # Regression replay only. These are the historical R/B data, never R/C measurements.
    count=0
    totals=collections.Counter()
    for ver,file in [(2,"rules15.tar.gz"),(3,"rules3.tar.gz")]:
        _,raw=archived(ROOT/file)
        for key in sorted(k for k in raw if k.endswith("/bindings.json")):
            tag=key.split("/")[1]
            folder=key[:-len("bindings.json")]
            version,z,rule,abi,qual,qp,ptr,original,build,plan=request(tag)
            assert version==ver
            pre=lambda k:read_json(raw[folder+k])
            r=pre("record.json")
            l,a,src,counters,changed,indices,bind=validate_old(z,rule,build,plan,ptr,pre)
            for p in "AB":
                check_launch_files(raw,folder,pre,r["preflight_files"],p,pre(p+"/load.json"))
            assert all(x["live"]==abi[x["logical"]] for x in bind)
            cut=build["arms"]["A"]["cut"]
            q=build["case"]
            att=next(x for x in a[:cut] if x["kernel"]=="causal_attention")
            h=att["binary"]
            root="build/"+tag+"/B/native/"+h+"/"
            check_abi(z.json(root+"context.json"),z.files[root+"original.mlir"],att)
            chosen=replay(att["args"][4:10])
            totals[chosen["bm"]]+=1
            # Reuse the actual original 16-row object only for verifying source routing.
            body=plan["profiles"]["B"]["texts"][h]
            _,sources,_,ch,_,_=reconstruct(l,a,src,plan,abi,cut,q["g"],att,body)
            seen={}
            for v,s in zip(l,sources):assert seen.setdefault(identity(v),s)==s
            assert set(ch)<={"vector_kernel","act_fwd"}
            count+=1
    assert count==18
    print("Validated historical A/B and rule bindings on",count,"configurations. Proposed widths:",dict(totals))
    print("Admission only. No R/C measurements evaluated.")

if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("archives",type=Path,nargs="*")
    cmd.add_argument("--admission",action="store_true")
    cmd.add_argument("--require-all",action="store_true")
    opts=cmd.parse_args()
    if opts.admission:
        assert not opts.archives
        admission()
    else:
        assert opts.archives,"Supply one or more width exports, or use --admission"
        audit(opts.archives,opts.require_all)


