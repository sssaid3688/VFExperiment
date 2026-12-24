"""Offline audit of five independently timed D/C counterfactuals.
python -B width_test/audit_static.py width18.tar.gz static5.tar.gz [--partial]
D fixes the prefill query tile to 64. C predicts 32 on these requests.
No timing or improvement is assigned to the 13 requests on which C already uses 64.
"""
import argparse
import collections
import copy
import csv
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics as st
import sys

if not __debug__:raise RuntimeError("Evidence validation needs assertions")
sys.dont_write_bytecode=True
import audit_width as aw
from export_width import HERE,sha,relative,read_json
from export_static import PIN,TAGS,NATIVE
from selection import raw_text,identity

STATIC_CODE={"static64.py":"77dcd36f3eb1d51264042c89bb33c1a7ddae3ecb060c248f19acddfd02deccbc",
             "static64.sh":"528d5280ab23a09e511bd5ed9551cd5740a33a1b8b691927cb32f26f3207c318"}
METRICS=("total","prefill","ttft","decode")
equal=aw.typed_equal

def results(raw):
    tags=set()
    for k in raw:
        if k.startswith("results/"):
            tag=PurePosixPath(k).stem
            assert k=="results/"+tag+".json" and tag not in tags
            tags.add(tag)
    return tags

def receipt(raw,tag):
    point=read_json(raw["results/"+tag+".json"])
    path=point["file"]
    assert re.fullmatch("attempts/"+re.escape(tag)+r"/\d+/record\.json",path)
    assert sha(raw[path])==point["sha256"]
    r=read_json(raw[path])
    assert r["case"]["id"]==tag and r["status"]=="PASS"
    base=str(PurePosixPath(path).parent)+"/"
    names=r["preflight_files"]
    assert set(names)=={k[len(base):] for k in raw if k.startswith(base) and k!=path}
    for n,h in names.items():assert sha(raw[base+relative(n)])==h,n
    def pre(k):
        assert k in names
        return read_json(raw[base+k])
    return point,r,base,pre

def main_width(raw,partial):
    expected=aw.baseline(2)[0].expected
    tags=results(raw)
    assert tags and tags<=set(expected)
    if not partial:assert tags==set(expected),("Incomplete R/C archive",set(expected)-tags)
    checked={}
    for tag in expected:
        if tag not in tags:continue
        summary,_,_=aw.check_one(raw,tag,"results/"+tag+".json")
        assert summary["bm"]==(32 if tag in TAGS else 64),(tag,summary["bm"])
        checked[tag]=summary
    return checked

def event_proof(z,plan,tag,raw,base,pre,names,p,call,details):
    """Validate a native object, actual program launch, cache, compiler input and feature artifacts."""
    root=p+"/"
    ev=aw.only(pre(root+"compile.json"))
    h=call["binary"]
    proof=pre(root+"objects.json")
    assert set(proof)=={h} and ev["object"]==h and ev["grid"]==call["grid"]
    assert ev["kernel"]==proof[h]["kernel"]==call["kernel"]=="causal_attention"
    assert ev["ns"]==ev["end_ns"]-ev["start_ns"]>0
    obj=root+"native/"+h+"/"
    for n in NATIVE:assert obj+n in names
    provider=copy.copy(z)
    provider.files=raw
    provider.data=collections.defaultdict(list)
    body=provider.proof(tag,p,base+root,h,proof[h],[ev])
    op=aw.only(provider.data["objects"])
    assert not op["guarded"] and op["plan"]=="staged" and op["retention_gate"]
    def blob(n):return raw[base+obj+n]
    def read(n):return pre(obj+n)
    assert body==raw_text(blob("kernel.o"))
    cmd=read("command.json")
    rep=read("report.json")
    ctx=read("context.json")
    assert details["context"]==ctx and ctx["runtime_value_scope"]["kind"]=="fixed_model_schedule"
    assert rep["upper_compiler_command_sha256"]==sha(blob("command.json"))
    assert blob("launch_context.json")==blob("context.json")
    assert ctx["compiler_input_sha256"]==sha(blob("compiler_input.mlir"))
    nentries=aw.check_abi(ctx,blob("original.mlir"),call)
    live=aw.only(aw.check_launch_files(raw,base,pre,names,root+"jit/B",[ev]))
    assert all(equal(live[k],ctx[k]) for k in ("entrypoint","grid","scalar_arguments","runtime_abi_signature"))
    reference=aw.only(x for x in plan["profiles"]["B"]["ev"] if x["kernel"]=="causal_attention")
    target=copy.deepcopy(reference["ctx"])
    target["grid"]=call["grid"]
    target["arguments"]["BM"]=target["constants"]["BM"]=call["args"][12]
    assert equal(ev["ctx"],target)
    assert all(equal(ctx["launch_signature"][k],v) for k,v in target.items())
    route=details["jit_route"]
    assert route["tag"]=="staged" and route["phase"]=="prefill" and not route["evidence"]
    assert identity(route)==identity(route["original"])==identity(call)
    assert route["source"]==ev["ctx"]["source_sha256"]
    assert set(details["jit_guard"])<=aw.ALLOWED
    cache=details["cache"]
    image=PurePosixPath(relative(cache["image"]))
    assert image.parts[0]=="cache" and image.name=="causal_attention.npubin"
    assert raw[base+root+"cache/image.npubin"]==blob("kernel.o") and cache["binary"]==h
    for k in ("metadata","group"):assert sha(raw[base+root+"cache/"+k+".json"])==cache[k]
    md=pre(root+"cache/metadata.json")
    assert md["target"]==z.inputs["inputs/target.json"]["target"] and md["enable_vf_fusion"]
    children=pre(root+"cache/group.json")["child_paths"]
    assert len({PurePosixPath(x).parent for x in children.values()})==1
    for item in (image,image.with_suffix(".json")):
        assert children[item.name].endswith("/"+str(item))
    f=read("features.json")
    a=read("features.json.artifact.json")
    pl=a["plan"]
    assert a["returncode"]==read("result.json")["returncode"]==0 and not a["failure"] and not a["identity_failure"]
    assert a["feature_artifacts_bound"] and pl["resource_gate"] and pl["id"]=="staged"
    assert f["domain"]["class"]=="cube_vector" and len(f["features"])==16
    assert f["features"]==pl["features"] and f["transform_count"]==pl["transform_count"]==op["contractions"]
    assert f["launch_context_sha256"]==sha(blob("launch_context.json"))
    assert f["low_level_ir_sha256"]==sha(blob("features.json.mlir"))
    assert h==a["object_sha256"]==pl["executed_binary_sha256"]==pl["executable_code_sha256"]==rep["object_sha256"]
    assert any(flag.startswith("--vf-plan-feature-output=") and
               flag.split("=",1)[1]==str(PurePosixPath(rep["upper_compiler_command"]).parent/"features.json")
               for flag in cmd["argv"])
    missing=sum(x is None for x in f["features"].values())
    stats=dict(compiler_object=h,text_sha256=body,jit_s=ev["ns"]/1e9,entries=nentries,
               vf=op["vf"],contractions=op["contractions"],retention_gate=rep["semantic_retention_gate"],
               resource_gate=pl["resource_gate"],plan_semantic_gate=pl["semantic_gate"],
               missing_features=missing,weighted=f["feature_evidence"]["execution_weighted"],
               ir_sha256=f["low_level_ir_sha256"],original_ir_sha256=rep["original_sha256"])
    return ev,stats

def compare_bindings(tag,actual,previous,baseline):
    z,plan,abi,cut,q=baseline
    raw,base,pre,r=actual
    prev,old,old_base,oldpre=previous
    logical,rr,origins,counts,old_changes,indices,oldbind=aw.validate_old(
        z,aw.baseline(2)[1],plan["ready"],plan,r["main_result"],pre)
    assert r["rule_source_calls"]==counts and r["rule_changed_calls"]==old_changes
    for name in ("bindings.json","A/calls.json","B/calls.json","R/calls.json"):
        assert equal(pre(name),oldpre(name))
    for p in "AB":
        aw.check_launch_files(raw,base,pre,r["preflight_files"],p,pre(p+"/load.json"))
    assert all(k not in r["preflight_files"] for k in ("C/load.json","D/load.json","R/load.json","R/compile.json"))
    original=oldpre("C/width.json")
    assert original["decision"]["bm"]==32
    input_args=original["decision_input"]
    assert input_args[0:3]==[1,128,32] and input_args[5]==160
    prior=oldpre("C/calls.json")
    first=next(x for x in rr[:cut] if x["kernel"]=="causal_attention")
    assert first["args"][4:10]==input_args and first["args"][10:]==[0,128,16,64,False]
    h0=original["jit_record"]["binary"]
    h1=aw.only(pre("C/objects.json"))
    prior_text=raw_text(prev[old_base+"C/native/"+h0+"/kernel.o"])
    prior_proof=oldpre("C/objects.json")[h0]
    replay=pre("C/objects.json")[h1]
    for k in ("text","compiler","flags","kernel","guarded","contractions","vf"):
        assert prior_proof[k]==replay[k],k
    assert r["replay"]==dict(prior_binary=h0,current_binary=h1,identical_binary=h0==h1,text=replay["text"])
    calls={}
    events={}
    outputs={}
    for p,m in (("C",32),("D",64)):
        details=pre(p+"/width.json")
        assert details["decision_input"]==input_args
        if p=="C":
            assert details["decision"]==aw.replay(input_args)==original["decision"]
            assert details["jit_route"]==original["jit_route"]
        else:
            assert equal(details["decision"],{"bm":64,"bn":64,"fixed":True})
        target=copy.deepcopy(first)
        target["grid"]=[1,input_args[2],128//m]
        target["args"][12]=m
        target["binary"]=aw.only(pre(p+"/objects.json"))
        assert equal(target,details["jit_record"])
        ev,stat=event_proof(z,plan,tag,raw,base,pre,r["preflight_files"],p,target,details)
        events[p]=ev
        outputs.update({p+"_"+k:v for k,v in stat.items()})
        physical,sources,totals,changes,_,_=aw.reconstruct(logical,rr,origins,plan,abi,cut,q["g"],target,stat["text_sha256"])
        assert details["trace_sources"]==original["trace_sources"]==sources
        assert totals==r["source_calls"] and totals["J"]==z.inputs["inputs/"+q["model"]+"/metadata.json"]["config"]["num_hidden_layers"]
        if p=="C":
            assert changes==old["changed_calls"]==r["width_changed_calls"]
            assert stat["text_sha256"]==prior_text
            old_ev=aw.only(oldpre("C/compile.json"))
            for key in ("kernel","grid","ctx","key"):assert equal(old_ev[key],ev[key]),key
        calls[p]=pre(p+"/calls.json")
        assert equal(calls[p],physical)
        assert len(indices)==len(details["bindings"])
        for i,row,oldrow in zip(indices,details["bindings"],oldbind):
            assert row["source"]==sources[i] and equal(row["logical"],logical[i])
            assert row["live"]==oldrow["live"]==abi[logical[i]["kernel"]]
            assert equal(row["rule"],rr[i]) and equal(row["selected"],plan["profiles"]["B"]["calls"][i])
            assert equal(row["candidate"],physical[i])
    assert outputs["C_text_sha256"]!=outputs["D_text_sha256"]
    assert events["C"]["end_ns"]<events["D"]["start_ns"]
    assert len(prior)==len(calls["C"])==len(calls["D"])==2*cut
    changes=0
    for i,(a,c,d) in enumerate(zip(prior,calls["C"],calls["D"])):
        if a["kernel"]=="causal_attention":
            assert i<cut and equal(a,dict(c,binary=h0))
            assert a["args"][10:]==[0,128,32,64,False]
            expected=copy.deepcopy(c)
            expected["grid"][2]=2
            expected["args"][12]=64
            expected["binary"]=outputs["D_compiler_object"]
            assert equal(d,expected)
            changes+=1
        else:
            assert equal(a,c) and equal(c,d)
    assert changes==r["source_calls"]["J"] and r["changed_calls"]=={"attention_kernel":changes}
    assert not r["same_code_schedule"] and calls["C"][cut:]==calls["D"][cut:]==rr[cut:]
    outputs.update(prior_C_compiler_object=h0,prior_C_same_binary=h0==h1,prior_C_same_text=True,
                   prior_C_same_schedule=True,different=changes,decode_changes=0)
    return events,outputs

def timing(r,old,original,events,q,count,vocab):
    assert set(r["checks"])==set(r["guards"])==set("ABRCD")
    for p in "ABRCD":
        assert set(r["guards"][p])<=aw.ALLOWED and r["checks"][p]["cut"]==count//q["g"]
        if p!="D":assert equal(r["checks"][p],old["checks"][p])
        for stage in ("prefill","decode"):aw.accuracy(r["checks"][p][stage])
    assert set(r["warmup"])=={"D","C"}
    for p in "DC":
        assert len(r["warmup"][p])==3 and all(math.isfinite(x) and x>0 for x in r["warmup"][p])
    orders=[o.replace("A","D").replace("B","C") for o in q["pairs"]]
    assert [pair["order"] for pair in r["rounds"]]==orders==[a["order"].replace("R","D") for a in old["rounds"]]
    assert collections.Counter(orders)=={"DC":5,"CD":5}
    previous=old["rounds"][-1]
    assert previous[previous["order"][-1]]["end_ns"]<events["C"]["start_ns"]
    last=events["D"]["end_ns"]
    pairs=[]
    for i,pair in enumerate(r["rounds"]):
        row=dict(id=q["id"],index=i+1,order=pair["order"])
        for p in pair["order"]:
            g=pair[p]
            assert all(type(g[k+"_ns"]) is int for k in ("start","pre","first","end"))
            aw.validate_generation(g,1,32,count,vocab)
            assert last<g["start_ns"]
            last=g["end_ns"]
        assert pair["equal"] is True and pair["D"]["ids"]==pair["C"]["ids"]==old["rounds"][i]["C"]["ids"]==original["rounds"][i]["B"]["ids"]
        assert count==pair["D"]["calls"]==pair["C"]["calls"]
        for p in "DC":
            row.update({p+"_"+k+"_ns":pair[p][k+"_ns"] for k in ("start","pre","first","end")})
            row.update({p+"_"+k+"_ms":pair[p][k] for k in METRICS})
        times={"total":("start","end"),"ttft":("start","first"),"prefill":("start","pre"),"decode":("first","end")}
        for k in METRICS:
            a,b=times[k]
            d,c=[pair[p][b+"_ns"]-pair[p][a+"_ns"] for p in "DC"]
            row[k+"_x"]=d/c
            row[k+"_saved_ms"]=(d-c)/1e6
        row.update(equal=True,ids_sha256=sha(json.dumps(pair["D"]["ids"],separators=(",",":")).encode()))
        pairs.append(row)
    metrics={k:st.median(row[k+"_x"] for row in pairs) for k in METRICS}
    assert set(metrics)==set(r["metrics"])
    for k in metrics:assert aw.close(metrics[k],r["metrics"][k])
    assert aw.close(r["normalized_x"],metrics["total"])
    return pairs,metrics

def verify_case(tag,raw,oldraw,width):
    point,r,base,pre=receipt(raw,tag)
    prior,old,oldbase,oldpre=receipt(oldraw,tag)
    ver,z,rule,abi,qual,qp,ptr,original,b,plan=aw.request(tag)
    assert ver==2 and r["schema"]=="vf015-static64-1" and r["width_result"]==prior
    assert prior["sha256"]==width["width_sha"]
    assert r["roles"]=={"D":"fixed-64","C":"prefill-width"} and r["bm"]=={"D":64,"C":32}
    assert r["code"]==dict(old["code"],**STATIC_CODE) and r["code"]["pins"]==PIN
    assert raw["source/pins_"+PIN+".json"]==oldraw["source/pins_"+PIN+".json"]
    for name,h in r["code"].items():
        if name=="pins":continue
        assert sha(raw["source/"+name])==h
        if name in STATIC_CODE:assert h==aw.sha_file(HERE/name)
        else:assert raw["source/"+name]==oldraw["source/"+name]
    for key in ("main_result","main_qualification","case","main_build","main_source","input_sha",
                "original_sha","versions","device","reference_logits_sha","expected_per_request",
                "source_calls","rule_source_calls","rule_changed_calls","pause"):
        assert equal(r[key],old[key]),key
    assert r["width_changed_calls"]==old["changed_calls"]
    assert r["device"]==1 and old["finished"]<=r["started"]<r["finished"]
    assert r["admission"]["pid"]==r["pid"] and r["admission"]["device"]==1
    assert r["admission"]["locks"]==2 and not r["admission"]["conflicts"]
    q=r["case"]
    assert (q["b"],q["s"],q["g"])==(1,128,32) and q["id"]==tag
    cut=b["arms"]["A"]["cut"]
    n=cut*q["g"]
    assert n==sum(r["source_calls"].values())==r["expected_per_request"]==sum(original["calls"].values())
    ev,proof=compare_bindings(tag,(raw,base,pre,r),(oldraw,old,oldbase,oldpre),(z,plan,abi,cut,q))
    assert width["text_sha256"]==proof["C_text_sha256"]
    vocab=z.inputs["inputs/"+q["model"]+"/metadata.json"]["config"]["vocab_size"]
    rows,metrics=timing(r,old,original,ev,q,n,vocab)
    out=dict(id=tag,model=q["model"],B=1,S=128,G=32,D_bm=64,C_bm=32,
             calls=n,prefill_calls=cut,decode_calls=n-cut,**proof,
             raw_x=metrics["total"],normalized_x=metrics["total"],prefill_raw_x=metrics["prefill"],
             ttft_raw_x=metrics["ttft"],decode_raw_x=metrics["decode"],
             drop_pct=100*(1-1/metrics["total"]),prefill_drop_pct=100*(1-1/metrics["prefill"]),
             equal_pairs=10,tokens_per_arm=320,faster_pairs=sum(x["total_x"]>1 for x in rows),
             prefill_faster_pairs=sum(x["prefill_x"]>1 for x in rows),pairs=10,
             prior_width_sha=prior["sha256"],static_sha=point["sha256"])
    for k in METRICS:
        out[k+"_saved_ms"]=st.median(row[k+"_saved_ms"] for row in rows)
        for seq in ("DC","CD"):
            name=seq+"_x" if k=="total" else seq+"_"+k+"_x"
            out[name]=st.median(row[k+"_x"] for row in rows if row["order"]==seq)
        for p in "DC":
            out[p+"_"+k+"_ms"]=st.median(row[p+"_"+k+"_ms"] for row in rows)
    for p in "DC":
        for stage in ("prefill","decode"):
            for key in ("cosine","relative"):out[p+"_"+stage+"_"+key]=r["checks"][p][stage][key]
    return out,rows

def aggregate(cases):
    if not cases:return None
    numbers={k:st.geometric_mean(v[k] for v in cases) for k in cases[0] if k.endswith("_x")}
    return dict(cases=len(cases),pairs=sum(r["pairs"] for r in cases),
            equal_pairs=sum(r["equal_pairs"] for r in cases),
            tokens_per_arm=sum(r["tokens_per_arm"] for r in cases),
            wins=sum(r["raw_x"]>1 for r in cases),prefill_wins=sum(r["prefill_raw_x"]>1 for r in cases),
            faster_pairs=sum(r["faster_pairs"] for r in cases),
            prefill_faster_pairs=sum(r["prefill_faster_pairs"] for r in cases),
            drop_pct=100*(1-1/numbers["raw_x"]),prefill_drop_pct=100*(1-1/numbers["prefill_raw_x"]),
            calls_per_pass=sum(r["calls"] for r in cases),different_per_pass=sum(r["different"] for r in cases),
            decode_changes=0,verified_C_replays=len(cases),native_objects=2*len(cases),
            retained=sum(r[p+"_retention_gate"] for p in "CD" for r in cases),
            plan_semantic_passes=sum(bool(r[p+"_plan_semantic_gate"]) for p in "CD" for r in cases),
            all_features_missing=sum(r[p+"_missing_features"]==16 for p in "CD" for r in cases),
            C_jit_s=sum(r["C_jit_s"] for r in cases),D_jit_s=sum(r["D_jit_s"] for r in cases),**numbers)

def audit(width_path,static_path,partial=False):
    wh,oldraw=aw.archived(width_path)
    sh,raw=aw.archived(static_path)
    checked=main_width(oldraw,partial)
    measured=results(raw)
    assert measured<=set(TAGS) and measured<=set(checked)
    if not partial:assert measured==set(TAGS),("Incomplete D/C archive",set(TAGS)-measured)
    failures=[]
    for path,v in raw.items():
        if path.startswith("attempts/") and path.endswith("/record.json"):
            r=read_json(v)
            tag=r["case"]["id"]
            assert tag in TAGS and path.startswith("attempts/"+tag+"/")
            if r["status"]=="PASS":assert read_json(raw["results/"+tag+".json"])["file"]==path
            else:
                assert r["status"]=="FAILED"
                failures.append(dict(id=tag,sha256=sha(v),attempt=path,completed_pairs=len(r["rounds"])))
    assert measured or failures
    cases=[]
    pairs=[]
    for tag in TAGS:
        if tag in measured:
            x,y=verify_case(tag,raw,oldraw,checked[tag])
            cases.append(x)
            pairs.extend(y)
    assert len(pairs)==10*len(cases)
    report=dict(width_archive=dict(name=width_path.name,sha256=wh,verified=len(checked)),
                static_archive=dict(name=static_path.name,sha256=sh),
                planned=5,measured=len(cases),pairs=len(pairs),missing=[t for t in TAGS if t not in measured],
                complete=len(checked)==18 and len(measured)==5,failed_attempts=len(failures),failures=failures,
                roles={"D":"fixed-64","C":"prefill-width (32)"},
                estimator="Geometric mean of per-request median D/C ratios. Values above one favor C.",
                scope="Only timed 1x128x32 requests where C differs from fixed 64. No imputation.",
                width64_without_static_timing=sorted(t for t,x in checked.items() if x["bm"]==64),
                total=aggregate(cases))
    fingerprint=sha(json.dumps(report,sort_keys=True,allow_nan=False).encode())[:12]
    folder=HERE/("audit_static_"+fingerprint)
    folder.mkdir(exist_ok=True)
    for name,rows,fields in (("cases",cases,["id","model","raw_x"]),("pairs",pairs,["id","index","order","total_x"])):
        with (folder/(name+".csv")).open("w",newline="",encoding="utf-8") as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]) if rows else fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (folder/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(folder,len(cases),"of 5 measured",len(pairs),"pairs",report["total"])
    return report

if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("width",type=Path)
    cmd.add_argument("static",type=Path)
    cmd.add_argument("--partial",action="store_true")
    args=cmd.parse_args()
    audit(args.width,args.static,args.partial)

