// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Bounded execution analysis of actual regbase intrinsics before SCF->CF.
#ifndef VF_PLAN_WHOLE_KERNEL_FEATURES_V2_H
#define VF_PLAN_WHOLE_KERNEL_FEATURES_V2_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/ADT/StringExtras.h"
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <functional>
#include <optional>
#include <set>

namespace mlir::analysis::vfplan {
using I = int64_t;
using Opt = std::optional<I>;
inline constexpr const char *kNames[] = {
    "ub_read_bytes", "ub_write_bytes", "vf_calls", "sync_count",
    "critical_path_alu", "critical_path_sfu", "cast_count", "reduce_count",
    "v2s_count", "peak_live_vector_bytes", "peak_ub_bytes", "loop_iterations",
    "tail_fraction", "program_count", "core_loop_iterations", "compute_ops"};
inline std::string printed(Type type) { std::string s; llvm::raw_string_ostream o(s); type.print(o); return s; }
inline std::string printed(Attribute attr) { std::string s; llvm::raw_string_ostream o(s); if (attr) attr.print(o); return s; }
inline std::string hashText(StringRef text) {
  auto bytes = llvm::ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(text.data()), text.size());
  return llvm::toHex(llvm::SHA256::hash(bytes), true);
}
// Feature015: finite, source-bound model schedule contracts. Not a proof of an
// arbitrary input domain. The actual selected binaries require separate full
// numerical validation and three complete schedule replays before timing.
inline bool verifyModelScheduleContract(const llvm::json::Object &body,
    const llvm::json::Object &scope, const llvm::json::Object &context,
    const llvm::json::Object &bindings, const std::set<unsigned> &fixedRuntime,
    llvm::json::Object &launchCopy) {
  auto key=body.getString("cache_key"),actualKey=context.getString("actual_frontend_cache_key");
  auto scopeKey=scope.getString("cache_key"),identity=body.getString("cache_identity");
  auto tracePath=body.getString("trace_path"),traceSHA=body.getString("trace_sha256");
  auto sequence=body.getString("trace_sequence_sha256"),scopeSequence=scope.getString("trace_sequence_sha256");
  auto grid=body.getArray("logical_grid"),actualGrid=context.getArray("logical_grid");
  if(!key||!actualKey||!scopeKey||*key!=*actualKey||*key!=*scopeKey||!identity||!tracePath||!traceSHA||
     !sequence||!scopeSequence||*sequence!=*scopeSequence||!grid||!actualGrid||
     llvm::json::Value(llvm::json::Array(*grid))!=llvm::json::Value(llvm::json::Array(*actualGrid))||
     !body.getBoolean("launch_geometry_fixed").value_or(false)||
     !body.getBoolean("structural_launch_signature_fixed").value_or(false)||
     !body.getBoolean("warmup_replay_required").value_or(false))return false;
  bool traceBound=false;
  for(auto &binding:bindings)if(auto b=binding.second.getAsObject())
    traceBound |= b->getString("path")==tracePath&&b->getString("sha256")==traceSHA;
  auto buffer=llvm::MemoryBuffer::getFile(*tracePath);
  if(!traceBound||!buffer||hashText((*buffer)->getBuffer())!=*traceSHA)return false;
  auto parsed=llvm::json::parse((*buffer)->getBuffer());auto trace=parsed?parsed->getAsObject():nullptr;
  if(!trace||trace->getString("schema")!="vf-model-fixed-schedule-trace-v2"||
     trace->getString("status")!="COMPLETE_P0_SCHEDULE_TRACE"||
     trace->getString("native_mode")!="forced_complete_P0_no_profile"||
     trace->getString("sequence_sha256")!=sequence||trace->getBoolean("performance_result")!=false)return false;
  auto caseObject=body.getObject("case");auto traceCase=trace->getObject("case");
  if(!caseObject||!traceCase||llvm::json::Value(llvm::json::Object(*caseObject))!=llvm::json::Value(llvm::json::Object(*traceCase)))return false;
  auto model=caseObject->getString("model");auto batch=caseObject->getInteger("batch"),prompt=caseObject->getInteger("prompt");
  if(!model||(*model!="qwen"&&*model!="mistral"&&*model!="opt"&&*model!="opt125m"&&*model!="opt1_3b"&&*model!="qwen1_5b")||
     !batch||(*batch!=1&&*batch!=4)||!prompt||(*prompt!=128&&*prompt!=512&&*prompt!=1024)||
     caseObject->getInteger("generate")!=128||caseObject->getString("dtype")!="float16")return false;
  auto profile=body.getString("profile");if(!profile||(*profile!="A"&&*profile!="B")||trace->getString("profile")!=profile)return false;
  auto audit=trace->getObject("graph_audit");auto contractAudit=body.getObject("source_graph_audit");
  if(!audit||!contractAudit||llvm::json::Value(llvm::json::Object(*audit))!=llvm::json::Value(llvm::json::Object(*contractAudit))||
     audit->getString("status")!="PASS_FIXED_SOURCE_GRAPH_AUDIT"||audit->getBoolean("token_value_control_flow")!=false||
     audit->getBoolean("early_eos")!=false||audit->getInteger("generation_tokens")!=128)return false;
  // This version admits only the reviewed, unchanged executor and schedule.
  // Necessary model-ID dispatch adaptations are outside these immutable bodies.
  static const std::pair<const char*,const char*> pinned[]={
    {"triton_model.py","c611259f862ac6f0f61f5ed84d0cd55f93369d618b731e130882e46b84dcfdf9"},
    {"model_kernels.py","97a2e33fb1fd3718519967de796f9ec358c445f6edf7f107379dacc80bc60fcd"},
    {"model_paired_case.py","29acefdbc6babbd728403b74a85455c8996d1e6f2930b53c798d2870fef39a71"},
    {"model_full_validation.py","2d5943faeabdb92da1fb3675c15d2f4aa3e7b4ebb8471d2c7d84978294b696f8"},
    {"triton_guard.py","03e44d682972761e651a513ac960a8eb2cf8beafe9cf9199d76adac8d078e7b3"},
    {"model_variant.json","03c92d3f7b5b8332b7a214f7083b133affe01045d5b5421376a817232896ac91"}};
  auto sources=audit->getObject("sources");if(!sources)return false;
  for(auto [name,hash]:pinned) {
    auto source=sources->getObject(name);if(!source||source->getString("sha256")!=hash)return false;
    bool bound=false;for(auto &entry:bindings)if(auto b=entry.second.getAsObject())
      bound |= b->getString("path")==source->getString("path")&&b->getString("sha256")==source->getString("sha256");
    if(!bound)return false;
  }
  auto traceSources=trace->getObject("source_bindings");if(!traceSources||traceSources->empty())return false;
  for(auto &source:*traceSources){auto supplied=bindings.get(source.first);if(!supplied||*supplied!=source.second)return false;}
  auto schedule=caseObject->getString("schedule");auto stages=trace->getArray("stages"),events=trace->getArray("events");
  if(!schedule||trace->getString("schedule_kind")!=schedule||!stages||!events||events->empty())return false;
  llvm::json::Array expected;
  auto stage=[&](StringRef kind,I step,I offset){expected.push_back(llvm::json::Object{{"kind",kind},{"step",step},{"offset",offset}});};
  if(*schedule=="generation128") {
    stage("forward",0,0);stage("argmax",0,0);
    for(I j=0;j<127;++j){stage("forward",j+1,*prompt+j);stage("argmax",j+1,*prompt+j);}
  } else if(*schedule=="validation32") {
    for(I window=0;window<32;++window){stage("validation_full_forward",window,0);
      for(I start=0;start<511;start+=32)stage("validation_lm_head",window,start);
      stage("validation_prefill",window,0);
      for(I j=0;j<12;++j){stage("validation_argmax",window,j);if(j<11)stage("validation_decode",window,500+j);}}
  } else return false;
  if(llvm::json::Value(llvm::json::Array(*stages))!=llvm::json::Value(llvm::json::Array(expected)))return false;
  auto keys=trace->getObject("keys");auto row=keys?keys->getObject(*identity):nullptr;
  if(!row||row->getString("frontend_key")!=key||row->getInteger("calls")!=body.getInteger("call_count"))return false;
  auto first=row->getObject("first_context");auto abi=first?first->getArray("runtime_abi_signature"):nullptr;
  auto currentABI=context.getArray("runtime_abi_signature");auto firstLaunch=first?first->getObject("launch_signature"):nullptr;
  if(!abi||!currentABI||!firstLaunch||llvm::json::Value(llvm::json::Array(*abi))!=llvm::json::Value(llvm::json::Array(*currentABI))||
     firstLaunch->getString("source_sha256")!=launchCopy.getString("source_sha256"))return false;
  auto varying=body.getArray("varying_argument_names");auto args=launchCopy.getObject("arguments");
  if(!varying||!args)return false;
  std::set<std::string> varyingNames;
  for(auto &value:*varying){auto name=value.getAsString();if(!name||!varyingNames.insert(name->str()).second)return false;}
  // Removing an argument from the structural comparison is legal only when it
  // is a real runtime scalar and is deliberately unavailable to feature counts.
  std::set<std::string> allowedVarying;std::set<unsigned> expectedFixed;
  auto values=row->getObject("scalar_values");if(!values)return false;
  for(auto &value:*abi){auto arg=value.getAsObject();auto type=arg?arg->getString("type"):std::nullopt;
    auto name=arg?arg->getString("name"):std::nullopt;auto index=arg?arg->getInteger("entry_argument_index"):std::nullopt;
    if(!type||!name||!index)return false;if(type->starts_with("*"))continue;
    auto distinct=values->getObject(std::to_string(*index));if(!distinct||distinct->empty())return false;
    if(distinct->size()==1)expectedFixed.insert(unsigned(*index));else allowedVarying.insert(name->str());}
  if(expectedFixed!=fixedRuntime||allowedVarying!=varyingNames)return false;
  for(auto &name:varyingNames)if(!args->erase(name))return false;
  auto signatures=row->getObject("launch_signatures");if(!signatures||signatures->empty())return false;
  for(auto &record:*signatures){auto signature=record.second.getAsObject();if(!signature)return false;
    llvm::json::Object projected(*signature);projected.erase("physical_program_count");
    auto projectedArgs=projected.getObject("arguments");if(!projectedArgs)return false;
    for(auto &name:varyingNames)if(!projectedArgs->erase(name))return false;
    if(llvm::json::Value(std::move(projected))!=llvm::json::Value(llvm::json::Object(launchCopy)))return false;}
  auto contractScalars=body.getObject("scalar_arguments");if(!contractScalars)return false;
  size_t stageIndex=0;I calls=0;std::map<std::string,std::set<std::string>> observed;
  for(auto &value:*events){auto event=value.getAsObject();auto evStage=event?event->get("stage"):nullptr;
    if(!event||!evStage)return false;
    if(*evStage!=expected[stageIndex]){if(stageIndex+1>=expected.size()||*evStage!=expected[++stageIndex])return false;}
    if(event->getString("key")!=identity)continue;++calls;
    auto eventGrid=event->getArray("grid");auto eventScalars=event->getObject("scalar_arguments");
    if(!eventGrid||!eventScalars||llvm::json::Value(llvm::json::Array(*eventGrid))!=llvm::json::Value(llvm::json::Array(*grid)))return false;
    for(auto &scalar:*eventScalars)observed[scalar.first.str()].insert(llvm::formatv("{0}",scalar.second).str());
    for(unsigned index:fixedRuntime){auto name=std::to_string(index);auto expectedValue=contractScalars->get(name);auto actualValue=eventScalars->get(name);
      if(!expectedValue||!actualValue||*expectedValue!=*actualValue)return false;}}
  if(stageIndex+1!=expected.size()||calls<=0||row->getInteger("calls")!=calls)return false;
  for(auto &value:*abi){auto arg=value.getAsObject();auto type=arg->getString("type");if(type->starts_with("*"))continue;
    auto index=*arg->getInteger("entry_argument_index");auto count=observed[std::to_string(index)].size();
    if(!count||(fixedRuntime.count(unsigned(index))?count!=1:count<=1))return false;}
  return true;
}

inline std::string printModule(ModuleOp module) {
  std::string text; llvm::raw_string_ostream out(text); module.print(out); return text;
}
inline Opt bytes(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasStaticShape() || !shaped.getElementType().isIntOrFloat()) return {};
  __int128 bits = __int128(shaped.getNumElements()) * shaped.getElementTypeBitWidth();
  if (bits < 0 || bits > __int128(std::numeric_limits<I>::max()) * 8) return {};
  return I((bits + 7) / 8);
}
inline bool isVector(Value value) { return isa<VectorType>(value.getType()); }
inline bool isPredicate(Value value) {
  auto type = dyn_cast<VectorType>(value.getType());
  return type && type.getElementType().isInteger(1);
}
inline Opt checked(__int128 value) {
  if (value < std::numeric_limits<I>::min() || value > std::numeric_limits<I>::max()) return {};
  return I(value);
}

// Initial structural domain is independent of function/operator names. It is
// captured before a candidate changes the graph, then attached to all plans.
inline std::string analyzeInitialPlanIR(ModuleOp module) {
  bool cube = false, reduction = false, fanout = false, cast = false;
  bool sum = false, max = false, otherReduce = false;
  I arithmetic = 0;
  std::set<std::string> floating;
  module.walk([&](Operation *op) {
    StringRef n = op->getName().getStringRef();
    cube |= n == "tt.dot" || n.contains("matmul") || n.contains("mmad");
    bool r = n == "tt.reduce" || n.contains("hfusion.reduce") || n == "linalg.reduce";
    if (auto iterators = op->getAttrOfType<ArrayAttr>("iterator_types"))
      for (Attribute a : iterators) r |= printed(a).find("reduction") != std::string::npos;
    reduction |= r;
    if (r) {
      bool localSum = false, localMax = false;
      op->walk([&](Operation *body) {
        auto name = body->getName().getStringRef();
        localSum |= name == "arith.addf" || name == "arith.addi";
        localMax |= name.contains("max");
      });
      sum |= localSum; max |= localMax; otherReduce |= !localSum && !localMax;
    }
    cast |= n == "arith.extf" || n == "arith.truncf" || n == "tt.fp_to_fp";
    bool floatingResult=false;
    for(Value value:op->getResults()){Type t=value.getType();if(auto s=dyn_cast<ShapedType>(t))t=s.getElementType();floatingResult|=isa<FloatType>(t);}
    if (floatingResult && (n.starts_with("arith.") || n.starts_with("math."))) ++arithmetic;
    for (Value value : op->getResults()) {
      Type t = value.getType();
      if (auto s = dyn_cast<ShapedType>(t)) t = s.getElementType();
      if (t.isF16()) floating.insert("f16");
      if (t.isBF16()) floating.insert("bf16");
      if (t.isF32()) floating.insert("f32");
      if ((isa<TensorType>(value.getType())||isa<VectorType>(value.getType())) && isa<FloatType>(t)) {
        unsigned dataConsumers=0;
        for(Operation *user:value.getUsers()) {
          auto name=user->getName().getStringRef();
          if(name.starts_with("arith.")||name.starts_with("math.")||name.starts_with("linalg.")||name.starts_with("hfusion.")||name=="tt.store"||name=="tt.reduce")++dataConsumers;
        }
        fanout|=dataConsumers>1;
      }
    }
  });
  llvm::json::Object d;
  d["class"] = cube ? "cube_vector" : reduction ? "reduction" : fanout ? "fanout" : cast ? "mixed_precision" : arithmetic > 1 ? "elementwise" : "memory";
  d["dtype"] = floating.empty() ? "unknown" : floating.size() == 1 ? *floating.begin() : "mixed";
  d["reduction"] = otherReduce ? "other" : sum && max ? "sum_max" : sum ? "sum" : max ? "max" : reduction ? "other" : "none";
  d["classification_basis"] = "pre-candidate operation types, reduction iterator regions, value use graph; no kernel/model name dispatch";
  d["initial_ir_sha256"] = hashText(printModule(module));
  return llvm::formatv("{0}", llvm::json::Value(std::move(d))).str();
}

struct Analyzer {
  ModuleOp module;
  std::array<I, 16> values{};
  std::array<std::set<std::string>, 16> unknown;
  llvm::DenseMap<Value, I> scalars;
  llvm::DenseMap<Value, std::pair<I, I>> depths;
  llvm::DenseMap<Value, Value> argumentRoots;
  llvm::DenseMap<Value, std::pair<I, I>> storedDepth;
  struct View { const void *base=nullptr; I baseBytes=0, offset=0, elementBytes=0; bool offsetKnown=true; SmallVector<I> sizes,strides; };
  llvm::DenseMap<Value,View> boundViews;
  struct Write {const void *base;I begin,end;std::pair<I,I> depth;};
  SmallVector<Write> writes;
  std::map<std::pair<const void *, I>, I> scalarMemory;
  std::set<Operation *> callStack;
  I program = 0, steps = 0, activeLanes = 0, issuedLanes = 0;
  I currentAlu = 0, currentSfu = 0, liveUpper = 0, allocatedUpper = 0;
  func::FuncOp entryFunction, currentFunction;
  I currentCoreLoops = 0, vectorEvents = 0;
  unsigned entryLoopDepth = 0;
  bool seenFull = false, seenTail = false, blockDependent = false;
  bool sawUnknownMask = false;
  bool cannHelperLibraryVerified=false;
  std::map<std::string,std::string> diagnosticSamples;
  explicit Analyzer(ModuleOp m) : module(m) {}

  void fail(unsigned feature, StringRef reason) { unknown[feature].insert(reason.str()); }
  void countsUnknown(StringRef reason) {
    for (unsigned i : {0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,14u,15u}) fail(i, reason);
  }
  void add(unsigned feature, I n) {
    auto sum = checked(__int128(values[feature]) + n);
    if (!sum || n < 0) fail(feature, "integer-count-overflow"); else values[feature] = *sum;
  }
  Opt scalar(Value v, unsigned recursion = 0) {
    if (recursion > 80) return {};
    auto known = scalars.find(v); if (known != scalars.end()) return known->second;
    Operation *op = v.getDefiningOp(); if (!op) return {};
    auto n = op->getName().getStringRef();
    if(auto extract=dyn_cast<LLVM::ExtractValueOp>(op)) {
      auto pos=extract.getPosition();
      if(pos.size()==1 && pos[0]==2){auto view=memoryView(extract.getContainer());if(view&&view->offsetKnown)return view->offset;}
      if(pos.size()==2 && (pos[0]==3 || pos[0]==4)){auto view=memoryView(extract.getContainer());if(view){auto &a=pos[0]==3?view->sizes:view->strides;if(pos[1]>=0 && unsigned(pos[1])<a.size())return a[pos[1]];}}
    }
    if(auto meta=dyn_cast<memref::ExtractStridedMetadataOp>(op)) {
      auto view=memoryView(meta.getSource());if(!view)return {};
      unsigned index=cast<OpResult>(v).getResultNumber();
      if(index==1)return view->offsetKnown?Opt(view->offset):Opt{};
      if(index>=2 && index<2+view->sizes.size())return view->sizes[index-2];
      if(index>=2+view->sizes.size() && index<2+2*view->sizes.size())return view->strides[index-2-view->sizes.size()];
    }
    if(auto apply=dyn_cast<affine::AffineApplyOp>(op)) {
      SmallVector<I> args;
      for(Value operand:op->getOperands()){auto value=scalar(operand,recursion+1);if(!value)return {};args.push_back(*value);}
      std::function<Opt(AffineExpr)> eval=[&](AffineExpr e)->Opt {
        if(auto c=dyn_cast<AffineConstantExpr>(e))return c.getValue();
        if(auto d=dyn_cast<AffineDimExpr>(e))return args[d.getPosition()];
        if(auto s=dyn_cast<AffineSymbolExpr>(e))return args[apply.getAffineMap().getNumDims()+s.getPosition()];
        auto b=dyn_cast<AffineBinaryOpExpr>(e);if(!b)return {};
        auto l=eval(b.getLHS()),r=eval(b.getRHS());if(!l||!r)return {};
        switch(e.getKind()){
        case AffineExprKind::Add:return checked(__int128(*l)+*r);
        case AffineExprKind::Mul:return checked(__int128(*l)* *r);
        case AffineExprKind::Mod:if(*r>0)return ((*l%*r)+*r)%*r;return {};
        case AffineExprKind::FloorDiv:if(*r>0)return *l / *r-(*l<0 && *l%*r!=0);return {};
        case AffineExprKind::CeilDiv:if(*r>0)return *l / *r+(*l>0 && *l%*r!=0);return {};
        default:return {};
        }
      };
      return eval(apply.getAffineMap().getResult(0));
    }
    if (n == "hivm.hir.get_block_idx") { blockDependent = true; return program; }
    if (auto a = op->getAttrOfType<IntegerAttr>("value")) return a.getValue().getBitWidth()==1?Opt(!a.getValue().isZero()):a.getValue().getBitWidth() <= 64 ? Opt(a.getInt()) : Opt{};
    auto operand = [&](unsigned i) -> Opt { return i < op->getNumOperands() ? scalar(op->getOperand(i), recursion + 1) : Opt{}; };
    auto a = operand(0), b = operand(1);
    if((n=="llvm.zext"||n=="arith.extui")&&a){auto type=dyn_cast<IntegerType>(op->getOperand(0).getType());if(!type)return {};if(*a>=0)return a;if(type.getWidth()<63)return checked(__int128(*a)+(__int128(1)<<type.getWidth()));return {};}
    if((n=="llvm.sext"||n=="arith.extsi")&&a){auto type=dyn_cast<IntegerType>(op->getOperand(0).getType());if(type&&type.getWidth()==1)return -*a;return a;}
    if((n=="llvm.trunc" || n=="arith.trunci") && a) {
      auto type=dyn_cast<IntegerType>(v.getType());if(!type)return {};
      if(type.getWidth()==1)return *a&1;
      if(type.getWidth()<64 && *a>=0 && uint64_t(*a)<(uint64_t(1)<<(type.getWidth()-1)))return a;
      return {}; // Nontrivial signed wrap needs exact APInt semantics.
    }
    if ((n == "builtin.unrealized_conversion_cast" || n.contains("index_cast") || n == "llvm.sext" || n == "llvm.zext" || n == "arith.extsi" || n == "arith.extui") && op->getNumOperands() == 1) return a;
    if ((n == "arith.select" || n == "llvm.select") && a) return operand(*a ? 1 : 2);
    if (!a || !b) return {};
    if (n == "arith.addi" || n == "llvm.add") return checked(__int128(*a) + *b);
    if (n == "arith.subi" || n == "llvm.sub") return checked(__int128(*a) - *b);
    if (n == "arith.muli" || n == "llvm.mul") return checked(__int128(*a) * *b);
    if ((n == "arith.divsi" || n == "arith.divui" || n == "llvm.sdiv" || n == "llvm.udiv") && *b > 0 && *a >= 0) return *a / *b;
    if ((n == "arith.remsi" || n == "arith.remui" || n == "llvm.urem" || n == "llvm.srem") && *a >= 0 && *b > 0) return *a % *b;
    if (n == "arith.minsi" || n == "arith.minui" || n=="llvm.intr.smin") return std::min(*a,*b);
    if (n == "arith.maxsi" || n == "arith.maxui" || n=="llvm.intr.smax") return std::max(*a,*b);
    if (n == "arith.andi" || n=="llvm.and") return *a & *b;
    if (n == "arith.ori" || n=="llvm.or") return *a | *b;
    if (n == "arith.xori" || n=="llvm.xor") return *a ^ *b;
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq: return *a == *b;
      case arith::CmpIPredicate::ne: return *a != *b;
      case arith::CmpIPredicate::slt: return *a < *b;
      case arith::CmpIPredicate::sle: return *a <= *b;
      case arith::CmpIPredicate::sgt: return *a > *b;
      case arith::CmpIPredicate::sge: return *a >= *b;
      default: return {}; // Unsigned negative-bit-pattern semantics not guessed.
      }
    }
    if (auto cmp = dyn_cast<LLVM::ICmpOp>(op)) {
      switch(cmp.getPredicate()) {
      case LLVM::ICmpPredicate::eq:return *a==*b;
      case LLVM::ICmpPredicate::ne:return *a!=*b;
      case LLVM::ICmpPredicate::slt:return *a<*b;
      case LLVM::ICmpPredicate::sle:return *a<=*b;
      case LLVM::ICmpPredicate::sgt:return *a>*b;
      case LLVM::ICmpPredicate::sge:return *a>=*b;
      default:return {};
      }
    }
    return {};
  }

  Opt folded(OpFoldResult f) {if(auto v=dyn_cast<Value>(f))return scalar(v);if(auto i=dyn_cast<IntegerAttr>(cast<Attribute>(f)))return i.getInt();return {};}
  std::optional<View> memoryView(Value v,unsigned recursion=0) {
    if(recursion>60)return {};
    if(auto bound=boundViews.find(v);bound!=boundViews.end())return bound->second;
    if(auto bound=argumentRoots.find(v);bound!=argumentRoots.end())return memoryView(bound->second,recursion+1);
    Operation *op=v.getDefiningOp();auto type=dyn_cast<MemRefType>(v.getType());
    if(!op) {
      if(!type || !type.getLayout().isIdentity() || !type.getElementType().isIntOrFloat())return {};
      View view;view.base=v.getAsOpaquePointer();view.elementBytes=type.getElementTypeBitWidth()/8;
      I stride=1;for(I size:llvm::reverse(type.getShape())){view.sizes.insert(view.sizes.begin(),size);view.strides.insert(view.strides.begin(),stride);stride*=size;}return view;
    }
    auto n=op->getName().getStringRef();
    if((n=="llvm.select"||n=="arith.select")&&op->getNumOperands()==3){auto condition=scalar(op->getOperand(0));return condition?memoryView(op->getOperand(*condition?1:2),recursion+1):std::nullopt;}
    if(n=="builtin.unrealized_conversion_cast"||n=="memref.cast")return memoryView(op->getOperand(0),recursion+1);
    if(auto meta=dyn_cast<memref::ExtractStridedMetadataOp>(op)) {auto view=memoryView(meta.getSource(),recursion+1);if(view && cast<OpResult>(v).getResultNumber()==0){view->offset=0;view->offsetKnown=true;view->sizes.clear();view->strides.clear();return view;}return {};}
    if(auto cast=dyn_cast<memref::ReinterpretCastOp>(op)) {
      auto view=memoryView(cast.getSource(),recursion+1);if(!view)return {};
      auto offsets=cast.getMixedOffsets();if(offsets.size()!=1)return {};auto offset=folded(offsets[0]);view->offsetKnown=bool(offset);if(offset)view->offset=*offset;
      view->sizes.clear();view->strides.clear();for(auto f:cast.getMixedSizes()){auto s=folded(f);if(!s)return {};view->sizes.push_back(*s);}for(auto f:cast.getMixedStrides()){auto s=folded(f);if(!s)return {};view->strides.push_back(*s);}return view;
    }
    if(n=="hivm.hir.pointer_cast" || n=="memref.alloc" || n=="memref.alloca") {
      if(!type || !type.hasStaticShape()||!type.getLayout().isIdentity()||!type.getElementType().isIntOrFloat())return {};
      View view;view.elementBytes=type.getElementTypeBitWidth()/8;
      if(n=="hivm.hir.pointer_cast"){auto address=scalar(op->getOperand(0));if(!address)return {};view.baseBytes=*address;}
      else view.base=v.getAsOpaquePointer();
      I stride=1;for(I size:llvm::reverse(type.getShape())){view.sizes.insert(view.sizes.begin(),size);view.strides.insert(view.strides.begin(),stride);stride*=size;}return view;
    }
    return {};
  }
  std::optional<std::pair<const void *,I>> pointerAddress(Value v,unsigned recursion=0) {
    if(recursion>60)return {};
    Operation *op=v.getDefiningOp();
    if(!op){if(auto bound=argumentRoots.find(v);bound!=argumentRoots.end())return pointerAddress(bound->second,recursion+1);if(isa<LLVM::LLVMPointerType>(v.getType()))return std::make_pair(v.getAsOpaquePointer(),I(0));return {};}
    if(auto extract=dyn_cast<LLVM::ExtractValueOp>(op)){auto pos=extract.getPosition();if(pos.size()==1&&(pos[0]==0||pos[0]==1)){auto view=memoryView(extract.getContainer());if(view)return std::make_pair(view->base,view->baseBytes);}return {};}
    if(auto gep=dyn_cast<LLVM::GEPOp>(op)) {
      auto base=pointerAddress(gep.getBase(),recursion+1);if(!base||!gep.getElemType().isIntOrFloat())return {};
      auto raw=gep.getRawConstantIndices();if(raw.size()!=1)return {};
      Opt offset;I index=raw[0];if(index==LLVM::GEPOp::kDynamicIndex){if(gep.getDynamicIndices().size()!=1)return {};offset=scalar(gep.getDynamicIndices()[0]);}else offset=index;
      if(!offset)return {};auto bytes=checked(__int128(base->second)+__int128(*offset)*std::max<I>(1,(gep.getElemType().getIntOrFloatBitWidth()+7)/8));if(!bytes)return {};return std::make_pair(base->first,*bytes);
    }
    if(op->getName().getStringRef()=="builtin.unrealized_conversion_cast" && op->getNumOperands()==1)return pointerAddress(op->getOperand(0),recursion+1);
    return {};
  }
  bool distinctBasesProved(const void *left,const void *right) {
    if(left==right)return false;
    if(!left||!right)return false; // Absolute arena versus an unknown pointer.
    auto isolated=[](const void *opaque) {
      Value value=Value::getFromOpaquePointer(opaque);
      if(auto arg=dyn_cast<BlockArgument>(value)) {
        auto function=dyn_cast_or_null<func::FuncOp>(arg.getOwner()->getParentOp());
        return function && bool(function.getArgAttr(arg.getArgNumber(),"llvm.noalias"));
      }
      auto *op=value.getDefiningOp();return op&&(op->getName().getStringRef()=="memref.alloc"||op->getName().getStringRef()=="memref.alloca");
    };
    return isolated(left)&&isolated(right);
  }

  // Returns active and issued logical predicate lanes. PGE ALL=0 is confirmed
  // in HIVMAVEToAVEIntrin.cpp createMaskByPGE and PGE lowering. Other immediate
  // patterns are unknown until their enum semantics are added and tested.
  std::optional<std::pair<I,I>> mask(Value v) {
    auto *op = v.getDefiningOp(); if (!op) return {};
    auto n = op->getName().getStringRef();
    I width = 0;
    if (auto a = op->getAttrOfType<IntegerAttr>("mask_bit_width")) width = a.getInt();
    if (!width) width = n.contains(".b32") ? 32 : n.contains(".b16") ? 16 : n.contains(".b8") ? 8 : 0;
    if (n == "llvm.extractvalue" && op->getNumOperands() == 1) {
      auto *def = op->getOperand(0).getDefiningOp();
      if(def && def->getName().getStringRef().contains(".plt.")) {
        auto name=def->getName().getStringRef();width=name.contains(".b32")?32:name.contains(".b16")?16:name.contains(".b8")?8:0;
        if(auto attr=def->getAttrOfType<IntegerAttr>("mask_bit_width"))width=attr.getInt();
      }
      if (def && def->getName().getStringRef().contains(".plt.") && width > 0) {
        auto limit = scalar(def->getOperand(0));
        if (limit) return std::make_pair(std::clamp<I>(*limit, 0, 2048 / width), 2048 / width);
      }
    }
    if (n.contains(".pge.") && width > 0 && op->getNumOperands() == 2) {
      auto pattern = scalar(op->getOperand(1));
      if(pattern){
        I total=2048/width, active=-1;
        if(*pattern==0)active=total;
        else if(*pattern>=1 && *pattern<=4)active=*pattern;
        else if(*pattern>=5 && *pattern<=9)active=I(1)<<(*pattern-2);
        else if(*pattern==12)active=total/2;
        else if(*pattern==13)active=total/4;
        else if(*pattern==15)active=0;
        if(active>=0)return std::make_pair(std::min(active,total),total);
      }
    }
    return {};
  }
  Value root(Value v) {
    for (unsigned i = 0; i < 50; ++i) {
      auto bound = argumentRoots.find(v); if (bound != argumentRoots.end()) { v = bound->second; continue; }
      Operation *op = v.getDefiningOp(); if (!op || !op->getNumOperands()) return v;
      auto n = op->getName().getStringRef();
      if((n=="llvm.select" || n=="arith.select") && op->getNumOperands()==3) {
        auto condition=scalar(op->getOperand(0)); if(condition){v=op->getOperand(*condition?1:2);continue;} return {};
      }
      if (n == "llvm.getelementptr" || n == "llvm.extractvalue" || n == "builtin.unrealized_conversion_cast" ||
          n == "memref.reinterpret_cast" || n == "memref.extract_strided_metadata" || n == "memref.cast" || n == "memref.subview") v = op->getOperand(0);
      else return v;
    }
    return {};
  }
  std::pair<I,I> dependency(Operation *op) {
    std::pair<I,I> d{0,0};
    for (Value v : op->getOperands()) { auto found = depths.find(v); if (found != depths.end()) {d.first = std::max(d.first,found->second.first); d.second = std::max(d.second,found->second.second);} }
    return d;
  }
  void remember(Operation *op, std::pair<I,I> d) {
    for (Value value : op->getResults()) depths[value] = d;
    currentAlu = std::max(currentAlu, d.first); currentSfu = std::max(currentSfu,d.second);
  }

  // Installed CANN 5c9feb... source closure: FP32 contiguous rank-1 load.
  // This is a requested-payload summary, not a physical bandwidth model.
  // Keep this separate from the existing FP16 and UB-copy summaries.
  bool summarizeContiguousFP32GMLoad(func::CallOp call) {
    if (!cannHelperLibraryVerified ||
        call.getCallee() != "load_gm_to_ubuf_1d_float" ||
        call.getNumOperands() != 6 || call.getNumResults() != 0)
      return false;
    if (!call.getOperand(2).getType().isInteger(32) ||
        !call.getOperand(3).getType().isF32() ||
        !isa<IndexType>(call.getOperand(4).getType()) ||
        !call.getOperand(5).getType().isInteger(32))
      return false;
    auto src = memoryView(call.getOperand(0));
    auto dst = memoryView(call.getOperand(1));
    auto srcType = dyn_cast<MemRefType>(call.getOperand(0).getType());
    auto dstType = dyn_cast<MemRefType>(call.getOperand(1).getType());
    if (!src || !dst || !srcType || !dstType ||
        srcType.getRank() != 1 || dstType.getRank() != 1 ||
        src->sizes.size() != 1 || dst->sizes.size() != 1 ||
        src->strides.size() != 1 || dst->strides.size() != 1 ||
        src->strides[0] != 1 || dst->strides[0] != 1 ||
        src->elementBytes != 4 || dst->elementBytes != 4 ||
        !srcType.getElementType().isF32() ||
        !dstType.getElementType().isF32() ||
        src->sizes[0] < 0 || src->sizes[0] != dst->sizes[0])
      return false;
    auto srcSpace = printed(srcType.getMemorySpace());
    auto dstSpace = printed(dstType.getMemorySpace());
    if (srcSpace.find("address_space<gm>") == std::string::npos ||
        dstSpace.find("address_space<ub>") == std::string::npos)
      return false;
    auto mode = scalar(call.getOperand(2));
    auto left = scalar(call.getOperand(4));
    auto eviction = scalar(call.getOperand(5));
    if (!mode || (*mode != 0 && *mode != 2) || !left || *left != 0 ||
        !eviction || *eviction < 0 || *eviction > 15)
      return false;
    auto begin = checked(__int128(dst->baseBytes) + __int128(dst->offset) * 4);
    auto payload = checked(__int128(src->sizes[0]) * 4);
    if (!dst->offsetKnown || dst->base || !begin || *begin < 0 ||
        *begin % 32 || !payload || *payload % 32 || *payload >= 2097152)
      return false;
    auto end = checked(__int128(*begin) + *payload);
    if (!end)
      return false;

    // The source is_no_op<1> loop visits one descriptor dimension even at N=0.
    // Empty input returns before SET.MOV.PAD.VAL and performs no DMA/work event.
    add(11, 1);
    if (*payload == 0)
      return true;

    // Both strides are one and destination is aligned: exactly one DMA burst.
    // Byte length is 4*N; this initial subset needs neither left nor right pad.
    // SET.MOV.PAD.VAL writes control state, not UB and not a synchronization.
    // Caller-side flags/barriers remain accounted for only by analyzeBlock.
    add(1, *payload);
    std::pair<I, I> dependency{0, 0};
    memoryDependencyAt(false, std::make_pair(dst->base, *begin), I(0),
                       payload, dependency);
    ++vectorEvents;
    return true;
  }

  bool summarizeCANNHelper(func::CallOp call, I retained=0) {
    if (call.getCallee() == "load_gm_to_ubuf_1d_float")
      return summarizeContiguousFP32GMLoad(call);
    auto name=call.getCallee();bool copy=name=="copy_ubuf_to_ubuf_1d_float"||name=="copy_ubuf_to_ubuf_2d_float";
    bool load=name=="load_gm_to_ubuf_1d_half"||name=="load_gm_to_ubuf_2d_half";
    bool store=name=="store_ubuf_to_gm_1d_half"||name=="store_ubuf_to_gm_2d_half"||name=="store_ubuf_to_gm_1d_float";
    unsigned rank=name.contains("_2d_")?2:1;I element=name.ends_with("_float")?4:2;
    if(!cannHelperLibraryVerified || (!copy&&!load&&!store) || call.getNumOperands()!=(copy?2u:load?6u:3u))return false;
    auto src=memoryView(call.getOperand(0)),dst=memoryView(call.getOperand(1));
    if(!src||!dst||src->sizes.size()!=rank||dst->sizes.size()!=rank||src->strides.size()!=rank||dst->strides.size()!=rank||src->strides.back()!=1||dst->strides.back()!=1||src->elementBytes!=element||dst->elementBytes!=element)return false;
    for(unsigned i=0;i<rank;++i)if(src->sizes[i]<=0||src->sizes[i]!=dst->sizes[i])return false;
    auto srcType=dyn_cast<MemRefType>(call.getOperand(0).getType()),dstType=dyn_cast<MemRefType>(call.getOperand(1).getType());
    if(!srcType||!dstType||srcType.getElementType()!=dstType.getElementType()||!(element==4?srcType.getElementType().isF32():srcType.getElementType().isF16()))return false;
    auto srcSpace=printed(srcType.getMemorySpace()),dstSpace=printed(dstType.getMemorySpace());
    if(srcSpace.find(load?"address_space<gm>":"address_space<ub>")==std::string::npos||dstSpace.find(store?"address_space<gm>":"address_space<ub>")==std::string::npos)return false;
    auto &ub=load?*dst:*src;auto begin=checked(__int128(ub.baseBytes)+__int128(ub.offset)*element),rowBytes=checked(__int128(src->sizes.back())*element);
    if(!ub.offsetKnown||!begin||!rowBytes||*begin<0||*begin%32||*rowBytes>=2097152||ub.base)return false;
    if(copy) {
      auto dest=checked(__int128(dst->baseBytes)+__int128(dst->offset)*element);
      if(rank==2) {
        // Source-bound CANN 5c9feb...: both inner strides are one (proved
        // above); aligned, padded rows with 8-f32-granular widths/strides take
        // copy_ubuf_to_ubuf_2d_intrin_core -> MOV.UB.TO.UB.v310. Do not reuse
        // this summary for the flattened or unaligned-vector branches.
        I rows=src->sizes[0], cols=src->sizes[1];
        I srcStride=src->strides[0],dstStride=dst->strides[0];
        if(!dst->offsetKnown||!dest||*dest<0||*dest%32||dst->base||
           rows>4095||cols%8||srcStride%8||dstStride%8||
           srcStride<cols||dstStride<cols||srcStride>65535||dstStride>65535||
           (srcStride==cols&&dstStride==cols)||cols/8>65535)return false;
        auto srcEnd=checked(__int128(*begin)+__int128(rows-1)*srcStride*element+*rowBytes);
        auto dstEnd=checked(__int128(*dest)+__int128(rows-1)*dstStride*element+*rowBytes);
        // This first extension proves disjoint absolute UB ranges only.
        // Overlap/order-dependent copies remain unknown, never zero cost.
        if(!srcEnd||!dstEnd||!(*srcEnd<=*dest||*dstEnd<=*begin))return false;
        add(11,2); // is_no_op<2> visits two positive dimensions; no DMA loop.
        for(I row=0;row<rows;++row) {
          I source=*begin+row*srcStride*element,target=*dest+row*dstStride*element;
          std::pair<I,I>d{0,0};add(0,*rowBytes);add(1,*rowBytes);
          memoryDependencyAt(true,std::make_pair(ub.base,source),I(0),rowBytes,d);
          memoryDependencyAt(false,std::make_pair(dst->base,target),I(0),rowBytes,d);
        }
        // DMA transfers logical row payload, not padding; it creates neither
        // a vector function/ALU instruction nor an extra synchronization.
        ++vectorEvents;return true;
      }
      I n=src->sizes[0], repeats=(n+63)/64;
      if(!dst->offsetKnown||!dest||*dest<0||*dest%32||dst->base||repeats>65535)return false;
      add(11,1); // is_no_op<1> descriptor loop, all sizes positive.
      if(n%8==0) {
        // One UB DMA: contiguous_last_dim -> copy_ubuf_to_ubuf_intrin_core.
        if(n/8>65535)return false;
        std::pair<I,I>d{0,0};add(0,*rowBytes);add(1,*rowBytes);
        memoryDependencyAt(true,std::make_pair(ub.base,*begin),I(0),rowBytes,d);
        memoryDependencyAt(false,std::make_pair(dst->base,*dest),I(0),rowBytes,d);
      } else {
        // Verified vector_dma_unalign_size_vv_1d_vf<float>: one VF region,
        // 64-f32 unmasked load then post-updated active predicate store.
        add(2,1);add(11,1+repeats);values[9]=std::max(values[9],retained+288);
        for(I i=0;i<repeats;++i) {
          I active=std::min<I>(64,n-i*64);std::pair<I,I>d{0,0};add(0,256);add(1,active*4);
          memoryDependencyAt(true,std::make_pair(ub.base,*begin+i*256),I(0),I(256),d);
          memoryDependencyAt(false,std::make_pair(dst->base,*dest+i*256),I(0),I(active*4),d);
          activeLanes+=64+active;issuedLanes+=128;seenFull=true;seenTail|=active<64;
        }
      }
      ++vectorEvents;return true;
    }
    if(load){auto pad=scalar(call.getOperand(2)),left=scalar(call.getOperand(4)),eviction=scalar(call.getOperand(5));if(!pad||(*pad!=0&&*pad!=2)||!left||*left!=0||!eviction||*eviction<0||*eviction>15)return false;}
    else {auto atomic=scalar(call.getOperand(2));if(!atomic||*atomic!=0)return false;}
    I rows=rank==1?1:src->sizes[0],ubStride=rank==1?src->sizes[0]:ub.strides[0];
    if(rank==2) {
      auto &gm=load?*src:*dst;
      // Source selects contiguous-last-dimension, nonnegative-gap DMA path.
      if(ubStride<src->sizes[1]||gm.strides[0]<src->sizes[1]||ubStride*element>=2097152||__int128(gm.strides[0])*element>1099511627775)return false;
    }
    add(11,rank+(rank==2?rows/4080:0)); // is_no_op<rank> and burst-main loop.
    for(I row=0;row<rows;++row) {
      auto address=checked(__int128(*begin)+__int128(row)*ubStride*element);if(!address)return false;
      add(load?1:0,*rowBytes);
      if(load){std::pair<I,I> zero{0,0};memoryDependencyAt(false,std::make_pair(ub.base,*address),I(0),rowBytes,zero);}
    }
    ++vectorEvents;return true;
  }

  void analyzeBlock(Block &block) {
    if (steps > 20000000) { countsUnknown("bounded-analysis-step-limit"); return; }
    // Lexical last-use liveness at this structured level. Nested region uses
    // are lifted to the enclosing owner operation, never lost from liveness.
    llvm::DenseMap<Value,I> lastUse;
    I position = 0;
    for (Operation &op : block) {
      op.walk([&](Operation *inner) { for (Value v : inner->getOperands()) if (isVector(v)) lastUse[v] = position; });
      ++position;
    }
    llvm::DenseMap<Value,I> live;
    for (auto &entry : lastUse) {
      auto *def = entry.first.getDefiningOp();
      if (!def || def->getBlock() != &block) if (auto b = bytes(entry.first.getType())) live[entry.first] = *b;
    }
    position = 0;
    for (Operation &op : block) {
      if (++steps > 20000000) { countsUnknown("bounded-analysis-step-limit"); return; }
      for (Value v : op.getResults()) if (isVector(v)) {auto b = bytes(v.getType()); if (b) live[v] = *b; else fail(9,"dynamic-vector-type");}
      I occupied = liveUpper;
      for (auto &entry : live) { auto sum = checked(__int128(occupied)+entry.second); if (!sum) fail(9,"liveness-overflow"); else occupied=*sum; }
      values[9] = std::max(values[9], occupied);
      auto n = op.getName().getStringRef();
      if (auto loop = dyn_cast<scf::ForOp>(&op)) {
        auto lo = scalar(loop.getLowerBound()), hi = scalar(loop.getUpperBound()), st = scalar(loop.getStep());
        if (!lo || !hi || !st || *st <= 0) { countsUnknown("dynamic-or-unsupported-scf-for-bounds"); }
        else {
          auto iterArgs = loop.getRegionIterArgs();
          for (auto pair : llvm::zip(iterArgs, loop.getInitArgs())) { Value to = std::get<0>(pair), from = std::get<1>(pair); if (auto i=scalar(from)) scalars[to]=*i; depths[to]=depths.lookup(from);if(isa<MemRefType>(to.getType())){auto view=memoryView(from);if(view)boundViews[to]=*view;else boundViews.erase(to);} }
          I previousLive = liveUpper; liveUpper=occupied;
          bool entryLoop=currentFunction==entryFunction;
          for (I i=*lo; i<*hi && steps<=20000000;) {
            I previousEvents=vectorEvents,previousCoreLoops=currentCoreLoops;
            scalars[loop.getInductionVar()]=i; add(11,1); analyzeBlock(*loop.getBody());
            if(entryLoop && vectorEvents>previousEvents && currentCoreLoops==previousCoreLoops)++currentCoreLoops;
            auto yield=cast<scf::YieldOp>(loop.getBody()->getTerminator());
            SmallVector<Opt> ints; SmallVector<std::pair<I,I>> ds;SmallVector<std::optional<View>> views;
            for (Value v : yield.getOperands()) { ints.push_back(scalar(v)); ds.push_back(depths.lookup(v));views.push_back(isa<MemRefType>(v.getType())?memoryView(v):std::nullopt); }
            for (unsigned j=0;j<iterArgs.size();++j) { if (ints[j]) scalars[iterArgs[j]]=*ints[j]; else scalars.erase(iterArgs[j]); depths[iterArgs[j]]=ds[j];if(views[j])boundViews[iterArgs[j]]=*views[j];else boundViews.erase(iterArgs[j]); }
            auto next=checked(__int128(i)+*st); if (!next) { countsUnknown("scf-induction-overflow"); break; } i=*next;
          }
          liveUpper=previousLive;
          for (auto pair:llvm::zip(loop.getResults(),iterArgs)) { Value to=std::get<0>(pair),from=std::get<1>(pair); if(auto i=scalar(from)) scalars[to]=*i; depths[to]=depths.lookup(from);if(isa<MemRefType>(to.getType())){auto view=memoryView(from);if(view)boundViews[to]=*view;else boundViews.erase(to);} }
        }
      } else if (auto cond=dyn_cast<scf::IfOp>(&op)) {
        auto condition=scalar(cond.getCondition());
        if (!condition) countsUnknown("data-dependent-scf-if");
        else {
          Region &region=*condition ? cond.getThenRegion() : cond.getElseRegion();
          if (!region.empty()) {
            analyzeBlock(region.front()); auto yield=cast<scf::YieldOp>(region.front().getTerminator());
            for(auto pair:llvm::zip(cond.getResults(),yield.getOperands())) {Value to=std::get<0>(pair),from=std::get<1>(pair);if(auto i=scalar(from)) scalars[to]=*i;else scalars.erase(to);depths[to]=depths.lookup(from);if(isa<MemRefType>(to.getType())){auto view=memoryView(from);if(view)boundViews[to]=*view;else boundViews.erase(to);}}
          }
        }
      } else if (auto call=dyn_cast<func::CallOp>(&op)) {
        auto function=module.lookupSymbol<func::FuncOp>(call.getCallee());
        if(function && function.isExternal() && summarizeCANNHelper(call,occupied)) {}
        else if (!function || function.isExternal() || !llvm::hasSingleElement(function.getBody()) || callStack.count(function)) countsUnknown("unknown-external-recursive-or-multiblock-call:"+call.getCallee().str());
        else {
          if(function->hasAttr("hivm.vector_function")) add(2,1);
          for(auto pair:llvm::zip(function.getArguments(),call.getOperands())) { Value to=std::get<0>(pair),from=std::get<1>(pair);if(isa<MemRefType>(to.getType())){auto view=memoryView(from);if(view)boundViews[to]=*view;else boundViews.erase(to);}argumentRoots[to]=from; if(auto i=scalar(from)) scalars[to]=*i; else scalars.erase(to); depths[to]=depths.lookup(from); }
          I oldLive=liveUpper;liveUpper=occupied;
          auto previousFunction=currentFunction;currentFunction=function;
          callStack.insert(function); analyzeBlock(function.front()); callStack.erase(function);liveUpper=oldLive;currentFunction=previousFunction;
          auto ret=cast<func::ReturnOp>(function.front().getTerminator());
          for(auto pair:llvm::zip(call.getResults(),ret.getOperands())) {Value to=std::get<0>(pair),from=std::get<1>(pair);if(auto i=scalar(from)) scalars[to]=*i;else scalars.erase(to);depths[to]=depths.lookup(from);if(isa<MemRefType>(to.getType())){auto view=memoryView(from);if(view)boundViews[to]=*view;else boundViews.erase(to);}}
        }
      } else if (n.starts_with("hivm_regbaseintrins.intr.hivm.")) {
        analyzeIntrinsic(&op);
      } else if (n == "memref.alloc" || n == "memref.alloca") {
        auto type=dyn_cast<MemRefType>(op.getResult(0).getType());
        auto space=type ? printed(type.getMemorySpace()) : std::string{};
        if(space.find("address_space<ub>")!=std::string::npos || space=="6 : i64" || space=="6 : i32") {
          auto b=bytes(type); if(b) {auto sum=checked(__int128(allocatedUpper)+*b);if(sum) allocatedUpper=*sum;else fail(10,"allocation-overflow");} else fail(10,"dynamic-UB-allocation");
        } else if(!space.empty() && space.find("address_space<gm>")==std::string::npos && space!="0 : i64" && space!="0 : i32") fail(10,"allocation-memory-space-unproved");
      } else if(n=="hivm.hir.pointer_cast") {
        auto type=dyn_cast<MemRefType>(op.getResult(0).getType());
        if(type && printed(type.getMemorySpace()).find("address_space<ub>")!=std::string::npos) {
          auto base=scalar(op.getOperand(0)), size=bytes(type);
          if(base && size && *base>=0 && type.getLayout().isIdentity()) {
            auto end=checked(__int128(*base)+*size);if(end)allocatedUpper=std::max(allocatedUpper,*end);else fail(10,"UB-arena-end-overflow");
          } else fail(10,"UB-arena-range-unproved");
        }
      } else if(n=="memref.store" || n=="memref.load") {
        unsigned mi=n=="memref.store"?1:0; Value mem=op.getOperand(mi);
        auto type=dyn_cast<MemRefType>(mem.getType());
        bool ub=type&&printed(type.getMemorySpace()).find("address_space<ub>")!=std::string::npos;
        if(ub) {
          auto view=memoryView(mem);Opt offset=view&&view->offsetKnown?Opt(view->offset):Opt{};
          if(view&&offset&&view->strides.size()==unsigned(type.getRank())&&op.getNumOperands()==mi+1+unsigned(type.getRank())) {
            for(unsigned j=0;j<unsigned(type.getRank());++j){auto i=scalar(op.getOperand(mi+1+j));if(!i){offset={};break;}offset=checked(__int128(*offset)+__int128(*i)*view->strides[j]);if(!offset)break;}
          }else offset={};
          I size=type.getElementType().isIntOrFloat()?std::max<I>(1,(type.getElementTypeBitWidth()+7)/8):0;
          auto begin=view&&offset?checked(__int128(view->baseBytes)+__int128(*offset)*size):Opt{};
          if(!begin||!size)countsUnknown("UB-scalar-memory-range-unproved");
          else {
            auto d=dependency(&op);auto key=std::make_pair(view->base,*begin);
            add(n=="memref.load"?0:1,size);++vectorEvents;
            if(n=="memref.store") {
              memoryDependencyAt(false,std::make_pair(view->base,*begin),I(0),size,d);
              auto value=scalar(op.getOperand(0));if(value)scalarMemory[key]=*value;else scalarMemory.erase(key);
            }else {
              memoryDependencyAt(true,std::make_pair(view->base,*begin),I(0),size,d);
              auto value=scalarMemory.find(key);if(value!=scalarMemory.end())scalars[op.getResult(0)]=value->second;else scalars.erase(op.getResult(0));
            }
            remember(&op,d);
          }
        } else if(type&&printed(type.getMemorySpace()).find("address_space<gm>")!=std::string::npos) {
          // Scalar index/data reads from GM have no UB payload. Their value is
          // unknown; if it controls a loop or mask that consumer rejects it.
          for(Value result:op.getResults())scalars.erase(result);
          remember(&op,dependency(&op));
        } else {
        bool privateInteger=type && !type.getMemorySpace() && type.hasStaticShape() && type.getElementType().isIntOrIndex();
        Opt linear=I{0};
        if(privateInteger && op.getNumOperands()==mi+1+unsigned(type.getRank())) {
          for(unsigned j=0;j<unsigned(type.getRank());++j){auto index=scalar(op.getOperand(mi+1+j));if(!index||*index<0||*index>=type.getDimSize(j)){linear={};break;}linear=checked(__int128(*linear)*type.getDimSize(j)+*index);if(!linear)break;}
        } else linear={};
        if(!linear)countsUnknown("scalar-memory-address-or-space-unproved");
        else {
          auto key=std::make_pair(root(mem).getAsOpaquePointer(),*linear);
          if(n=="memref.store"){auto value=scalar(op.getOperand(0));if(value)scalarMemory[key]=*value;else scalarMemory.erase(key);}
          else {auto found=scalarMemory.find(key);if(found!=scalarMemory.end())scalars[op.getResult(0)]=found->second;else scalars.erase(op.getResult(0));}
        }
        }
      } else if(n=="hivm.hir.set_flag" || n=="hivm.hir.wait_flag" || n=="hivm.hir.pipe_barrier") {
        add(3,1);
      } else if(n.starts_with("cf.") || (n.starts_with("affine.") && n!="affine.apply") || (n.starts_with("scf.") && n!="scf.yield")) {
        countsUnknown("unsupported-control-flow:"+n.str());
      } else if(n=="llvm.call" || n.contains("load") || n.contains("store") || n.contains("copy") || n.contains("barrier") || n.contains("wait") || n.contains("set_flag")) {
        countsUnknown("unclassified-side-effect:"+n.str());
      } else {
        // Constants, pointer descriptors and scalar address arithmetic are not
        // vector compute. Any unlowered vector arithmetic is explicitly unknown.
        bool vectorResult=false; for(Value v:op.getResults()) vectorResult|=isVector(v);
        if(vectorResult && n!="llvm.bitcast" && n!="llvm.extractvalue" && n!="builtin.unrealized_conversion_cast" && n!="arith.constant" && n!="llvm.mlir.constant") countsUnknown("unlowered-vector-operation:"+n.str());
        remember(&op,dependency(&op));
      }
      for(auto it=live.begin();it!=live.end();) {if(lastUse.lookup(it->first)<=position) {auto old=it++;live.erase(old);} else ++it;}
      ++position;
    }
  }

  void memoryDependencyAt(bool load,std::optional<std::pair<const void *,I>> address,Opt immediate,Opt transferred,std::pair<I,I> &d) {
    if(!address || !immediate || !transferred) {fail(4,"UB-memory-dependency-range-unresolved");fail(5,"UB-memory-dependency-range-unresolved");}
    else {
      auto begin=checked(__int128(address->second)+*immediate),end=begin?checked(__int128(*begin)+*transferred):Opt{};
      if(!begin||!end){fail(4,"UB-range-overflow");fail(5,"UB-range-overflow");}
      else if(!load){
        writes.push_back({address->first,*begin,*end,d});
        for(auto it=scalarMemory.begin();it!=scalarMemory.end();)if(it->first.first==address->first&&it->first.second>=*begin&&it->first.second<*end)it=scalarMemory.erase(it);else ++it;
      }
      else {
        SmallVector<std::pair<I,I>> pending{{*begin,*end}};
        for(auto &write:llvm::reverse(writes)) {
          if(write.base!=address->first){if(!distinctBasesProved(write.base,address->first)){fail(4,"UB-base-alias-disjointness-unproved");fail(5,"UB-base-alias-disjointness-unproved");}continue;}
          SmallVector<std::pair<I,I>> next;
          for(auto range:pending) {
            I lo=std::max(range.first,write.begin),hi=std::min(range.second,write.end);
            if(lo>=hi){next.push_back(range);continue;}
            d.first=std::max(d.first,write.depth.first);d.second=std::max(d.second,write.depth.second);
            if(range.first<lo)next.push_back({range.first,lo});if(hi<range.second)next.push_back({hi,range.second});
          }
          pending=std::move(next);if(pending.empty())break;
        }
        // Bytes with no preceding store are incoming data; their dependency
        // starts at zero. Actual fixed UB arena offsets establish disjointness.
      }
    }
  }

  void memoryDependency(bool load,Value ptr,Opt immediate,Opt transferred,std::pair<I,I> &d){
    auto address=ptr?pointerAddress(ptr):std::nullopt;
    if(!address && ptr && !diagnosticSamples.count("unresolved-pointer")){std::string s;llvm::raw_string_ostream stream(s);ptr.print(stream);diagnosticSamples["unresolved-pointer"]=s;}
    if(address&&address->first&&!diagnosticSamples.count("non-arena-base")){std::string s;llvm::raw_string_ostream stream(s);Value::getFromOpaquePointer(address->first).print(stream);diagnosticSamples["non-arena-base"]=s;}
    memoryDependencyAt(load,address,immediate,transferred,d);
  }

  bool continuousStorePair(Operation *store, Operation *flush = nullptr) {
    if(!store->getName().getStringRef().contains(".vstus.post.") || !store->hasAttr("hivm.is_continuous") || store->getNumOperands()!=4)return false;
    auto state=dyn_cast<BlockArgument>(store->getOperand(3));
    if(!state || state.getArgNumber()==0 || !state.hasOneUse())return false;
    auto loop=dyn_cast_or_null<scf::ForOp>(state.getOwner()->getParentOp());
    if(!loop || store->getBlock()!=loop.getBody())return false;
    unsigned index=state.getArgNumber()-1;
    Operation *init=loop.getInitArgs()[index].getDefiningOp();
    if(!init || !init->getName().getStringRef().ends_with(".init.vector.align.data"))return false;
    auto yield=cast<scf::YieldOp>(loop.getBody()->getTerminator());
    auto stateOut=dyn_cast_or_null<LLVM::ExtractValueOp>(yield.getOperand(index).getDefiningOp());
    if(!stateOut || stateOut.getContainer()!=store->getResult(0) || stateOut.getPosition()!=ArrayRef<int64_t>{0} || !stateOut.getResult().hasOneUse())return false;
    Value stateResult=loop.getResult(index);
    if(!stateResult.hasOneUse())return false;
    Operation *final=*stateResult.getUsers().begin();
    if((flush && flush!=final) || !final->getName().getStringRef().ends_with(".vstas") || final->getOperand(0)!=stateResult)return false;
    auto pointerResult=dyn_cast<OpResult>(final->getOperand(1));
    if(!pointerResult || pointerResult.getOwner()!=loop)return false;
    auto pointerOut=dyn_cast_or_null<LLVM::ExtractValueOp>(yield.getOperand(pointerResult.getResultNumber()).getDefiningOp());
    if(!pointerOut || pointerOut.getContainer()!=store->getResult(0) || pointerOut.getPosition()!=ArrayRef<int64_t>{1} || !pointerOut.getResult().hasOneUse())return false;
    auto offset=scalar(final->getOperand(2)),mode=scalar(final->getOperand(3));
    return offset && *offset==0 && mode && *mode==0;
  }

  void analyzeIntrinsic(Operation *op) {
    auto name=op->getName().getStringRef(); auto d=dependency(op);
    if(name.contains(".pge.") || name.contains(".plt.") || name.contains(".pset.")) {remember(op,d);return;}
    if(name.ends_with(".init.vector.align.data")){remember(op,d);return;}
    if(name.ends_with(".vldas")) {
      bool paired=op->getNumResults()==1&&op->getResult(0).hasOneUse();
      if(paired){auto *use=*op->getResult(0).getUsers().begin();paired=use->getName().getStringRef().contains(".vldus.post.")&&use->getOperand(0)==op->getOperand(0)&&use->getOperand(1)==op->getResult(0);}
      if(!paired)countsUnknown("unpaired-unaligned-load-state");remember(op,d);return;
    }
    if(name.contains(".vldus.post.")) {
      auto *state=op->getOperand(1).getDefiningOp();auto mode=scalar(op->getOperand(2));
      auto result=dyn_cast<LLVM::LLVMStructType>(op->getResult(0).getType());
      if(!state||!state->getName().getStringRef().ends_with(".vldas")||state->getOperand(0)!=op->getOperand(0)||!mode||*mode!=0||!result||result.getBody().empty())countsUnknown("unproved-unaligned-load-pair");
      else if(auto count=bytes(result.getBody()[0])){add(0,*count);memoryDependency(true,op->getOperand(0),I(0),count,d);++vectorEvents;}
      else countsUnknown("unknown-unaligned-load-width");
      remember(op,d);return;
    }
    if(name.contains(".vstus.post.")||name.contains(".pstu.")) {
      bool predicate=name.contains(".pstu.");Value state=op->getOperand(predicate?2:3);auto *init=state.getDefiningOp();
      Opt amount=predicate?Opt(name.contains(".b32")?8:name.contains(".b16")?16:0):scalar(op->getOperand(2));
      std::set<Operation *> flushes;bool otherUse=false;
      for(Operation *user:op->getResult(0).getUsers())if(auto extract=dyn_cast<LLVM::ExtractValueOp>(user))for(Operation *use:extract.getResult().getUsers()){if(use->getName().getStringRef().ends_with(".vstas"))flushes.insert(use);else otherUse=true;}else otherUse=true;
      bool direct=init&&init->getName().getStringRef().ends_with(".init.vector.align.data")&&flushes.size()==1&&!otherUse;
      if((!direct&&!continuousStorePair(op))||!amount||*amount<0||*amount>256)countsUnknown("unproved-unaligned-store-flush-pair");
      else {add(1,*amount);memoryDependency(false,op->getOperand(1),I(0),amount,d);++vectorEvents;}
      remember(op,d);return;
    }
    if(name.ends_with(".vstas")) {
      auto state=dyn_cast_or_null<LLVM::ExtractValueOp>(op->getOperand(0).getDefiningOp());auto ptr=dyn_cast_or_null<LLVM::ExtractValueOp>(op->getOperand(1).getDefiningOp());
      auto offset=scalar(op->getOperand(2)),mode=scalar(op->getOperand(3));
      bool valid=state&&ptr&&state.getContainer()==ptr.getContainer()&&state.getPosition()==ArrayRef<int64_t>{0}&&ptr.getPosition()==ArrayRef<int64_t>{1}&&offset&&*offset==0&&mode&&*mode==0;
      if(valid){auto producer=state.getContainer().getDefiningOp();valid=producer&&(producer->getName().getStringRef().contains(".vstus.post.")||producer->getName().getStringRef().contains(".pstu."));}
      if(!valid)if(auto result=dyn_cast<OpResult>(op->getOperand(0)))if(auto loop=dyn_cast<scf::ForOp>(result.getOwner())) {
        auto yield=cast<scf::YieldOp>(loop.getBody()->getTerminator());
        if(auto out=dyn_cast_or_null<LLVM::ExtractValueOp>(yield.getOperand(result.getResultNumber()).getDefiningOp()))if(auto *store=out.getContainer().getDefiningOp())valid=continuousStorePair(store,op);
      }
      if(!valid)countsUnknown("unproved-unaligned-flush-origin");remember(op,d);return;
    }
    bool load=name.contains(".vldsx1."), store=name.contains(".vstsx1.");
    bool reduction=name.contains(".vcadd.") || name.contains(".vcmax.") || name.contains(".vcmin.");
    bool isCast=name.contains(".vcvt");
    bool sfu=(name.contains(".vexp.") || name.ends_with(".vexpdif")) || name.contains(".vln.") || name.contains(".vsqrt.") || name.contains(".vrsqrt.") || name.contains(".vdiv.");
    bool unmasked=name.ends_with(".vbr")||name.ends_with(".vsel")||name.ends_with(".movvp");
    bool arithmetic=sfu || isCast || reduction || unmasked || name.contains(".vcmp.") || name.contains(".vadd") || name.contains(".vsub") || name.contains(".vmul") || name.contains(".vmax") || name.contains(".vmin") || name.contains(".vabs") || name.contains(".vneg") || name.contains(".vdup") || name.contains(".vand.") || name.contains(".vor.") || name.contains(".vshl.") || name.contains(".vshr.");
    Value data; if(load && op->getNumResults()==1) data=op->getResult(0); else for(Value v:op->getOperands()) if(isVector(v) && !isPredicate(v)) {data=v;break;}
    Opt dataBytes=data ? bytes(data.getType()) : Opt{};
    std::optional<std::pair<I,I>> lanes;
    for(Value v:op->getOperands()) if(isPredicate(v)) {lanes=mask(v);break;}
    if(unmasked){I count=data?cast<VectorType>(data.getType()).getNumElements():0;for(Value v:op->getResults())if(auto type=dyn_cast<VectorType>(v.getType()))if(!type.getElementType().isInteger(1))count=type.getNumElements();if(count>0)lanes=std::make_pair(count,count);}
    Opt transferred;
    if(load && dataBytes) {
      auto dist=scalar(op->getOperand(2)),post=scalar(op->getOperand(3));
      if(dist && post && *post==0) {
        if(*dist==0)transferred=*dataBytes;
        else if(*dist>=1 && *dist<=3)transferred=I(1)<<(*dist-1);
        else if(*dist==27)transferred=8;
        else if(*dist==13 || *dist==14 || *dist==18)transferred=*dataBytes/2;
        else if(*dist==20)transferred=*dataBytes/4;
      }
      if(!transferred)fail(0,"unsupported-load-distribution-or-postupdate");
      I count=cast<VectorType>(data.getType()).getNumElements();lanes=std::make_pair(count,count);
    }
    if((store || arithmetic) && !lanes) {fail(12,"unproved-intrinsic-predicate");sawUnknownMask=true;if(store)fail(1,"unproved-store-active-lanes");}
    if(lanes) {
      auto active=checked(__int128(activeLanes)+lanes->first), issued=checked(__int128(issuedLanes)+lanes->second);
      if(!active||!issued)fail(12,"mask-count-overflow");else {activeLanes=*active;issuedLanes=*issued;}
      seenFull |= lanes->first==lanes->second; seenTail |= lanes->first<lanes->second;
    }
    if(load || store) {
      if(!dataBytes) fail(load?0:1,"unknown-vector-memory-width");
      else if(load) {if(transferred)add(0,*transferred);}
      else {
        auto dist=scalar(op->getOperand(3)),post=scalar(op->getOperand(4));
        I bits=cast<VectorType>(data.getType()).getElementTypeBitWidth();
        if(dist && post && *post==0 && lanes) {
          bool norm=(*dist==0 && bits==8)||(*dist==1 && bits==16)||(*dist==2 && bits==32)||(*dist==16 && bits==64);
          bool one=(*dist==3 && bits==8)||(*dist==4 && bits==16)||(*dist==5 && bits==32)||(*dist==17 && bits==64);
          if(norm && (__int128(*dataBytes)*lanes->first)%lanes->second==0)transferred=I(__int128(*dataBytes)*lanes->first/lanes->second);
          else if(one)transferred=lanes->first?bits/8:0;
          else if(((*dist==6&&bits==16)||(*dist==7&&bits==32)||(*dist==10&&bits==64)) && (__int128(*dataBytes)*lanes->first)%(lanes->second*2)==0)transferred=I(__int128(*dataBytes)*lanes->first/(lanes->second*2));
          else if(*dist==12&&bits==32 && (__int128(*dataBytes)*lanes->first)%(lanes->second*4)==0)transferred=I(__int128(*dataBytes)*lanes->first/(lanes->second*4));
        }
        if(transferred)add(1,*transferred);else fail(1,"unsupported-store-distribution-or-postupdate");
      }
      Value ptr;for(Value v:op->getOperands()) if(printed(v.getType()).find("!llvm.ptr<6>")!=std::string::npos){ptr=v;break;}
      if(!ptr)fail(load?0:1,"UB-address-space-not-proved");
      memoryDependency(load,ptr,scalar(op->getOperand(load?1:2)),transferred,d);
      ++vectorEvents;
    } else if(arithmetic) {
      ++vectorEvents;
      add(15,1);if(isCast)add(6,1);if(reduction)add(7,1);
      if(sfu)++d.second;else ++d.first;
    } else if(name.contains(".v2s.")) {add(8,1);}
    else {countsUnknown("unclassified-native-intrinsic:"+name.str());}
    remember(op,d);
  }
};

struct WholeKernelFeatureExportPass final
    : PassWrapper<WholeKernelFeatureExportPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WholeKernelFeatureExportPass)
  std::string output, launchContext;
  WholeKernelFeatureExportPass()=default;
  WholeKernelFeatureExportPass(StringRef o,StringRef l):output(o.str()),launchContext(l.str()){}
  WholeKernelFeatureExportPass(const WholeKernelFeatureExportPass &other):PassWrapper(other),output(other.output),launchContext(other.launchContext){}
  StringRef getArgument() const final{return "vf-plan-export-whole-kernel-features";}
  void runOnOperation() final {
    if(output.empty())return;
    ModuleOp module=getOperation(); Analyzer a(module);
    llvm::json::Object report, feature, evidence, derivations;
    llvm::json::Array unknownNames, reasons;
    bool scopeVerified=false;std::string scopeKind="missing";
    std::string entryName; I programs=0; std::optional<llvm::json::Value> context;
    if(!launchContext.empty()) {
      auto file=llvm::MemoryBuffer::getFile(launchContext);
      if(file) {
        auto parsed=llvm::json::parse((*file)->getBuffer());
        if(parsed){context=std::move(*parsed);}
        if(context)if(auto obj=context->getAsObject()) {
          if(auto cann=obj->getObject("cann"))if(auto files=cann->getObject("binding_files"))for(auto &file:*files) {
            StringRef path(file.first);auto expected=file.second.getAsString();
            if(path.ends_with("/meta_op.aiv.c310.bc")&&expected&&*expected=="5c9feb572ed389282e411856fa8fda8750947e270f6109b32eb3cde2952ed855") {
              auto bytes=llvm::MemoryBuffer::getFile(path);if(bytes&&hashText((*bytes)->getBuffer())==*expected)a.cannHelperLibraryVerified=true;
            }
          }
          auto schema=obj->getString("schema"), entry=obj->getString("entrypoint");
          if(schema && *schema=="vf-plan-launch-context-v2" && entry) {
            entryName=entry->str();auto grid=obj->getArray("grid");
            if(grid && grid->size()==3) {programs=1;for(auto &v:*grid){auto n=v.getAsInteger();auto product=n?checked(__int128(programs)* *n):Opt{};if(!n||*n<=0||!product){programs=0;break;}programs=*product;}}
            if(auto physical=obj->getInteger("physical_program_count"))programs=*physical;
            else if(!obj->getBoolean("cpu_test_fixture").value_or(false))programs=0;
            report["launch_context_sha256"]=hashText((*file)->getBuffer());
          }
        }
      }
    }
    func::FuncOp entry;
    if(!entryName.empty())entry=module.lookupSymbol<func::FuncOp>(entryName);
    else for(auto f:module.getOps<func::FuncOp>())if(f->hasAttr("hacc.entry")&&!f.isExternal()){if(entry){entry={};break;}entry=f;}
    if(!entry || !llvm::hasSingleElement(entry.getBody()))a.countsUnknown("missing-or-multiblock-entry");
    else {
      a.entryFunction=entry;a.currentFunction=entry;
      std::map<unsigned,I> scalarBindings;
      bool abiOK=false;
      if(context)if(auto obj=context->getAsObject()) {
        bool fixture=obj->getBoolean("cpu_test_fixture").value_or(false);
        auto runtime=obj->getArray("runtime_abi_signature");auto args=obj->getObject("scalar_arguments");
        if(fixture){abiOK=true;scopeVerified=true;scopeKind="cpu_test_fixture";}
        else if(runtime && args && obj->getInteger("coalesce_factor")==1 && entry.getNumArguments()==runtime->size()+5) {
          abiOK=printed(entry.getArgAttr(0,"hacc.arg_type"))=="#hacc.arg_type<sync_block_lock>" && printed(entry.getArgAttr(1,"hacc.arg_type"))=="#hacc.arg_type<workspace>";
          for(unsigned i=0;i<3;++i)abiOK &= entry.getArgument(entry.getNumArguments()-3+i).getType().isInteger(32);
          for(unsigned i=0;i<runtime->size();++i) {
            auto item=(*runtime)[i].getAsObject();if(!item){abiOK=false;break;}
            auto type=item->getString("type");auto index=item->getInteger("entry_argument_index");
            if(!type||!index||*index!=I(i+2)){abiOK=false;break;}
            Type actual=entry.getArgument(i+2).getType();
            if(type->starts_with("*")) {
              auto memref=dyn_cast<MemRefType>(actual);std::string element=type->drop_front().str();
              if(element=="fp16")element="f16";if(element=="fp32")element="f32";if(element=="fp64")element="f64";
              if(!element.empty()&&element[0]=='u')element[0]='i';
              abiOK &= memref&&printed(memref.getElementType())==element;
            }
            else {
              std::string expected=type->str();if(expected=="fp32")expected="f32";if(expected=="fp64")expected="f64";
              if(!expected.empty()&&expected[0]=='u')expected[0]='i';
              abiOK &= printed(actual)==expected;
            }
          }
          auto physical=obj->getObject("physical_program_count_derivation");auto grid=obj->getArray("logical_grid");
          if(!physical||!grid||grid->size()!=3)abiOK=false;
          else {
            auto capped=physical->getBoolean("actual_auto_blockify_argument");auto cores=physical->getInteger("runtime_core_count");auto mode=physical->getString("mix_mode");
            I logical=1;for(auto &d:*grid){auto v=d.getAsInteger();if(!v||*v<=0){abiOK=false;break;}auto product=checked(__int128(logical)* *v);if(!product){abiOK=false;break;}logical=*product;}
            auto entryMode=entry->getAttrOfType<StringAttr>("mix_mode");
            if(!capped||!cores||!mode||!entryMode||entryMode.getValue()!=*mode||(*mode!="aiv"&&*mode!="aic"))abiOK=false;
            else {
              auto target=printed(module->getAttr("dlti.target_system_spec"));
              std::string key=*mode=="aiv"?"VECTOR_CORE_COUNT":"CUBE_CORE_COUNT";
              abiOK &= target.find("\""+key+"\", "+std::to_string(*cores)+" : i32>")!=std::string::npos;
              abiOK &= programs==(*capped?std::min(logical,*cores):logical);
              bool found=false,invalid=false;
              entry.walk([&](scf::ForOp loop){if(loop->hasAttr("autoblockify.subloop")){found=true;auto stride=a.scalar(loop.getStep());invalid|=!stride||*stride!=*cores;}});
              if(*capped && logical>*cores)abiOK &= found&&!invalid;
            }
          }
        }
        if(abiOK && args)for(auto &item:*args) {
          unsigned index=0;if(StringRef(item.first).getAsInteger(10,index)||index>=entry.getNumArguments()){abiOK=false;break;}
          if(auto type=dyn_cast<IntegerType>(entry.getArgument(index).getType())){auto number=item.second.getAsInteger();if(!number){abiOK=false;break;}unsigned width=type.getWidth();if(width==1&&(*number<0||*number>1)){abiOK=false;break;}if(width>1&&width<64&&(*number<-(I(1)<<(width-1))||*number>=(I(1)<<(width-1)))){abiOK=false;break;}scalarBindings[index]=*number;}
          else if(isa<FloatType>(entry.getArgument(index).getType())){if(!item.second.getAsNumber())abiOK=false;}
          else abiOK=false;
        }
        if(abiOK&&!fixture) {
          auto grid=obj->getArray("logical_grid");
          for(unsigned i=0;i<3;++i){unsigned index=entry.getNumArguments()-3+i;auto value=grid?(*grid)[i].getAsInteger():std::nullopt;abiOK &= value&&scalarBindings.count(index)&&scalarBindings[index]==*value;}
          for(unsigned i=2;i<entry.getNumArguments();++i)if(isa<IntegerType>(entry.getArgument(i).getType()))abiOK &= scalarBindings.count(i)>0;
        }
      }
      // Runtime integer values are usable only inside an explicit fixed-call
      // contract. A JIT cache key does not generally specialize every scalar.
      std::set<unsigned> fixedRuntime;
      if(context)if(auto obj=context->getAsObject())if(scopeKind!="cpu_test_fixture") {
        if(auto scope=obj->getObject("runtime_value_scope")) {
          auto kind=scope->getString("kind");auto fixed=scope->getArray("fixed_entry_argument_indices");
          if(kind&&fixed&&(*kind=="fixed_call_closure"||*kind=="fixed_model_schedule"||*kind=="dynamic_runtime")) {
            scopeKind=kind->str();scopeVerified=true;
            for(auto &v:*fixed) {auto index=v.getAsInteger();if(!index||*index<2||*index>=I(entry.getNumArguments()-3)||!entry.getArgument(*index).getType().isIntOrFloat()){scopeVerified=false;break;}fixedRuntime.insert(unsigned(*index));}
            if(*kind=="fixed_call_closure"||*kind=="fixed_model_schedule"||!fixedRuntime.empty()) {
              auto contract=scope->getString("contract_sha256");auto bindings=scope->getObject("source_bindings");
              bool boundContract=false;
              if(!contract||contract->size()!=64||!bindings||bindings->empty())scopeVerified=false;
              else for(auto &binding:*bindings) {
                auto item=binding.second.getAsObject();auto path=item?item->getString("path"):std::nullopt;auto expected=item?item->getString("sha256"):std::nullopt;
                if(!path||!expected||expected->size()!=64){scopeVerified=false;break;}
                auto content=llvm::MemoryBuffer::getFile(*path);
                if(!content||hashText((*content)->getBuffer())!=*expected){scopeVerified=false;break;}
                if(*expected==*contract) {
                  auto parsed=llvm::json::parse((*content)->getBuffer());
                  auto body=parsed?parsed->getAsObject():nullptr;
                  auto schema=body?body->getString("schema"):std::nullopt;
                  auto contractScalars=body?body->getObject("scalar_arguments"):nullptr;
                  auto contractLaunch=body?body->getObject("launch_signature"):nullptr;
                  auto actualScalars=obj->getObject("scalar_arguments"),actualLaunch=obj->getObject("launch_signature");
                  bool valid=body&&schema&&((*kind=="fixed_model_schedule"&&*schema=="vf-fixed-model-schedule-contract-v2")||(*kind!="fixed_model_schedule"&&*schema=="vf-fixed-operator-call-contract-v2"))&&body->getBoolean("capture_guard_active").value_or(false)&&scope->getBoolean("capture_guard_active").value_or(false)&&contractScalars&&actualScalars&&contractLaunch&&actualLaunch;
                  if(valid) {
                    llvm::json::Object launchCopy(*actualLaunch);launchCopy.erase("physical_program_count");
                    if(*kind=="fixed_model_schedule")valid=verifyModelScheduleContract(*body,*scope,*obj,*bindings,fixedRuntime,launchCopy);
                    valid &= llvm::json::Value(llvm::json::Object(*contractLaunch))==llvm::json::Value(std::move(launchCopy));
                    auto contractSources=body->getObject("source_bindings");
                    valid &= contractSources&&!contractSources->empty();
                    if(contractSources)for(auto &source:*contractSources){auto supplied=bindings->get(source.first);valid &= supplied&&*supplied==source.second;}
                    valid &= contractScalars->size()==fixedRuntime.size();
                    for(unsigned index:fixedRuntime){auto key=std::to_string(index);auto lhs=contractScalars->get(key),rhs=actualScalars->get(key);valid &= lhs&&rhs&&*lhs==*rhs;}
                  }
                  boundContract|=valid;
                }
              }
              scopeVerified &= boundContract;
            }
          }
        }
        for(auto it=scalarBindings.begin();it!=scalarBindings.end();) {
          if(it->first<entry.getNumArguments()-3&&(!scopeVerified||!fixedRuntime.count(it->first)))it=scalarBindings.erase(it);else ++it;
        }
      }
      bool geometryVerified=scopeVerified&&(scopeKind=="fixed_call_closure"||scopeKind=="fixed_model_schedule"||scopeKind=="cpu_test_fixture");
      // A runtime grid is also outside the ordinary JIT cache specialization.
      // Dynamic contexts need a future separately audited range/geometry contract.
      if(!geometryVerified){a.fail(13,"runtime-launch-geometry-scope-unproved");a.countsUnknown("runtime-launch-geometry-scope-unproved");}
      scopeVerified &= geometryVerified;
      evidence["runtime_value_scope_verified"]=scopeVerified;
      evidence["conditional_on_launch_context"]=!scopeVerified;
      report["runtime_value_scope_kind"]=scopeKind;
      evidence["runtime_launch_geometry_scope_verified"]=geometryVerified;
      if(!scopeVerified)reasons.push_back("runtime-scalar-validity-scope-not-proved; context is diagnostic-only");
      report["native_launch_abi_verified"]=abiOK;
      if(!abiOK)a.countsUnknown("launch-ABI-or-physical-program-binding-unproved");
      I count=abiOK&&geometryVerified?(programs>0?programs:1):0;
      bool usesBlockId=false;
      module.walk([&](Operation *op){usesBlockId|=op->getName().getStringRef()=="hivm.hir.get_block_idx";});
      I exactMultiplier=usesBlockId?1:count;
      if(!usesBlockId&&count>0)count=1;
      if(count>65536){a.countsUnknown("physical-program-enumeration-limit");count=0;}
      derivations["program_multiplicity"]=usesBlockId?"each proved physical block ID enumerated, logical task loops interpreted separately":"block-ID-independent body analyzed once; exact external multiplicity applied to extensive counters";
      for(I p=0;p<count;++p){a.program=p;a.steps=0;a.scalars.clear();a.scalarMemory.clear();a.depths.clear();a.argumentRoots.clear();a.boundViews.clear();a.storedDepth.clear();a.writes.clear();a.allocatedUpper=0;a.currentAlu=0;a.currentSfu=0;a.currentCoreLoops=0;a.vectorEvents=0;for(auto binding:scalarBindings)a.scalars[entry.getArgument(binding.first)]=binding.second;a.analyzeBlock(entry.front());a.values[14]=std::max(a.values[14],a.currentCoreLoops?a.currentCoreLoops:(a.vectorEvents?I(1):I(0)));a.values[4]=std::max(a.values[4],a.currentAlu);a.values[5]=std::max(a.values[5],a.currentSfu);a.values[10]=std::max(a.values[10],a.allocatedUpper);}
      if(exactMultiplier>1) {
        for(unsigned i:{0u,1u,2u,3u,6u,7u,8u,11u,15u}){auto product=checked(__int128(a.values[i])*exactMultiplier);if(product)a.values[i]=*product;else a.fail(i,"whole-program-multiplicity-overflow");}
      }
    }
    if(programs<=0){a.fail(13,"runtime-launch-context-missing");for(unsigned i:{0u,1u,2u,3u,6u,7u,8u,11u,15u})a.fail(i,"whole-kernel-program-multiplicity-unknown");}
    else a.values[13]=programs;
    
    for(unsigned i=0;i<16;++i){
      if(!a.unknown[i].empty()){feature[kNames[i]]=nullptr;unknownNames.push_back(kNames[i]);for(auto &s:a.unknown[i])reasons.push_back(std::string(kNames[i])+":"+s);}
      else if(i==12)feature[kNames[i]]=a.issuedLanes?double(a.issuedLanes-a.activeLanes)/a.issuedLanes:0.0;
      else feature[kNames[i]]=a.values[i];
    }
    llvm::json::Object domain;
    if(auto attr=module->getAttrOfType<StringAttr>("hfusion.vf_plan_initial_domain")) {
      auto parsed=llvm::json::parse(attr.getValue());if(parsed)if(auto object=parsed->getAsObject()) {
        for(StringRef key:{"class","dtype","reduction"})if(auto value=object->getString(key))domain[key]=value->str();
        report["initial_provenance"]=std::move(*object);
      }
    }
    if(domain.empty()){domain["class"]="unknown";domain["dtype"]="unknown";domain["reduction"]="unknown";reasons.push_back("initial-domain-not-captured");}
    domain["mask"]=a.sawUnknownMask?"unknown":a.seenTail?(a.seenFull?"mixed":"tail"):"full";
    bool interleaved=false;
    if(entry)entry.walk([&](Operation *op){if(op->getName().getStringRef()=="llvm.select"&&op->getNumResults()==1&&isa<LLVM::LLVMStructType>(op->getResult(0).getType()))interleaved=true;});
    domain["schedule"]=interleaved?"interleaved":"serial";
    evidence["execution_weighted"]=unknownNames.empty();evidence["loop_multiplicity_verified"]=a.unknown[11].empty();
    evidence["unknown_features"]=std::move(unknownNames);
    derivations["execution_method"]="bounded SCF execution and reachable function expansion; concrete block IDs when launch context is bound";
    derivations["peak_live_vector_bytes"]="structured lexical last-use logical SSA liveness with conservative enclosing-scope retention; not physical register capacity";
    derivations["peak_ub_bytes"]="sum of statically sized executed UB allocations per entry; conservative whole-entry concurrent upper bound; no alias reuse assumed";
    derivations["ub_memory_counts"]="source-bound LoadDist NORM/broadcast/UNPK and StoreDist NORM/ONEPT/PK with proved predicate; other distributions unknown";
    derivations["core_loop_iterations"]="maximum per physical program of executed innermost entry-function SCF loop iterations containing actual vector work; no such loop with work yields one";
    derivations["cann_helpers"]="source-bound FP16 rank1/rank2 contiguous non-atomic no-left-padding DMA, FP32 rank1 output DMA and aligned-address UB copy (DMA or unaligned-size VF), plus disjoint aligned padded FP32 rank2 UB DMA with rows<=4095 and representable width/stride; exact library SHA256 5c9feb572ed389282e411856fa8fda8750947e270f6109b32eb3cde2952ed855; helper descriptor/burst/VF loops included; logical requested UB payload excludes padding; plus rank1 FP32 GM-to-UB unit-stride, destination-UB-32B-aligned, nonnegative known equal length, 4*N multiple32 and below2^21, no-left/right-padding DMA or explicit empty no-op; control pad-mode0/2 and eviction0..15 proven, no helper sync; other paths unknown";
    report["schema"]="whole-kernel-execution-features-v2";report["features"]=std::move(feature);report["feature_evidence"]=std::move(evidence);
    report["domain"]=std::move(domain);report["unknowns"]=std::move(reasons);report["derivations"]=std::move(derivations);
    llvm::json::Object diagnostics;for(auto &sample:a.diagnosticSamples)diagnostics[sample.first]=sample.second;report["diagnostic_samples"]=std::move(diagnostics);
    I contractions=0;bool contractionAttr=false;
    module.walk([&](Operation *op){if(auto n=op->getAttrOfType<IntegerAttr>("hfusion.vf_plan_contractions")){contractionAttr=true;auto total=checked(__int128(contractions)+n.getInt());if(total)contractions=*total;else contractions=-1;}});
    report["transform_count"]=contractionAttr&&contractions>=0?llvm::json::Value(contractions):llvm::json::Value(nullptr);
    report["candidate_generator_version"]="native-legal-plan-v2";
    report["entrypoint"]=entry?entry.getSymName().str():entryName;report["block_dependent"]=a.blockDependent;
    std::string original=printModule(module);report["low_level_ir_sha256"]=hashText(original);
    std::error_code ec;llvm::raw_fd_ostream ir(output+".mlir",ec,llvm::sys::fs::OF_Text);
    if(ec){module.emitError("feature IR export failed: "+ec.message());return signalPassFailure();}ir<<original;ir.close();
    llvm::raw_fd_ostream stream(output,ec,llvm::sys::fs::OF_Text);
    if(ec){module.emitError("feature JSON export failed: "+ec.message());return signalPassFailure();}
    stream<<llvm::formatv("{0:2}",llvm::json::Value(std::move(report)))<<"\n";
  }
};
inline std::unique_ptr<Pass> createWholeKernelFeatureExportPass(StringRef outputPath,StringRef launchContextPath="") {
  return std::make_unique<WholeKernelFeatureExportPass>(outputPath,launchContextPath);
}
} // namespace mlir::analysis::vfplan
#endif
