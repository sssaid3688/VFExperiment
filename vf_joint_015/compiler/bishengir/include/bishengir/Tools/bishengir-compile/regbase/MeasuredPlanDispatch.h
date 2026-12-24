// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Whole-artifact dispatch. No profile field is an authority for runtime identity.
#ifndef BISHENGIR_MEASURED_PLAN_DISPATCH_V2_H
#define BISHENGIR_MEASURED_PLAN_DISPATCH_V2_H

#include "bishengir/Dialect/Analysis/VFFusion/ClassifiedBuildIdentity.h"
#include "bishengir/Tools/bishengir-compile/regbase/MeasuredPlanCostV2.h"
#include "bishengir/Tools/bishengir-compile/regbase/WholeKernelFeatures.h"
#include "mlir/IR/Verifier.h"
#include "bishengir/Tools/bishengir-compile/regbase/CandidateSupportGuard.h"
#include "llvm/Support/Path.h"
#include <functional>

namespace bishengir::regbase::plandispatch {
namespace model = ::vf::measured_v2;
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;
inline constexpr const char *kGenerator = "native-legal-plan-v2";

inline llvm::Error error(llvm::StringRef message) {
  return llvm::createStringError(std::errc::invalid_argument, "%s", message.str().c_str());
}
inline llvm::Expected<Object> readObject(llvm::StringRef path) {
  auto data = model::detail::readFile(path);
  if (!data) return data.takeError();
  auto value = llvm::json::parse(*data);
  if (!value) return value.takeError();
  auto object = value->getAsObject();
  if (!object) return error("JSON root is not an object");
  return std::move(*object);
}
inline llvm::Error writeJSON(llvm::StringRef path, Object object) {
  std::error_code ec;
  llvm::raw_fd_ostream out(path, ec, llvm::sys::fs::OF_Text);
  if (ec) return llvm::errorCodeToError(ec);
  out << llvm::formatv("{0:2}\n", Value(std::move(object)));
  out.flush();
  if (out.has_error()) return error("writing decision artifact failed");
  return llvm::Error::success();
}
inline llvm::Error writeText(llvm::StringRef path, llvm::StringRef text) {
  std::error_code ec;
  llvm::raw_fd_ostream out(path, ec, llvm::sys::fs::OF_Text);
  if (ec) return llvm::errorCodeToError(ec);
  out << text;
  out.flush();
  if (out.has_error()) return error("writing IR artifact failed");
  return llvm::Error::success();
}
inline std::string artifactPath(llvm::StringRef root, llvm::StringRef name) {
  llvm::SmallString<256> p(root); llvm::sys::path::append(p, name); return p.str().str();
}
inline llvm::Error checkFileHash(llvm::StringRef path, llvm::StringRef expected) {
  if (!model::detail::shaOK(expected)) return error("missing SHA256 binding");
  auto hash = model::detail::fileHash(path);
  if (!hash) return hash.takeError();
  if (*hash != expected) return error("independent file binding mismatch: " + path.str());
  return llvm::Error::success();
}

// Record remaining actual arguments conservatively. Diagnostic/artifact paths
// and the policy toggles are not computation identity. Unknown flags are kept.
inline Object commonFlags(const BiShengIRCompileMainConfig &config,
                          llvm::ArrayRef<std::string> args) {
  Array other;
  std::vector<std::string> kept;
  bool skipNext = false, removedInput = false;
  const std::set<std::string> exclude = {
      "o", "output", "save-temps", "triton-metadata-output",
      "vf-plan-output-dir", "vf-plan-launch-context", "vf-plan-feature-output",
      "vf-plan-candidate", "vf-cost-profile", "vf-optimization-policy",
      "enable-vf-fusion"};
  for (const auto &arg : args) {
    if (skipNext) { skipNext = false; continue; }
    llvm::StringRef s(arg);
    if (!removedInput && s == config.getInputFile()) {
      removedInput = true; continue;
    }
    if (!s.starts_with("-")) {
      // Keep separate option values, including integers and quoted paths.
      // Dropping all positional-looking strings would alias --option 1/2.
      kept.push_back(arg); continue;
    }
    auto pair = s.ltrim('-').split('=');
    if (exclude.count(pair.first.str())) {
      skipNext = !s.contains('=') && pair.first != "enable-vf-fusion";
      continue;
    }
    if (pair.first.starts_with("mlir-print") || pair.first == "mlir-disable-threading") continue;
    kept.push_back(arg);
  }
  // Preserve order: repeated flags may override earlier ones.
  for (auto &arg : kept) other.push_back(arg);
  return Object{{"auto_vectorize_v2", config.getEnableAutoVectorizeV2()},
      {"merge_level", int64_t(config.getEnableVfMergeLevel())},
      {"max_fused_elementwise_ops", int64_t(config.getHfusionMaxFusedElementwiseOps())},
      {"max_fused_ops_in_av2", int64_t(config.getHfusionMaxFusedOpsInAutoVectorizeV2())},
      {"fusion_mode", int64_t(config.getVfFusionMode())},
      {"scope", config.getVfOptimizationScope()},
      {"other_actual_arguments", std::move(other)}};
}

inline llvm::Expected<std::string> boundIdentity(const Object &context,
                                                llvm::StringRef key) {
  const auto *binding = context.getObject(key);
  if (!binding) return error("missing independently bound identity: " + key.str());
  auto identity = binding->getString("identity");
  auto files = binding->getObject("binding_files");
  if (!identity || identity->empty() || !files || files->empty())
    return error("identity requires pinned name and nonempty binding_files");
  for (const auto &item : *files) {
    auto sha = item.second.getAsString();
    if (!sha) return error("invalid identity binding SHA");
    if (auto e = checkFileHash(item.first, *sha)) return std::move(e);
  }
  return identity->str();
}

inline llvm::Expected<Object> validatedIdentity(
    const Object &context, const BiShengIRCompileMainConfig &config,
    llvm::ArrayRef<std::string> arguments) {
  if (context.getString("schema") != "vf-plan-launch-context-v2")
    return error("unsupported launch context schema");
  if (config.getInputFile().empty() || config.getInputFile() == "-")
    return error("runtime context requires file input binding");
  auto input = context.getString("compiler_input_sha256");
  auto executable = context.getString("compiler_executable_sha256");
  if (!input || !executable) return error("compiler input/executable binding missing");
  if (auto e = checkFileHash(config.getInputFile(), *input)) return std::move(e);
  if (auto e = checkFileHash(config.getExecutablePath(), *executable)) return std::move(e);
  const auto *grid = context.getArray("grid");
  const auto *launch = context.getObject("launch_signature");
  const auto *launchGrid = launch ? launch->getArray("grid") : nullptr;
  if (!grid || grid->size() != 3 || !launchGrid || *grid != *launchGrid ||
      context.getInteger("coalesce_factor") != 1)
    return error("actual launch grid/coalesce binding invalid");
  for (const auto &dim : *grid)
    if (!dim.getAsInteger() || *dim.getAsInteger() <= 0)
      return error("launch grid must be positive integers");
  if (!context.getString("entrypoint") || !context.getObject("scalar_arguments") ||
      !context.getObject("abi"))
    return error("entrypoint/scalar ABI evidence missing");
  auto frontend = boundIdentity(context, "frontend");
  if (!frontend) return frontend.takeError();
  auto cann = boundIdentity(context, "cann");
  if (!cann) return cann.takeError();
  return Object{{"target", mlir::hacc::stringifyTargetDeviceEnum(config.getTarget()).str()},
      {"compiler_source_sha256", mlir::analysis::vfmodel::classified::kClassifiedCompilerSourceIdentity},
      {"frontend", *frontend}, {"cann", *cann},
      {"common_flags", commonFlags(config, arguments)},
      {"feature_version", "whole-kernel-execution-features-v2"},
      {"candidate_generator_version", kGenerator}};
}

inline std::vector<std::string> replaceArg(llvm::ArrayRef<std::string> input,
                                         llvm::StringRef key, llvm::StringRef value) {
  std::vector<std::string> result;
  bool skip = false;
  for (const auto &s : input) {
    if (skip) { skip = false; continue; }
    auto arg = llvm::StringRef(s);
    if (arg.ltrim('-').split('=').first == key) {
      skip = !arg.contains('='); continue;
    }
    result.push_back(s);
  }
  result.push_back(("--" + key + "=" + value).str());
  return result;
}

inline void configureP0(BiShengIRCompileMainConfig &config,
                        std::vector<std::string> &args) {
  config.setEnableVFFusion(false);
  config.setVfOptimizationPolicy("off");
  config.setVfCostProfile("");
  config.setVfPlanCandidate("");
  config.setVfOptimizationScope("fusion-only");
  config.setVfClassifiedPreserveRegionBoundaries(true);
  args = replaceArg(args, "enable-vf-fusion", "false");
  config.setHIVMCArgs(replaceArg(config.getHIVMCArgs(), "enable-vf-fusion", "false"));
}

struct Artifact {
  std::string id, directory, binary, metadata, featureFile, hash, failure;
  bool success = false, featuresBound = false;
  Object features, supportRejection;
};

inline void bindFeatures(Artifact &a, llvm::StringRef contextPath) {
  const auto supportFile=a.featureFile+".support.json";
  if(llvm::sys::fs::exists(supportFile)) {
    auto proof=readObject(supportFile);
    if(!proof) {a.failure=llvm::toString(proof.takeError());return;}
    if(proof->getString("schema")!="vf-candidate-support-rejection-v1" ||
       proof->getString("requested_candidate")!=a.id ||
       proof->getBoolean("p0_fallback")!=true ||
       proof->getBoolean("fallback_completed")!=true ||
       proof->getInteger("transform_count")!=int64_t(0) ||
       proof->getString("object_sha256")!=a.hash ||
       proof->getString("compiler_source_sha256")!=
          mlir::analysis::vfmodel::classified::kClassifiedCompilerSourceIdentity) {
      a.failure="support-rejection/P0 object proof mismatch";return;
    }
    for(auto key:{"rejected_ir","common_p0_ir"}) {
      const auto *item=proof->getObject(key);
      auto path=item?item->getString("path"):std::optional<llvm::StringRef>{};
      auto hash=item?item->getString("sha256"):std::optional<llvm::StringRef>{};
      if(!path || !hash) {a.failure="support rejection lacks raw IR binding";return;}
      if(auto e=checkFileHash(*path,*hash)) {a.failure=llvm::toString(std::move(e));return;}
    }
    a.supportRejection=std::move(*proof);
  }
  if (auto f=readObject(a.featureFile)) {
    a.features=std::move(*f);
    auto irHash=a.features.getString("low_level_ir_sha256");
    auto launchHash=a.features.getString("launch_context_sha256");
    if(a.features.getString("schema")!="whole-kernel-execution-features-v2" ||
       !irHash || !launchHash || contextPath.empty())
      a.failure="feature export lacks bound low-level IR/runtime context";
    else if(auto e=checkFileHash(a.featureFile+".mlir",*irHash))
      a.failure="feature IR binding: "+llvm::toString(std::move(e));
    else if(auto e=checkFileHash(contextPath,*launchHash))
      a.failure="feature launch binding: "+llvm::toString(std::move(e));
    else if(!a.supportRejection.empty() && a.features.getInteger("transform_count")!=int64_t(0))
      a.failure="P0 replay did not export a proven zero transform count";
    else a.featuresBound=true;
  } else a.failure="feature export: "+llvm::toString(f.takeError());
}

// Compiler success is the semantic/resource legality gate. Numerical testing
// is external and is required by the profile's bound native measurements.
inline Object planRecord(const Artifact &a, const Object &context) {
  const auto *evidence=a.features.getObject("feature_evidence");
  const bool scopeVerified=evidence && model::detail::truth(*evidence,"runtime_value_scope_verified",true);
  Object p{{"id", a.id}, {"executed_binary_sha256", a.hash},
      {"executable_code_sha256", a.hash},
      {"code_fingerprint_kind", "complete-object-conservative"},
      {"semantic_gate", a.success && scopeVerified}, {"resource_gate", a.success},
      {"semantic_gate_basis", "verified compiler lowering and runtime value scope; independent numerical checks remain required"}};
  if (const auto *launch = context.getObject("launch_signature")) p["launch_signature"] = Object(*launch);
  if (a.featuresBound) {
    if (const auto *f = a.features.getObject("features")) p["features"] = Object(*f);
    if (const auto *f = a.features.getObject("feature_evidence")) p["feature_evidence"] = Object(*f);
  }
  if(!a.supportRejection.empty()) {
    p["support_rejection"]=Object(a.supportRejection);
    p["p0_fallback"]=true;
  }
  if (a.id == "P0") p["transform_count"] = int64_t(0);
  else if (auto n = a.features.getInteger("transform_count")) p["transform_count"] = *n;
  else p["transform_count"] = int64_t(-1); // Unknown is retained and not admitted.
  return p;
}

// Development plans are unselected measurements. Emit their actual identity
// and object/IR bindings for the offline collector without qualifying them.
inline int recordDevelopment(const BiShengIRCompileMainConfig &original,
                             llvm::ArrayRef<std::string> args, int returnCode) {
  if(original.getVfPlanFeatureOutput().empty()) return returnCode;
  Object context, identity;
  std::string identityFailure;
  if(auto c=readObject(original.getVfPlanLaunchContext())) {
    context=std::move(*c);
    if(auto i=validatedIdentity(context,original,args)) identity=std::move(*i);
    else identityFailure=llvm::toString(i.takeError());
  } else identityFailure=llvm::toString(c.takeError());
  Artifact a;
  a.id=!original.getEnableVFFusion() ? "P0" : original.getVfPlanCandidate();
  if(a.id=="p0") a.id="P0";
  if(a.id.empty()) a.id="legacy-vf";
  llvm::SmallString<256> object(original.getOutputFile());
  llvm::sys::path::replace_extension(object,".o");
  a.binary=object.str().str();
  a.featureFile=original.getVfPlanFeatureOutput();
  a.success=returnCode==EXIT_SUCCESS;
  if(auto h=model::detail::fileHash(a.binary)) a.hash=*h;
  else {a.success=false;a.failure=llvm::toString(h.takeError());}
  if(a.success) bindFeatures(a,original.getVfPlanLaunchContext());
  a.featuresBound = a.featuresBound && identityFailure.empty();
  Object record{{"schema","vf-plan-development-artifact-v2"},
      {"mode","explicit-unselected-development"},{"returncode",returnCode},
      {"object",a.binary},{"object_sha256",a.hash},
      {"feature_file",a.featureFile},{"feature_artifacts_bound",a.featuresBound},
      {"failure",a.failure},{"identity_failure",identityFailure},
      {"plan",planRecord(a,context)}};
  if(!a.supportRejection.empty()) record["support_rejection"]=Object(a.supportRejection);
  if(!identity.empty()) record["runtime_identity"]=std::move(identity);
  if(auto d=a.features.getObject("domain")) record["domain"]=Object(*d);
  if(auto e=writeJSON(a.featureFile+".artifact.json",std::move(record))) {
    llvm::errs()<<llvm::toString(std::move(e))<<"\n";return EXIT_FAILURE;
  }
  return returnCode;
}

using CompileContinuation = std::function<int(mlir::ModuleOp,
    BiShengIRCompileMainConfig, llvm::ArrayRef<std::string>)>;

inline int run(mlir::ModuleOp common, BiShengIRCompileMainConfig original,
               llvm::ArrayRef<std::string> arguments, CompileContinuation compile) {
  // hivmc's -o is a stem. Its externally consumed object replaces the suffix
  // with .o (the existing Triton/CANN bridge uses this same contract).
  llvm::SmallString<256> finalObject(original.getOutputFile());
  llvm::sys::path::replace_extension(finalObject,".o");
  std::string parent = original.getVfPlanOutputDir();
  if (parent.empty()) parent = original.getOutputFile() + ".vfplans";
  if (auto ec = llvm::sys::fs::create_directories(parent)) {
    llvm::errs() << "VF_PLAN_V2 cannot create artifact directory: " << ec.message() << "\n";
    return EXIT_FAILURE;
  }
  llvm::SmallString<256> unique;
  if (auto ec = llvm::sys::fs::createUniqueDirectory(artifactPath(parent,"compile-%%%%%%"), unique)) {
    llvm::errs() << "VF_PLAN_V2 cannot create unique artifact directory: " << ec.message() << "\n";
    return EXIT_FAILURE;
  }
  const std::string root = unique.str().str();
  Object context, identity;
  std::string contextPath, contextFailure;
  if (auto c = readObject(original.getVfPlanLaunchContext())) {
    context = std::move(*c);
    if (auto i = validatedIdentity(context, original, arguments)) {
      identity = std::move(*i);
      contextPath = artifactPath(root, "launch_context.json");
      if (auto e = writeJSON(contextPath, Object(context))) {
        contextFailure = llvm::toString(std::move(e)); contextPath.clear();
      }
    } else contextFailure = llvm::toString(i.takeError());
  } else contextFailure = llvm::toString(c.takeError());
  const auto initialDomain = mlir::analysis::vfplan::analyzeInitialPlanIR(common);
  if (auto e = writeText(artifactPath(root, "common.mlir"), mlir::analysis::vfplan::printModule(common))) {
    llvm::errs() << llvm::toString(std::move(e)) << "\n"; return EXIT_FAILURE;
  }
  std::vector<Artifact> artifacts;
  auto compileOne = [&](llvm::StringRef id) {
    Artifact a; a.id = id.str(); a.directory = artifactPath(root,id);
    a.binary = artifactPath(a.directory,"kernel.o");
    a.metadata = artifactPath(a.directory,"metadata.json");
    a.featureFile = artifactPath(a.directory,"features.json");
    if (auto ec = llvm::sys::fs::create_directories(a.directory)) {
      a.failure = ec.message(); return a;
    }
    auto config = original;
    std::vector<std::string> args(arguments.begin(),arguments.end());
    configureP0(config,args);
    config.setOutputFile(a.binary);
    config.setSaveTemps(a.directory);
    config.setTritonMetadataOutput(original.getTritonMetadataOutput().empty() ? "" : a.metadata);
    config.setVfPlanLaunchContext(contextPath);
    config.setVfPlanFeatureOutput(a.featureFile);
    args = replaceArg(args,"save-temps",a.directory);
    args = replaceArg(args,"triton-metadata-output",config.getTritonMetadataOutput());
    auto downstream = replaceArg(config.getHIVMCArgs(),"save-temps",a.directory);
    downstream = replaceArg(downstream,"triton-metadata-output",config.getTritonMetadataOutput());
    config.setHIVMCArgs(downstream);
    mlir::OwningOpRef<mlir::ModuleOp> clone(common.clone());
    clone->getOperation()->setAttr("hfusion.vf_plan_initial_domain",mlir::StringAttr::get(common.getContext(),initialDomain));
    if (id != "P0") clone->getOperation()->setAttr("hfusion.vf_plan_candidate",mlir::StringAttr::get(common.getContext(),id));
    if (failed(mlir::verify(*clone))) { a.failure="input clone verification failed"; return a; }
    if (compile(*clone,config,args) != EXIT_SUCCESS) { a.failure="complete candidate compilation failed"; return a; }
    auto h = model::detail::fileHash(a.binary);
    if (!h) { a.failure=llvm::toString(h.takeError()); return a; }
    a.hash=*h; a.success=true;
    bindFeatures(a,contextPath);
    return a;
  };
  // P0 is always compiled from the untouched common module, before candidates.
  artifacts.push_back(compileOne("P0"));
  Object decision = model::detail::fallback("no qualified profile");
  std::optional<model::LoadedProfile> profile;
  if (!artifacts[0].success) decision = model::detail::fallback("P0 compilation failed");
  else if (!contextFailure.empty()) decision = model::detail::fallback(contextFailure);
  else if (auto p = model::loadProfile(original.getVfCostProfile(), identity)) profile.emplace(std::move(*p));
  else decision = model::detail::fallback(llvm::toString(p.takeError()));
  Object request;
  if (profile) {
    std::vector<std::string> candidateIds;
    auto d = llvm::json::parse(initialDomain);
    auto *o = d ? d->getAsObject() : nullptr;
    auto cls = o ? o->getString("class") : std::optional<llvm::StringRef>{};
    if (cls && *cls != "memory" && *cls != "cube_vector") {
      candidateIds={"chain","pressure-split"};
      if (*cls == "reduction") candidateIds.insert(candidateIds.end(),{"reduce-pre","reduce-post","staged"});
      else if (*cls == "fanout") candidateIds.push_back("staged");
    }
    for (const auto &id:candidateIds) artifacts.push_back(compileOne(id));
    request["identity"]=Object(identity);
    if (const auto *domain=artifacts[0].features.getObject("domain")) request["domain"]=Object(*domain);
    request["p0"]=planRecord(artifacts[0],context);
    Array candidates;
    for (size_t i=1;i<artifacts.size();++i) if(artifacts[i].success) candidates.push_back(planRecord(artifacts[i],context));
    request["candidates"]=std::move(candidates);
    // Revalidate all independently bound context files after full compilation.
    if (auto i=validatedIdentity(context,original,arguments)) decision=model::select(*profile,request);
    else decision=model::detail::fallback(llvm::toString(i.takeError()));
  }
  std::string selected=decision.getString("selected")->str();
  const Artifact *winner=&artifacts[0];
  for(const auto &a:artifacts) if(a.id==selected && a.success) winner=&a;
  bool delivered=false;
  if(winner->success) {
    std::error_code ec = llvm::sys::fs::copy_file(winner->binary,finalObject);
    // Some valid AIV paths do not emit optional Triton metadata even when its
    // output option is present. Preserve the complete continuation's behavior.
    if(!ec && !original.getTritonMetadataOutput().empty() &&
       llvm::sys::fs::exists(winner->metadata))
      ec=llvm::sys::fs::copy_file(winner->metadata,original.getTritonMetadataOutput());
    if(!ec) {
      auto h=model::detail::fileHash(finalObject);
      if(h) delivered=(*h==winner->hash); else llvm::consumeError(h.takeError());
    }
    if(ec) decision["delivery_error"]=ec.message();
  }
  Array manifest;
  for(const auto &a:artifacts) {
    Object entry{{"id",a.id},{"compiled",a.success},{"object",a.binary},
        {"object_sha256",a.hash},{"feature_file",a.featureFile},
        {"feature_artifacts_bound",a.featuresBound},{"failure",a.failure}};
    if(!a.supportRejection.empty()) entry["support_rejection"]=Object(a.supportRejection);
    manifest.push_back(std::move(entry));
  }
  decision["artifact_root"]=root;
  decision["selected_object"]=winner->binary;
  decision["selected_object_sha256"]=winner->hash;
  decision["requested_output_stem"]=original.getOutputFile();
  decision["output"]=finalObject.str().str();
  decision["output_sha256"]=delivered?winner->hash:std::string{};
  decision["delivered"]=delivered;
  decision["metadata_generated"]=llvm::sys::fs::exists(winner->metadata);
  decision["artifacts"]=std::move(manifest);
  if(!identity.empty()) decision["runtime_identity"]=Object(identity);
  if(auto e=writeJSON(artifactPath(root,"request.json"),std::move(request))) {llvm::errs()<<llvm::toString(std::move(e))<<"\n";return EXIT_FAILURE;}
  if(auto e=writeJSON(artifactPath(root,"decision.json"),std::move(decision))) {llvm::errs()<<llvm::toString(std::move(e))<<"\n";return EXIT_FAILURE;}
  llvm::errs()<<"VF_PLAN_V2 selection="<<selected<<" delivered="<<delivered<<" decision="<<artifactPath(root,"decision.json")<<"\n";
  return delivered?EXIT_SUCCESS:EXIT_FAILURE;
}
} // namespace bishengir::regbase::plandispatch
#endif
