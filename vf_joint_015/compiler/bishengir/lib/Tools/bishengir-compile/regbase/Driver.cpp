//===- Driver.cpp - RegBase compile driver ----------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Tools/bishengir-compile/regbase/Driver.h"

#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Tools/Utils/Utils.h"
#include "bishengir/Tools/bishengir-compile/regbase/PassPipeline.h"
#include "bishengir/Tools/bishengir-compile/regbase/Utility.h"
#include "bishengir/Tools/bishengir-compile/regbase/MeasuredPlanDispatch.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>

using namespace mlir;
using namespace llvm;

namespace bishengir {
namespace regbase {
namespace {

bool shouldUseDirectRegBasePipeline(const BiShengIRCompileMainConfig &config) {
  if (config.getPureSimt())
    return false;
#if defined(BISHENGIR_ENABLE_TRITON_COMPILE) && BISHENGIR_ENABLE_TRITON_COMPILE
  if (config.getEnableSimdSimtMixCompile() || config.getEnableTritonIRCompile())
    return false;
#endif
  return true;
}

int runExternalRegBaseCompile(ArrayRef<std::string> originalCLArgs) {
  SmallVector<StringRef> arguments;
  arguments.push_back(""); // placeholder, replaced by execute with full path
  for (const auto &arg : originalCLArgs)
    arguments.push_back(arg);

  if (failed(bishengir::execute("bishengir-compile-a5",
                                bishengir::getBiShengInstallPath(), arguments)))
    return EXIT_FAILURE;
  return EXIT_SUCCESS;
}

int runCoreContinuation(ModuleOp module, BiShengIRCompileMainConfig config,
                            ArrayRef<std::string> args) {
  if (failed(inferLayoutOptimization(module, config))) {
    llvm::errs() << "[ERROR] Failed to infer layout optimization\n";
    return EXIT_FAILURE;
  }
  if (config.getEnableTritonKernelCompile() && failed(inferMixedCV(module, config))) {
    llvm::errs() << "[ERROR] Failed to infer mix mode\n";
    return EXIT_FAILURE;
  }
  config.setClArgs(filterRegBaseForwardedHIVMCOptions(args));
  if (failed(runRegBasePipeline(module, config))) {
    if (!module->hasAttr(supportguard::kVerified))
      llvm::errs() << "[ERROR] Failed to run BiShengIR regbase pipeline\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

int runCompleteContinuation(ModuleOp module, BiShengIRCompileMainConfig config,
                            ArrayRef<std::string> args) {
  auto candidate = module->getAttrOfType<StringAttr>("hfusion.vf_plan_candidate");
  if (!candidate) return runCoreContinuation(module, config, args);
  if (!supportguard::candidateName(candidate.getValue()) ||
      supportguard::hasReservedState(module))
    return EXIT_FAILURE;
  const std::string prefix = config.getVfPlanFeatureOutput().empty()
      ? config.getOutputFile() : config.getVfPlanFeatureOutput();
  for (auto suffix : {".support.json", ".rejected.mlir", ".p0-common.mlir"}) {
    if (llvm::sys::fs::exists(prefix+suffix)) {
      llvm::errs()<<"[ERROR] Existing candidate support evidence; fresh outputs required\n";
      return EXIT_FAILURE;
    }
  }
  // The snapshot predates inferLayoutOptimization/inferMixedCV and every VF pass.
  OwningOpRef<ModuleOp> common(module.clone());
  const auto result = runCoreContinuation(module, config, args);
  if (result == EXIT_SUCCESS) return result;
  auto rejected = supportguard::rejection(module, candidate.getValue());
  if (!rejected || !module->hasAttrOfType<UnitAttr>(supportguard::kVerified))
    return result; // Ordinary compiler failure is never candidate unavailability.
  const std::string rejectedPath = prefix + ".rejected.mlir";
  auto rejectedHash = plandispatch::model::detail::fileHash(rejectedPath);
  if (!rejectedHash) { llvm::consumeError(rejectedHash.takeError()); return EXIT_FAILURE; }
  common->getOperation()->removeAttr("hfusion.vf_plan_candidate");
  common->getOperation()->removeAttr("hfusion.vf_plan_development_only");
  common->getOperation()->setAttr("hfusion.vf_plan_contractions",
      IntegerAttr::get(mlir::IntegerType::get(module.getContext(),64),0));
  const std::string commonPath = prefix + ".p0-common.mlir";
  if (!supportguard::saveModule(*common, commonPath)) return EXIT_FAILURE;
  auto commonHash = plandispatch::model::detail::fileHash(commonPath);
  if (!commonHash) { llvm::consumeError(commonHash.takeError()); return EXIT_FAILURE; }
  auto p0Config = config;
  std::vector<std::string> p0Args(args.begin(),args.end());
  plandispatch::configureP0(p0Config,p0Args);
  const int p0Result = runCoreContinuation(*common,p0Config,p0Args);
  SmallString<256> object(config.getOutputFile());
  llvm::sys::path::replace_extension(object,".o");
  std::string objectHash;
  if (p0Result == EXIT_SUCCESS) {
    auto h=plandispatch::model::detail::fileHash(object);
    if(!h) {llvm::consumeError(h.takeError());return EXIT_FAILURE;}
    objectHash=*h;
  }
  plandispatch::Object proof{{"schema","vf-candidate-support-rejection-v1"},
      {"requested_candidate",candidate.getValue().str()}, {"support_rejection",supportguard::asJSON(rejected)},
      {"compiler_source_sha256",mlir::analysis::vfmodel::classified::kClassifiedCompilerSourceIdentity},
      {"rejected_ir",plandispatch::Object{{"path",rejectedPath},{"sha256",*rejectedHash}}},
      {"common_p0_ir",plandispatch::Object{{"path",commonPath},{"sha256",*commonHash}}},
      {"p0_fallback",true},{"fallback_completed",p0Result==EXIT_SUCCESS},
      {"transform_count",int64_t(0)},{"object",object.str().str()},{"object_sha256",objectHash}};
  if(auto e=plandispatch::writeJSON(prefix+".support.json",std::move(proof))) {
    llvm::errs()<<llvm::toString(std::move(e))<<"\n";return EXIT_FAILURE;
  }
  llvm::errs()<<"VF_PLAN_SUPPORT_REJECTED candidate="<<candidate.getValue()
              <<" complete_p0="<<(p0Result==EXIT_SUCCESS)<<"\n";
  return p0Result;
}

} // namespace

int runRegBaseCompile(ModuleOp module, BiShengIRCompileMainConfig config,
                      ArrayRef<std::string> originalCLArgs) {
  // if (!shouldUseDirectRegBasePipeline(config))
  //   return runExternalRegBaseCompile(originalCLArgs);

  // Plan selection starts before every VF-dependent pipeline branch.  The
  // baseline is the COMPLETE disabled-VF pipeline, not an analyzer returning
  // an empty set of contractions.  No candidate may change the public tiling.
  std::vector<std::string> effectiveCLArgs(originalCLArgs.begin(),
                                           originalCLArgs.end());
  if (supportguard::hasReservedState(module)) {
    llvm::errs()<<"[ERROR] Input contains reserved support-rejection state\n";
    return EXIT_FAILURE;
  }
  const BiShengIRCompileMainConfig originalConfig = config;
  const std::string initialDomain = config.getVfPlanFeatureOutput().empty()
      ? std::string{} : mlir::analysis::vfplan::analyzeInitialPlanIR(module);
  if (config.getVfOptimizationPolicy() == "classified-v2") {
    const bool enabled = config.getEnableVFFusion();
    const std::string candidate = config.getVfPlanCandidate();
    const bool known = candidate.empty() || candidate == "p0" ||
        candidate == "chain" || candidate == "pressure-split" ||
        candidate == "reduce-pre" || candidate == "reduce-post" ||
        candidate == "staged";
    if (!known) {
      llvm::errs() << "[ERROR] Unknown classified-v2 candidate\n";
      return EXIT_FAILURE;
    }
    if (enabled && candidate.empty())
      return plandispatch::run(module, config, originalCLArgs,
                              runCompleteContinuation);
    const bool transform = enabled && !candidate.empty() && candidate != "p0";
    if (transform) {
      module->setAttr("hfusion.vf_plan_candidate",
                      StringAttr::get(module.getContext(), candidate));
      module->setAttr("hfusion.vf_plan_development_only",
                      UnitAttr::get(module.getContext()));
    }
    llvm::errs() << "VF_PLAN_V2 selection=" << (transform ? candidate : "p0")
                 << " reason=" << (!enabled ? "vf-disabled" :
                     candidate.empty() ? "no-qualified-profile" : "explicit-development-candidate")
                 << " legacy_vf_pipeline=false\n";
    plandispatch::configureP0(config, effectiveCLArgs);
  } else if (!config.getVfPlanCandidate().empty()) {
    llvm::errs() << "[ERROR] vf-plan-candidate requires classified-v2 policy\n";
    return EXIT_FAILURE;
  }

  if (!config.getVfPlanFeatureOutput().empty())
    module->setAttr("hfusion.vf_plan_initial_domain", StringAttr::get(
        module.getContext(), initialDomain));
  const int result = runCompleteContinuation(module, config, effectiveCLArgs);
  return plandispatch::recordDevelopment(originalConfig, originalCLArgs, result);
}

} // namespace regbase
} // namespace bishengir
