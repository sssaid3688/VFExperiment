//===- VFFusionPass.cpp --------- VF Fusion Pass --------------------------===//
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

#include "bishengir/Dialect/Analysis/VFFusion/Passes.h"
#include "bishengir/Dialect/Analysis/VFFusion/ClassifiedBuildIdentity.h"
#include "bishengir/Dialect/Analysis/VFFusion/IncrementalMLIRFeatures.h"
#include "bishengir/Dialect/Analysis/VFFusion/Transforms/Transforms.h"
#include "bishengir/Dialect/Analysis/VFFusion/VFStackInfo.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <string>

#define DEBUG_TYPE "vf-fusion"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::analysis {
#define GEN_PASS_DEF_VFFUSION
#include "bishengir/Dialect/Analysis/VFFusion/Passes.h.inc"
} // namespace mlir::analysis

using namespace mlir;
using namespace mlir::impl;

namespace mlir {
namespace analysis {
class VFFusionPass : public impl::VFFusionBase<VFFusionPass> {
  template <typename FusionKind>
  LogicalResult tryToFuse(Operation *op, OpBuilder &builder) const;

  VFFusionKindOption getFusionOption() const;

public:
  explicit VFFusionPass(const mlir::VFFusionOptions &options)
      : impl::VFFusionBase<VFFusionPass>(options) {}
  void runOnOperation() override;
  LogicalResult preProcess();

private:
  int64_t ubBudgetBytes_ = 0;
  int64_t ubAlignBytes_ = 0;
  std::shared_ptr<const vfmodel::IncrementalSession> incrementalSession_;
};

LogicalResult VFFusionPass::preProcess() {
  ModuleOp moduleOp = getOperation();
  RewritePatternSet patterns(&getContext());
  populateEmptifyReduceInitPatterns(patterns);
  if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
    return moduleOp.emitError("fail to preprocess");
  }
  return success();
}

VFFusionKindOption VFFusionPass::getFusionOption() const {
  // Region formation happens before outlining. Until a measured region plan
  // is admitted, and for the remaining operations, preserve the original
  // UB-aware partitioner exactly. Do not inherit the v2 cost/ownership changes.
  FusionMode effectiveMode = fusionMode;
  if (effectiveMode == FusionMode::UBAwareMaxParallelV3Classified)
    effectiveMode = FusionMode::UBAwareMaxParallel;
  return VFFusionKindOption(enableOutlineCF, enableOutlineMemref,
                            enableOutlineArith, enableOutlineCube,
                            ubBudgetBytes_, ubAlignBytes_, enableRA, enableAR,
                            maxVFParams, enableVFStackLimit, effectiveMode,
                            decisionDiagnostics, incrementalSession_, structuralBoundaryRanking);
}

template <typename FusionKind>
LogicalResult VFFusionPass::tryToFuse(Operation *op, OpBuilder &builder) const {
  for (auto &region : op->getRegions()) {
    // if disabled, need to traverse the all operations inside operation's
    // regions.
    if (!enableOutlineCF) {
      for (auto &block : region.getBlocks()) {
        for (Operation &opBlock : block.getOperations()) {
          if (!opBlock.hasTrait<RegionBranchOpInterface::Trait>())
            continue;
          if (failed(tryToFuse<FusionKind>(&opBlock, builder)))
            return failure();
        }
      }
    }

    // only consider the outter most operations.
    for (auto &block : region.getBlocks()) {
      std::unique_ptr<FusionKindBase> fuser =
          std::make_unique<FusionKind>(getFusionOption());
      if (failed(fuser->fuse(block, builder)))
        return failure();
    }
  }
  return success();
}

static bool isCVCases(ModuleOp moduleOp) {
  auto result = moduleOp.walk([](Operation *op) {
    if (auto funcOp = dyn_cast<func::FuncOp>(op)) {
      if (funcOp->hasAttr(hivm::TPartOfMixAttr::name))
        return WalkResult::interrupt();
    }
    if (isa<scope::ScopeOp>(op)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  return result.wasInterrupted();
}

// Restrict scalar ownership repair to pure, straight-line tensor computation.
// In particular, do not turn a memref load or host/control scalar into a VF
// tensor parameter, and do not move an extraction across mutable alias writes.
static bool isPureTensorOutlinedFunction(func::FuncOp function) {
  if (!function || !function.isPrivate() || function.isExternal() ||
      !llvm::hasSingleElement(function.getBody()))
    return false;
  for (Operation &op : function.getBody().front()) {
    if (isa<func::ReturnOp, arith::ConstantOp, tensor::EmptyOp>(op))
      continue;
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp || !linalgOp.hasPureTensorSemantics())
      return false;
    bool pureBody = true;
    linalgOp.getBlock()->walk([&](Operation *inner) {
      if (!isMemoryEffectFree(inner))
        pureBody = false;
    });
    if (!pureBody)
      return false;
  }
  return true;
}

static void retainTensorScalarInputs(
    ModuleOp moduleOp, const DenseSet<Operation *> &originalFunctions,
    bool enableStackLimit) {
  DenseMap<Operation *, SmallVector<func::CallOp>> calls;
  moduleOp.walk([&](func::CallOp call) {
    auto callee = moduleOp.lookupSymbol<func::FuncOp>(call.getCallee());
    if (callee && !originalFunctions.contains(callee.getOperation()))
      calls[callee.getOperation()].push_back(call);
  });
  // Snapshot every eligibility decision before changing any function body.
  // In X -> Y -> Z, repairing Y inserts an extract and must not change whether
  // Y qualified as Z's pure source in the original IR. Module order also avoids
  // pointer-hash-dependent rewrite ordering.
  struct ScalarOwnershipRewrite {
    func::FuncOp callee;
    func::CallOp call;
    tensor::ExtractOp extract;
    RankedTensorType tensorType;
    unsigned argumentIndex;
  };
  SmallVector<ScalarOwnershipRewrite> rewrites;
  SmallVector<func::FuncOp> orderedCallees;
  moduleOp.walk([&](func::FuncOp function) {
    if (calls.count(function.getOperation()))
      orderedCallees.push_back(function);
  });
  DominanceInfo dominance(moduleOp);
  for (func::FuncOp callee : orderedCallees) {
    const auto &users = calls.find(callee.getOperation())->second;
    if (users.size() != 1 || !isPureTensorOutlinedFunction(callee))
      continue;
    func::CallOp call = users.front();
    int64_t plannedExtraSlots = 0;
    for (unsigned i = 0; i < call.getNumOperands(); ++i) {
      auto extract = call.getOperand(i).getDefiningOp<tensor::ExtractOp>();
      if (!extract || !extract->getResult(0).getType().isF32() ||
          !extract->getResult(0).hasOneUse() ||
          !dominance.dominates(extract.getOperation(), call.getOperation()))
        continue;
      auto tensorType = dyn_cast<RankedTensorType>(extract.getTensor().getType());
      if (!tensorType || !tensorType.hasStaticShape() ||
          tensorType.getNumElements() != 1 || tensorType.getRank() > 1 ||
          !tensorType.getElementType().isF32())
        continue;
      bool zeroIndices = true;
      for (Value index : extract.getIndices()) {
        auto constant = index.getDefiningOp<arith::ConstantOp>();
        auto value = constant ? dyn_cast<IntegerAttr>(constant.getValue())
                              : IntegerAttr();
        if (!value || value.getInt() != 0)
          zeroIndices = false;
      }
      if (!zeroIndices)
        continue;
      // Only an immutable tensor result from another newly outlined pure
      // function is eligible. Raw to_tensor/memref aliases are not admitted.
      auto sourceCall = extract.getTensor().getDefiningOp<func::CallOp>();
      auto source = sourceCall ? moduleOp.lookupSymbol<func::FuncOp>(
                                     sourceCall.getCallee()) : func::FuncOp();
      if (!source || originalFunctions.contains(source.getOperation()) ||
          !isPureTensorOutlinedFunction(source))
        continue;
      // The returned value must be newly computed into a local empty tensor,
      // not a forwarded argument or an alias view of caller memory. In tensor
      // semantics this result is an immutable value; bufferization must retain
      // it across the consumer, including when unrelated caller memory changes.
      auto sourceResult = dyn_cast<OpResult>(extract.getTensor());
      auto sourceReturn = dyn_cast<func::ReturnOp>(
          source.getBody().front().getTerminator());
      if (!sourceResult || !sourceReturn ||
          sourceResult.getResultNumber() >= sourceReturn.getNumOperands())
        continue;
      auto returnedResult = dyn_cast<OpResult>(
          sourceReturn.getOperand(sourceResult.getResultNumber()));
      auto returnedLinalg = returnedResult
                                ? dyn_cast<linalg::LinalgOp>(
                                      returnedResult.getOwner())
                                : linalg::LinalgOp();
      if (!returnedLinalg || !returnedLinalg.hasPureTensorSemantics())
        continue;
      auto dps = cast<DestinationStyleOpInterface>(
          returnedLinalg.getOperation());
      OpOperand *init = dps.getTiedOpOperand(returnedResult);
      Value initValue = init ? init->get() : Value();
      auto empty = initValue ? initValue.getDefiningOp<tensor::EmptyOp>()
                             : tensor::EmptyOp();
      bool freshDestination =
          empty && empty->getParentOp() == source.getOperation();
      // Outlining may capture the caller's empty as a formal parameter.
      // Follow only this exact call/argument binding, never an arbitrary
      // forwarded tensor, cast, alias view or initialized destination.
      auto initArgument = dyn_cast_if_present<BlockArgument>(initValue);
      if (!freshDestination && initArgument &&
          initArgument.getOwner() == &source.getBody().front() &&
          initArgument.getArgNumber() < sourceCall.getNumOperands()) {
        Value actualInit = sourceCall.getOperand(initArgument.getArgNumber());
        auto actualEmpty = actualInit.getDefiningOp<tensor::EmptyOp>();
        freshDestination =
            actualEmpty &&
            dominance.dominates(actualEmpty.getOperation(),
                                sourceCall.getOperation());
      }
      if (!freshDestination)
        continue;
      BlockArgument argument = callee.getArgument(i);
      bool inputOnly = !argument.use_empty();
      for (OpOperand &use : argument.getUses()) {
        auto owner = dyn_cast<linalg::LinalgOp>(use.getOwner());
        if (!owner || !owner.hasPureTensorSemantics() ||
            !llvm::is_contained(owner.getDpsInputs(), argument))
          inputOnly = false;
      }
      if (!inputOnly)
        continue;
      // The existing parameter-register estimate charges both f32 and
      // tensor<...xf32> two slots, so its count does not increase. Retain the
      // optional stack gate as well: the new extract and index introduce at
      // most two scalar slots plus four index slots in its conservative model.
      VFStackInfoBuilder stackInfo(enableStackLimit);
      if (stackInfo.isEnabled()) {
        SmallVector<Operation *> body;
        for (Operation &op : callee.getBody().front())
          if (!isa<func::ReturnOp>(op))
            body.push_back(&op);
        int64_t addedSlots = 2 + (tensorType.getRank() == 1 ? 4 : 0);
        if (stackInfo.compute(body).totalSlots() + plannedExtraSlots +
                addedSlots > stackInfo.getSlotLimit())
          continue;
        plannedExtraSlots += addedSlots;
      }
      rewrites.push_back({callee, call, extract, tensorType, i});
    }
  }
  // No purity or source-ownership predicate is reevaluated after mutation.
  // Each planned extract has one use and each private callee one direct call;
  // result types and source tensor values are unchanged by another rewrite.
  for (const ScalarOwnershipRewrite &rewrite : rewrites) {
    auto callee = rewrite.callee;
    auto call = rewrite.call;
    auto extract = rewrite.extract;
    auto tensorType = rewrite.tensorType;
    unsigned i = rewrite.argumentIndex;
    BlockArgument argument = callee.getArgument(i);
    OpBuilder builder(callee.getContext());
    builder.setInsertionPointToStart(&callee.getBody().front());
    SmallVector<Value> indices;
    if (tensorType.getRank() == 1)
      indices.push_back(builder.create<arith::ConstantIndexOp>(
          extract.getLoc(), 0));
    argument.setType(tensorType);
    auto inner = builder.create<tensor::ExtractOp>(
        extract.getLoc(), argument, indices);
    argument.replaceAllUsesExcept(inner.getResult(), inner.getOperation());
    SmallVector<Type> inputs(callee.getFunctionType().getInputs());
    inputs[i] = tensorType;
    callee.setFunctionType(builder.getFunctionType(
        inputs, callee.getFunctionType().getResults()));
    callee.setArgAttr(i, "hfusion.vf_vector_owned_scalar",
                      builder.getUnitAttr());
    call->setOperand(i, extract.getTensor());
    if (extract->use_empty())
      extract.erase();
  }
}

void VFFusionPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  RewritePatternSet patterns(&getContext());
  OpBuilder builder(moduleOp.getContext());
  OpBuilder::InsertionGuard insGuard(builder);
  if (fusionMode == FusionMode::UBAwareMaxParallelV3Classified) {
    moduleOp->setAttr("hfusion.vf_classified", builder.getUnitAttr());
    moduleOp->setAttr("hfusion.vf_cost_profile",
                      builder.getStringAttr(classifiedCostProfile.getValue()));
    moduleOp->setAttr("hfusion.vf_cost_binding", builder.getStringAttr(
        vfmodel::classified::kClassifiedCompilerSourceIdentity));
    if (auto device = hacc::utils::getTargetDevice(moduleOp))
      moduleOp->setAttr("hfusion.vf_cost_target", builder.getStringAttr(
          hacc::stringifyTargetDeviceEnum(*device)));
    moduleOp->setAttr("hfusion.vf_classified_diagnostics",
                      builder.getBoolAttr(decisionDiagnostics));
    moduleOp->setAttr("hfusion.vf_classified_restricted_caps",
                      builder.getBoolAttr(classifiedRestrictedCaps));
    // The early region pass must obey the same mixed Cube/Vector exclusions
    // as outlining, which runs later in the pipeline.
    moduleOp->setAttr("hfusion.vf_classified_skip",
                      builder.getBoolAttr(isCVCases(moduleOp)));
    moduleOp->setAttr("hfusion.vf_classified_phase",
                      builder.getStringAttr(prepareClassifiedOnly ? "select" : "lower"));
    // Diagnostic-only IR attributes must never admit an unmeasured production
    // region through the compiler pipeline. Direct pass tests use opt fixtures.
    moduleOp->removeAttr("hfusion.vf_classified_test_only");
    moduleOp->removeAttr("hfusion.vf_classified_region_only");
    if (classifiedRegionOnly)
      moduleOp->setAttr("hfusion.vf_classified_region_only", builder.getUnitAttr());
    if (prepareClassifiedOnly)
      return;
  } else if (prepareClassifiedOnly || classifiedRegionOnly || !classifiedCostProfile.getValue().empty()) {
    moduleOp.emitError("classified options require classified mode");
    signalPassFailure();
    return;
  }
  DenseSet<Operation *> originalFunctions;
  if (fusionMode == FusionMode::UBAwareMaxParallelV2)
    moduleOp.walk([&](func::FuncOp function) {
      originalFunctions.insert(function.getOperation());
    });

  if (enableOutlineCF)
    llvm::report_fatal_error("unsupported at the moment");

  // for CV cases, temporarily bypass vffusion
  if (isCVCases(moduleOp))
    return;

  if (failed(preProcess())) {
    signalPassFailure();
    return;
  }

  ubBudgetBytes_ = 0;
  ubAlignBytes_ = 0;
  if (fusionMode == FusionMode::UBAwareOp ||
      fusionMode == FusionMode::UBAwareMaxParallel ||
      fusionMode == FusionMode::UBAwareMaxParallelV2Reduction ||
      fusionMode == FusionMode::UBAwareMaxParallelV2 ||
      fusionMode == FusionMode::UBAwareMaxParallelV3Classified) {
    // UB-aware mode requires outlining memref operands so that
    // materialize_in_destination stores are included in VF groups.
    // Without this, intermediate buffers persist in caller UB across VF
    // boundaries, causing false UB overflow in PlanMemory.
    enableOutlineMemref = true;

    if (auto spec = hacc::utils::getNPUTargetSpec(moduleOp)) {
      auto ubEntry = spec->getSpecForIdentifierEnum(hacc::DeviceSpec::UB_SIZE);
      ubBudgetBytes_ = cast<IntegerAttr>(ubEntry.getValue()).getInt() / 8;
      LDBG("UB budget from target spec: " << ubBudgetBytes_ << " bytes");

      auto alignEntry =
          spec->getSpecForIdentifierEnum(hacc::DeviceSpec::UB_ALIGN_SIZE);
      ubAlignBytes_ = cast<IntegerAttr>(alignEntry.getValue()).getInt() / 8;
      LDBG("UB align from target spec: " << ubAlignBytes_ << " bytes");
    }
  }

  // clone multi-use extract_slice to ensure each can be independently fused
  // into its uses.
  SmallVector<tensor::ExtractSliceOp> sliceOps;
  moduleOp.walk([&](tensor::ExtractSliceOp sliceOp) {
    if (sliceOp->use_empty() || sliceOp->hasOneUse())
      return;

    sliceOps.push_back(sliceOp);
  });

  for (tensor::ExtractSliceOp sliceOp : sliceOps) {
    // collect all uses
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : sliceOp->getUses()) {
      uses.push_back(&use);
    }

    // keep first use, clone others
    builder.setInsertionPointAfter(sliceOp);
    for (size_t i = 1; i < uses.size(); ++i) {
      Operation *clonedOp = builder.clone(*sliceOp);
      uses[i]->set(clonedOp->getResult(0));
    }
  }

  // Opt-in feature extraction is observational and cannot enable a merge.
  incrementalSession_.reset();
  if (fusionMode == FusionMode::UBAwareMaxParallelV2Reduction ||
      fusionMode == FusionMode::UBAwareMaxParallelV2) {
    std::string target;
    if (auto device = hacc::utils::getTargetDevice(moduleOp))
      target = hacc::stringifyTargetDeviceEnum(*device);
    incrementalSession_ = vfmodel::loadIncrementalSession(moduleOp, target);
  }

  auto walkResult = moduleOp.walk([&](func::FuncOp funcOp) -> WalkResult {
    // Cube/MixCV function requires special fusion strategy (refer to
    // SplitMixKernel).
    // Currectly, only support VFFusion for AIV kernel.
    if (!enableOutlineCube && isCubeFunc(funcOp)) {
      return WalkResult::advance();
    }

    switch (fusionMode) {
    case FusionMode::AllOp:
      return WalkResult(
          this->tryToFuse<AllOpKind>(funcOp.getOperation(), builder));
    case FusionMode::MaxParallel:
      return WalkResult(
          this->tryToFuse<MaxParallelKind>(funcOp.getOperation(), builder));
    case FusionMode::UBAwareOp:
      return WalkResult(
          this->tryToFuse<UBAwareOpKind>(funcOp.getOperation(), builder));
    case FusionMode::UBAwareMaxParallelV2Reduction:
    case FusionMode::UBAwareMaxParallelV2:
    case FusionMode::UBAwareMaxParallelV3Classified:
    case FusionMode::UBAwareMaxParallel:
      return WalkResult(
          this->tryToFuse<UBAwareMaxParallelKind>(funcOp.getOperation(), builder));
    }
    return WalkResult::interrupt();
  });
  if (walkResult.wasInterrupted())
    signalPassFailure();
  else if (fusionMode == FusionMode::UBAwareMaxParallelV2)
    retainTensorScalarInputs(moduleOp, originalFunctions, enableVFStackLimit);
}

std::unique_ptr<Pass> createVFFusionPass(const VFFusionOptions &option) {
  return std::make_unique<VFFusionPass>(option);
}

} // namespace analysis
} // namespace mlir
