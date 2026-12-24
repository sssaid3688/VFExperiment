// Included in PlanMemory.cpp after VFScratchReuse.inc. No standalone pass/CLI.
namespace {
static bool isScratchRescueSIMDModule(ModuleOp module) {
  bool valid = true;
  unsigned entries = 0;
  module.walk([&](ModuleOp nested) {
    if (nested->hasAttr(hacc::SIMTModuleAttr::name)) valid = false;
  });
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (fn.isExternal() || hacc::utils::isHost(fn)) continue;
    if (auto mode = fn->getAttrOfType<VFModeAttr>(VFModeAttr::name))
      if (mode.getValue() != VFMode::SIMD) valid = false;
    // No AIC/CV path, including functions other than the failed caller.
    if (!fn->hasAttr("hivm.func_core_type") ||
        queryFuncCoreType(fn) != TFuncCoreType::AIV) valid = false;
    if (hivm::isVF(fn)) continue;
    ++entries;
    auto mode = fn->getAttrOfType<VFModeAttr>(VFModeAttr::name);
    if (!mode || mode.getValue() != VFMode::SIMD) valid = false;
  }
  return valid && entries != 0;
}
} // namespace

void PlanMemoryPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  // Unchanged common snapshot repair. The retry clone already contains its
  // result; never run it a second time on that clone.
  preserveUnsafeLoopStateGenerations(moduleOp);
  PlanMemoryFailure observed;
  if (succeeded(planAllFunctions(moduleOp, observed))) return;
  if (attemptState) attemptState->failure = observed;

  if (!attemptState || !attemptState->permitScratchRescue ||
      attemptState->outerAttempt != 6 || attemptState->rescueTried ||
      attemptState->unclassifiedError || !attemptState->expectedFailure ||
      !observed.sameCapacityFailure(*attemptState->expectedFailure) ||
      !isScratchRescueSIMDModule(moduleOp)) {
    signalPassFailure();
    return;
  }
  attemptState->rescueTried = true;
  // The failed attempt has not rewritten ANY alloc: all function planning
  // completes before planAllFunctions enters its address-rewrite traversal.
  OwningOpRef<ModuleOp> transaction(cast<ModuleOp>(moduleOp->clone()));
  auto failedCaller = transaction.get().lookupSymbol<func::FuncOp>(observed.function);
  if (!failedCaller || failed(verify(transaction.get()))) {
    attemptState->rescueReason = "invalid-transaction-clone";
    signalPassFailure();
    return;
  }
  unsigned merged = coalesceVFLocalScratch(transaction.get(), failedCaller,
                                           attemptState->merges);
  if (!merged || failed(verify(transaction.get()))) {
    attemptState->rescueReason = "no-proven-scratch-pair-or-invalid-rewrite";
    signalPassFailure();
    return;
  }
  // This method builds NEW CV pairs, VF inplace analysis, per-function liveness,
  // buffer offsets, and cross-function ID offsets. No old SSA analysis survives.
  PlanMemoryFailure retryFailure;
  if (failed(planAllFunctions(transaction.get(), retryFailure)) ||
      failed(verify(transaction.get()))) {
    attemptState->rescueReason = "transaction-replan-or-verifier-failed";
    signalPassFailure();
    return;
  }
  moduleOp->setAttrs(transaction.get()->getAttrDictionary());
  moduleOp.getBodyRegion().takeBody(transaction.get().getBodyRegion());
  attemptState->rescueCommitted = true;
  attemptState->rescueReason = "local-ub-plan-committed-external-compile-pending";
}
