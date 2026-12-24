// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Value-only, per-compilation admission data. No process-global retry policy.
#ifndef BISHENGIR_HIVM_PLAN_MEMORY_ATTEMPT_H
#define BISHENGIR_HIVM_PLAN_MEMORY_ATTEMPT_H

#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include <cstdint>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace mlir::hivm {
struct CapacityRequirement {
  AddressSpace space;
  uint64_t requiredBits;
  uint64_t availableBits;
  bool operator==(const CapacityRequirement &rhs) const {
    return space == rhs.space && requiredBits == rhs.requiredBits &&
           availableBits == rhs.availableBits;
  }
};

enum class PlanFailureKind { Capacity, InvalidTarget, Other };
struct PlanMemoryFailure {
  PlanFailureKind kind = PlanFailureKind::Other;
  MemPlanMode mode = MemPlanMode::LOCAL_MEM_PLAN;
  std::string function;
  bool pureAIVSIMD = false;
  std::vector<std::vector<CapacityRequirement>> attempts;

  // An exact, positively identified capacity failure, not absence of another
  // error. Each of the 20 deterministic seeds must report UB capacity only.
  bool admitsLocalUBRescue() const {
    if (kind != PlanFailureKind::Capacity ||
        mode != MemPlanMode::LOCAL_MEM_PLAN || !pureAIVSIMD ||
        function.empty() || attempts.size() != 20)
      return false;
    for (const auto &attempt : attempts)
      if (attempt.size() != 1 || attempt[0].space != AddressSpace::UB ||
          !attempt[0].availableBits ||
          attempt[0].requiredBits <= attempt[0].availableBits)
        return false;
    return true;
  }

  bool sameCapacityFailure(const PlanMemoryFailure &rhs) const {
    return admitsLocalUBRescue() && rhs.admitsLocalUBRescue() &&
           function == rhs.function && attempts == rhs.attempts;
  }
};

struct ScratchMergeReceipt {
  std::string caller, originalCallee, mergedCallee;
  unsigned keptArgument, erasedArgument, lastRead, firstWrite;
  uint64_t bytes, alignment;
};

struct PlanMemoryAttempt {
  unsigned outerAttempt = 0;
  bool permitScratchRescue = false;
  bool unclassifiedError = false;
  bool rescueTried = false;
  bool rescueCommitted = false;
  std::optional<PlanMemoryFailure> failure;
  std::optional<PlanMemoryFailure> expectedFailure;
  std::vector<ScratchMergeReceipt> merges;
  std::vector<std::string> diagnostics;
  std::string rescueReason;
  std::mutex diagnosticMutex;
  std::map<std::thread::id, unsigned> typedCapacityEmissions;

  bool isEmittingTypedCapacity() {
    std::lock_guard<std::mutex> lock(diagnosticMutex);
    auto it = typedCapacityEmissions.find(std::this_thread::get_id());
    return it != typedCapacityEmissions.end() && it->second;
  }

  bool admitsSixthAttempt() const {
    return outerAttempt == 5 && !permitScratchRescue &&
           !unclassifiedError && failure && failure->admitsLocalUBRescue();
  }
};

// Restrict classification to the synchronous, typed capacity emitter. An
// unrelated error (including one from another thread) never inherits this tag.
// The map belongs to this one attempt; there is no static/TLS/global state.
struct TypedCapacityDiagnosticScope {
  PlanMemoryAttempt *attempt;
  explicit TypedCapacityDiagnosticScope(PlanMemoryAttempt *state)
      : attempt(state) {
    if (!attempt) return;
    std::lock_guard<std::mutex> lock(attempt->diagnosticMutex);
    ++attempt->typedCapacityEmissions[std::this_thread::get_id()];
  }
  ~TypedCapacityDiagnosticScope() {
    if (!attempt) return;
    std::lock_guard<std::mutex> lock(attempt->diagnosticMutex);
    auto it = attempt->typedCapacityEmissions.find(std::this_thread::get_id());
    if (!--it->second) attempt->typedCapacityEmissions.erase(it);
  }
};

std::unique_ptr<Pass> createPlanMemoryRegBasePassForAttempt(
    const ::mlir::PlanMemoryRegBaseOptions &options,
    std::shared_ptr<PlanMemoryAttempt> attempt);
} // namespace mlir::hivm
#endif
