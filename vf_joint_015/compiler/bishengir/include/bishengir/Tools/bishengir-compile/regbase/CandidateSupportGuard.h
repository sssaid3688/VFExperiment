// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef BISHENGIR_CANDIDATE_SUPPORT_GUARD_H
#define BISHENGIR_CANDIDATE_SUPPORT_GUARD_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

namespace bishengir::regbase::supportguard {
inline constexpr const char *kRejected = "hfusion.vf_plan_support_rejected";
inline constexpr const char *kVerified = "hfusion.vf_plan_support_rejection_verified";
inline bool candidateName(llvm::StringRef s) {
  return s == "chain" || s == "pressure-split" || s == "reduce-pre" ||
         s == "reduce-post" || s == "staged";
}
inline mlir::DictionaryAttr validateRejection(mlir::DictionaryAttr d,
                                               llvm::StringRef expected) {
  if (!d || d.size() != 7 || !candidateName(expected)) return {};
  auto candidate = d.getAs<mlir::StringAttr>("candidate");
  auto reason = d.getAs<mlir::StringAttr>("reason");
  auto stage = d.getAs<mlir::StringAttr>("source_stage");
  auto bits = d.getAs<mlir::IntegerAttr>("element_bits");
  auto lanes = d.getAs<mlir::IntegerAttr>("vector_lanes");
  auto extent = d.getAs<mlir::IntegerAttr>("extent");
  auto attempted = d.getAs<mlir::IntegerAttr>("attempted_transform_count");
  if (!candidate || candidate.getValue() != expected || !reason ||
      reason.getValue() != "unverified-fp32-prereduction-tail" || !stage ||
      (stage.getValue() != "prevector-scalar-fusion" &&
       stage.getValue() != "prevector-av2-group")) return {};
  for (auto n : {bits, lanes, extent, attempted})
    if (!n || !n.getType().isInteger(64)) return {};
  if (bits.getInt() != 32 || lanes.getInt() != 64 || extent.getInt() <= 0 ||
      extent.getInt() % 64 == 0 || attempted.getInt() < 0) return {};
  return d;
}

inline mlir::DictionaryAttr rejection(mlir::ModuleOp module,
                                      llvm::StringRef expected) {
  return validateRejection(
      module->getAttrOfType<mlir::DictionaryAttr>(kRejected), expected);
}
inline bool hasReservedState(mlir::ModuleOp module) {
  bool found = false;
  module.walk([&](mlir::Operation *op) {
    found |= op->hasAttr(kRejected) || op->hasAttr(kVerified);
  });
  return found;
}
// Called only after the pass manager has joined its nested function passes.
// Each function owns its rejection attribute. No function pass writes/reads
// a sibling's marker or mutates the parent module. The walk order is the IR
// order, not worker completion order; every marker must pass the strict schema.
inline mlir::DictionaryAttr collectFunctionRejections(mlir::ModuleOp module,
                                                      llvm::StringRef expected) {
  mlir::DictionaryAttr first;
  bool invalid = false;
  module.walk([&](mlir::Operation *op) {
    if (op->hasAttr(kVerified)) invalid = true;
    if (!op->hasAttr(kRejected)) return;
    auto typed = validateRejection(
        op->getAttrOfType<mlir::DictionaryAttr>(kRejected), expected);
    if (!mlir::isa<mlir::func::FuncOp>(op) || !typed) {
      invalid = true;
      return;
    }
    if (!first) first = typed;
  });
  return invalid ? mlir::DictionaryAttr{} : first;
}
inline llvm::json::Object asJSON(mlir::DictionaryAttr d) {
  llvm::json::Object o;
  for (const auto &a : d) {
    if (auto s = mlir::dyn_cast<mlir::StringAttr>(a.getValue()))
      o[a.getName().getValue()] = s.getValue().str();
    else if (auto n = mlir::dyn_cast<mlir::IntegerAttr>(a.getValue()))
      o[a.getName().getValue()] = n.getInt();
  }
  return o;
}
inline bool saveModule(mlir::ModuleOp module, llvm::StringRef path) {
  std::error_code ec;
  llvm::raw_fd_ostream out(path, ec);
  if (ec) return false;
  module.print(out); out.flush();
  return !out.has_error();
}
} // namespace bishengir::regbase::supportguard
#endif
