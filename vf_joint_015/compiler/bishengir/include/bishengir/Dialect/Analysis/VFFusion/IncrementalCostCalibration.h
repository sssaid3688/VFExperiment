// Inactive calibration reader: call once per compiler pass, retain the result.
// SPDX-License-Identifier: Apache-2.0
#ifndef BISHENGIR_VFFUSION_INCREMENTAL_COST_CALIBRATION_H
#define BISHENGIR_VFFUSION_INCREMENTAL_COST_CALIBRATION_H

#include "bishengir/Dialect/Analysis/VFFusion/IncrementalCostFeatures.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Error.h"

namespace mlir::analysis::vfmodel {

struct CalibrationParseResult {
  std::optional<Calibration> calibration;
  std::string reason;
};

// The owner may load this document from an explicit CLI file or module target
// attribute. This function does no file/network I/O and caches no global state.
// An empty document deliberately returns no calibration, causing r1 fallback.
inline CalibrationParseResult parseCalibrationOnce(llvm::StringRef document) {
  if (document.empty())
    return {std::nullopt, "no-calibration"};
  auto parsed = llvm::json::parse(document);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return {std::nullopt, "malformed-json"};
  }
  const auto *object = parsed->getAsObject();
  if (!object)
    return {std::nullopt, "expected-object"};
  auto schema = object->getString("schema");
  auto target = object->getString("target");
  auto compiler = object->getString("compiler_identity");
  auto source = object->getString("measurement_sha256");
  auto minimum = object->getNumber("minimum_benefit_ns");
  auto ub = object->getInteger("ub_budget_bytes");
  auto registers = object->getInteger("vector_register_budget");
  const auto *coefficients = object->getObject("coefficients");
  if (!schema || *schema != "vf-incremental-cost-calibration-v1" || !target ||
      !compiler || !source || !minimum || !ub || !registers || !coefficients ||
      *ub <= 0 || *registers <= 0)
    return {std::nullopt, "missing-or-invalid-required-fields"};
  Calibration calibration{target->str(), compiler->str(), source->str(), {},
                          *minimum, static_cast<uint64_t>(*ub),
                          static_cast<uint64_t>(*registers)};
  for (const auto &entry : *coefficients) {
    const auto *coefficient = entry.second.getAsObject();
    if (!coefficient)
      return {std::nullopt, "coefficient-must-be-object"};
    auto rate = coefficient->getNumber("ns_per_unit");
    auto error = coefficient->getNumber("absolute_error_ns_per_unit");
    if (!rate || !error)
      return {std::nullopt, "coefficient-missing-rate-or-error"};
    calibration.coefficients.emplace(entry.first.str(), Coefficient{*rate, *error});
  }
  if (!validCalibration(calibration))
    return {std::nullopt, "nonfinite-negative-or-invalid-calibration"};
  return {std::move(calibration), "validated-document-not-hardware-verified"};
}

} // namespace mlir::analysis::vfmodel
#endif
