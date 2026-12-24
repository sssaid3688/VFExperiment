// SPDX-License-Identifier: Apache-2.0
#ifndef BISHENGIR_VFFUSION_CLASSIFIED_FUSION_PROFILE_H
#define BISHENGIR_VFFUSION_CLASSIFIED_FUSION_PROFILE_H
#include "bishengir/Dialect/Analysis/VFFusion/ClassifiedFusionCost.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

namespace mlir::analysis::vfmodel::classified {
struct ProfileParseResult {
  std::optional<Profile> profile;
  std::string reason;
  bool diagnosticOnlyBootstrap = false;
};

inline std::optional<Resource> parseResource(llvm::StringRef s) {
  if (s == "alu") return Resource::ALU;
  if (s == "sfu") return Resource::SFU;
  if (s == "reduction") return Resource::Reduction;
  if (s == "ub") return Resource::UB;
  if (s == "control") return Resource::Control;
  return std::nullopt;
}
inline std::optional<Class> parseClass(llvm::StringRef s) {
  for (Class c : {Class::MemoryOrLaunch, Class::ElementwiseChain,
                  Class::NonlinearChain, Class::ReductionBroadcast,
                  Class::Reduction, Class::Gather, Class::Cube})
    if (s == name(c)) return c;
  return std::nullopt;
}

// Parse once at pass setup. The offline fitter verifies raw files and audit
// receipts and seals their digest into the manifest; this parser validates
// that attestation and target/source binding. It does not pretend JSON alone
// independently measures hardware or reread raw files at every compilation.
inline ProfileParseResult parseClassifiedProfileOnce(llvm::StringRef document,
                                                     const Binding &binding,
                                                     bool diagnosticBootstrap = false) {
  if (document.empty()) return {{}, "no-measured-classified-profile"};
  auto parsed = llvm::json::parse(document);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return {{}, "malformed-classified-profile-json"};
  }
  const auto *o = parsed->getAsObject();
  if (!o) return {{}, "classified-profile-not-object"};
  auto schema = o->getString("schema");
  auto origin = o->getString("origin");
  auto timeUnit = o->getString("time_unit");
  auto verified = o->getBoolean("raw_evidence_verified");
  auto testOnly = o->getBoolean("test_only");
  auto ready = o->getBoolean("production_ready");
  if (!schema || *schema != "vf-classified-cost-profile-v1" ||
      !origin || *origin != "measured-hardware" ||
      !timeUnit || *timeUnit != "ns" || !verified || !*verified ||
      !testOnly || *testOnly || !ready || (!*ready && !diagnosticBootstrap))
    return {{}, "profile-not-measured-production-attestation"};
  auto target = o->getString("target");
  auto compiler = o->getString("compiler_identity");
  auto digest = o->getString("measurement_sha256");
  auto vector = o->getInteger("vector_bytes");
  auto ub = o->getInteger("ub_budget_bytes");
  auto registers = o->getInteger("vector_register_budget_bytes");
  const auto *coefficients = o->getObject("coefficients");
  const auto *errors = o->getObject("class_error95_ns");
  const auto *evidence = o->getObject("evidence");
  if (!target || !compiler || !digest || !vector || *vector <= 0 ||
      !ub || *ub <= 0 || !registers || *registers <= 0 ||
      !coefficients || coefficients->empty() || !errors || !evidence)
    return {{}, "missing-classified-profile-fields"};
  auto samples = evidence->getInteger("measured_sample_count");
  auto audits = evidence->getInteger("audit_receipt_count");
  auto validation = evidence->getInteger("validation_sample_count");
  auto source = evidence->getString("raw_manifest_sha256");
  if (!samples || *samples <= 0 || !audits || *audits <= 0 ||
      !validation || *validation <= 0 || !source || *source != *digest)
    return {{}, "missing-measured-raw-and-validation-evidence"};
  Profile p;
  p.target = target->str(); p.compilerIdentity = compiler->str();
  p.measurementSha256 = digest->str(); p.origin = Origin::MeasuredHardware;
  p.rawEvidenceVerified = true;
  p.diagnosticOnlyBootstrap = !*ready;
  p.vectorBytes = static_cast<uint64_t>(*vector);
  p.ubBudgetBytes = static_cast<uint64_t>(*ub);
  p.vectorRegisterBudgetBytes = static_cast<uint64_t>(*registers);
  for (const auto &entry : *coefficients) {
    const auto *c = entry.second.getAsObject();
    if (!c) return {{}, "invalid-coefficient-object"};
    auto resource = c->getString("resource");
    auto service = c->getNumber("service_ns_per_unit");
    auto latency = c->getNumber("dependency_ns");
    auto error = c->getNumber("error95_ns");
    auto parsedResource = resource ? parseResource(*resource) : std::nullopt;
    if (!parsedResource || !service || !latency || !error)
      return {{}, "missing-coefficient-fields"};
    p.costs.emplace(entry.first.str(), UnitCost{*parsedResource, *service, *latency, *error});
  }
  for (const auto &entry : *errors) {
    auto c = parseClass(entry.first);
    auto error = entry.second.getAsNumber();
    if (!c || !error) return {{}, "invalid-class-validation-error-object"};
    p.classError95Ns.emplace(*c, *error);
  }
  std::string reason = validateProfile(p, binding);
  if (!reason.empty()) return {{}, std::move(reason)};
  const bool diagnosticOnly = p.diagnosticOnlyBootstrap;
  return {std::move(p), diagnosticOnly ? "measured-bootstrap-for-diagnostics-only"
                                     : "validated-offline-measured-profile-attestation",
          diagnosticOnly};
}
} // namespace mlir::analysis::vfmodel::classified
#endif
