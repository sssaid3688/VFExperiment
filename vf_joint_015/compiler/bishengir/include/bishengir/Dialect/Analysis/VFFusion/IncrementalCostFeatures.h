// Experimental R2 candidate library; compiler integration is feature-export only.
// SPDX-License-Identifier: Apache-2.0
#ifndef BISHENGIR_VFFUSION_INCREMENTAL_COST_FEATURES_H
#define BISHENGIR_VFFUSION_INCREMENTAL_COST_FEATURES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace mlir::analysis::vfmodel {

using Count = std::optional<uint64_t>;
using Id = uint64_t;

inline Count checkedAdd(Count a, Count b) {
  if (!a || !b || *b > std::numeric_limits<uint64_t>::max() - *a)
    return std::nullopt;
  return *a + *b;
}
inline Count checkedMultiply(Count a, Count b) {
  if (!a || !b || (*a && *b > std::numeric_limits<uint64_t>::max() / *a))
    return std::nullopt;
  return *a * *b;
}
inline Count alignedBytes(const std::vector<int64_t> &shape,
                          uint64_t elementBits, uint64_t alignBytes) {
  if (!elementBits || !alignBytes)
    return std::nullopt;
  Count elements = uint64_t{1};
  for (int64_t extent : shape) {
    if (extent < 0)
      return std::nullopt;
    elements = checkedMultiply(elements, static_cast<uint64_t>(extent));
  }
  Count bits = checkedMultiply(elements, elementBits);
  Count roundedBits = checkedAdd(bits, uint64_t{7});
  if (!roundedBits)
    return std::nullopt;
  Count bytes = *roundedBits / 8;
  Count round = checkedAdd(bytes, alignBytes - 1);
  if (!round)
    return std::nullopt;
  return checkedMultiply(*round / alignBytes, alignBytes);
}

// These describe a supplied, already ordered candidate-lowering schedule.
// Tensor types alone do NOT establish UB residency or register allocation.
enum class Storage { UB, VectorSSA, Scalar, Unknown };
enum class ScalarOrigin { NotScalar, Constant, HostArgument, TensorExtract, Unknown };
struct ValueInfo {
  Id id;
  Count bytes;
  Storage storage = Storage::Unknown;
  Count vectorRegisterUnits; // Requires target vector width + concrete tile.
  std::optional<Id> definition; // None means input from outside this region.
  bool escapesRegion = false;
  ScalarOrigin scalarOrigin = ScalarOrigin::NotScalar;
};
struct OperationInfo {
  Id id; // Stable topological ordinal, never pointer address.
  std::vector<Id> inputs;
  std::vector<Id> outputs;
  // e.g. compute.add.f32, compute.exp.f32, cast.f16_to_f32,
  // reduce.add.f32. Units must match the calibration document exactly.
  std::map<std::string, Count> workPerExecution;
  Count executionCount; // Includes enclosing static loop trip counts.
};
struct RegionInfo {
  std::vector<OperationInfo> operations;
  std::map<Id, ValueInfo> values;
  Count groupInvocationCount; // Common enclosing-loop count for this block.
  bool disjointAllocationsProved = false;
  bool concreteVectorSchedule = false;
};
struct GroupFeatures {
  std::vector<Id> members;
  std::map<std::string, Count> values;
  std::vector<std::string> uncertainty;
  Count peakUBBytes;
  Count peakVectorRegisterUnits;
  bool usableForCalibratedDecision() const { return uncertainty.empty(); }
};

// Validate identities and dataflow rather than silently repairing an invalid
// candidate schedule. Alias, tiling and legality proofs are caller inputs.
inline bool validateRegion(const RegionInfo &region) {
  std::map<Id, size_t> positions;
  for (size_t i = 0; i < region.operations.size(); ++i)
    if (!positions.emplace(region.operations[i].id, i).second)
      return false;
  for (const auto &[id, value] : region.values)
    if (id != value.id ||
        (value.definition && !positions.count(*value.definition)))
      return false;
  std::set<Id> produced;
  for (size_t i = 0; i < region.operations.size(); ++i) {
    const auto &op = region.operations[i];
    for (Id id : op.inputs) {
      auto found = region.values.find(id);
      if (found == region.values.end())
        return false;
      const auto &v = found->second;
      if (v.definition && positions.at(*v.definition) >= i)
        return false;
    }
    for (Id id : op.outputs) {
      auto found = region.values.find(id);
      if (found == region.values.end() || found->second.definition != op.id ||
          !produced.insert(id).second)
        return false;
    }
  }
  for (const auto &[id, value] : region.values)
    if (value.definition && !produced.count(id))
      return false;
  return true;
}

inline GroupFeatures estimateGroup(const RegionInfo &region,
                                  const std::vector<Id> &requestedMembers) {
  GroupFeatures invalid;
  invalid.uncertainty.push_back("invalid-region-or-group");
  if (!validateRegion(region))
    return invalid;
  std::set<Id> members(requestedMembers.begin(), requestedMembers.end());
  if (members.empty() || members.size() != requestedMembers.size())
    return invalid;
  GroupFeatures result;
  std::map<Id, size_t> lastUse;
  std::map<Id, std::set<Id>> users;
  std::set<Id> externalInputs, externalOutputs;
  std::vector<const OperationInfo *> ordered;
  for (const auto &op : region.operations) {
    for (Id input : op.inputs)
      users[input].insert(op.id);
    if (members.count(op.id)) {
      result.members.push_back(op.id);
      ordered.push_back(&op);
    }
  }
  if (ordered.size() != members.size())
    return invalid;
  for (size_t i = 0; i < ordered.size(); ++i) {
    const auto &op = *ordered[i];
    for (Id input : op.inputs) {
      const auto &value = region.values.at(input);
      if (!value.definition || !members.count(*value.definition))
        externalInputs.insert(input);
      lastUse[input] = i;
    }
    for (Id output : op.outputs) {
      if (region.values.at(output).escapesRegion ||
          std::any_of(users[output].begin(), users[output].end(),
                      [&](Id user) { return !members.count(user); }))
        externalOutputs.insert(output);
    }
    for (const auto &[kind, work] : op.workPerExecution) {
      if (kind.empty())
        return invalid;
      Count weighted = checkedMultiply(work, op.executionCount);
      auto [it, inserted] = result.values.emplace(kind, uint64_t{0});
      it->second = checkedAdd(it->second, weighted);
    }
  }
  // Boundary bytes are materialized interface traffic for one invocation.
  // Do not confuse them with every physical vector load/store in a loop.
  Count readBytes = uint64_t{0}, writeBytes = uint64_t{0};
  for (Id id : externalInputs)
    if (region.values.at(id).storage != Storage::Scalar)
      readBytes = checkedAdd(readBytes, region.values.at(id).bytes);
  for (Id id : externalOutputs)
    if (region.values.at(id).storage != Storage::Scalar)
      writeBytes = checkedAdd(writeBytes, region.values.at(id).bytes);
  result.values["boundary.read_bytes"] =
      checkedMultiply(readBytes, region.groupInvocationCount);
  result.values["boundary.write_bytes"] =
      checkedMultiply(writeBytes, region.groupInvocationCount);
  result.values["vf.invocations"] = region.groupInvocationCount;
  std::map<std::string, Count> scalarArguments = {
      {"scalar.arguments.constant", uint64_t{0}},
      {"scalar.arguments.host", uint64_t{0}},
      {"scalar.arguments.runtime_tensor_extract", uint64_t{0}},
      {"scalar.arguments.unknown", uint64_t{0}}};
  for (Id id : externalInputs) {
    const auto &value = region.values.at(id);
    if (value.storage != Storage::Scalar)
      continue;
    std::string name = "scalar.arguments.unknown";
    if (value.scalarOrigin == ScalarOrigin::Constant)
      name = "scalar.arguments.constant";
    else if (value.scalarOrigin == ScalarOrigin::HostArgument)
      name = "scalar.arguments.host";
    else if (value.scalarOrigin == ScalarOrigin::TensorExtract)
      name = "scalar.arguments.runtime_tensor_extract";
    scalarArguments[name] = checkedAdd(scalarArguments[name], uint64_t{1});
  }
  // These count interface arguments, NOT physical PIPE_V -> PIPE_S barriers.
  for (const auto &[name, count] : scalarArguments)
    result.values[name] = checkedMultiply(count, region.groupInvocationCount);


  // Conservative straight-line liveness: allocate outputs before retiring
  // last-use inputs; do not assume in-place reuse or alias disjointness.
  std::set<Id> live = externalInputs;
  Count peakUB = uint64_t{0}, peakRegisters = uint64_t{0};
  auto sampleLive = [&]() {
    Count ub = uint64_t{0}, registers = uint64_t{0};
    for (Id id : live) {
      const auto &value = region.values.at(id);
      // Any cross-group shaped value has a boundary materialization even if
      // its internal representation in a merged candidate can be VectorSSA.
      if (externalInputs.count(id) || externalOutputs.count(id) ||
          value.storage == Storage::UB) {
        if (value.storage != Storage::Scalar)
          ub = checkedAdd(ub, value.bytes);
      }
      if (value.storage == Storage::VectorSSA)
        registers = checkedAdd(registers, value.vectorRegisterUnits);
      else if (value.storage == Storage::Unknown) {
        ub = std::nullopt;
        registers = std::nullopt;
      }
    }
    peakUB = peakUB && ub ? Count(std::max(*peakUB, *ub)) : std::nullopt;
    peakRegisters = peakRegisters && registers
                        ? Count(std::max(*peakRegisters, *registers))
                        : std::nullopt;
  };
  sampleLive();
  for (size_t i = 0; i < ordered.size(); ++i) {
    for (Id id : ordered[i]->outputs)
      live.insert(id);
    sampleLive();
    for (auto it = live.begin(); it != live.end();) {
      Id id = *it;
      if (!externalOutputs.count(id) &&
          (!lastUse.count(id) || lastUse.at(id) <= i))
        it = live.erase(it);
      else
        ++it;
    }
  }
  result.peakUBBytes = peakUB;
  result.peakVectorRegisterUnits = peakRegisters;
  // Resource safety uses the unscaled peaks above. A latency coefficient for
  // pressure applies per invocation, so its feature includes the loop count.
  result.values["pressure.peak_ub_byte_invocations"] =
      checkedMultiply(peakUB, region.groupInvocationCount);
  result.values["pressure.peak_vector_register_unit_invocations"] =
      checkedMultiply(peakRegisters, region.groupInvocationCount);
  if (!region.disjointAllocationsProved)
    result.uncertainty.push_back("allocation-alias-analysis-unavailable");
  if (!region.concreteVectorSchedule)
    result.uncertainty.push_back("concrete-vector-lowering-schedule-unavailable");
  for (const auto &[name, count] : result.values)
    if (!count)
      result.uncertainty.push_back("unknown-or-overflow:" + name);
  return result;
}

struct Coefficient {
  double nsPerUnit;
  double absoluteErrorNsPerUnit;
};
struct Calibration {
  std::string target;
  std::string compilerIdentity;
  std::string measurementSha256;
  std::map<std::string, Coefficient> coefficients;
  double minimumBenefitNs;
  uint64_t ubBudgetBytes;
  uint64_t vectorRegisterBudget;
};
struct CostInterval { double lowerNs = 0, upperNs = 0; };

inline bool validCalibration(const Calibration &c) {
  if (c.target.empty() || c.compilerIdentity.empty() ||
      c.measurementSha256.size() != 64 || c.coefficients.empty() ||
      !std::isfinite(c.minimumBenefitNs) || c.minimumBenefitNs < 0 ||
      !c.ubBudgetBytes || !c.vectorRegisterBudget)
    return false;
  for (char ch : c.measurementSha256)
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')))
      return false;
  for (const auto &[name, coefficient] : c.coefficients)
    if (name.empty() || !std::isfinite(coefficient.nsPerUnit) ||
        !std::isfinite(coefficient.absoluteErrorNsPerUnit) ||
        coefficient.nsPerUnit < 0 || coefficient.absoluteErrorNsPerUnit < 0)
      return false;
  return true;
}

inline std::optional<CostInterval> cost(const GroupFeatures &features,
                                      const Calibration &calibration) {
  if (!features.usableForCalibratedDecision() || !validCalibration(calibration))
    return std::nullopt;
  CostInterval result;
  for (const auto &[name, count] : features.values) {
    if (!count)
      return std::nullopt;
    auto it = calibration.coefficients.find(name);
    if (it == calibration.coefficients.end())
      return std::nullopt; // Missing coefficients are never silently zero.
    const auto &c = it->second;
    result.lowerNs += *count * std::max(0.0, c.nsPerUnit - c.absoluteErrorNsPerUnit);
    result.upperNs += *count * (c.nsPerUnit + c.absoluteErrorNsPerUnit);
  }
  if (!std::isfinite(result.lowerNs) || !std::isfinite(result.upperNs))
    return std::nullopt;
  return result;
}

struct Proposal {
  std::vector<Id> producer, consumer;
  bool legalityProved = false; // Existing compiler legality is mandatory.
};
struct Decision {
  bool proposeMerge = false;
  bool actualPlanMemoryGateRequired = true;
  std::string reason = "fallback-r1:no-calibration";
  double guaranteedBenefitNs = 0; // Relative to the supplied model intervals.
  GroupFeatures beforeProducer, beforeConsumer, after;
};

inline Decision evaluate(const RegionInfo &region, const Proposal &proposal,
                         const std::optional<Calibration> &calibration,
                         const std::string &target,
                         const std::string &compilerIdentity) {
  Decision result;
  result.beforeProducer = estimateGroup(region, proposal.producer);
  result.beforeConsumer = estimateGroup(region, proposal.consumer);
  std::vector<Id> merged = proposal.producer;
  merged.insert(merged.end(), proposal.consumer.begin(), proposal.consumer.end());
  result.after = estimateGroup(region, merged);
  if (!proposal.legalityProved) {
    result.reason = "reject:legality-not-proved";
    return result;
  }
  if (!calibration)
    return result;
  if (!validCalibration(*calibration) || calibration->target != target ||
      calibration->compilerIdentity != compilerIdentity) {
    result.reason = "fallback-r1:invalid-or-mismatched-calibration";
    return result;
  }
  auto p = cost(result.beforeProducer, *calibration);
  auto c = cost(result.beforeConsumer, *calibration);
  auto m = cost(result.after, *calibration);
  if (!p || !c || !m || !result.after.peakUBBytes ||
      !result.after.peakVectorRegisterUnits) {
    result.reason = "fallback-r1:unknown-features-or-coefficients";
    return result;
  }
  if (*result.after.peakUBBytes > calibration->ubBudgetBytes ||
      *result.after.peakVectorRegisterUnits > calibration->vectorRegisterBudget) {
    result.reason = "reject:estimated-resource-budget";
    return result;
  }
  result.guaranteedBenefitNs = p->lowerNs + c->lowerNs - m->upperNs;
  if (!std::isfinite(result.guaranteedBenefitNs) ||
      result.guaranteedBenefitNs <= calibration->minimumBenefitNs) {
    result.reason = "reject:no-positive-benefit-beyond-model-uncertainty";
    return result;
  }
  result.proposeMerge = true;
  result.reason = "propose:positive-calibrated-benefit-requires-PlanMemory";
  return result;
}

// Deterministic candidate ranking: best conservative benefit, then sorted
// stable operation identities. No pointer addresses or hash iteration ties.
inline std::vector<size_t> rankAccepted(const std::vector<Decision> &decisions) {
  std::vector<size_t> result;
  for (size_t i = 0; i < decisions.size(); ++i)
    if (decisions[i].proposeMerge)
      result.push_back(i);
  std::stable_sort(result.begin(), result.end(), [&](size_t a, size_t b) {
    const auto &x = decisions[a], &y = decisions[b];
    if (x.guaranteedBenefitNs > y.guaranteedBenefitNs)
      return true;
    if (x.guaranteedBenefitNs < y.guaranteedBenefitNs)
      return false;
    auto xMembers = x.after.members, yMembers = y.after.members;
    std::sort(xMembers.begin(), xMembers.end());
    std::sort(yMembers.begin(), yMembers.end());
    return xMembers < yMembers;
  });
  return result;
}

} // namespace mlir::analysis::vfmodel
#endif
