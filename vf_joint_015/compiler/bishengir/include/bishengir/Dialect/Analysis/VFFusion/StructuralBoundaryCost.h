// SPDX-License-Identifier: Apache-2.0
// Structural heuristic, not a calibrated latency or physical resource model.
#ifndef BISHENGIR_VFFUSION_STRUCTURAL_BOUNDARY_COST_H
#define BISHENGIR_VFFUSION_STRUCTURAL_BOUNDARY_COST_H
#include "bishengir/Dialect/Analysis/VFFusion/IncrementalCostFeatures.h"

namespace mlir::analysis::vfmodel {
struct StructuralBoundaryDelta {
  Count savedBytesPerInvocation;
  Count mergedLogicalLiveBytes;
  Count runtimeTensorExtractInputs;
  Count unknownScalarInputs;
};

// Logical live tensor bytes are a cost proxy only. No assignment to a physical
// UB allocation or vector register is implied; actual PlanMemory remains later.
inline Count logicalLiveBytes(const RegionInfo &region,
                              const std::vector<Id> &membersList) {
  if (!validateRegion(region))
    return std::nullopt;
  std::set<Id> members(membersList.begin(), membersList.end());
  std::set<Id> live, escaping;
  std::map<Id, size_t> lastUse;
  std::vector<const OperationInfo *> schedule;
  for (const auto &op : region.operations)
    if (members.count(op.id))
      schedule.push_back(&op);
  if (schedule.empty() || schedule.size() != members.size())
    return std::nullopt;
  for (size_t i = 0; i < schedule.size(); ++i) {
    for (Id id : schedule[i]->inputs) {
      const auto &value = region.values.at(id);
      if (!value.definition || !members.count(*value.definition))
        live.insert(id);
      lastUse[id] = i;
    }
    for (Id id : schedule[i]->outputs)
      if (region.values.at(id).escapesRegion)
        escaping.insert(id);
  }
  for (const auto &op : region.operations)
    if (!members.count(op.id))
      for (Id id : op.inputs) {
        const auto &value = region.values.at(id);
        if (value.definition && members.count(*value.definition))
          escaping.insert(id);
      }
  Count peak = uint64_t{0};
  auto sample = [&]() {
    Count current = uint64_t{0};
    for (Id id : live)
      current = checkedAdd(current, region.values.at(id).bytes);
    peak = peak && current ? Count(std::max(*peak, *current)) : std::nullopt;
  };
  sample();
  for (size_t i = 0; i < schedule.size(); ++i) {
    live.insert(schedule[i]->outputs.begin(), schedule[i]->outputs.end());
    sample();
    for (auto it = live.begin(); it != live.end();) {
      if (!escaping.count(*it) &&
          (!lastUse.count(*it) || lastUse.at(*it) <= i))
        it = live.erase(it);
      else
        ++it;
    }
  }
  return peak;
}

inline StructuralBoundaryDelta structuralBoundaryDelta(
    const RegionInfo &input, const std::vector<Id> &producer,
    const std::vector<Id> &consumer) {
  RegionInfo region = input;
  // This heuristic is explicitly per invocation. A common surrounding loop
  // multiplies both partitions equally and is not guessed as one execution.
  region.groupInvocationCount = uint64_t{1};
  auto merged = producer;
  merged.insert(merged.end(), consumer.begin(), consumer.end());
  auto p = estimateGroup(region, producer);
  auto c = estimateGroup(region, consumer);
  auto m = estimateGroup(region, merged);
  auto traffic = [](const GroupFeatures &features) -> Count {
    auto reads = features.values.find("boundary.read_bytes");
    auto writes = features.values.find("boundary.write_bytes");
    if (reads == features.values.end() || writes == features.values.end())
      return std::nullopt;
    return checkedAdd(reads->second, writes->second);
  };
  Count before = checkedAdd(traffic(p), traffic(c));
  Count after = traffic(m);
  Count saving;
  if (before && after)
    saving = *before > *after ? *before - *after : uint64_t{0};
  auto runtime = m.values.find("scalar.arguments.runtime_tensor_extract");
  auto unknown = m.values.find("scalar.arguments.unknown");
  return {saving, logicalLiveBytes(region, merged),
          runtime == m.values.end() ? Count{} : runtime->second,
          unknown == m.values.end() ? Count{} : unknown->second};
}
} // namespace mlir::analysis::vfmodel
#endif
