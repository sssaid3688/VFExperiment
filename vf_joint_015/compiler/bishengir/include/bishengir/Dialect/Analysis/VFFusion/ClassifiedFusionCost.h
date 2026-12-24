// SPDX-License-Identifier: Apache-2.0
// Static, auditable local-tile cost model. There are deliberately no default
// hardware coefficients. All times are calibrated nanoseconds, NOT invented
// clock cycles. This header has no LLVM dependencies and is unit-testable.
#ifndef BISHENGIR_VFFUSION_CLASSIFIED_FUSION_COST_H
#define BISHENGIR_VFFUSION_CLASSIFIED_FUSION_COST_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace mlir::analysis::vfmodel::classified {
using Count = std::optional<uint64_t>;
enum class OpKind { Add, Sub, Neg, Mul, Div, Exp, Sqrt, Rsqrt, Cast, ReduceAdd,
                    ReduceMax, UBRead, UBWrite, VFCall, VectorToScalar, Unknown };
enum class DType { F16, BF16, F32, I32, Unknown };
enum class Mask { Full, Tail, Unknown };
enum class Resource { ALU, SFU, Reduction, UB, Control };
enum class Class { MemoryOrLaunch, ElementwiseChain, NonlinearChain,
                   ReductionBroadcast, Reduction, Gather, Cube, Unknown };
enum class Origin { Unverified, MeasuredHardware, SyntheticTest };
// Production callers MUST use the default. Synthetic testing is explicit and
// cannot be enabled through environment variables or calibration JSON.
enum class EvaluationMode { Production, UnitTest };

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
inline const char *name(OpKind k) {
  switch (k) {
  case OpKind::Add: return "add"; case OpKind::Sub: return "sub";
  case OpKind::Neg: return "neg";
  case OpKind::Mul: return "mul"; case OpKind::Div: return "div";
  case OpKind::Exp: return "exp"; case OpKind::Sqrt: return "sqrt";
  case OpKind::Rsqrt: return "rsqrt"; case OpKind::Cast: return "cast";
  case OpKind::ReduceAdd: return "reduce_add";
  case OpKind::ReduceMax: return "reduce_max";
  case OpKind::UBRead: return "ub_read"; case OpKind::UBWrite: return "ub_write";
  case OpKind::VFCall: return "vf_call";
  case OpKind::VectorToScalar: return "vector_to_scalar";
  default: return "unknown";
  }
}
inline const char *name(DType d) {
  switch (d) { case DType::F16: return "f16"; case DType::BF16: return "bf16";
  case DType::F32: return "f32"; case DType::I32: return "i32";
  default: return "unknown"; }
}
inline const char *name(Mask m) {
  switch (m) { case Mask::Full: return "full"; case Mask::Tail: return "tail";
  default: return "unknown"; }
}
inline const char *name(Class c) {
  switch (c) {
  case Class::MemoryOrLaunch: return "memory_or_launch";
  case Class::ElementwiseChain: return "elementwise_chain";
  case Class::NonlinearChain: return "nonlinear_chain";
  case Class::ReductionBroadcast: return "reduction_broadcast";
  case Class::Reduction: return "reduction";
  case Class::Gather: return "gather"; case Class::Cube: return "cube";
  default: return "unknown";
  }
}
inline bool isNonlinear(OpKind k) {
  return k == OpKind::Exp || k == OpKind::Sqrt || k == OpKind::Rsqrt ||
         k == OpKind::Div;
}
inline bool isReduction(OpKind k) {
  return k == OpKind::ReduceAdd || k == OpKind::ReduceMax;
}
inline bool isMemory(OpKind k) {
  return k == OpKind::UBRead || k == OpKind::UBWrite;
}
inline Resource resourceFor(OpKind k) {
  if (isMemory(k)) return Resource::UB;
  if (isReduction(k)) return Resource::Reduction;
  if (isNonlinear(k)) return Resource::SFU;
  if (k == OpKind::VFCall || k == OpKind::VectorToScalar)
    return Resource::Control;
  return Resource::ALU;
}
inline uint64_t dtypeBytes(DType d) {
  switch (d) { case DType::F16: case DType::BF16: return 2;
  case DType::F32: case DType::I32: return 4; default: return 0; }
}

struct Node {
  OpKind op = OpKind::Unknown;
  DType inputType = DType::Unknown, outputType = DType::Unknown;
  Mask mask = Mask::Unknown;
  // UB: exact active bytes, not padded lanes. Compute: actual vector instruction
  // issues including masked issues. Sync/call: count. NOT tensor element count.
  Count unitsPerIteration;
  // Serial homogeneous repetitions inside this event. A multi-op loop must be
  // represented by the whole DAG's sequentialIterations (or expanded), not by
  // independently multiplying each node and thereby destroying dependencies.
  Count repetitions;
  std::vector<size_t> predecessors;
  // Classification follows true def-use edges, not stage/order fences. When
  // supplied these must be a subset of predecessors. Empty explicitly means
  // no data input; nullopt retains legacy callers' all-edges-are-data contract.
  std::optional<std::vector<size_t>> dataPredecessors;
};
inline std::string coefficientKey(const Node &n) {
  return std::string(name(n.op)) + "." + name(n.inputType) + "." +
         name(n.outputType) + "." + name(n.mask);
}

struct GraphFeatures {
  std::vector<Node> nodes; // Topological order is required, not repaired.
  Count sequentialIterations;
  Count peakLiveVectorBytes, peakUBBytes;
  bool legalityProved = false;
  bool memoryAccountingProved = false;
  bool sameLaunchGeometryProved = false;
  bool hasGather = false, hasCube = false, hasReductionBroadcast = false;
  // An explicit measurement/proof, if available. Missing means a local-tile
  // estimate; neither 100% occupancy nor kernel-wide speedup is assumed.
  std::optional<double> taskUtilization;
};

struct UnitCost {
  Resource resource = Resource::ALU;
  double serviceNsPerUnit = 0; // independent resource throughput regression
  double dependencyNs = 0;    // serial dependent-issue latency regression
  double error95Ns = 0;       // held-out primitive residual, diagnostic only
};
struct Profile {
  std::string target, compilerIdentity, measurementSha256;
  Origin origin = Origin::Unverified;
  bool rawEvidenceVerified = false;
  // A source-bound measured primitive profile may bootstrap graph diagnostics
  // before independent class E95 exists. It can never admit a compiler change.
  bool diagnosticOnlyBootstrap = false;
  uint64_t vectorBytes = 0, ubBudgetBytes = 0, vectorRegisterBudgetBytes = 0;
  std::map<std::string, UnitCost> costs;
  // Independent class-level held-out prediction-difference residuals. Missing
  // class error prevents admission. Primitive residuals do not replace this.
  std::map<Class, double> classError95Ns;
};
struct Binding { std::string target, compilerIdentity; };

inline bool sha256Syntax(const std::string &s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}
inline bool finiteNonnegative(double d) { return std::isfinite(d) && d >= 0; }
inline std::string validateProfile(const Profile &p, const Binding &b,
                                  EvaluationMode mode = EvaluationMode::Production) {
  const bool syntheticTest = mode == EvaluationMode::UnitTest &&
                             p.origin == Origin::SyntheticTest;
  if (!syntheticTest && (p.origin != Origin::MeasuredHardware ||
                         !p.rawEvidenceVerified))
    return "unverified-or-nonmeasured-calibration";
  if (p.target.empty() || p.compilerIdentity.empty() || p.target != b.target ||
      p.compilerIdentity != b.compilerIdentity)
    return "calibration-binding-mismatch";
  if (!sha256Syntax(p.measurementSha256)) return "invalid-measurement-sha256";
  if (!p.vectorBytes || !p.ubBudgetBytes || !p.vectorRegisterBudgetBytes)
    return "unknown-resource-budget";
  for (const auto &entry : p.costs) {
    const auto &c = entry.second;
    if (static_cast<unsigned>(c.resource) > static_cast<unsigned>(Resource::Control) ||
        !finiteNonnegative(c.serviceNsPerUnit) || c.serviceNsPerUnit == 0 ||
        !finiteNonnegative(c.dependencyNs) || c.dependencyNs == 0 ||
        !finiteNonnegative(c.error95Ns))
      return "invalid-calibration-coefficient";
  }
  for (const auto &e : p.classError95Ns)
    if (e.first == Class::Unknown || !finiteNonnegative(e.second))
      return "invalid-class-validation-error";
  return {};
}

inline Class classify(const GraphFeatures &g) {
  if (g.hasCube) return Class::Cube;
  if (g.hasGather) return Class::Gather;
  bool nonlinear = false, reduction = false;
  size_t arithmeticDepth = 0;
  std::vector<size_t> depths;
  for (const auto &n : g.nodes) {
    if (n.op == OpKind::Unknown) return Class::Unknown;
    nonlinear |= isNonlinear(n.op); reduction |= isReduction(n.op);
    size_t predecessorDepth = 0;
    const auto &dataEdges = n.dataPredecessors ? *n.dataPredecessors : n.predecessors;
    for (size_t predecessor : dataEdges) {
      if (predecessor >= depths.size()) return Class::Unknown;
      predecessorDepth = std::max(predecessorDepth, depths[predecessor]);
    }
    const bool arithmetic = !isMemory(n.op) && n.op != OpKind::VFCall &&
                            n.op != OpKind::VectorToScalar;
    depths.push_back(predecessorDepth + static_cast<size_t>(arithmetic));
    arithmeticDepth = std::max(arithmeticDepth, depths.back());
  }
  if (g.hasReductionBroadcast && !reduction) return Class::Unknown;
  if (reduction) return g.hasReductionBroadcast ? Class::ReductionBroadcast
                                                : Class::Reduction;
  if (nonlinear) return Class::NonlinearChain;
  return arithmeticDepth > 1 ? Class::ElementwiseChain : Class::MemoryOrLaunch;
}

// Conservative storage liveness utility. Values have an explicit allocation
// birth and all last uses in a topological *serial* schedule. Simultaneously
// executing schedules must supply conservative overlapping lifetimes instead.
enum class Storage { Vector, UB, Other, Unknown };
struct LiveValue {
  Storage storage = Storage::Unknown;
  Count bytes;
  size_t birth = 0, lastUse = 0; // closed intervals; outputs exist at birth
};
struct PeakLiveness { Count vectorBytes, ubBytes; std::string reason; };
inline PeakLiveness inferPeakLiveness(const std::vector<LiveValue> &values,
                                     size_t eventCount) {
  if (!eventCount) return {{}, {}, "empty-liveness-schedule"};
  uint64_t peakVector = 0, peakUB = 0;
  for (size_t t = 0; t < eventCount; ++t) {
    Count liveVector = uint64_t{0}, liveUB = uint64_t{0};
    for (const auto &v : values) {
      if (!v.bytes || v.storage == Storage::Unknown || v.birth > v.lastUse ||
          v.lastUse >= eventCount)
        return {{}, {}, "unknown-or-invalid-liveness"};
      if (v.birth > t || v.lastUse < t) continue;
      if (v.storage == Storage::Vector) liveVector = checkedAdd(liveVector, v.bytes);
      if (v.storage == Storage::UB) liveUB = checkedAdd(liveUB, v.bytes);
    }
    if (!liveVector || !liveUB) return {{}, {}, "liveness-overflow"};
    peakVector = std::max(peakVector, *liveVector);
    peakUB = std::max(peakUB, *liveUB);
  }
  return {peakVector, peakUB, {}};
}

struct Estimate {
  bool supported = false, localTileOnly = true;
  Class graphClass = Class::Unknown;
  double timeNs = 0, dependencyCriticalPathNs = 0;
  std::array<double, 5> resourceBusyNs{};
  uint64_t dynamicUBReadBytes = 0, dynamicUBWriteBytes = 0;
  uint64_t peakLiveVectorBytes = 0, peakUBBytes = 0;
  std::string reason;
};

inline Estimate estimate(const GraphFeatures &g, const Profile &p,
                         const Binding &binding,
                         EvaluationMode mode = EvaluationMode::Production) {
  Estimate e;
  auto reject = [&](std::string reason) { e.reason = std::move(reason); return e; };
  auto error = validateProfile(p, binding, mode);
  if (!error.empty()) return reject(error);
  e.graphClass = classify(g);
  if (e.graphClass == Class::Unknown) return reject("unknown-graph-class");
  // These paths need different issue/resource models and are retained as
  // controls, never opportunistically treated as cheap elementwise operations.
  if (g.hasGather || g.hasCube) return reject("unsupported-gather-or-cube-resource-model");
  if (!g.legalityProved || !g.memoryAccountingProved)
    return reject("missing-legality-or-memory-proof");
  if (g.nodes.empty() || !g.sequentialIterations || !*g.sequentialIterations)
    return reject("unknown-or-empty-dynamic-schedule");
  if (!g.peakLiveVectorBytes || !g.peakUBBytes)
    return reject("unknown-peak-liveness");
  if (*g.peakLiveVectorBytes > p.vectorRegisterBudgetBytes)
    return reject("vector-register-budget-exceeded");
  if (*g.peakUBBytes > p.ubBudgetBytes) return reject("ub-budget-exceeded");
  e.peakLiveVectorBytes = *g.peakLiveVectorBytes; e.peakUBBytes = *g.peakUBBytes;
  if (g.taskUtilization && (!std::isfinite(*g.taskUtilization) ||
                           *g.taskUtilization <= 0 || *g.taskUtilization > 1))
    return reject("invalid-task-utilization");
  // This scheduler costs one local tile; occupancy is diagnostic and is not a
  // magic divisor. Same-launch proof is required by pick below.
  std::array<double, 5> available{};
  std::vector<double> finish(g.nodes.size()), criticalFinish(g.nodes.size());
  Count read = uint64_t{0}, write = uint64_t{0};
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    const auto &n = g.nodes[i];
    if (n.op == OpKind::Unknown || !dtypeBytes(n.inputType) ||
        !dtypeBytes(n.outputType) || n.mask == Mask::Unknown)
      return reject("unknown-op-dtype-or-mask");
    if (!n.unitsPerIteration || !n.repetitions || !*n.unitsPerIteration ||
        !*n.repetitions)
      return reject("unknown-or-zero-node-work");
    if (isMemory(n.op) && !*g.peakUBBytes)
      return reject("ub-access-with-zero-live-ub-proof");
    if (!isMemory(n.op) && n.op != OpKind::VFCall &&
        n.op != OpKind::VectorToScalar && !*g.peakLiveVectorBytes)
      return reject("vector-operation-with-zero-live-vector-proof");
    Count units = checkedMultiply(n.unitsPerIteration, n.repetitions);
    Count dynamicUnits = checkedMultiply(units, g.sequentialIterations);
    if (!units || !dynamicUnits) return reject("dynamic-work-overflow");
    const auto found = p.costs.find(coefficientKey(n));
    if (found == p.costs.end()) return reject("missing-coefficient:" + coefficientKey(n));
    const auto &cost = found->second;
    if (cost.resource != resourceFor(n.op)) return reject("coefficient-resource-mismatch");
    double dependencyReady = 0, criticalReady = 0;
    std::set<size_t> seen;
    for (size_t predecessor : n.predecessors) {
      if (predecessor >= i || !seen.insert(predecessor).second)
        return reject("invalid-or-cyclic-predecessor");
      dependencyReady = std::max(dependencyReady, finish[predecessor]);
      criticalReady = std::max(criticalReady, criticalFinish[predecessor]);
    }
    if (n.dataPredecessors) {
      std::set<size_t> dataSeen;
      for (size_t predecessor : *n.dataPredecessors)
        if (!seen.count(predecessor) || !dataSeen.insert(predecessor).second)
          return reject("data-edge-not-a-unique-schedule-edge");
    }
    const auto r = static_cast<size_t>(cost.resource);
    const double service = cost.serviceNsPerUnit * static_cast<double>(*units);
    // A homogeneous instruction sequence is conservatively dependent. Adapter
    // may split independent issues into separate DAG nodes to expose overlap.
    const double latency = cost.dependencyNs * static_cast<double>(
        isMemory(n.op) ? *n.repetitions : *units);
    if (!std::isfinite(service) || !std::isfinite(latency))
      return reject("cost-arithmetic-overflow");
    double start = std::max(dependencyReady, available[r]);
    available[r] = start + service; // resource free before result dependency
    finish[i] = start + std::max(service, latency);
    criticalFinish[i] = criticalReady + std::max(service, latency);
    e.resourceBusyNs[r] += service;
    e.timeNs = std::max(e.timeNs, finish[i]);
    e.dependencyCriticalPathNs = std::max(e.dependencyCriticalPathNs, criticalFinish[i]);
    if (n.op == OpKind::UBRead) read = checkedAdd(read, dynamicUnits);
    if (n.op == OpKind::UBWrite) write = checkedAdd(write, dynamicUnits);
    if (!read || !write) return reject("dynamic-ub-byte-overflow");
  }
  const double loops = static_cast<double>(*g.sequentialIterations);
  e.timeNs *= loops; e.dependencyCriticalPathNs *= loops;
  for (auto &busy : e.resourceBusyNs) busy *= loops;
  if (!std::isfinite(e.timeNs) || e.timeNs <= 0 ||
      !std::isfinite(e.dependencyCriticalPathNs) ||
      std::any_of(e.resourceBusyNs.begin(), e.resourceBusyNs.end(),
                  [](double x) { return !std::isfinite(x); }))
    return reject("cost-arithmetic-overflow");
  e.dynamicUBReadBytes = *read; e.dynamicUBWriteBytes = *write;
  e.supported = true; e.reason = "calibrated-local-tile-estimate";
  return e;
}

struct Candidate { std::string id; GraphFeatures graph; };
struct Decision {
  size_t selected = 0;
  bool admitted = false;
  std::string reason;
  double predictedGainNs = 0, thresholdNs = 0;
  // Signed counts are avoided: added traffic is explicitly separate.
  uint64_t eliminatedUBBytes = 0, addedUBBytes = 0;
  std::vector<Estimate> estimates;
  std::vector<std::string> rejectionReasons;
};
inline Decision pick(const std::vector<Candidate> &candidates, size_t baseline,
                     const Profile &profile, const Binding &binding,
                     EvaluationMode mode = EvaluationMode::Production) {
  Decision d; d.selected = baseline;
  if (profile.diagnosticOnlyBootstrap) {
    d.reason = "diagnostic-bootstrap-profile-cannot-admit"; return d;
  }
  if (candidates.empty() || candidates.size() > 6 || baseline >= candidates.size()) {
    d.reason = "invalid-candidate-count-or-baseline"; return d;
  }
  std::set<std::string> ids;
  for (const auto &c : candidates)
    if (c.id.empty() || !ids.insert(c.id).second) {
      d.reason = "empty-or-duplicate-candidate-id"; return d;
    }
  for (const auto &c : candidates) d.estimates.push_back(estimate(c.graph, profile, binding, mode));
  d.rejectionReasons.resize(candidates.size());
  const auto &base = d.estimates[baseline];
  if (!base.supported) { d.reason = "baseline:" + base.reason; return d; }
  if (!candidates[baseline].graph.sameLaunchGeometryProved) {
    d.reason = "baseline-launch-geometry-unproved"; return d;
  }
  const auto error = profile.classError95Ns.find(base.graphClass);
  if (error == profile.classError95Ns.end()) {
    d.reason = "missing-independent-class-validation-error"; return d;
  }
  d.thresholdNs = std::max(0.03 * base.timeNs, error->second);
  double bestTime = base.timeNs;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (i == baseline) continue;
    const auto &e = d.estimates[i];
    if (!e.supported) { d.rejectionReasons[i] = e.reason; continue; }
    if (!candidates[i].graph.sameLaunchGeometryProved) {
      d.rejectionReasons[i] = "candidate-launch-geometry-unproved"; continue;
    }
    if (e.graphClass != base.graphClass) {
      d.rejectionReasons[i] = "candidate-structural-class-mismatch"; continue;
    }
    if (!(base.timeNs - e.timeNs > d.thresholdNs)) {
      d.rejectionReasons[i] = "gain-below-three-percent-or-e95"; continue;
    }
    if (e.timeNs < bestTime) { bestTime = e.timeNs; d.selected = i; }
  }
  if (d.selected == baseline) { d.reason = "retained-original-plan"; return d; }
  const auto &selected = d.estimates[d.selected];
  auto baseBytes = checkedAdd(base.dynamicUBReadBytes, base.dynamicUBWriteBytes);
  auto selectedBytes = checkedAdd(selected.dynamicUBReadBytes, selected.dynamicUBWriteBytes);
  if (!baseBytes || !selectedBytes) {
    d.selected = baseline; d.reason = "total-dynamic-ub-overflow"; return d;
  }
  d.admitted = true; d.predictedGainNs = base.timeNs - bestTime;
  d.eliminatedUBBytes = *baseBytes > *selectedBytes ? *baseBytes - *selectedBytes : 0;
  d.addedUBBytes = *selectedBytes > *baseBytes ? *selectedBytes - *baseBytes : 0;
  d.reason = "gain-exceeds-three-percent-and-independent-e95";
  return d;
}
} // namespace mlir::analysis::vfmodel::classified
#endif
