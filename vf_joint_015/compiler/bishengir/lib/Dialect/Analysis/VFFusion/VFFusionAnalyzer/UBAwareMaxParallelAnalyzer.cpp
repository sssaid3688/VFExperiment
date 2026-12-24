//===- UBAwareMaxParallelAnalyzer.cpp - UB-aware MaxParallel fusion -------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
//
// UBAwareMaxParallelAnalyzer extends MaxParallel's cost-model scoring with
// UB-awareness through a unified "Plan A" scoring formula:
//
//     score = benefit_norm - gamma * ubPressure^2   (gamma = 0.7)
//     fuse iff score > 0
//
// Phase 1 iterates in reverse traversal order over producer-consumer pairs,
// computing UB pressure and MaxParallel benefit for each candidate.
// Phase 2 merges remaining IO-bound groups.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Analysis/VFFusion/CostModelInfo/CostModelInfoUtils.h"
#include "bishengir/Dialect/Analysis/VFFusion/VFFusionAnalyzer.h"
#include "bishengir/Dialect/Analysis/VFFusion/IncrementalMLIRFeatures.h"
#include "bishengir/Dialect/Analysis/VFFusion/StructuralBoundaryCost.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/Support/JSON.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <vector>

#define DEBUG_TYPE "vf-fusion-ub-aware-max-parallel"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::analysis {

//==============================================================================
// Constants
//==============================================================================
static constexpr unsigned kIssueQueueLen = 64;
static constexpr double kEpsilon = std::numeric_limits<double>::epsilon();

//==============================================================================
// UnifiedFusionScoring — Plan A
//==============================================================================
struct UnifiedFusionScoringParams {
  double benefitRef = 4.0;
  // double gamma = 0.5;  // original default
  double gamma = 0.7;       // tuned for Softmax: keeps hfusion.select out of big-tile VF groups
  double threshold = 0.0;
};

static double computeUnifiedFusionScore(double benefit, double ubPressure,
                                        const UnifiedFusionScoringParams &p) {
  double benefitNorm = benefit / p.benefitRef;
  return benefitNorm - p.gamma * ubPressure * ubPressure;
}

// Benefit-assembly constants
static constexpr double kBaseBenefit = 1.0;
static constexpr double kIoWeight = 1.0;
static constexpr double kUtilWeight = 1.0;
static constexpr double kParWeight = 1.0;
static constexpr double kStrongBenefit = 1.0e6;
static constexpr double kNoBenefit = -1.0;

//==============================================================================
// MaxParallel cost-model helpers
//==============================================================================

template <typename CallbackT>
static bool iterateLinalgInnerOps(linalg::LinalgOp linalgOp,
                                  CallbackT &&callback) {
  if (!linalgOp || linalgOp->getNumRegions() == 0 ||
      linalgOp->getRegion(0).empty()) {
    return false;
  }
  for (Operation &innerOp : linalgOp->getRegion(0).front()) {
    if (!innerOp.hasTrait<OpTrait::IsTerminator>()) {
      callback(&innerOp);
    }
  }
  return true;
}

static bool isValidLinalgOp(linalg::LinalgOp linalgOp) {
  if (!linalgOp || linalgOp.getOperation()->getNumRegions() == 0 ||
      linalgOp.getOperation()->getRegion(0).empty()) {
    return false;
  }
  return true;
}

static bool isLinalgReductionOp(linalg::LinalgOp linalgOp) {
  auto iteratorTypes = linalgOp.getIteratorTypesArray();
  return llvm::any_of(iteratorTypes, [](auto attr) {
    return linalg::isReductionIterator(attr);
  });
}

static bool isReductionOp(Operation *innerOp, Operation *outterOp) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(outterOp);
  if (!linalgOp)
    return false;
  int64_t numInputs = linalgOp.getNumDpsInputs();
  Block *body = &linalgOp->getRegion(0).front();
  for (Value operand : innerOp->getOperands()) {
    auto blockArg = dyn_cast<BlockArgument>(operand);
    if (!blockArg || blockArg.getOwner() != body)
      continue;
    if (blockArg.getArgNumber() >= numInputs) {
      return true;
    }
  }
  return false;
}

static bool isInFusionWhiteList(Operation *op) {
  return isReshapeOp(op) || isa<tensor::ExtractSliceOp>(op) ||
         isa<tensor::ExtractOp>(op) ||
         isValidLinalgOp(dyn_cast<linalg::LinalgOp>(op));
}

// Instruction-set extraction
static void extractInstrSet(linalg::LinalgOp linalgOp,
                            SmallVector<CostInfo> &costInfoSet) {
  iterateLinalgInnerOps(linalgOp, [&](Operation *innerOp) {
    auto isReduction = isReductionOp(innerOp, linalgOp.getOperation());
    costInfoSet.push_back(
        CostModelInfoUtils::getOpCostInfo(innerOp, isReduction));
  });
}

template <typename RangeT>
static void extractInstrSet(const RangeT &ops,
                            SmallVector<CostInfo> &costInfoSet) {
  for (auto *op : ops) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (linalgOp) {
      extractInstrSet(linalgOp, costInfoSet);
    }
  }
}

static std::pair<int, int> getExuCnt(const SmallVector<CostInfo> &costInfoSet) {
  int singleExuCnt = 0;
  int doubleExuCnt = 0;
  for (const auto &costInfo : costInfoSet) {
    if (costInfo.execUnit == 2) {
      doubleExuCnt++;
    } else {
      singleExuCnt++;
    }
  }
  return {singleExuCnt, doubleExuCnt};
}

template <typename RangeT>
static llvm::DenseMap<std::pair<int64_t, int64_t>, unsigned>
getSameGroupOpCnts(const RangeT &ops) {
  llvm::DenseMap<std::pair<int64_t, int64_t>, unsigned> innerOpCnts;
  SmallVector<CostInfo> costInfoSet;
  extractInstrSet(ops, costInfoSet);
  for (const auto &costInfo : costInfoSet) {
    auto key = std::make_pair(costInfo.execInterval, costInfo.execUnit);
    innerOpCnts[key]++;
  }
  return innerOpCnts;
}

template <typename RangeT>
static std::pair<int, int> getExecUnitCounts(const RangeT &ops) {
  SmallVector<CostInfo> costInfoSet;
  extractInstrSet(ops, costInfoSet);
  return getExuCnt(costInfoSet);
}

template <typename RangeT>
static double getComputeScores(const RangeT &ops) {
  double total = 0.0;
  for (Operation *op : ops) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!isValidLinalgOp(linalgOp))
      continue;
    for (Operation &innerOp : linalgOp.getOperation()->getRegion(0).front()) {
      if (!innerOp.hasTrait<OpTrait::IsTerminator>()) {
        auto isReduction = isReductionOp(&innerOp, op);
        auto costInfo =
            CostModelInfoUtils::getOpCostInfo(&innerOp, isReduction);
        total += 1.0 * costInfo.execInterval /
                 std::max(1, costInfo.execUnit);
      }
    }
  }
  return total;
}

template <typename RangeT>
static double getFusedOpsComputeScores(const RangeT &producer,
                                       const RangeT &consumer) {
  return getComputeScores(producer) + getComputeScores(consumer);
}

static int getComputeOpCount(Operation *op) {
  int count = 0;
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  iterateLinalgInnerOps(linalgOp, [&](Operation *) { count++; });
  return count;
}

template <typename RangeT>
static int getComputeOpCount(const RangeT &ops) {
  int count = 0;
  for (auto *op : ops)
    count += getComputeOpCount(op);
  return count;
}

template <typename RangeT>
static double getExecUnitUtilization(const RangeT &ops) {
  if (ops.empty())
    return 0.0;
  SmallVector<Operation *> opsVec(ops.begin(), ops.end());
  const auto execUnitCounts = getExecUnitCounts(opsVec);
  double avgMaxCycle = 0.0;
  const auto &groupInstMap = getSameGroupOpCnts(opsVec);
  for (const auto &[key, opCnt] : groupInstMap) {
    const auto [numerator, denominator] = key;
    if (denominator == 0)
      continue;
    const double cycle =
        1.0 * opCnt * (static_cast<double>(numerator) / denominator);
    avgMaxCycle = std::max(cycle, avgMaxCycle);
  }
  if (execUnitCounts.second < execUnitCounts.first) {
    avgMaxCycle = std::max(avgMaxCycle,
                           1.0 * static_cast<double>(execUnitCounts.first));
  }
  int totalExecUnits = execUnitCounts.second + execUnitCounts.first;
  double maxAllowedUnits = avgMaxCycle * 2.0;
  if (maxAllowedUnits <= 0)
    return 1.0;
  double utilization = totalExecUnits / maxAllowedUnits;
  return std::min(utilization, 1.0);
}

struct IoCounts {
  int numInputs = 0;
  int numOutputs = 0;
};

template <typename RangeT>
static IoCounts calculateIoCounts(const RangeT &ops, bool externalOnly = false) {
  if (externalOnly) {
    DenseSet<Operation *> members;
    for (Operation *op : ops)
      members.insert(op);
    SetVector<Value> inputs, outputs;
    for (Operation *op : ops) {
      for (Value operand : op->getOperands()) {
        if (!isa<ShapedType>(operand.getType()))
          continue;
        Operation *def = operand.getDefiningOp();
        if (def && (members.contains(def) || isa<tensor::EmptyOp>(def)))
          continue;
        inputs.insert(operand);
      }
      for (Value result : op->getResults()) {
        if (!isa<ShapedType>(result.getType()))
          continue;
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !members.contains(user);
            }))
          outputs.insert(result);
      }
    }
    return {static_cast<int>(inputs.size()), static_cast<int>(outputs.size())};
  }
  SetVector<Value> uniqueInputs, uniqueOutputs;
  for (Operation *op : ops) {
    for (Value operand : op->getOperands())
      uniqueInputs.insert(operand);
    for (Value result : op->getResults())
      uniqueOutputs.insert(result);
  }
  int shared = 0;
  for (Value v : uniqueInputs)
    if (uniqueOutputs.contains(v))
      shared++;
  return {static_cast<int>(uniqueInputs.size()),
          std::max(1, static_cast<int>(uniqueOutputs.size()) - shared)};
}

template <typename RangeT>
static double getFusedOpsIoScores(const RangeT &producer,
                                  const RangeT &consumer, bool externalOnly = false) {
  DenseSet<Operation *> merged;
  for (auto *op : producer)
    merged.insert(op);
  for (auto *op : consumer)
    merged.insert(op);
  auto cnts = calculateIoCounts(merged, externalOnly);
  if (cnts.numInputs > cnts.numOutputs)
    return (cnts.numInputs + cnts.numOutputs) * 0.5;
  return cnts.numOutputs;
}

template <typename RangeT>
static IoCounts getFusedIoCount(const RangeT &producer,
                                const RangeT &consumer, bool externalOnly = false) {
  DenseSet<Operation *> merged;
  for (auto *op : producer)
    merged.insert(op);
  for (auto *op : consumer)
    merged.insert(op);
  return calculateIoCounts(merged, externalOnly);
}

template <typename RangeT>
static double getParallelism(const RangeT &ops) {
  double maxP = 1.0;
  for (Operation *op : ops) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!isValidLinalgOp(linalgOp))
      continue;
    for (Operation &innerOp : linalgOp.getOperation()->getRegion(0).front()) {
      if (!innerOp.hasTrait<OpTrait::IsTerminator>()) {
        auto isReduction = isReductionOp(&innerOp, op);
        auto costInfo =
            CostModelInfoUtils::getOpCostInfo(&innerOp, isReduction);
        if (costInfo.execInterval == 0)
          continue;
        maxP = std::max(maxP, 1.0 * costInfo.execUnit * costInfo.execLatency /
                                   costInfo.execInterval);
      }
    }
  }
  return maxP;
}

//==============================================================================
// UBAware capacity-model helpers
//==============================================================================

static int64_t getShapedBytes(Type type, int64_t alignBytes) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasStaticShape() ||
      !shaped.getElementType().isIntOrFloat())
    return 0;
  int64_t raw = (shaped.getNumElements() *
                     shaped.getElementType().getIntOrFloatBitWidth() +
                 7) /
                8;
  if (alignBytes <= 0)
    return raw;
  return ((raw + alignBytes - 1) / alignBytes) * alignBytes;
}

static bool canReuseInputForOutput(Value output, Value input,
                                   const DenseSet<Operation *> &mergedOps,
                                   int64_t alignBytes, bool fixDpsReuse = false) {
  auto *outputOp = output.getDefiningOp();
  if (!outputOp || !mergedOps.contains(outputOp))
    return false;
  auto dpsOp = dyn_cast<DestinationStyleOpInterface>(outputOp);
  if (!dpsOp)
    return false;
  auto opResult = dyn_cast<OpResult>(output);
  if (!opResult)
    return false;
  if (fixDpsReuse) {
    if (opResult.getResultNumber() >=
        static_cast<unsigned>(dpsOp.getNumDpsInits()))
      return false;
    OpOperand *init = dpsOp.getTiedOpOperand(opResult);
    if (!init || !init->get().getDefiningOp<tensor::EmptyOp>())
      return false;
  } else {
    // Preserve historical behavior in the original and reduction-only modes.
    bool isDpsInit = false;
    for (OpOperand &init : dpsOp.getDpsInitsMutable()) {
      if (init.get() == output) {
        isDpsInit = true;
        break;
      }
    }
    if (!isDpsInit)
      return false;
  }
  for (Operation *user : input.getUsers()) {
    if (!mergedOps.contains(user))
      return false;
    if (auto userDps = dyn_cast<DestinationStyleOpInterface>(user)) {
      for (OpOperand &init : userDps.getDpsInitsMutable()) {
        if (init.get() == input)
          return false;
      }
    }
  }
  return getShapedBytes(input.getType(), alignBytes) >=
         getShapedBytes(output.getType(), alignBytes);
}

template <typename RangeT>
static void collectExternalInputs(const RangeT &groupOps,
                                  const DenseSet<Operation *> &allOps,
                                  SetVector<Value> &inputs) {
  for (Operation *op : groupOps) {
    op->walk<WalkOrder::PreOrder>([&](Operation *inner) {
      for (Value operand : inner->getOperands()) {
        if (!isa<ShapedType>(operand.getType()))
          continue;
        if (auto *defOp = operand.getDefiningOp()) {
          if (allOps.contains(defOp))
            continue;
          if (isa<tensor::EmptyOp>(defOp))
            continue;
        }
        inputs.insert(operand);
      }
    });
  }
}

template <typename RangeT, typename Pred>
static int64_t sumResultBytesIf(const RangeT &ops,
                                int64_t alignBytes, Pred userPred) {
  int64_t total = 0;
  for (Operation *op : ops) {
    for (Value result : op->getResults()) {
      for (Operation *user : result.getUsers()) {
        if (userPred(user)) {
          total += getShapedBytes(result.getType(), alignBytes);
          break;
        }
      }
    }
  }
  return total;
}

//==============================================================================
// UBAwareMaxParallelAnalyzer implementation
//==============================================================================

std::vector<OpOperand *>
UBAwareMaxParallelAnalyzer::getSortedConsumerOperands(Operation *producerOp) {
  std::vector<OpOperand *> uses;
  for (Value result : producerOp->getResults()) {
    for (OpOperand &use : result.getUses()) {
      Operation *user = use.getOwner();
      if (opToIndex.contains(user))
        uses.push_back(&use);
    }
  }

  // Sort the uses in ascending called order by DSU max index.
  std::sort(uses.begin(), uses.end(), [&](OpOperand *x, OpOperand *y) {
    int xIndex = opToIndex.at(x->getOwner());
    int pxMax = dsu.getMaxIndexUnion(xIndex);
    int yIndex = opToIndex.at(y->getOwner());
    int pyMax = dsu.getMaxIndexUnion(yIndex);
    return pxMax < pyMax;
  });

  return uses;
}

bool UBAwareMaxParallelAnalyzer::hasReductionToConsumer(int producerIndex,
                                                         int consumerIndex) {
  Operation *producer = opsInBlock[producerIndex];
  Operation *consumer = opsInBlock[consumerIndex];
  SmallPtrSet<Operation *, 16> intermediate;
  for (int i = producerIndex + 1; i < consumerIndex; ++i)
    intermediate.insert(opsInBlock[i]);
  for (Value result : producer->getResults()) {
    for (Operation *user : result.getUsers()) {
      if (user == consumer)
        continue;
      if (opToIndex.contains(user) && !intermediate.contains(user))
        return true;
    }
  }
  return false;
}

bool UBAwareMaxParallelAnalyzer::isGuardedReductionEpilogue(
    int producerIndex, int consumerIndex) {
  if (!isV2())
    return false;
  Operation *producer = opsInBlock[producerIndex];
  Operation *consumer = opsInBlock[consumerIndex];
  auto reduce = dyn_cast<linalg::ReduceOp>(producer);
  if (!reduce || !reduce.hasPureTensorSemantics() ||
      reduce->getNumResults() != 1 || reduce.getInputs().size() != 1 ||
      producer->getBlock() != consumer->getBlock() ||
      !producer->isBeforeInBlock(consumer))
    return false;
  // Pure tensor semantics alone does not prove the region has no effects.
  // Admit only the existing scalar sum/max combiners; preserve their exact
  // operands, attributes, init and yield rather than rebuilding the reduction.
  Block &body = reduce.getRegion().front();
  if (body.getNumArguments() != 2 || body.getOperations().size() != 2)
    return false;
  Operation &combine = body.front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!isa<arith::AddFOp, arith::MaximumFOp>(combine) ||
      combine.getNumOperands() != 2 || combine.getNumResults() != 1 ||
      combine.getOperand(0) != body.getArgument(0) ||
      combine.getOperand(1) != body.getArgument(1) || !yield ||
      yield->getNumOperands() != 1 ||
      yield->getOperand(0) != combine.getResult(0))
    return false;
  Value result = reduce->getResult(0);
  if (!result.hasOneUse() || *result.getUsers().begin() != consumer)
    return false;
  auto inputType = dyn_cast<RankedTensorType>(reduce.getInputs()[0].getType());
  auto resultType = dyn_cast<RankedTensorType>(result.getType());
  // First candidate is the observed 2D inner-axis reduction. Do not expand
  // RA/AR/TreeReduce coverage or dynamic-shape support implicitly.
  if (!inputType || !resultType || !inputType.hasStaticShape() ||
      !resultType.hasStaticShape() || inputType.getRank() != 2 ||
      resultType.getRank() != 1 || reduce.getDimensions().size() != 1 ||
      reduce.getDimensions()[0] != 1 ||
      !inputType.getElementType().isF32() ||
      resultType.getElementType() != inputType.getElementType() ||
      resultType.getShape()[0] != inputType.getShape()[0])
    return false;
  if (shouldSkipFusion(producer, option) || shouldSkipFusion(consumer, option))
    return false;

  bool supportedConsumer = false;
  if (auto add = dyn_cast<linalg::ElemwiseBinaryOp>(consumer)) {
    if (add.getFun() == linalg::BinaryFn::add && add.hasPureTensorSemantics() &&
        add.getInputs().size() == 2 && add->getNumResults() == 1 &&
        add->getResult(0).getType() == resultType) {
      Value other = add.getInputs()[0] == result ? add.getInputs()[1]
                                               : add.getInputs()[0];
      auto accumulator = dyn_cast<BlockArgument>(other);
      auto loop = dyn_cast<scf::ForOp>(producer->getBlock()->getParentOp());
      supportedConsumer = accumulator && loop &&
                          accumulator.getOwner() == producer->getBlock() &&
                          accumulator.getArgNumber() > 0 &&
                          other.getType() == resultType &&
                          add.getInputs()[0].getType() == resultType &&
                          add.getInputs()[1].getType() == resultType;
    }
  } else if (auto broadcast = dyn_cast<linalg::BroadcastOp>(consumer)) {
    supportedConsumer = broadcast.hasPureTensorSemantics() &&
                        broadcast->getNumResults() == 1 &&
                        broadcast.getInput() == result &&
                        broadcast->getResult(0).getType() == inputType &&
                        broadcast.getDimensions().size() == 1 &&
                        broadcast.getDimensions()[0] == 1;
  }
  if (!supportedConsumer)
    return false;

  int pId = opToGroupIndex.at(producer), cId = opToGroupIndex.at(consumer);
  DenseSet<Operation *> members;
  for (Operation *op : AllFusedGroupBlocks[pId])
    members.insert(op);
  for (Operation *op : AllFusedGroupBlocks[cId])
    members.insert(op);
  // Keep one reduction per candidate, avoiding accidental group-wide bypass.
  for (Operation *op : members) {
    if (op->getBlock() != producer->getBlock())
      return false;
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (op != producer && linalgOp && isLinalgReductionOp(linalgOp))
      return false;
  }
  // No crossing side effects, synchronization, calls, unrelated computation,
  // or control flow. Existing base dependency/reshape checks still run later.
  for (Operation *op = producer->getNextNode(); op && op != consumer;
       op = op->getNextNode()) {
    if (!members.contains(op) &&
        !isa<tensor::EmptyOp, arith::ConstantOp>(op))
      return false;
  }
  return true;
}

void UBAwareMaxParallelAnalyzer::emitDecision(
    int producerIndex, int consumerIndex, llvm::StringRef reason, bool accepted) {
  if (!isV2() || !option.decisionDiagnostics)
    return;
  Operation *producer = opsInBlock[producerIndex];
  Operation *consumer = opsInBlock[consumerIndex];
  llvm::json::Object record;
  record["schema"] = "vf-fusion-v2-decision-v1";
  record["mode"] = useCostFixes() ? "ub-aware-max-parallel-v2"
                                  : "ub-aware-max-parallel-v2-reduction";
  record["stage"] = stage;
  record["block_ordinal"] = diagnosticBlockOrdinal_;
  if (auto function = producer->getParentOfType<func::FuncOp>())
    record["function"] = function.getSymName().str();
  record["producer_index"] = producerIndex;
  record["consumer_index"] = consumerIndex;
  record["producer_op"] = producer->getName().getStringRef().str();
  record["consumer_op"] = consumer->getName().getStringRef().str();
  record["reason"] = reason.str();
  record["accepted"] = accepted;
  record["guarded_reduction_epilogue"] =
      isGuardedReductionEpilogue(producerIndex, consumerIndex);
  record["ub_budget_bytes"] = ubBudgetBytes_;
  if (opToGroupIndex.contains(producer) && opToGroupIndex.contains(consumer)) {
    auto &p = AllFusedGroupBlocks[opToGroupIndex.at(producer)];
    auto &c = AllFusedGroupBlocks[opToGroupIndex.at(consumer)];
    auto indices = [&](const llvm::SetVector<Operation *> &ops) {
      SmallVector<int64_t> order;
      for (Operation *op : ops)
        order.push_back(static_cast<int64_t>(opToIndex.at(op)));
      llvm::sort(order);
      llvm::json::Array array;
      for (int64_t index : order)
        array.push_back(index);
      return array;
    };
    record["producer_members"] = indices(p);
    record["consumer_members"] = indices(c);
    record["estimated_merged_boundary_bytes"] = estimateMergedGroupBytes(p, c);
    record["estimated_split_boundary_bytes"] = estimateSplitCostBytes(p, c);
  }
  llvm::errs() << "[vf-fusion-decision] "
               << llvm::json::Value(std::move(record)) << "\n";
}

bool UBAwareMaxParallelAnalyzer::areFusibleOps(int producerIndex,
                                                int consumerIndex) {
  Operation *producerOp = opsInBlock[producerIndex];
  Operation *consumerOp = opsInBlock[consumerIndex];

  // If a SyncBlockSetOp is found, prohibit fusion to avoid data races
  for (auto it = producerOp->getNextNode(); it != nullptr && it != consumerOp;
       it = it->getNextNode()) {
    if (isa<hivm::SyncBlockSetOp>(it)) {
      return false;
    }
  }

  // Only producer ExtractSlice/Extract Ops need to be fused to VF.
  // If the extract op has external users outside the fused group, fusion
  // would break IR validity.
  int producerGroupId = static_cast<int>(opToGroupIndex[producerOp]);
  int consumerGroupId = static_cast<int>(opToGroupIndex[consumerOp]);
  auto &producerGroup = AllFusedGroupBlocks[producerGroupId];
  auto &consumerGroup = AllFusedGroupBlocks[consumerGroupId];
  SmallVector<Operation *, 4> extractVec;
  if (producerGroup.size() == 1)
    for (Operation *op : producerGroup)
      if (isa<tensor::ExtractSliceOp>(op) || isa<tensor::ExtractOp>(op))
        extractVec.push_back(op);
  if (consumerGroup.size() == 1)
    for (Operation *op : consumerGroup)
      if (isa<tensor::ExtractSliceOp>(op) || isa<tensor::ExtractOp>(op))
        extractVec.push_back(op);
  for (auto *extractOp : extractVec)
    for (auto *user : extractOp->getUsers())
      if (!consumerGroup.count(user) && !producerGroup.count(user))
        return false;

  if (!isInFusionWhiteList(producerOp) || !isInFusionWhiteList(consumerOp))
    return false;
  auto producerLinalgOp = dyn_cast<linalg::LinalgOp>(producerOp);
  if (producerLinalgOp && isLinalgReductionOp(producerLinalgOp) &&
      !isGuardedReductionEpilogue(producerIndex, consumerIndex))
    return false;
  if (hasReductionToConsumer(producerIndex, consumerIndex))
    return false;
  return true;
}

bool UBAwareMaxParallelAnalyzer::fuseProducerConsumerImpl(Block &block) {
  bool fusedAny = false;
  for (auto it = block.rbegin(); it != block.rend(); ++it) {
    Operation &producerOp = *it;
    if (!opToIndex.contains(&producerOp))
      continue;
    const int producerIndex = opToIndex.at(&producerOp);
    auto validUses = getSortedConsumerOperands(&producerOp);
    for (OpOperand *use : validUses) {
      Operation *consumerOp = use->getOwner();
      if (!opToGroupIndex.contains(&producerOp) ||
          !opToGroupIndex.contains(consumerOp))
        continue;
      int pId = opToGroupIndex[&producerOp];
      int cId = opToGroupIndex[consumerOp];
      if (pId == cId) continue;
      int consumerIndex = opToIndex.at(consumerOp);
      // Observe rejected edges too: outside users are part of true boundaries.
      emitIncrementalFeatures(pId, cId);
      if (!areFusibleOps(producerIndex, consumerIndex)) {
        emitDecision(producerIndex, consumerIndex, "edge-legality", false);
        continue;
      }
      if (tryFuseGroups(producerIndex, consumerIndex, pId, cId))
        fusedAny = true;
    }
  }
  return fusedAny;
}

void UBAwareMaxParallelAnalyzer::initializeImpl(Block &block) {
  incrementalEmitted_.clear();
  AllFusedGroupBlocks.clear();
  opToGroupIndex.clear();
  if (isV2()) {
    diagnosticBlockOrdinal_ = 0;
    if (auto function = block.getParentOp()->getParentOfType<func::FuncOp>()) {
      int64_t ordinal = 0;
      function.walk([&](Operation *op) {
        for (Region &region : op->getRegions())
          for (Block &candidate : region) {
            if (&candidate == &block)
              diagnosticBlockOrdinal_ = ordinal;
            ++ordinal;
          }
      });
    }
  }
  int groupId = 0;
  for (size_t i = 0; i < opsInBlock.size(); ++i) {
    Operation *op = opsInBlock[i];
    if (!isInFusionWhiteList(op))
      continue;
    AllFusedGroupBlocks[groupId].insert(op);
    opToGroupIndex[op] = groupId;
    groupId++;
  }
}

double UBAwareMaxParallelAnalyzer::parallelismGain(
    DenseSet<Operation *> &producerGroup,
    DenseSet<Operation *> &consumerGroup) {
  auto cnts = getFusedIoCount(producerGroup, consumerGroup, useCostFixes());
  int totalOps =
      getComputeOpCount(producerGroup) + getComputeOpCount(consumerGroup);
  int fusedIoCountNum = cnts.numInputs + cnts.numOutputs;
  double fusedParallelism =
      (kIssueQueueLen * 2.0 / (fusedIoCountNum + totalOps)) *
      (static_cast<double>(totalOps) / (fusedIoCountNum + totalOps));
  double maxOpParallelism = getParallelism(producerGroup);
  maxOpParallelism = std::max(maxOpParallelism, getParallelism(consumerGroup));
  if (fusedParallelism <= maxOpParallelism)
    return 0.0;
  return (fusedParallelism - maxOpParallelism) /
         std::max(kEpsilon, fusedParallelism + maxOpParallelism);
}

double UBAwareMaxParallelAnalyzer::execUnitUtilizationGain(
    DenseSet<Operation *> &producerGroup,
    DenseSet<Operation *> &consumerGroup) {
  DenseSet<Operation *> merged;
  for (auto *op : producerGroup)
    merged.insert(op);
  for (auto *op : consumerGroup)
    merged.insert(op);
  double fusedUtil = getExecUnitUtilization(merged);
  double beforeUtil = std::max(getExecUnitUtilization(producerGroup),
                               getExecUnitUtilization(consumerGroup));
  if (beforeUtil >= 1.0 - kEpsilon)
    return 0.0;
  return std::max(0.0, fusedUtil - beforeUtil);
}

double UBAwareMaxParallelAnalyzer::maxParallelBenefit(
    DenseSet<Operation *> &producerGroup,
    DenseSet<Operation *> &consumerGroup) {
  DenseSet<Operation *> merged;
  for (auto *op : producerGroup)
    merged.insert(op);
  for (auto *op : consumerGroup)
    merged.insert(op);
  double fusedIoScores = getFusedOpsIoScores(producerGroup, consumerGroup, useCostFixes());
  double producerIoScores = 0.0, consumerIoScores = 0.0;
  {
    auto pc = calculateIoCounts(producerGroup, useCostFixes());
    producerIoScores = pc.numInputs > pc.numOutputs
                           ? (pc.numInputs + pc.numOutputs) * 0.5
                           : static_cast<double>(pc.numOutputs);
  }
  {
    auto cc = calculateIoCounts(consumerGroup, useCostFixes());
    consumerIoScores = cc.numInputs > cc.numOutputs
                           ? (cc.numInputs + cc.numOutputs) * 0.5
                           : static_cast<double>(cc.numOutputs);
  }
  double fusedCompute = getFusedOpsComputeScores(producerGroup, consumerGroup);
  double producerCompute = getComputeScores(producerGroup);
  double consumerCompute = getComputeScores(consumerGroup);

  bool ioBeneficial = false;
  bool bothIoBound = (producerIoScores + kEpsilon > producerCompute) &&
                     (consumerIoScores + kEpsilon > consumerCompute);
  if (bothIoBound)
    ioBeneficial = true;
  else {
    bool notBothComputeBound =
        !(producerIoScores < producerCompute &&
          consumerIoScores < consumerCompute);
    bool fusedIoDominant = (fusedIoScores + kEpsilon) > fusedCompute;
    if (notBothComputeBound && fusedIoDominant)
      ioBeneficial = true;
  }

  double paralGain = parallelismGain(producerGroup, consumerGroup);
  double utilGain = execUnitUtilizationGain(producerGroup, consumerGroup);

  if (!ioBeneficial && paralGain <= 0.0 && utilGain <= 0.0)
    return kNoBenefit;

  double strength = kBaseBenefit;
  if (ioBeneficial) {
    double ioGain =
        std::max(0.0, (fusedIoScores - fusedCompute) /
                          std::max(kEpsilon, fusedIoScores + fusedCompute));
    strength += kIoWeight * ioGain;
  }
  strength += kUtilWeight * utilGain;
  strength += kParWeight * paralGain;
  return strength;
}

bool UBAwareMaxParallelAnalyzer::isIOBoundGroup(int groupId) {
  auto &ops = AllFusedGroupBlocks[groupId];
  if (ops.empty())
    return false;
  auto cnts = calculateIoCounts(ops, useCostFixes());
  double computeScore = getComputeScores(ops);
  double ioScore = cnts.numInputs > cnts.numOutputs
                       ? (cnts.numInputs + cnts.numOutputs) * 0.5
                       : static_cast<double>(cnts.numOutputs);
  return (ioScore + kEpsilon) > computeScore;
}

bool UBAwareMaxParallelAnalyzer::mergeGroups(int producerGroupId,
                                              int consumerGroupId) {
  auto &producerGroup = AllFusedGroupBlocks[producerGroupId];
  auto &consumerGroup = AllFusedGroupBlocks[consumerGroupId];
  for (auto *op : producerGroup) {
    consumerGroup.insert(op);
    opToGroupIndex[op] = consumerGroupId;
  }
  producerGroup.clear();
  return true;
}

int64_t UBAwareMaxParallelAnalyzer::estimateMergedGroupBytes(
    const llvm::SetVector<Operation *> &producerGroup,
    const llvm::SetVector<Operation *> &consumerGroup) {
  DenseSet<Operation *> merged;
  for (auto *op : producerGroup)
    merged.insert(op);
  for (auto *op : consumerGroup)
    merged.insert(op);
  SetVector<Value> externalInputs;
  collectExternalInputs(merged, merged, externalInputs);
  SetVector<Value> externalOutputs;
  for (Operation *op : merged) {
    for (Value result : op->getResults()) {
      for (Operation *user : result.getUsers()) {
        if (!merged.contains(user)) {
          externalOutputs.insert(result);
          break;
        }
      }
    }
  }
  int64_t total = 0;
  for (Value v : externalInputs)
    total += getShapedBytes(v.getType(), ubAlignBytes_);
  Value reusedOutput;
  for (Value output : externalOutputs) {
    if (!reusedOutput) {
      for (Value input : externalInputs) {
        if (canReuseInputForOutput(output, input, merged, ubAlignBytes_, useCostFixes())) {
          reusedOutput = output;
          break;
        }
      }
    }
    if (output != reusedOutput)
      total += getShapedBytes(output.getType(), ubAlignBytes_);
  }
  return total;
}

int64_t UBAwareMaxParallelAnalyzer::estimateSplitCostBytes(
    const llvm::SetVector<Operation *> &producerGroup,
    const llvm::SetVector<Operation *> &consumerGroup) {
  DenseSet<Operation *> all;
  for (auto *op : producerGroup)
    all.insert(op);
  for (auto *op : consumerGroup)
    all.insert(op);
  SetVector<Value> inputsX, inputsY;
  collectExternalInputs(producerGroup, all, inputsX);
  collectExternalInputs(consumerGroup, all, inputsY);
  int64_t exclusiveX = 0, exclusiveY = 0, shared = 0;
  SetVector<Value> allInputs;
  for (Value v : inputsX)
    allInputs.insert(v);
  for (Value v : inputsY)
    allInputs.insert(v);
  for (Value v : allInputs) {
    int64_t bytes = getShapedBytes(v.getType(), ubAlignBytes_);
    if (inputsX.contains(v) && inputsY.contains(v))
      shared += bytes;
    else if (inputsX.contains(v))
      exclusiveX += bytes;
    else
      exclusiveY += bytes;
  }
  int64_t boundary =
      sumResultBytesIf(producerGroup, ubAlignBytes_,
                       [&](Operation *u) { return consumerGroup.contains(u); }) +
      sumResultBytesIf(consumerGroup, ubAlignBytes_,
                       [&](Operation *u) { return producerGroup.contains(u); });
  int64_t outX = sumResultBytesIf(
      producerGroup, ubAlignBytes_,
      [&](Operation *u) { return !all.contains(u); });
  int64_t outY = sumResultBytesIf(
      consumerGroup, ubAlignBytes_,
      [&](Operation *u) { return !all.contains(u); });
  return std::max(exclusiveX + shared + boundary + outX,
                  exclusiveY + shared + boundary + outY);
}

bool UBAwareMaxParallelAnalyzer::isUBFeasible(int producerGroupId,
                                               int consumerGroupId) {
  if (ubBudgetBytes_ <= 0)
    return true;
  auto pIt = AllFusedGroupBlocks.find(producerGroupId);
  auto cIt = AllFusedGroupBlocks.find(consumerGroupId);
  if (pIt == AllFusedGroupBlocks.end() || cIt == AllFusedGroupBlocks.end())
    return true;
  int64_t merged = estimateMergedGroupBytes(pIt->second, cIt->second);
  if (merged <= ubBudgetBytes_)
    return true;
  int64_t split = estimateSplitCostBytes(pIt->second, cIt->second);
  if (split > merged)
    return true;
  return false;
}

void UBAwareMaxParallelAnalyzer::emitIncrementalFeatures(int producerGroupId,
                                                        int consumerGroupId) {
  if (!option.incrementalSession || !isV2())
    return;
  auto pIt = AllFusedGroupBlocks.find(producerGroupId);
  auto cIt = AllFusedGroupBlocks.find(consumerGroupId);
  if (pIt == AllFusedGroupBlocks.end() || cIt == AllFusedGroupBlocks.end() ||
      pIt->second.empty() || cIt->second.empty())
    return;
  const auto &session = *option.incrementalSession;
  Block *block = (*pIt->second.begin())->getBlock();
  for (Operation *op : pIt->second)
    if (op->getBlock() != block)
      return;
  for (Operation *op : cIt->second)
    if (op->getBlock() != block)
      return;
  auto extracted = vfmodel::extractMLIRRegion(*block,
      ubAlignBytes_ > 0 ? uint64_t(ubAlignBytes_) : uint64_t{0});
  std::vector<vfmodel::Id> producer, consumer, merged;
  for (Operation *op : pIt->second)
    producer.push_back(extracted.operationIds.lookup(op));
  for (Operation *op : cIt->second)
    consumer.push_back(extracted.operationIds.lookup(op));
  std::sort(producer.begin(), producer.end());
  std::sort(consumer.begin(), consumer.end());
  merged = producer;
  merged.insert(merged.end(), consumer.begin(), consumer.end());
  auto function = block->getParentOp()->getParentOfType<func::FuncOp>();
  if (!function)
    function = dyn_cast<func::FuncOp>(block->getParentOp());
  std::string identity = session.inputIRSha256 + ":" +
      (function ? function.getSymName().str() : "") + ":" +
      std::to_string(diagnosticBlockOrdinal_) + ":" + session.target + ":" +
      std::to_string(ubAlignBytes_) + ":" +
      std::to_string(static_cast<int>(option.fusionMode)) + ":";
  for (auto id : producer)
    identity += std::to_string(id) + ",";
  identity += "->";
  for (auto id : consumer)
    identity += std::to_string(id) + ",";
  std::string key = vfmodel::sha256(identity);
  // The same pair is queried repeatedly by the historical analyzer. Export
  // it once per analyzer instance; never let diagnostics perturb grouping.
  if (!incrementalEmitted_.insert(key).second)
    return;
  auto beforeP = vfmodel::estimateGroup(extracted.region, producer);
  auto beforeC = vfmodel::estimateGroup(extracted.region, consumer);
  auto after = vfmodel::estimateGroup(extracted.region, merged);
  std::string reason = session.calibration
      ? "fallback-r1:verified-lowering-and-PlanMemory-witness-unavailable"
      : session.calibrationReason;
  llvm::json::Object record{
      {"schema", "vf-incremental-mlir-features-v1"},
      {"candidate_sha256", key},
      {"input_ir_sha256", session.inputIRSha256},
      {"compiler_sha256", session.compilerSha256},
      {"target", session.target},
      {"calibration_sha256", session.calibrationSha256},
      {"calibration_status", session.calibrationReason},
      {"function", function ? function.getSymName().str() : ""},
      {"block_ordinal", diagnosticBlockOrdinal_},
      {"stage", stage},
      {"mode", useCostFixes() ? "ub-aware-max-parallel-v2"
                             : "ub-aware-max-parallel-v2-reduction"},
      {"ub_alignment_bytes", ubAlignBytes_},
      {"selection", "r1-unmodified"},
      {"legality_status", "not-evaluated-in-feature-export"},
      {"reason", reason},
      {"actual_plan_memory_gate_required", true},
      {"lowering_witness_verified", false},
      {"before_producer", vfmodel::featureJSON(beforeP)},
      {"before_consumer", vfmodel::featureJSON(beforeC)},
      {"after", vfmodel::featureJSON(after)}};
  llvm::errs() << "[vf-incremental-features] "
               << llvm::json::Value(std::move(record)) << "\n";
}

std::optional<std::pair<uint64_t, uint64_t>>
UBAwareMaxParallelAnalyzer::boundarySaving(int producerGroupId,
                                          int consumerGroupId) {
  structuralFallbackReason_ = "structural-unknown-or-non-linalg-defer-r1";
  auto pIt = AllFusedGroupBlocks.find(producerGroupId);
  auto cIt = AllFusedGroupBlocks.find(consumerGroupId);
  if (pIt == AllFusedGroupBlocks.end() || cIt == AllFusedGroupBlocks.end() ||
      pIt->second.empty() || cIt->second.empty())
    return std::nullopt;
  Block *block = (*pIt->second.begin())->getBlock();
  // Views and materialization operations keep their existing R1 treatment.
  // This first active candidate ranks pure tensor linalg groups only.
  for (const auto *group : {&pIt->second, &cIt->second})
    for (Operation *op : *group) {
      auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
      if (!linalgOp || !linalgOp.hasPureTensorSemantics() ||
          op->getBlock() != block)
        return std::nullopt;
    }
  auto extracted = vfmodel::extractMLIRRegion(*block,
      ubAlignBytes_ > 0 ? uint64_t(ubAlignBytes_) : uint64_t{0});
  std::vector<vfmodel::Id> producer, consumer;
  for (Operation *op : pIt->second)
    producer.push_back(extracted.operationIds.lookup(op));
  for (Operation *op : cIt->second)
    consumer.push_back(extracted.operationIds.lookup(op));
  auto delta = vfmodel::structuralBoundaryDelta(extracted.region, producer, consumer);
  if (!delta.runtimeTensorExtractInputs || !delta.unknownScalarInputs ||
      *delta.runtimeTensorExtractInputs || *delta.unknownScalarInputs) {
    structuralFallbackReason_ = delta.runtimeTensorExtractInputs &&
        *delta.runtimeTensorExtractInputs
        ? "structural-runtime-extracted-scalar-defer-r1"
        : "structural-unknown-scalar-provenance-defer-r1";
    return std::nullopt;
  }
  if (!delta.savedBytesPerInvocation || !delta.mergedLogicalLiveBytes)
    return std::nullopt;
  return std::make_pair(*delta.savedBytesPerInvocation, *delta.mergedLogicalLiveBytes);
}

bool UBAwareMaxParallelAnalyzer::fuseBestBoundarySaving(Block &block) {
  struct Candidate {
    int producerIndex, consumerIndex, producerGroup, consumerGroup;
    uint64_t savedBytes, logicalLiveBytes;
  };
  std::vector<Candidate> candidates;
  std::set<std::pair<int, int>> seenGroups;
  for (Operation &producerOp : block) {
    if (!opToGroupIndex.contains(&producerOp))
      continue;
    int producerIndex = opToIndex.at(&producerOp);
    for (OpOperand *use : getSortedConsumerOperands(&producerOp)) {
      Operation *consumerOp = use->getOwner();
      if (!opToGroupIndex.contains(consumerOp))
        continue;
      int pId = opToGroupIndex[&producerOp], cId = opToGroupIndex[consumerOp];
      if (pId == cId || seenGroups.count({pId, cId}))
        continue;
      int consumerIndex = opToIndex.at(consumerOp);
      auto delta = boundarySaving(pId, cId);
      if (!delta) {
        emitDecision(producerIndex, consumerIndex,
                     structuralFallbackReason_, false);
        continue;
      }
      if (!delta->first || !areFusibleOps(producerIndex, consumerIndex) ||
          !VFFusionAnalyzerBase::isFusible(producerIndex, consumerIndex))
        continue;
      seenGroups.insert({pId, cId});
      candidates.push_back({producerIndex, consumerIndex, pId, cId,
                            delta->first, delta->second});
    }
  }
  std::sort(candidates.begin(), candidates.end(), [](const Candidate &a,
                                                    const Candidate &b) {
    if (a.savedBytes != b.savedBytes)
      return a.savedBytes > b.savedBytes;
    if (a.logicalLiveBytes != b.logicalLiveBytes)
      return a.logicalLiveBytes < b.logicalLiveBytes;
    return std::make_pair(a.producerIndex, a.consumerIndex) <
           std::make_pair(b.producerIndex, b.consumerIndex);
  });
  for (const Candidate &candidate : candidates) {
    if (!tryFuseGroups(candidate.producerIndex, candidate.consumerIndex,
                       candidate.producerGroup, candidate.consumerGroup))
      continue;
    if (option.decisionDiagnostics) {
      llvm::json::Object record{
          {"schema", "vf-structural-boundary-decision-v1"},
          {"function", opsInBlock[candidate.producerIndex]->getParentOfType<func::FuncOp>().getSymName().str()},
          {"producer_index", candidate.producerIndex},
          {"consumer_index", candidate.consumerIndex},
          {"block_ordinal", diagnosticBlockOrdinal_},
          {"saved_logical_boundary_bytes_per_invocation", candidate.savedBytes},
          {"merged_logical_live_bytes_proxy", candidate.logicalLiveBytes},
          {"logical_proxy_is_physical_resource_proof", false},
          {"actual_plan_memory_gate_required", true},
          {"predicted_latency_ns", nullptr},
          {"accepted", true}};
      llvm::errs() << "[vf-structural-boundary-decision] "
                   << llvm::json::Value(std::move(record)) << "\n";
    }
    return true; // Recompute complete-group features after every union.
  }
  return false;
}

double UBAwareMaxParallelAnalyzer::fusionScore(int producerGroupId,
                                                int consumerGroupId,
                                                int producerIndex) {
  emitIncrementalFeatures(producerGroupId, consumerGroupId);
  auto &consumerGroup = AllFusedGroupBlocks[consumerGroupId];
  Operation *const candidateOp = opsInBlock[producerIndex];

  double benefit;
  if (useCostFixes()) {
    // Score the entire actual groups, including phase two; no 1e6 bypass.
    auto &producerGroup = AllFusedGroupBlocks[producerGroupId];
    DenseSet<Operation *> producerSet(producerGroup.begin(), producerGroup.end());
    DenseSet<Operation *> consumerSet(consumerGroup.begin(), consumerGroup.end());
    benefit = maxParallelBenefit(producerSet, consumerSet);
  } else if (isa<hfusion::CastOp>(candidateOp)) {
    benefit = kStrongBenefit;
  } else if (stage == 1) {
    DenseSet<Operation *> candidateOpGroup;
    candidateOpGroup.insert(candidateOp);
    DenseSet<Operation *> consumerSet(consumerGroup.begin(),
                                      consumerGroup.end());
    benefit = maxParallelBenefit(candidateOpGroup, consumerSet);
  } else {
    benefit = kStrongBenefit;
  }
  if (benefit <= 0.0)
    return benefit;
  if (ubBudgetBytes_ <= 0)
    return benefit;

  auto pIt = AllFusedGroupBlocks.find(producerGroupId);
  if (pIt == AllFusedGroupBlocks.end())
    return benefit;
  auto cIt = AllFusedGroupBlocks.find(consumerGroupId);
  if (cIt == AllFusedGroupBlocks.end())
    return benefit;

  int64_t mergedBytes = estimateMergedGroupBytes(pIt->second, cIt->second);
  double ubPressure =
      static_cast<double>(mergedBytes) / static_cast<double>(ubBudgetBytes_);
  if (ubPressure > 1.0) {
    int64_t splitBytes = estimateSplitCostBytes(pIt->second, cIt->second);
    if (splitBytes > mergedBytes)
      ubPressure = 1.0;
    else
      return -std::numeric_limits<double>::infinity();
  }

  UnifiedFusionScoringParams params;
  return computeUnifiedFusionScore(benefit, ubPressure, params);
}

bool UBAwareMaxParallelAnalyzer::canFuseGroups(int producerGroupId,
                                                int consumerGroupId,
                                                int producerIndex) {
  if (structuralActive_) {
    auto delta = boundarySaving(producerGroupId, consumerGroupId);
    return delta && delta->first > 0 &&
           isUBFeasible(producerGroupId, consumerGroupId);
  }
  double score = fusionScore(producerGroupId, consumerGroupId, producerIndex);
  return score > 0.0;
}

bool UBAwareMaxParallelAnalyzer::tryFuseGroups(int producerIndex,
                                                int consumerIndex,
                                                int producerGroupId,
                                                int consumerGroupId) {
  if (!VFFusionAnalyzerBase::isFusible(producerIndex, consumerIndex)) {
    emitDecision(producerIndex, consumerIndex, "base-legality-or-cost", false);
    return false;
  }
  if (!canFuseGroups(producerGroupId, consumerGroupId, producerIndex)) {
    emitDecision(producerIndex, consumerIndex, "cost", false);
    return false;
  }
  if (!VFFusionAnalyzerBase::fuseIndexWith(producerIndex, consumerIndex)) {
    emitDecision(producerIndex, consumerIndex, "union", false);
    return false;
  }
  // Preserve only an already accepted, structurally guarded edge across the
  // second (AutoVectorizeV2) planner. The default/legacy mode never creates
  // these markers. Outlining clones them; losing either marker fails closed.
  if (isGuardedReductionEpilogue(producerIndex, consumerIndex)) {
    auto *producer = opsInBlock[producerIndex];
    auto *consumer = opsInBlock[consumerIndex];
    auto function = producer->getParentOfType<func::FuncOp>();
    std::string identity = function.getSymName().str() + ":" +
        std::to_string(diagnosticBlockOrdinal_) + ":" +
        std::to_string(producerIndex) + ":" + std::to_string(consumerIndex);
    auto marker = StringAttr::get(producer->getContext(), identity);
    producer->setAttr("hfusion.vf_preserve_reduction_edge", marker);
    consumer->setAttr("hfusion.vf_preserve_reduction_edge", marker);
  }
  emitDecision(producerIndex, consumerIndex, "merge", true);
  return mergeGroups(producerGroupId, consumerGroupId);
}

bool UBAwareMaxParallelAnalyzer::isFusibleImpl(int xIndex, int yIndex) {
  Operation *xOp = opsInBlock[xIndex];
  Operation *yOp = opsInBlock[yIndex];
  if (!isInFusionWhiteList(xOp) || !isInFusionWhiteList(yOp))
    return false;
  if (!opToGroupIndex.contains(xOp) || !opToGroupIndex.contains(yOp))
    return false;
  int pId = opToGroupIndex[xOp];
  int cId = opToGroupIndex[yOp];
  if (pId == cId)
    return true;
  if (!areFusibleOps(xIndex, yIndex))
    return false;

  auto &pGroup = AllFusedGroupBlocks[pId];
  auto &cGroup = AllFusedGroupBlocks[cId];

  // Fast path: if ALL ops in producer group have zero compute, fuse
  bool allZeroCompute = llvm::all_of(
      pGroup, [](Operation *op) { return getComputeOpCount(op) == 0; });
  if (allZeroCompute && !pGroup.empty()) {
    LDBG("producer group all zero compute op, fuse");
    return isUBFeasible(pId, cId);
  }

  // Fast path: if producer or consumer group are ALL reshape ops, fuse
  bool producerAllReshape = llvm::all_of(pGroup, isReshapeOp);
  bool consumerAllReshape = llvm::all_of(cGroup, isReshapeOp);
  if ((producerAllReshape || consumerAllReshape) && !pGroup.empty() &&
      !cGroup.empty()) {
    LDBG("producer or consumer group all reshape Op, fuse");
    return isUBFeasible(pId, cId);
  }

  if (canFuseGroups(pId, cId, xIndex))
    return true;
  return false;
}

bool UBAwareMaxParallelAnalyzer::fuseIOBoundGroupsWithNearestConsumer() {
  bool hasFused = false;
  bool madeProgress = true;
  while (madeProgress) {
    madeProgress = false;
    std::vector<int> ioBoundIds;
    for (auto &[id, ops] : AllFusedGroupBlocks)
      if (!ops.empty() && isIOBoundGroup(id))
        ioBoundIds.push_back(id);
    for (int pId : ioBoundIds) {
      auto &pGroup = AllFusedGroupBlocks[pId];
      if (pGroup.empty())
        continue;
      int bestCId = -1;
      std::vector<OpOperand *> bestUses;
      for (auto *op : pGroup) {
        for (auto &use : op->getUses()) {
          Operation *user = use.getOwner();
          if (!opToGroupIndex.contains(user))
            continue;
          int cId = opToGroupIndex[user];
          if (cId == pId)
            continue;
          if (!isInFusionWhiteList(user))
            continue;
          bestCId = cId;
          bestUses.push_back(&use);
        }
      }
      if (bestCId < 0)
        continue;
      for (OpOperand *use : bestUses) {
        Operation *consumerOp = use->getOwner();
        if (!opToGroupIndex.contains(consumerOp))
          continue;
        int cId = opToGroupIndex[consumerOp];
        if (cId == pId)
          continue;
        if (!areFusibleOps(opToIndex.at(*pGroup.begin()),
                           opToIndex.at(consumerOp)))
          continue;
        if (tryFuseGroups(opToIndex.at(*pGroup.begin()),
                          opToIndex.at(consumerOp), pId, cId)) {
          hasFused = true;
          madeProgress = true;
          break;
        }
      }
      if (madeProgress)
        break;
    }
  }
  return hasFused;
}

void UBAwareMaxParallelAnalyzer::printValidGroupCount() {
  int64_t count = 0;
  for (auto &[id, ops] : AllFusedGroupBlocks)
    if (!ops.empty())
      count++;
  LDBG("Total valid groups: " << count);
}

LogicalResult UBAwareMaxParallelAnalyzer::fuseImpl(Block &block) {
  LDBG("UBAwareMaxParallel fusing with UB budget " << ubBudgetBytes_
                                                    << " bytes");
  initialize(block);
  // New flag affects only the full v2 mode. Unknown/non-compute cases are
  // deferred to the unchanged R1 phases below, never assigned zero cost.
  structuralActive_ = option.structuralBoundaryRanking && useCostFixes();
  if (structuralActive_) {
    stage = 3;
    while (fuseBestBoundarySaving(block)) {}
    structuralActive_ = false;
  }
  stage = 1;

  // Phase 1: reverse-traversal producer-consumer fusion with cost-model scoring
  while (fuseProducerConsumerImpl(block)) {
  }

  // Phase 2: merge remaining IO-bound groups
  stage = 2;
  if (fuseIOBoundGroupsWithNearestConsumer())
    LDBG("=== Phase 2: find IO bound group to be merged ===");
  printValidGroupCount();
  return success();
}

} // namespace mlir::analysis
