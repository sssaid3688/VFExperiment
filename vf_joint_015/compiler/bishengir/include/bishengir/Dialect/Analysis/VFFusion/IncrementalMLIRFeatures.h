// SPDX-License-Identifier: Apache-2.0
// Opt-in R2 feature extraction. This adapter never asserts a lowering proof.
#ifndef BISHENGIR_VFFUSION_INCREMENTAL_MLIR_FEATURES_H
#define BISHENGIR_VFFUSION_INCREMENTAL_MLIR_FEATURES_H

#include "bishengir/Dialect/Analysis/VFFusion/IncrementalCostCalibration.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AsmState.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include <cstdlib>
#include <memory>

namespace mlir::analysis::vfmodel {

inline std::string sha256(llvm::StringRef text) {
  auto digest = llvm::SHA256::hash(llvm::ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(text.data()), text.size()));
  return llvm::toHex(digest, true);
}

inline std::string printStable(Operation *op) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  op->print(stream, OpPrintingFlags().useLocalScope().printGenericOpForm());
  return text;
}

struct IncrementalSession {
  std::optional<Calibration> calibration;
  std::string calibrationReason = "fallback-r1:no-calibration";
  std::string target, compilerSha256, inputIRSha256, calibrationSha256;
};

// Explicit experimental opt-in. Files are read once per VF pass invocation;
// nothing is read and no diagnostic is emitted in the normal compiler path.
// No untrusted JSON field is accepted as a resource or PlanMemory proof.
inline std::shared_ptr<const IncrementalSession>
loadIncrementalSession(Operation *module, llvm::StringRef target) {
  const char *enabled = std::getenv("BISHENGIR_VF_R2_FEATURES");
  if (!enabled || llvm::StringRef(enabled) != "1")
    return nullptr;
  auto session = std::make_shared<IncrementalSession>();
  session->target = target.str();
  session->inputIRSha256 = sha256(printStable(module));
  static int executableAnchor;
  auto executable = llvm::sys::fs::getMainExecutable("", &executableAnchor);
  if (auto buffer = llvm::MemoryBuffer::getFile(executable))
    session->compilerSha256 = sha256((*buffer)->getBuffer());
  const char *path = std::getenv("BISHENGIR_VF_R2_CALIBRATION");
  if (!path || !*path)
    return session;
  auto document = llvm::MemoryBuffer::getFile(path);
  if (!document) {
    session->calibrationReason = "fallback-r1:calibration-file-unreadable";
    return session;
  }
  session->calibrationSha256 = sha256((*document)->getBuffer());
  auto parsed = parseCalibrationOnce((*document)->getBuffer());
  session->calibration = std::move(parsed.calibration);
  session->calibrationReason = std::move(parsed.reason);
  if (session->calibration &&
      (session->target.empty() || session->compilerSha256.empty() ||
       session->calibration->target != session->target ||
       session->calibration->compilerIdentity != session->compilerSha256)) {
    session->calibration.reset();
    session->calibrationReason =
        "fallback-r1:target-or-compiler-identity-mismatch";
  }
  return session;
}

inline Count staticTripCount(scf::ForOp loop) {
  auto constant = [](Value value) -> std::optional<int64_t> {
    auto op = value.getDefiningOp<arith::ConstantOp>();
    if (!op)
      return std::nullopt;
    auto attr = dyn_cast<IntegerAttr>(op.getValue());
    if (!attr || attr.getValue().getBitWidth() > 64)
      return std::nullopt;
    return attr.getInt();
  };
  auto lower = constant(loop.getLowerBound());
  auto upper = constant(loop.getUpperBound());
  auto step = constant(loop.getStep());
  if (!lower || !upper || !step || *step <= 0)
    return std::nullopt;
  if (*upper <= *lower)
    return uint64_t{0};
  // Unsigned subtraction is exact even when the signed difference overflows.
  uint64_t distance = uint64_t(*upper) - uint64_t(*lower);
  return distance / uint64_t(*step) +
         uint64_t(distance % uint64_t(*step) != 0);
}

inline Count enclosingInvocations(Block &block) {
  Count result = uint64_t{1};
  for (Operation *op = block.getParentOp(); op; op = op->getParentOp()) {
    if (auto loop = dyn_cast<scf::ForOp>(op))
      result = checkedMultiply(result, staticTripCount(loop));
    else if (op->getName().getStringRef().starts_with("scf.") ||
             op->getName().getStringRef().starts_with("affine."))
      return std::nullopt; // Conditional execution, while and affine not guessed.
  }
  return result;
}

inline Count typeBytes(Type type, uint64_t alignment) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasRank())
    return shaped ? std::nullopt : Count(uint64_t{0});
  Type element = shaped.getElementType();
  if (!element.isIntOrFloat())
    return std::nullopt;
  std::vector<int64_t> shape(shaped.getShape().begin(), shaped.getShape().end());
  return alignedBytes(shape, element.getIntOrFloatBitWidth(), alignment);
}

inline std::string typeName(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type))
    type = shaped.getElementType();
  std::string name;
  llvm::raw_string_ostream stream(name);
  type.print(stream);
  return name;
}

struct ExtractedRegion {
  RegionInfo region;
  llvm::DenseMap<Operation *, Id> operationIds;
  std::vector<std::string> uncertainty;
};

// The complete block is traversed in lexical order. Non-candidate operations
// still count as external consumers, so shared outputs stay materialized.
// DPS tensor.empty operands are allocation destinations, not input traffic.
// Other DPS init values are kept unless a linalg payload proves them unused.
inline ExtractedRegion extractMLIRRegion(Block &block, uint64_t alignment) {
  ExtractedRegion extracted;
  auto &region = extracted.region;
  region.groupInvocationCount = enclosingInvocations(block);
  llvm::DenseMap<Value, Id> valueIds;
  Id nextValue = 0, nextOperation = 0;
  for (Operation &op : block)
    extracted.operationIds[&op] = nextOperation++;
  auto rememberValue = [&](Value value) -> Id {
    auto found = valueIds.find(value);
    if (found != valueIds.end())
      return found->second;
    Id id = nextValue++;
    valueIds[value] = id;
    ValueInfo info{id, typeBytes(value.getType(), alignment), Storage::Unknown,
                   std::nullopt, std::nullopt, false};
    if (!isa<ShapedType>(value.getType())) {
      info.storage = Storage::Scalar;
      info.scalarOrigin = ScalarOrigin::Unknown;
      if (value.getDefiningOp<arith::ConstantOp>())
        info.scalarOrigin = ScalarOrigin::Constant;
      else if (value.getDefiningOp<tensor::ExtractOp>())
        info.scalarOrigin = ScalarOrigin::TensorExtract;
      else if (auto argument = dyn_cast<BlockArgument>(value))
        if (auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp()))
          if (function->hasAttr("hacc.entry"))
            info.scalarOrigin = ScalarOrigin::HostArgument;
    }
    if (Operation *definition = value.getDefiningOp()) {
      auto position = extracted.operationIds.find(definition);
      if (position != extracted.operationIds.end())
        info.definition = position->second;
    }
    for (Operation *user : value.getUsers())
      if (!extracted.operationIds.count(user))
        info.escapesRegion = true;
    region.values.emplace(id, info);
    return id;
  };
  for (Operation &op : block) {
    OperationInfo info;
    info.id = extracted.operationIds.lookup(&op);
    info.executionCount = region.groupInvocationCount;
    auto dps = dyn_cast<DestinationStyleOpInterface>(&op);
    auto linalgOp = dyn_cast<linalg::LinalgOp>(&op);
    for (OpOperand &operand : op.getOpOperands()) {
      bool isInit = dps && dps.isDpsInit(&operand);
      if (isInit && (operand.get().getDefiningOp<tensor::EmptyOp>() ||
                     (linalgOp && !linalgOp.payloadUsesValueFromOperand(&operand))))
        continue;
      info.inputs.push_back(rememberValue(operand.get()));
    }
    // Generic scalar payloads may capture external values without listing
    // them as DPS inputs. Preserve their provenance and boundary participation.
    op.walk([&](Operation *nested) {
      if (nested == &op)
        return;
      for (Value operand : nested->getOperands()) {
        Operation *owner = operand.getDefiningOp();
        if (!owner)
          owner = cast<BlockArgument>(operand).getOwner()->getParentOp();
        if (owner == &op || op.isAncestor(owner))
          continue;
        info.inputs.push_back(rememberValue(operand));
      }
    });
    for (Value result : op.getResults())
      info.outputs.push_back(rememberValue(result));

    if (linalgOp) {
      Count iterations = uint64_t{1};
      for (int64_t extent : linalgOp.getStaticLoopRanges())
        iterations = extent < 0 ? std::nullopt
                               : checkedMultiply(iterations, uint64_t(extent));
      if (op.getNumRegions() != 1 || op.getRegion(0).empty() ||
          !llvm::hasSingleElement(op.getRegion(0))) {
        info.workPerExecution["unknown.linalg-region"] = std::nullopt;
      } else {
        Block &payload = op.getRegion(0).front();
        for (Operation &scalar : payload) {
          if (scalar.hasTrait<OpTrait::IsTerminator>() ||
              isa<arith::ConstantOp>(scalar))
            continue;
          bool reductionCombiner = false;
          bool hasReductionIterator = llvm::any_of(
              linalgOp.getIteratorTypesArray(),
              [](auto iterator) { return linalg::isReductionIterator(iterator); });
          for (Value operand : scalar.getOperands())
            if (auto arg = dyn_cast<BlockArgument>(operand))
              reductionCombiner |= hasReductionIterator &&
                  arg.getOwner() == &payload &&
                  arg.getArgNumber() >= linalgOp.getNumDpsInputs();
          std::string key = reductionCombiner ? "reduce." : "compute.";
          key += scalar.getName().getStringRef().str();
          if (scalar.getNumResults())
            key += "." + typeName(scalar.getResult(0).getType());
          if (scalar.getNumOperands() && scalar.getNumResults() &&
              scalar.getOperand(0).getType() != scalar.getResult(0).getType())
            key += ".from_" + typeName(scalar.getOperand(0).getType());
          auto inserted = info.workPerExecution.emplace(key, uint64_t{0});
          inserted.first->second = checkedAdd(inserted.first->second,
              scalar.getNumRegions() ? Count{} : iterations);
        }
      }
    } else if (!isa<tensor::EmptyOp, arith::ConstantOp>(&op) &&
               !op.hasTrait<OpTrait::IsTerminator>()) {
      // Views, slices, custom HFusion operations and control flow require a
      // lowering contract. They are never priced as zero by omission.
      info.workPerExecution["unknown." + op.getName().getStringRef().str()] =
          std::nullopt;
    }
    region.operations.push_back(std::move(info));
  }
  return extracted;
}

inline llvm::json::Value countJSON(Count value) {
  if (!value || *value > uint64_t(std::numeric_limits<int64_t>::max()))
    return nullptr;
  return int64_t(*value);
}

inline llvm::json::Object featureJSON(const GroupFeatures &features) {
  llvm::json::Object values;
  for (const auto &[name, count] : features.values)
    values[name] = countJSON(count);
  llvm::json::Array members, uncertainty;
  for (Id id : features.members)
    members.push_back(int64_t(id));
  for (const auto &reason : features.uncertainty)
    uncertainty.push_back(reason);
  return llvm::json::Object{{"members", std::move(members)}, {"features", std::move(values)},
          {"uncertainty", std::move(uncertainty)},
          {"peak_ub_bytes", countJSON(features.peakUBBytes)},
          {"peak_vector_register_units", countJSON(features.peakVectorRegisterUnits)}};
}

} // namespace mlir::analysis::vfmodel
#endif
