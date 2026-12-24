// Local proposal: intentionally not a change to the shared alias utilities.
// This file has NOT been compiled or run through the native MLIR test runner.
// The caller retains the old conversion whenever any proof below fails.

struct RecoveredCollapsedLoadPad {
  Value value;
};

// A one-dimensional allocation or a row with only a leading unit dimension.
// In particular, do not reinterpret a general strided/transpose view as a
// contiguous DMA prefix. An unknown offset or stride is not a proof.
static bool isZeroOffsetContiguousRow(Value value) {
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || !type.getElementType().isF16() || type.getRank() < 1 ||
      type.getRank() > 2)
    return false;
  if (type.getRank() == 2 && type.getDimSize(0) != 1)
    return false;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(getStridesAndOffset(type, strides, offset)))
    return false;
  return offset == 0 && strides.back() == 1;
}

// No calls, SCF arguments/results, reinterpret casts or multi-source tracing.
// A bounded iterative walk also makes a malformed cyclic graph fail closed.
static std::optional<Value> traceCollapsedPrefixAllocation(Value dst) {
  if (!dst.getDefiningOp<memref::CollapseShapeOp>())
    return std::nullopt;
  auto finalType = dyn_cast<MemRefType>(dst.getType());
  if (!finalType || finalType.getRank() != 1)
    return std::nullopt;
  SmallVector<Value> visited;
  Value current = dst;
  unsigned subviews = 0;
  for (unsigned depth = 0; depth != 64; ++depth) {
    if (llvm::is_contained(visited, current) ||
        !isZeroOffsetContiguousRow(current))
      return std::nullopt;
    visited.push_back(current);
    auto type = cast<MemRefType>(current.getType());
    if (type.getMemorySpace() != finalType.getMemorySpace())
      return std::nullopt;
    if (current.getDefiningOp<memref::AllocOp>()) {
      // Rounding a valid prefix up to a 32-byte DMA block stays in this alloc.
      // Dynamic valid lengths are allowed; dynamic allocation capacity is not.
      if (subviews != 1 || !type.hasStaticShape() ||
          type.getNumElements() <= 0 || type.getNumElements() % 16 != 0)
        return std::nullopt;
      return current;
    }
    if (auto collapse = current.getDefiningOp<memref::CollapseShapeOp>()) {
      current = collapse.getSrc();
      continue;
    }
    if (auto expand = current.getDefiningOp<memref::ExpandShapeOp>()) {
      current = expand.getSrc();
      continue;
    }
    if (auto view = current.getDefiningOp<memref::SubViewOp>()) {
      if (++subviews != 1)
        return std::nullopt;
      for (OpFoldResult offset : view.getMixedOffsets()) {
        auto constant = getConstantIntValue(offset);
        if (!constant || *constant != 0)
          return std::nullopt;
      }
      for (OpFoldResult stride : view.getMixedStrides()) {
        auto constant = getConstantIntValue(stride);
        if (!constant || *constant != 1)
          return std::nullopt;
      }
      current = view.getSource();
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

// The existing pad_const is a compiler-produced padding contract. Require its
// value to be usable at the load without moving either the load or a definition.
// Support the original conditional-fill shape, not arbitrary control flow.
static bool isOrderedPadInitialization(annotation::MarkOp mark,
                                       Operation *initialization,
                                       memref::CopyOp copy) {
  if (mark->getBlock() != initialization->getBlock() ||
      !mark->isBeforeInBlock(initialization))
    return false;
  if (initialization->getBlock() == copy->getBlock())
    return initialization->isBeforeInBlock(copy);
  auto conditional = dyn_cast<scf::IfOp>(initialization->getParentOp());
  if (!conditional || conditional->getBlock() != copy->getBlock() ||
      !conditional->isBeforeInBlock(copy) ||
      initialization->getBlock() != &conditional.getThenRegion().front() ||
      !conditional.getElseRegion().empty())
    return false;
  // Exactly this mark and fill (plus the terminator) in the conditional body.
  // Do not turn a contract behind additional control/data effects into one
  // that is unconditionally applicable to the following copy.
  for (Operation &op : conditional.getThenRegion().front())
    if (&op != mark.getOperation() && &op != initialization &&
        !isa<scf::YieldOp>(op))
      return false;
  return true;
}

static std::optional<RecoveredCollapsedLoadPad>
recoverCollapsedLoadPad(memref::CopyOp copy) {
  auto maybeRoot = traceCollapsedPrefixAllocation(copy.getTarget());
  if (!maybeRoot)
    return std::nullopt;
  Value root = *maybeRoot;
  auto function = copy->getParentOfType<func::FuncOp>();
  if (!function)
    return std::nullopt;
  DominanceInfo dominance(function);

  // Search every alias user, not only the destination's defining chain. The
  // first version requires exactly one copy on this allocation. An already
  // lowered load/copy/store also rejects it, so greedy rewrite order cannot
  // make an original multi-copy allocation appear to have only one copy.
  SmallVector<Value> pending{root};
  SmallVector<Value> visited;
  SmallVector<Operation *> seenUsers;
  annotation::MarkOp paddingMark;
  Operation *initialization = nullptr;
  unsigned copies = 0;
  while (!pending.empty()) {
    Value alias = pending.pop_back_val();
    if (llvm::is_contained(visited, alias))
      continue;
    if (visited.size() >= 128)
      return std::nullopt;
    visited.push_back(alias);
    for (Operation *user : alias.getUsers()) {
      if (llvm::is_contained(seenUsers, user))
        continue;
      if (seenUsers.size() >= 256)
        return std::nullopt;
      seenUsers.push_back(user);
      if (auto view = dyn_cast<memref::SubViewOp>(user)) {
        pending.push_back(view.getResult());
        continue;
      }
      if (auto view = dyn_cast<memref::CollapseShapeOp>(user)) {
        pending.push_back(view.getResult());
        continue;
      }
      if (auto view = dyn_cast<memref::ExpandShapeOp>(user)) {
        pending.push_back(view.getResult());
        continue;
      }
      if (auto existingCopy = dyn_cast<memref::CopyOp>(user)) {
        if (++copies != 1 || existingCopy != copy ||
            existingCopy.getTarget() != alias)
          return std::nullopt;
        continue;
      }
      if (isa<hivm::LoadOp, hivm::CopyOp, hivm::StoreOp>(user))
        return std::nullopt;
      if (auto mark = dyn_cast<annotation::MarkOp>(user)) {
        if (!mark.isAnnotatedByDynamicAttr("pad_const"))
          continue;
        if (alias != root || paddingMark)
          return std::nullopt;
        paddingMark = mark;
        continue;
      }
      if (isa<memref::DimOp>(user))
        continue;
      if (isa<bufferization::ToTensorOp, memref::DeallocOp>(user)) {
        if (!dominance.properlyDominates(copy.getOperation(), user))
          return std::nullopt;
        continue;
      }
      if (auto call = dyn_cast<func::CallOp>(user)) {
        auto module = function->getParentOfType<ModuleOp>();
        if (!module)
          return std::nullopt;
        auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
        if (alias != root || initialization || call.getNumOperands() != 1 ||
            call.getOperand(0) != root || call.getNumResults() != 0 || !callee ||
            !callee->hasAttr("hfusion.has_fill") ||
            !callee->hasAttr("hivm.vector_function"))
          return std::nullopt;
        initialization = user;
        continue;
      }
      if (isa<linalg::FillOp>(user)) {
        if (alias != root || initialization || user->getNumOperands() != 2 ||
            user->getOperand(1) != root)
          return std::nullopt;
        initialization = user;
        continue;
      }
      // No buffer escape, unclassified write, loop-carried alias, or call.
      return std::nullopt;
    }
  }
  if (copies != 1 || !paddingMark || !initialization)
    return std::nullopt;
  Value pad = paddingMark.getDynamicAttrValue("pad_const");
  auto constant = pad.getDefiningOp<arith::ConstantOp>();
  if (!constant || !isa<FloatAttr>(constant.getValue()) ||
      !pad.getType().isF16() ||
      !dominance.properlyDominates(constant.getOperation(), copy.getOperation()) ||
      !isOrderedPadInitialization(paddingMark, initialization, copy))
    return std::nullopt;
  if (isa<linalg::FillOp>(initialization) &&
      initialization->getOperand(0) != pad)
    return std::nullopt;

  // Do not consume pad_const here. Cleanup runs after all copy rewrites. Do
  // not expose the newly traced root to getUniqueInitInfo: this proposal must
  // not erase the original fill/VF or turn a whole-buffer fill into DMA padding.
  return RecoveredCollapsedLoadPad{pad};
}
