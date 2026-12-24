// Experimental common memory-planning change; NOT installed in production_007.
// Include after LoopStateSnapshot.inc. Invoke only on a verified UB-capacity
// failure in a transactional retry, then rebuild VFInplaceReuseAnalysis. Never
// invoke eagerly on successful baseline plans; see README.md integration gates.
// Only disjoint, complete, sequential rank-one scratch sweeps are supported.
namespace {
struct VFScratchInterval {
  unsigned argument;
  unsigned firstWrite;
  unsigned lastRead;
};

static bool vfScratchConstant(Value value, int64_t wanted) {
  auto op = value.getDefiningOp<arith::ConstantOp>();
  auto attr = op ? dyn_cast<IntegerAttr>(op.getValue()) : IntegerAttr{};
  return attr && attr.getInt() == wanted;
}

static bool vfScratchType(MemRefType type) {
  return getHIVMAddressSpace(type) == AddressSpace::UB &&
         type.getRank() == 1 && type.hasStaticShape() &&
         type.getDimSize(0) > 0 && type.getLayout().isIdentity() &&
         type.getElementType().isF32() && type.getDimSize(0) % 64 == 0;
}

// No call/async/DMA/unknown effect, nested control flow, or aliased argument
// annotations are permitted. This whitelist is deliberately independent of
// kernel names and VF cost/selection flags.
static bool vfScratchSimpleBody(func::FuncOp fn) {
  if (fn.isExternal() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.getNumResults() || !fn->hasAttr("hivm.vector_function"))
    return false;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i)
    if (auto attrs = fn.getArgAttrDict(i); attrs && !attrs.empty())
      return false;
  bool valid = true;
  fn.walk([&](Operation *op) {
    if (op == fn.getOperation())
      return;
    if (isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
            arith::DivFOp, arith::ExtFOp, arith::TruncFOp, memref::SubViewOp,
            vector::TransferReadOp, vector::TransferWriteOp,
            func::ReturnOp, scf::YieldOp>(op))
      return;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop->getParentOp() == fn.getOperation() &&
          loop.getNumRegionIterArgs() == 0 && loop.getNumResults() == 0)
        return;
    }
    valid = false;
  });
  return valid;
}

// Check the complete access set through exactly one subview; any other use
// rejects the argument. A full write must precede every read, and each transfer
// is one 64-lane chunk in an ordered, top-level 0..N step64 sweep.
static std::optional<VFScratchInterval>
vfScratchInterval(func::FuncOp fn, unsigned argIndex,
                  const DenseMap<Operation *, unsigned> &sweepIndex) {
  Value arg = fn.getArgument(argIndex);
  auto type = dyn_cast<MemRefType>(arg.getType());
  if (!type || !vfScratchType(type))
    return std::nullopt;
  unsigned writes = 0, reads = 0, firstWrite = 0, firstRead = ~0u, lastRead = 0;
  for (OpOperand &use : arg.getUses()) {
    auto view = dyn_cast<memref::SubViewOp>(use.getOwner());
    if (!view || view.getSource() != arg || view.getResult().use_empty())
      return std::nullopt;
    auto loop = dyn_cast<scf::ForOp>(view->getParentOp());
    if (!loop || loop->getParentOp() != fn.getOperation() ||
        !sweepIndex.count(loop.getOperation()) ||
        !vfScratchConstant(loop.getLowerBound(), 0) ||
        !vfScratchConstant(loop.getUpperBound(), type.getDimSize(0)) ||
        !vfScratchConstant(loop.getStep(), 64))
      return std::nullopt;
    OpBuilder b(view);
    SmallVector<OpFoldResult> offsets{loop.getInductionVar()};
    SmallVector<OpFoldResult> sizes{b.getIndexAttr(64)};
    SmallVector<OpFoldResult> strides{b.getIndexAttr(1)};
    if (!isEqualConstantIntOrValueArray(view.getMixedOffsets(), offsets) ||
        !isEqualConstantIntOrValueArray(view.getMixedSizes(), sizes) ||
        !isEqualConstantIntOrValueArray(view.getMixedStrides(), strides))
      return std::nullopt;
    for (OpOperand &access : view.getResult().getUses()) {
      Operation *op = access.getOwner();
      if (op->getBlock() != loop.getBody())
        return std::nullopt;
      ValueRange indices;
      VectorType vectorType;
      Value mask;
      bool write = false;
      AffineMap permutation;
      if (auto r = dyn_cast<vector::TransferReadOp>(op)) {
        if (r.getSource() != view.getResult() || !r.isDimInBounds(0))
          return std::nullopt;
        indices = r.getIndices(); vectorType = r.getVectorType();
        mask = r.getMask(); permutation = r.getPermutationMap();
      } else if (auto w = dyn_cast<vector::TransferWriteOp>(op)) {
        if (w.getSource() != view.getResult() || !w.isDimInBounds(0))
          return std::nullopt;
        indices = w.getIndices(); vectorType = w.getVectorType();
        mask = w.getMask(); permutation = w.getPermutationMap(); write = true;
      } else {
        return std::nullopt;
      }
      if (mask || indices.size() != 1 || !vfScratchConstant(indices[0], 0) ||
          vectorType.getRank() != 1 || vectorType.getDimSize(0) != 64 ||
          vectorType.getElementType() != type.getElementType() ||
          !permutation.isIdentity())
        return std::nullopt;
      unsigned phase = sweepIndex.lookup(loop.getOperation());
      if (write) { ++writes; firstWrite = phase; }
      else { ++reads; firstRead = std::min(firstRead, phase);
             lastRead = std::max(lastRead, phase); }
    }
  }
  if (writes != 1 || !reads || firstWrite >= firstRead)
    return std::nullopt;
  return VFScratchInterval{argIndex, firstWrite, lastRead};
}

static bool vfScratchPrivateAlloc(memref::AllocOp alloc, func::CallOp call) {
  if (!alloc || alloc->getBlock() != call->getBlock() ||
      !alloc->isBeforeInBlock(call) || !alloc.getDynamicSizes().empty() ||
      !alloc.getSymbolOperands().empty() || !alloc.getResult().hasOneUse() ||
      alloc.getResult().use_begin()->getOwner() != call.getOperation())
    return false;
  // A memory_unique snapshot, multi-buffer mark, or any unknown allocation
  // policy is never merged. Require a concrete matching alignment as well.
  if (!alloc->getAttrOfType<IntegerAttr>("alignment"))
    return false;
  for (NamedAttribute attr : alloc->getAttrs())
    if (attr.getName().getValue() != "alignment" &&
        attr.getName().getValue() != "operandSegmentSizes")
      return false;
  return true;
}

static unsigned coalesceVFLocalScratch(ModuleOp module, func::FuncOp failedCaller,
    std::vector<ScratchMergeReceipt> &receipts) {
  SmallVector<func::CallOp> calls;
  failedCaller.walk([&](func::CallOp call) { calls.push_back(call); });
  unsigned merged = 0;
  for (func::CallOp call : calls) {
    auto fn = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!fn || call.getNumResults() ||
        call.getNumOperands() != fn.getNumArguments() ||
        !vfScratchSimpleBody(fn))
      continue;
    DenseMap<Operation *, unsigned> phases;
    unsigned phase = 0;
    for (Operation &op : fn.getBody().front())
      if (isa<scf::ForOp>(op)) phases[&op] = phase++;
    SmallVector<VFScratchInterval> intervals;
    for (unsigned i = 0; i < fn.getNumArguments(); ++i)
      if (auto interval = vfScratchInterval(fn, i, phases))
        intervals.push_back(*interval);
    // One disjoint pair per call per invocation. This avoids needing a union
    // of already-aliased intervals, and suffices for the observed UB overflow.
    bool done = false;
    for (const auto &left : intervals) {
      for (const auto &right : intervals) {
        if (left.lastRead >= right.firstWrite)
          continue;
        Value a = call.getOperand(left.argument), b = call.getOperand(right.argument);
        auto aa = a.getDefiningOp<memref::AllocOp>();
        auto bb = b.getDefiningOp<memref::AllocOp>();
        if (a == b || a.getType() != b.getType() ||
            !vfScratchPrivateAlloc(aa, call) || !vfScratchPrivateAlloc(bb, call) ||
            aa->getAttr("alignment") != bb->getAttr("alignment"))
          continue;
        // The backend can attach noalias to each VF pointer argument. Merely
        // passing the same allocation twice would violate that contract even
        // for disjoint phase lifetimes. Clone for this call and merge the SSA
        // formal argument, so the backend sees only one scratch pointer.
        auto mergedFn = cast<func::FuncOp>(fn->clone());
        mergedFn.setName(fn.getName().str() + "__scratch_reuse");
        mergedFn.getArgument(right.argument).replaceAllUsesWith(
            mergedFn.getArgument(left.argument));
        mergedFn.eraseArgument(right.argument);
        SymbolTable symbols(module);
        StringAttr newName = symbols.insert(mergedFn);
        call->setAttr("callee", FlatSymbolRefAttr::get(module.getContext(),
                                                      newName.getValue()));
        call->eraseOperand(right.argument);
        auto type = cast<MemRefType>(a.getType());
        receipts.push_back({failedCaller.getName().str(), fn.getName().str(),
            newName.getValue().str(), left.argument, right.argument,
            left.lastRead, right.firstWrite,
            static_cast<uint64_t>(type.getDimSize(0)) * 4,
            static_cast<uint64_t>(aa->getAttrOfType<IntegerAttr>("alignment").getInt())});
        bb.erase();
        ++merged;
        llvm::errs() << "VF_LOCAL_SCRATCH_REUSE callee=" << call.getCallee()
                     << " args=" << left.argument << "," << right.argument
                     << " proof=disjoint-complete-ordered-sweeps\n";
        done = true; break;
      }
      if (done) break;
    }
  }
  return merged;
}
} // namespace
