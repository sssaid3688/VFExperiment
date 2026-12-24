// Common memory-planning correctness repair. This is not a VF cost candidate.
// Loop-carried pointer equivalence does not imply that two generations can
// overwrite one another before the previous generation's last read.
namespace {

static Value loopStateRoot(Value value) {
  while (auto view = value.getDefiningOp<memref::SubViewOp>())
    value = view.getSource();
  return value;
}

static bool loopStateSameSlice(Value lhs, Value rhs) {
  auto left = lhs.getDefiningOp<memref::SubViewOp>();
  auto right = rhs.getDefiningOp<memref::SubViewOp>();
  if (!left && !right)
    return isa<BlockArgument>(lhs) && isa<BlockArgument>(rhs);
  if (!left || !right)
    return false;
  return isEqualConstantIntOrValueArray(left.getMixedOffsets(), right.getMixedOffsets()) &&
         isEqualConstantIntOrValueArray(left.getMixedSizes(), right.getMixedSizes()) &&
         isEqualConstantIntOrValueArray(left.getMixedStrides(), right.getMixedStrides()) &&
         loopStateSameSlice(left.getSource(), right.getSource());
}

// Reject stores, unknown users, reinterpretation and escaping aliases. The
// snapshot may replace only a genuinely read-only old-state argument.
static bool loopStateReadOnly(Value value) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (auto read = dyn_cast<vector::TransferReadOp>(user)) {
      if (read.getSource() != value)
        return false;
      continue;
    }
    if (auto view = dyn_cast<memref::SubViewOp>(user)) {
      if (view.getSource() != value || !loopStateReadOnly(view.getResult()))
        return false;
      continue;
    }
    if (isa<memref::DimOp>(user))
      continue;
    return false;
  }
  return true;
}

static bool loopStateConstant(Value value, int64_t expected) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  return integer && integer.getInt() == expected;
}

// Restricted AV2 commonly emits one complete row/column sweep per operation.
// Distinct sweeps have distinct induction SSA values, so same-block matching
// alone cannot see their definite full-buffer overwrite. Prove exact complete
// coverage rather than relying on the textual order of arbitrary nested ops.
static scf::ForOp loopStateFullSweep(Operation *op, Value source,
                                     ValueRange indices, VectorType vectorType,
                                     Value mask) {
  if (mask || vectorType.getRank() != 2 || vectorType.getDimSize(0) != 1 ||
      vectorType.getDimSize(1) != 64 || indices.size() != 2 ||
      !loopStateConstant(indices[0], 0) || !loopStateConstant(indices[1], 0))
    return {};
  auto view = source.getDefiningOp<memref::SubViewOp>();
  if (!view || !isa<BlockArgument>(view.getSource()))
    return {};
  auto type = dyn_cast<MemRefType>(view.getSource().getType());
  auto columns = dyn_cast<scf::ForOp>(op->getParentOp());
  auto rows = columns ? dyn_cast<scf::ForOp>(columns->getParentOp()) : scf::ForOp{};
  if (!type || !rows || !isa<func::FuncOp>(rows->getParentOp()) ||
      !loopStateConstant(rows.getLowerBound(), 0) ||
      !loopStateConstant(rows.getUpperBound(), type.getDimSize(0)) ||
      !loopStateConstant(rows.getStep(), 1) ||
      !loopStateConstant(columns.getLowerBound(), 0) ||
      !loopStateConstant(columns.getUpperBound(), type.getDimSize(1)) ||
      !loopStateConstant(columns.getStep(), 64))
    return {};
  OpBuilder b(op);
  SmallVector<OpFoldResult> offsets{rows.getInductionVar(), columns.getInductionVar()};
  SmallVector<OpFoldResult> sizes{b.getIndexAttr(1), b.getIndexAttr(64)};
  SmallVector<OpFoldResult> strides{b.getIndexAttr(1), b.getIndexAttr(1)};
  if (!isEqualConstantIntOrValueArray(view.getMixedOffsets(), offsets) ||
      !isEqualConstantIntOrValueArray(view.getMixedSizes(), sizes) ||
      !isEqualConstantIntOrValueArray(view.getMixedStrides(), strides))
    return {};
  return rows;
}

// Require a concrete same-tile write-before-read hazard. Failure of a general
// reuse proof alone is deliberately insufficient: safe register-SSA versions
// must not gain an unnecessary copy, even if they read old state more than once.
static bool loopStateHasOverwrite(func::FuncOp callee, unsigned oldIndex,
                                  unsigned newIndex) {
  Value oldArg = callee.getArgument(oldIndex);
  Value newArg = callee.getArgument(newIndex);
  if (!loopStateReadOnly(oldArg))
    return false;
  SmallVector<vector::TransferReadOp> reads;
  SmallVector<vector::TransferWriteOp> writes;
  callee.walk([&](vector::TransferReadOp op) {
    if (loopStateRoot(op.getSource()) == oldArg)
      reads.push_back(op);
  });
  callee.walk([&](vector::TransferWriteOp op) {
    if (loopStateRoot(op.getSource()) == newArg)
      writes.push_back(op);
  });
  for (auto write : writes)
    for (auto read : reads) {
      if (write->getBlock() == read->getBlock() &&
          write->isBeforeInBlock(read) &&
          llvm::equal(write.getIndices(), read.getIndices()) &&
          write.getPermutationMap() == read.getPermutationMap() &&
          write.getVectorType() == read.getVectorType() &&
          loopStateSameSlice(write.getSource(), read.getSource()))
        return true;
      auto writeSweep = loopStateFullSweep(write, write.getSource(), write.getIndices(),
                                           write.getVectorType(), write.getMask());
      auto readSweep = loopStateFullSweep(read, read.getSource(), read.getIndices(),
                                          read.getVectorType(), read.getMask());
      if (writeSweep && readSweep && writeSweep != readSweep &&
          writeSweep->getBlock() == readSweep->getBlock() &&
          writeSweep->isBeforeInBlock(readSweep) &&
          write.getPermutationMap() == read.getPermutationMap())
        return true;
    }
  return false;
}

static func::FuncOp loopStateCopyVF(ModuleOp module, MemRefType type,
                                   func::FuncOp original) {
  std::string name = "__hivm_loop_state_snapshot_f32_" +
      std::to_string(type.getDimSize(0)) + "x" +
      std::to_string(type.getDimSize(1));
  if (auto existing = module.lookupSymbol<func::FuncOp>(name))
    return existing;
  OpBuilder builder(module.getContext());
  builder.setInsertionPointToEnd(module.getBody());
  Location loc = original.getLoc();
  auto fn = builder.create<func::FuncOp>(
      loc, name, builder.getFunctionType({type, type}, {}));
  fn->setAttr("hivm.vector_function", builder.getUnitAttr());
  fn->setAttr("hivm.storage_aligned", builder.getUnitAttr());
  fn->setAttr("no_inline", builder.getUnitAttr());
  fn->setAttr("hivm.loop_state_snapshot", builder.getUnitAttr());
  if (auto core = original->getAttr("hivm.func_core_type"))
    fn->setAttr("hivm.func_core_type", core);
  Block *body = fn.addEntryBlock();
  builder.setInsertionPointToStart(body);
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value rows = builder.create<arith::ConstantIndexOp>(loc, type.getDimSize(0));
  Value cols = builder.create<arith::ConstantIndexOp>(loc, type.getDimSize(1));
  Value width = builder.create<arith::ConstantIndexOp>(loc, 64);
  Value padding = builder.create<arith::ConstantOp>(
      loc, builder.getF32FloatAttr(0.0));
  auto rowLoop = builder.create<scf::ForOp>(loc, zero, rows, one);
  builder.setInsertionPointToStart(rowLoop.getBody());
  auto colLoop = builder.create<scf::ForOp>(loc, zero, cols, width);
  builder.setInsertionPointToStart(colLoop.getBody());
  auto vectorType = VectorType::get({64}, builder.getF32Type());
  SmallVector<Value> indices{rowLoop.getInductionVar(), colLoop.getInductionVar()};
  Value v = builder.create<vector::TransferReadOp>(
      loc, vectorType, body->getArgument(0), indices, padding,
      ArrayRef<bool>{true});
  builder.create<vector::TransferWriteOp>(
      loc, v, body->getArgument(1), indices, ArrayRef<bool>{true});
  builder.setInsertionPointToEnd(body);
  builder.create<func::ReturnOp>(loc);
  return fn;
}

static void preserveUnsafeLoopStateGenerations(ModuleOp module) {
  SmallVector<scf::ForOp> loops;
  for (auto fn : module.getOps<func::FuncOp>())
    if (!hivm::isVF(fn) && !hacc::utils::isHost(fn))
      fn.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  unsigned repaired = 0;
  for (auto loop : loops) {
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    for (auto [stateIndex, oldState] : llvm::enumerate(loop.getRegionIterArgs())) {
      auto type = dyn_cast<MemRefType>(oldState.getType());
      if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
          !type.getLayout().isIdentity() || !type.getElementType().isF32() ||
          type.getDimSize(0) <= 0 || type.getDimSize(1) <= 0 ||
          type.getDimSize(1) % 64 || getHIVMAddressSpace(type) != AddressSpace::UB)
        continue;
      auto initial = loop.getInitArgs()[stateIndex].getDefiningOp<memref::AllocOp>();
      auto next = yield.getOperand(stateIndex).getDefiningOp<memref::AllocOp>();
      if (!initial || !next || initial == next ||
          next->getBlock() != loop.getBody() || next.getType() != type ||
          !oldState.hasOneUse())
        continue;
      auto call = dyn_cast<func::CallOp>(*oldState.getUsers().begin());
      if (!call || !hivm::isVFCall(call) || call->getBlock() != loop.getBody())
        continue;
      if (llvm::any_of(next->getUsers(), [&](Operation *user) {
            return user != call.getOperation() && user != yield.getOperation();
          }))
        continue;
      unsigned oldIndex = 0, newIndex = 0, oldCount = 0, newCount = 0;
      for (auto [i, operand] : llvm::enumerate(call.getOperands())) {
        if (operand == oldState) { oldIndex = i; ++oldCount; }
        if (operand == next.getResult()) { newIndex = i; ++newCount; }
      }
      if (oldCount != 1 || newCount != 1)
        continue;
      auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (!callee || callee.empty() || !loopStateHasOverwrite(callee, oldIndex, newIndex))
        continue;
      func::FuncOp copy = loopStateCopyVF(module, type, callee);
      OpBuilder builder(call);
      Location loc = call.getLoc();
      auto snapshot = builder.create<memref::AllocOp>(loc, type);
      snapshot->setAttr("alignment", builder.getI64IntegerAttr(64));
      snapshot->setAttr("hivm.loop_state_snapshot", builder.getUnitAttr());
      // Never let copy in-place reuse silently reintroduce the bad alias. The
      // selected unsafe state is deliberately distinct for its entire lifetime.
      auto mark = builder.create<annotation::MarkOp>(
          loc, snapshot, ValueRange{}, builder.getArrayAttr({}));
      mark->setAttr(hivm::HIVMMemoryUniqueAttr::getMnemonic(), builder.getUnitAttr());
      auto copyCall = builder.create<func::CallOp>(
          loc, copy, ValueRange{oldState, snapshot});
      copyCall->setAttr("hivm.vector_function", builder.getUnitAttr());
      copyCall->setAttr("no_inline", builder.getUnitAttr());
      call->setOperand(oldIndex, snapshot);
      ++repaired;
    }
  }
  if (repaired)
    llvm::errs() << "LOOP_STATE_SNAPSHOT repaired=" << repaired << "\n";
}
} // namespace
