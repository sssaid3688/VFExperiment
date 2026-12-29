// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Complete-plan *candidate* generation. No timing/profile admission happens here.
// The enclosing compiler keeps P0 and chooses among fully lowered candidates.
namespace plan_candidate {
// Mode 1 delays multi-result boundaries. Mode 2 also grows regions in
// consumer-to-producer order. Mode 3 admits pure floating-point abs.
static llvm::cl::opt<unsigned> regionOrder(
    "vf-region-search", llvm::cl::Hidden, llvm::cl::init(0),
    llvm::cl::desc("VF region search: 0 original; 1 delay fan-out; 2 sink first; 3 sink first and abs; 4 add proven copies; 5 abs; 6 abs/copies; 7 sink/copies; 8 sink, copies and scalar offsets; 9 bounded rematerialization"));

static constexpr llvm::StringLiteral kCandidate = "hfusion.vf_plan_candidate";
static constexpr llvm::StringLiteral kSupportRejected =
    "hfusion.vf_plan_support_rejected";

static constexpr llvm::StringLiteral kPreservedStatistic =
    "hfusion.vf_plan_preserve_unit_statistic";

static unsigned scalarBits(Type type) {
  if (type.isF16() || type.isBF16()) return 16;
  if (type.isF32() || type.isInteger(32)) return 32;
  if (type.isInteger(1)) return 1;
  return 0;
}

static bool scalarLegal(Operation &op) {
  if (isa<arith::ConstantOp>(op))
    return op.getNumResults() == 1 && scalarBits(op.getResult(0).getType());
  StringRef n = op.getName().getStringRef();
  bool listed = n == "arith.addf" || n == "arith.subf" || n == "arith.mulf" ||
      n == "arith.divf" || n == "arith.negf" || n == "arith.extf" ||
      n == "arith.truncf" || n == "arith.maximumf" || n == "arith.minimumf" ||
      n == "arith.maxnumf" || n == "arith.minnumf" || n == "arith.cmpf" ||
      n == "arith.select" || n == "arith.andi" || n == "arith.ori" ||
      n == "arith.xori" || n == "math.exp" || n == "math.exp2" ||
      n == "math.log" || n == "math.log2" || n == "math.tanh" ||
      n == "math.sqrt" || n == "math.rsqrt" || (((regionOrder >= 3 && regionOrder <= 6) || (regionOrder == 8 || regionOrder == 9 || regionOrder == 10)) && n == "math.absf");
  if (!listed || op.getNumRegions() || op.getNumResults() != 1 ||
      !scalarBits(op.getResult(0).getType())) return false;
  return llvm::all_of(op.getOperandTypes(), [](Type t) { return scalarBits(t); });
}

// Only static tensor regions and projected maps: no arbitrary indexing, side
// effects, SIMT/Cube instructions, or accumulator removal. Named reductions are
// already generalized by the unchanged restricted preprocessing.
static bool supported(linalg::GenericOp op, bool allowReduction) {
  if (!op.hasPureTensorSemantics() || op->getNumResults() != 1 ||
      op.getNumDpsInits() != 1 || op.getNumLoops() < 1 || op.getNumLoops() > 2 ||
      (!allowReduction && op.getNumReductionLoops()) ||
      scope::utils::isInCubeScope(op) || op->hasAttr("library_call") ||
      op->hasAttr("hfusion.vf_preserve_reduction_edge") ||
      op->hasAttr(kPreservedStatistic)) return false;
  for (Type type : op->getOperandTypes()) {
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      if (!tensor.hasStaticShape() || tensor.getNumElements() < 1 ||
          !scalarBits(tensor.getElementType())) return false;
    } else if (!scalarBits(type)) return false;
  }
  for (AffineMap map : op.getIndexingMapsArray())
    if (!map.isProjectedPermutation(/*allowZeroInResults=*/true)) return false;
  if (!op.getNumReductionLoops() &&
      !op.getBody()->getArguments().back().use_empty()) return false;
  for (Operation &scalar : op.getBody()->without_terminator())
    if (!scalarLegal(scalar)) return false;
  return isa<linalg::YieldOp>(op.getBody()->getTerminator());
}

// Liveness in scalar bit-lanes is a deterministic search feature, NOT the
// physical register-file capacity. Values die at their actual final body use.
static uint64_t livePeak(linalg::GenericOp op) {
  DenseMap<Value, uint64_t> uses;
  for (Operation &body : op.getBody()->getOperations())
    for (Value operand : body.getOperands()) ++uses[operand];
  uint64_t live = 0, peak = 0;
  for (auto &entry : uses) {
    Value value = entry.first;
    Operation *definition = value.getDefiningOp();
    if (!definition || definition->getBlock() != op.getBody())
      live += scalarBits(value.getType());
  }
  peak = live;
  for (Operation &body : op.getBody()->getOperations()) {
    for (Value result : body.getResults())
      if (uses.lookup(result)) live += scalarBits(result.getType());
    peak = std::max(peak, live);
    for (Value operand : body.getOperands()) {
      auto it = uses.find(operand);
      if (it != uses.end() && it->second && --it->second == 0)
        live -= scalarBits(operand.getType());
    }
  }
  return peak;
}

// These operations only construct memref descriptors. Moving a pure tensor
// computation past them cannot reorder a load/store. In actual Triton IR the
// output reinterpret_cast commonly sits between div and the output truncf;
// treating that metadata as a memory barrier leaves an avoidable FP32 UB edge.
// Keep this whitelist narrow: no allocations, copies, calls or tensor users.
static bool descriptorOnly(Operation *op) {
  return isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp>(op);
}

// A producer has tensor semantics and a side-effect-free scalar body.
// Only permit it to move below a newly allocated read-only input bundle.
// The allocation, copy and conversion stay exactly where they were.
// There must be a unique writer, a unique reader, and no storage escape.
static bool isIsolatedInput(Operation *current, Operation *producer,
                            Operation *consumer) {
  auto allocation = dyn_cast<memref::AllocOp>(current);
  if (auto copy = dyn_cast<memref::CopyOp>(current))
    allocation = copy.getTarget().getDefiningOp<memref::AllocOp>();
  if (current->getName().getStringRef() == "bufferization.to_tensor" &&
      current->getNumOperands() == 1)
    allocation = current->getOperand(0).getDefiningOp<memref::AllocOp>();
  if (!allocation || !allocation.getType().hasStaticShape() ||
      allocation->getBlock() != producer->getBlock() ||
      !producer->isBeforeInBlock(allocation) ||
      !allocation->isBeforeInBlock(consumer))
    return false;
  Operation *writer = nullptr, *reader = nullptr;
  for (Operation *user : allocation->getUsers()) {
    if (user->getBlock() != producer->getBlock() ||
        !user->isBeforeInBlock(consumer))
      return false;
    if (auto transfer = dyn_cast<memref::CopyOp>(user)) {
      if (writer || transfer.getTarget() != allocation.getResult() ||
          !util::isFromFunctionArg(transfer.getSource()))
        return false;
      writer = user;
    } else if (user->getName().getStringRef() == "bufferization.to_tensor" &&
               user->getNumOperands() == 1 && user->getNumResults() == 1 &&
               user->hasAttr("restrict")) {
      if (reader) return false;
      reader = user;
    } else {
      return false;
    }
  }
  return writer && reader && writer->isBeforeInBlock(reader) &&
         (current == allocation.getOperation() || current == writer || current == reader);
}

// These are pure scalar SSA operations with no memory operands, side
// effects, nested operations or reads of tensor contents.  They frequently
// produce an offset for a subsequent view. Only the pure tensor producer
// moves. The operands and uses of the scalar operations remain unchanged.
// All original checks for fan-out, dominance and iteration maps still apply.
static bool isScalarOffset(Operation *op) {
  if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp,
           arith::IndexCastOp>(op) ||
      op->getNumRegions() || op->getNumResults() != 1)
    return false;
  auto integral = [](Type t) { return isa<IndexType, IntegerType>(t); };
  return integral(op->getResult(0).getType()) &&
         llvm::all_of(op->getOperandTypes(), integral);
}


// A masked read can materialize through a conditional fill on a fresh
// allocation followed by a copy into a subview. None of those operations,
// including the guard, moves. Only a pure tensor producer can be delayed.
// Certify a single writer to a view, an optional direct fill and a unique
// restricted tensor view. Reject extra readers, escapes and nested writers.
static bool isGuardedInput(Operation *current,Operation *producer,Operation *consumer) {
  auto name = [](Operation *op) {return op->getName().getStringRef();};
  auto initialized=[&](Operation *guard)->Value{
    if (!guard || name(guard)!="scf.if" || guard->getNumResults()!=0 ||
        guard->getNumRegions()!=2 || !guard->getRegion(1).empty() ||
        !guard->getRegion(0).hasOneBlock()) return {};
    auto &block=guard->getRegion(0).front();
    if (block.empty() || name(block.getTerminator())!="scf.yield") return {};
    Operation *fill=&block.front();
    Operation *mark=nullptr;
    if (name(fill)=="annotation.mark") {
      mark=fill;
      fill=fill->getNextNode();
    }
    if (!fill || fill->getNextNode()!=block.getTerminator() ||
        fill->getNumOperands()!=2 || fill->getNumResults()!=0 ||
        !fill->getOperand(0).getDefiningOp<arith::ConstantOp>()) return {};
    // The earlier generalization step rewrites fill to a one-yield generic.
    if (auto g=dyn_cast<linalg::GenericOp>(fill)) {
      if (g.getNumDpsInputs()!=1 || g.getNumReductionLoops() ||
          !g.getIndexingMapsArray().back().isIdentity()) return {};
      Block *body=g.getBody();
      if (body->getNumArguments()!=2 || !llvm::hasSingleElement(body->getOperations())) return {};
      auto y=dyn_cast<linalg::YieldOp>(body->getTerminator());
      if (!y || y->getNumOperands()!=1 || y->getOperand(0)!=body->getArgument(0)) return {};
    } else if (name(fill)!="linalg.fill") return {};
    Value dst=fill->getOperand(1);
    if (mark) {
      if (mark->getNumResults() || !mark->getNumOperands() ||
          mark->getOperand(0)!=dst || mark->getNumRegions()) return {};
      for (Value v:mark->getOperands().drop_front())
        if (v!=fill->getOperand(0)) return {};
    }
    return dst;
  };
  auto allocation = dyn_cast<memref::AllocOp>(current);
  if (auto copy = dyn_cast<memref::CopyOp>(current)) {
    auto view = copy.getTarget().getDefiningOp<memref::SubViewOp>();
    if (view) allocation = view.getSource().getDefiningOp<memref::AllocOp>();
  }
  if (name(current)=="bufferization.to_tensor" && current->getNumOperands()==1)
    allocation=current->getOperand(0).getDefiningOp<memref::AllocOp>();
  if (name(current)=="scf.if") {
    Value dst=initialized(current);
    if (!dst) return false;
    allocation=dst.getDefiningOp<memref::AllocOp>();
  }
  if (!allocation || !allocation.getType().hasStaticShape() ||
      allocation->getBlock()!=producer->getBlock() ||
      !producer->isBeforeInBlock(allocation) ||
      !allocation->isBeforeInBlock(consumer))
    return false;
  auto within=[&](Operation *op) {
    return op->getBlock()==producer->getBlock() &&
           allocation->isBeforeInBlock(op) && op->isBeforeInBlock(consumer);
  };
  Operation *guard=nullptr,*writer=nullptr,*reader=nullptr;
  for (Operation *user: allocation->getUsers()) {
    if (auto view=dyn_cast<memref::SubViewOp>(user)) {
      if (writer || !within(user) || !view.getResult().hasOneUse()) return false;
      auto copy=dyn_cast<memref::CopyOp>(*view.getResult().getUsers().begin());
      if (!copy || !within(copy) || copy.getTarget()!=view.getResult()) return false;
      auto source=copy.getSource().getDefiningOp<memref::SubViewOp>();
      if (!source || source->getBlock()!=producer->getBlock() ||
          !util::isFromFunctionArg(source.getSource())) return false;
      writer=copy.getOperation();
    } else if (name(user)=="linalg.fill" || name(user)=="linalg.generic" ||
               name(user)=="annotation.mark") {
      Operation *g=user->getParentOp();
      if ((guard && guard!=g) || initialized(g)!=allocation.getResult() ||
          !within(g)) return false;
      guard=g;
    } else if (name(user)=="bufferization.to_tensor" && user->getNumOperands()==1 &&
               user->getNumResults()==1 && user->hasAttr("restrict")) {
      if (reader || !within(user)) return false;
      reader=user;
    } else return false;
  }
  return writer && reader && (!guard || guard->isBeforeInBlock(writer)) &&
         writer->isBeforeInBlock(reader) &&
         (current==allocation.getOperation() || current==guard ||
          current==writer || current==reader);
}

static bool boundary(Operation *producer, Operation *consumer, bool inputBundles = false) {
  for (Operation *op = producer->getNextNode(); op != consumer; op = op->getNextNode()) {
    if (!op) return true;
    if (isa<tensor::EmptyOp, arith::ConstantOp>(op) || descriptorOnly(op)) continue;
    if (inputBundles && isIsolatedInput(op, producer, consumer)) continue;
    if (inputBundles && regionOrder == 10 &&
        isGuardedInput(op, producer, consumer)) continue;
    if (inputBundles && (regionOrder == 8 || regionOrder == 9 || regionOrder == 10) && isScalarOffset(op)) continue;
    auto generic = dyn_cast<linalg::GenericOp>(op);
    // No reduction changes position or evaluation order. Only a pure
    // producer can move. Its arguments dominate both insertion points.
    if (!generic || !supported(generic, inputBundles && regionOrder == 9)) return true;
  }
  return false;
}

static bool hasReductionAncestor(Value value, unsigned depth = 0) {
  if (depth > 32) return false;
  Operation *op = value.getDefiningOp();
  if (!op) return false;
  if (auto lin = dyn_cast<linalg::LinalgOp>(op))
    if (lin.getNumReductionLoops()) return true;
  if (!isa<linalg::GenericOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp,
           tensor::ExtractSliceOp>(op)) return false;
  return llvm::any_of(op->getOperands(), [&](Value v) {
    return hasReductionAncestor(v, depth + 1);
  });
}

static bool feedsReduction(Value value, unsigned depth = 0) {
  if (depth > 32) return false;
  for (Operation *user : value.getUsers()) {
    if (auto lin = dyn_cast<linalg::LinalgOp>(user)) {
      if (lin.getNumReductionLoops()) return true;
      if (isa<linalg::GenericOp>(user))
        for (Value result : user->getResults())
          if (feedsReduction(result, depth + 1)) return true;
    }
  }
  return false;
}

// A conservative support domain for NEW candidate scheduling on c310. The
// existing 256-byte FP32 vector sweep has 64 lanes. Static tensor shape is
// already required by supported(); do not infer a physical inplace bug from
// this condition or claim that unknown dimensions have zero cost.
//
// Only a legal, actually proposed pre-reduction fusion/group invokes this
// check. Ordinary A, post-reduction-only work, and standalone elementwise
// tails retain their original paths. We reject the whole clone transaction,
// rather than committing an earlier subset and calling it an unchanged P0.
static int64_t unsupportedFP32SweepExtent(linalg::GenericOp producer) {
  if (!archisAscend950 || producer.getNumResults() != 1)
    return 0;
  auto type = dyn_cast<RankedTensorType>(producer.getResult(0).getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
      !type.getElementType().isF32())
    return 0;
  constexpr int64_t lanes = 64;
  int64_t extent = type.getDimSize(type.getRank() - 1);
  return extent > 0 && extent % lanes != 0 ? extent : 0;
}

// This does NOT admit a short FP32 fusion. It proves a narrow statistic
// boundary that we can leave untouched while considering other column chains.
// The source and downstream column domains must both be complete 64-lane
// sweeps. Unknown origins/maps and ordinary short data vectors still reject.
static bool unitStatisticNode(linalg::GenericOp op) {
  if (!op || !op.hasPureTensorSemantics() || op.getNumResults() != 1 ||
      op.getNumDpsInits() != 1 || op.getNumLoops() != 1 ||
      op.getNumReductionLoops() ||
      !op.getBody()->getArguments().back().use_empty()) return false;
  auto unit = [](Type type) {
    auto t = dyn_cast<RankedTensorType>(type);
    return t && t.hasStaticShape() && t.getRank() == 1 &&
           t.getDimSize(0) == 1 && scalarBits(t.getElementType());
  };
  if (!unit(op.getResult(0).getType())) return false;
  auto maps = op.getIndexingMapsArray();
  if (!maps.back().isIdentity()) return false;
  for (auto [i, value] : llvm::enumerate(op.getDpsInputs())) {
    if (isa<RankedTensorType>(value.getType())) {
      if (!unit(value.getType()) || !maps[i].isIdentity()) return false;
    } else if (!scalarBits(value.getType()) || maps[i].getNumResults()) {
      return false;
    }
  }
  for (Operation &body : op.getBody()->without_terminator()) {
    if (scalarLegal(body)) continue;
    // Existing canonical NaN treatment uses these pure scalar conversions.
    // They are recognized only for preservation, not added to fusion legality.
    StringRef name = body.getName().getStringRef();
    if (body.getNumRegions() || body.getNumResults() != 1 ||
        !scalarBits(body.getResult(0).getType()) ||
        !llvm::all_of(body.getOperandTypes(), [](Type t) { return scalarBits(t); }) ||
        (name != "arith.bitcast" && name != "arith.addi" &&
         name != "arith.minsi" && name != "arith.maxsi" &&
         name != "arith.sitofp")) return false;
  }
  return isa<linalg::YieldOp>(op.getBody()->getTerminator());
}

static bool completeColumnReduction(linalg::GenericOp op) {
  if (!op || !op.hasPureTensorSemantics() || op.getNumResults() != 1 ||
      op.getDpsInputs().size() != 1 || op.getNumDpsInits() != 1 ||
      op.getNumLoops() != 2 || op.getNumReductionLoops() != 1) return false;
  auto input = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
  auto output = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!input || !output || !input.hasStaticShape() || !output.hasStaticShape() ||
      input.getRank() != 2 || output.getRank() != 1 ||
      !input.getElementType().isF32() || !output.getElementType().isF32() ||
      input.getDimSize(0) != 1 || output.getDimSize(0) != 1 ||
      input.getDimSize(1) <= 0 || input.getDimSize(1) % 64) return false;
  SmallVector<unsigned> axes; op.getReductionDims(axes);
  auto maps = op.getIndexingMapsArray();
  if (axes.size() != 1 || axes[0] != 1 || !maps[0].isIdentity() ||
      maps.back().getNumSymbols() || maps.back().getNumDims() != 2 ||
      maps.back().getNumResults() != 1 ||
      maps.back().getResult(0) != getAffineDimExpr(0, op.getContext())) return false;
  Block *body = op.getBody();
  if (body->getNumArguments() != 2 || body->getOperations().size() != 2)
    return false;
  Operation &combine = body->front();
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  return isa<arith::AddFOp, arith::MaximumFOp>(combine) && yield &&
      combine.getOperand(0) == body->getArgument(0) &&
      combine.getOperand(1) == body->getArgument(1) &&
      yield->getNumOperands() == 1 && yield->getOperand(0) == combine.getResult(0);
}

static bool hasCompleteStatisticOrigin(Value value, Block *block,
                                       unsigned depth = 0) {
  if (depth > 32) return false;
  auto op = value.getDefiningOp<linalg::GenericOp>();
  if (!op || op->getBlock() != block) return false;
  if (completeColumnReduction(op)) return true;
  if (!unitStatisticNode(op)) return false;
  return llvm::any_of(op.getDpsInputs(), [&](Value input) {
    return hasCompleteStatisticOrigin(input, block, depth + 1);
  });
}

static bool completeColumnBroadcast(Value statistic, linalg::GenericOp op) {
  if (!supported(op, false) || op.getNumLoops() != 2) return false;
  auto output = cast<RankedTensorType>(op.getResult(0).getType());
  if (output.getRank() != 2 || !output.getElementType().isF32() ||
      output.getDimSize(0) != 1 || output.getDimSize(1) <= 0 ||
      output.getDimSize(1) % 64 || !op.getIndexingMapsArray().back().isIdentity())
    return false;
  bool found = false;
  auto maps = op.getIndexingMapsArray();
  for (auto [i, input] : llvm::enumerate(op.getDpsInputs())) {
    auto type = dyn_cast<RankedTensorType>(input.getType());
    if (!type) { if (maps[i].getNumResults()) return false; continue; }
    if (type.getRank() == 1 && type.getDimSize(0) == 1) {
      if (maps[i].getNumResults() != 1 || maps[i].getNumSymbols()) return false;
      auto zero = dyn_cast<AffineConstantExpr>(maps[i].getResult(0));
      if (!zero || zero.getValue() != 0) return false;
      found |= input == statistic;
    } else if (type.getShape() != output.getShape() || !maps[i].isIdentity()) {
      return false;
    }
  }
  return found && feedsReduction(op.getResult(0));
}

// No crossing of an SCF region/call, no rank expansion or computation cloning.
// A same-block scf.yield is only a preserved endpoint; its next iteration is not
// traversed or used as an origin proof. Every non-unit outgoing use must be an
// explicit complete-column broadcast feeding a reduction.
static bool preservedStatisticBoundary(linalg::GenericOp p, linalg::GenericOp c,
                                       const DenseSet<Operation *> &origins,
                                       SmallVectorImpl<Operation *> &nodes) {
  if (!unitStatisticNode(p) || !unitStatisticNode(c) ||
      !origins.contains(p.getOperation())) return false;
  SmallVector<Operation *> work{p.getOperation(), c.getOperation()};
  DenseSet<Operation *> visited;
  bool foundBroadcast = false;
  for (size_t i = 0; i < work.size(); ++i) {
    Operation *current = work[i];
    if (!visited.insert(current).second) continue;
    if (visited.size() > 64) return false;
    nodes.push_back(current);
    for (OpOperand &use : current->getResult(0).getUses()) {
      Operation *user = use.getOwner();
      if (user->getBlock() != p->getBlock()) return false;
      if (user->getName().getStringRef() == "scf.yield" &&
          user->getParentOp()->getName().getStringRef() == "scf.for") continue;
      auto generic = dyn_cast<linalg::GenericOp>(user);
      if (!generic || use.getOperandNumber() >= generic.getDpsInputs().size())
        return false;
      if (unitStatisticNode(generic)) { work.push_back(user); continue; }
      if (!completeColumnBroadcast(current->getResult(0), generic)) return false;
      foundBroadcast = true;
    }
  }
  return foundBroadcast;
}

static void rejectUnsupportedPreReductionTail(func::FuncOp function,
                                              StringRef plan,
                                              int64_t extent,
                                              int64_t attemptedTransforms,
                                              StringRef stage) {
  OpBuilder builder(function.getContext());
  SmallVector<NamedAttribute> fields{
      builder.getNamedAttr("candidate", builder.getStringAttr(plan)),
      builder.getNamedAttr("reason", builder.getStringAttr(
          "unverified-fp32-prereduction-tail")),
      builder.getNamedAttr("element_bits", builder.getI64IntegerAttr(32)),
      builder.getNamedAttr("vector_lanes", builder.getI64IntegerAttr(64)),
      builder.getNamedAttr("extent", builder.getI64IntegerAttr(extent)),
      builder.getNamedAttr("attempted_transform_count",
                           builder.getI64IntegerAttr(attemptedTransforms)),
      builder.getNamedAttr("source_stage", builder.getStringAttr(stage))};
  // Function passes may run concurrently; never mutate their parent here.
  function->setAttr(kSupportRejected, builder.getDictionaryAttr(fields));
  // Zero is a proof of no COMMITTED candidate rewrite in this transaction.
  // The outer compiler must discard the rejected module and compile its saved
  // common input through the complete P0 branch, preserving requested plan ID.
  function->setAttr("hfusion.vf_plan_applied", builder.getStringAttr(plan));
  function->setAttr("hfusion.vf_plan_contractions", builder.getI64IntegerAttr(0));
  function.emitRemark() << "VF_PLAN_SUPPORT_REJECTED candidate=" << plan
      << " reason=unverified-fp32-prereduction-tail extent=" << extent
      << " lanes=64 committed_transforms=0 source_stage=" << stage;
}

// The producer has one identity output and executes exactly once per matching
// consumer iteration. Projected producer inputs retain their original maps.
// Multiple occurrences of the same producer in one consumer share one value.
// A shared pointwise producer can be cheaper to reconstruct in each
// downstream region than to carry across a reduction through a tensor.
// This is a separate alternative. The original producer is retained for
// every outstanding user. Never clone a reduction, address calculation,
// captured side effect, transcendental, or unconstrained expression.
static bool boundedReplay(linalg::GenericOp p, linalg::GenericOp c) {
  if (regionOrder != 9 || !supported(p, false) ||
      p->getNumResults() != 1 || p.getNumDpsInputs() > 4 ||
      p.getResult(0) == c.getDpsInits()[0]) return false;
  unsigned ops = 0;
  for (Operation &op : p.getBody()->without_terminator()) {
    StringRef n = op.getName().getStringRef();
    if (++ops > 4 ||
        !(n == "arith.extf" || n == "arith.truncf" ||
          n == "arith.negf" || n == "arith.addf" || n == "arith.subf" ||
          n == "arith.mulf" || n == "arith.maxnumf" ||
          n == "arith.minnumf" || n == "math.absf")) return false;
  }
  if (!ops) return false;
  Operation *other = nullptr;
  for (OpOperand &use : p.getResult(0).getUses()) {
    Operation *owner = use.getOwner();
    if (owner == c.getOperation()) continue;
    if (owner->getBlock() != c->getBlock() ||
        (other && owner != other)) return false;
    other = owner;
  }
  return other != nullptr;
}

static bool legal(linalg::GenericOp p, linalg::GenericOp c, StringRef plan,
                  bool stackLimit, bool &preserveProducer, bool &replay) {
  if (!supported(p, false) || !supported(c, true) ||
      p->getBlock() != c->getBlock() || !p->isBeforeInBlock(c) ||
      p.getNumLoops() != c.getNumLoops() ||
      !p.getIndexingMapsArray().back().isIdentity()) return false;
  bool across = (regionOrder == 4 || regionOrder == 6 || regionOrder == 7 || (regionOrder == 8 || regionOrder == 9 || regionOrder == 10)) &&
                plan == "staged" && !p->getParentOfType<func::FuncOp>()->hasAttr("hivm.part_of_mix");
  if (boundary(p, c, across)) return false;
  auto pType = cast<RankedTensorType>(p.getResult(0).getType());
  if (pType.getRank() != p.getNumLoops()) return false;
  bool found = false;
  for (auto [i, input] : llvm::enumerate(c.getDpsInputs())) {
    if (input != p.getResult(0)) continue;
    found = true;
    if (!c.getIndexingMapsArray()[i].isIdentity() || input.getType() != pType)
      return false;
  }
  if (!found) return false;
  preserveProducer = false;
  replay = across && boundedReplay(p, c);
  for (OpOperand &use : p.getResult(0).getUses()) {
    if (replay) continue;
    if (use.getOwner() == c.getOperation()) continue;
    // Multi-output fusion is valid only if the moved result still dominates
    // all its external consumers. Never duplicate the producer computation.
    if (plan != "staged" || c.getNumReductionLoops() ||
        use.getOwner()->getBlock() != c->getBlock() ||
        !c->isBeforeInBlock(use.getOwner())) return false;
    preserveProducer = true;
  }
  if (c.getNumReductionLoops() && plan != "reduce-pre" && plan != "staged")
    return false;
  bool post = llvm::any_of(c.getDpsInputs(), [](Value v) { return hasReductionAncestor(v); });
  if (plan == "reduce-pre" && !feedsReduction(c.getResult(0)) && !c.getNumReductionLoops())
    return false;
  if (plan == "reduce-post" && !post) return false;
  VFStackInfoBuilder stack(stackLimit);
  return stack.fitsStack({p.getOperation(), c.getOperation()});
}

static linalg::GenericOp fuse(IRRewriter &rw, linalg::GenericOp p,
                             linalg::GenericOp c, bool preserveProducer) {
  SmallVector<Value> inputs, outputs;
  SmallVector<Type> results;
  SmallVector<AffineMap> maps;
  SmallVector<unsigned> pInput, cInput;
  // Key by both SSA value and map. The same tensor may occur under distinct
  // projected maps; deduplicating only by SSA value silently changes semantics.
  auto add = [&](Value value, AffineMap map) {
    for (unsigned i = 0; i < inputs.size(); ++i)
      if (inputs[i] == value && maps[i] == map) return i;
    inputs.push_back(value); maps.push_back(map);
    return static_cast<unsigned>(inputs.size() - 1);
  };
  auto pMaps = p.getIndexingMapsArray(), cMaps = c.getIndexingMapsArray();
  for (auto [i, input] : llvm::enumerate(p.getDpsInputs())) pInput.push_back(add(input, pMaps[i]));
  for (auto [i, input] : llvm::enumerate(c.getDpsInputs()))
    cInput.push_back(input == p.getResult(0) ? UINT_MAX : add(input, cMaps[i]));
  if (preserveProducer) {
    outputs.push_back(p.getDpsInits()[0]); results.push_back(p.getResult(0).getType());
    maps.push_back(pMaps.back());
  }
  outputs.push_back(c.getDpsInits()[0]); results.push_back(c.getResult(0).getType());
  maps.push_back(cMaps.back());
  rw.setInsertionPoint(c);
  auto fused = rw.create<linalg::GenericOp>(c.getLoc(), results, inputs, outputs,
      maps, c.getIteratorTypesArray(), [&](OpBuilder &b, Location loc, ValueRange args) {
        IRMapping mapping;
        for (auto [i, n] : llvm::enumerate(pInput)) mapping.map(p.getBody()->getArgument(i), args[n]);
        for (Operation &scalar : p.getBody()->without_terminator()) b.clone(scalar, mapping);
        Value produced = mapping.lookupOrDefault(p.getBody()->getTerminator()->getOperand(0));
        for (auto [i, n] : llvm::enumerate(cInput))
          mapping.map(c.getBody()->getArgument(i), n == UINT_MAX ? produced : args[n]);
        mapping.map(c.getBody()->getArguments().back(), args.back());
        for (Operation &scalar : c.getBody()->without_terminator()) b.clone(scalar, mapping);
        Value consumed = mapping.lookupOrDefault(c.getBody()->getTerminator()->getOperand(0));
        SmallVector<Value> yield;
        if (preserveProducer) yield.push_back(produced);
        yield.push_back(consumed);
        b.create<linalg::YieldOp>(loc, yield);
      });
  for (NamedAttribute a : c->getAttrs()) {
    StringRef n = a.getName().strref();
    if (n == "indexing_maps" || n == "iterator_types" || n == "operand_segment_sizes" ||
        n == "operandSegmentSizes") continue;
    fused->setAttr(a.getName(), a.getValue());
  }
  return fused;
}

static bool groupNode(Operation *op) {
  if (auto generic = dyn_cast<linalg::GenericOp>(op))
    return !generic.getDpsInputs().empty() && supported(generic, true);
  if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(op)) return false;
  if (op->getNumResults() != 1) return false;
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return type && type.hasStaticShape();
}

// Native AV2's existing common-axis guard deliberately rejects a rank-2
// reduction feeding a rank-1 elementwise statistic update. Give the latter the
// equivalent [rows, 1] domain, not [rows, reduction_width]. Thus each original
// scalar operation still executes exactly once per row; the reduction tree and
// the externally visible rank-1 result remain unchanged. No axis guard changes.
static unsigned promoteStatisticConsumers(func::FuncOp function, StringRef plan,
                                           IRRewriter &rw) {
  if (plan != "reduce-post" && plan != "staged") return 0;
  SmallVector<linalg::GenericOp> candidates;
  function.walk([&](linalg::GenericOp op) {
    if (supported(op, false) && op.getNumLoops() == 1)
      candidates.push_back(op);
  });
  unsigned promoted = 0;
  for (linalg::GenericOp consumer : candidates) {
    auto resultType = cast<RankedTensorType>(consumer.getResult(0).getType());
    if (resultType.getRank() != 1 ||
        !consumer.getIndexingMapsArray().back().isIdentity()) continue;
    bool directReduction = false, legalInputs = true;
    for (Value input : consumer.getDpsInputs()) {
      if (auto type = dyn_cast<RankedTensorType>(input.getType()))
        legalInputs &= type.getRank() == 1 &&
                       type.getShape() == resultType.getShape();
      auto producer = input.getDefiningOp<linalg::GenericOp>();
      if (!producer || !supported(producer, true) ||
          producer.getNumLoops() != 2 || producer.getNumReductionLoops() != 1 ||
          producer->getBlock() != consumer->getBlock()) continue;
      SmallVector<unsigned> dims; producer.getReductionDims(dims);
      auto maps = producer.getIndexingMapsArray();
      directReduction |= dims.size() == 1 && dims[0] == 1 &&
          maps.back().getNumResults() == 1 &&
          maps.back().getResult(0) == getAffineDimExpr(0, rw.getContext());
    }
    if (!directReduction || !legalInputs) continue;
    SmallVector<AffineMap> maps;
    for (AffineMap map : llvm::drop_end(consumer.getIndexingMapsArray())) {
      if (map.getNumDims() != 1 || map.getNumSymbols()) {
        legalInputs = false; break;
      }
      maps.push_back(AffineMap::get(2, 0, map.getResults(), rw.getContext()));
    }
    if (!legalInputs) continue;
    maps.push_back(AffineMap::getMultiDimIdentityMap(2, rw.getContext()));
    auto expandedType = RankedTensorType::get(
        {resultType.getShape()[0], 1}, resultType.getElementType());
    SmallVector<ReassociationIndices> reassociation{{0, 1}};
    rw.setInsertionPoint(consumer);
    Value expandedInit = rw.create<tensor::ExpandShapeOp>(consumer.getLoc(),
        expandedType, consumer.getDpsInits()[0], reassociation);
    auto expanded = rw.create<linalg::GenericOp>(consumer.getLoc(),
        TypeRange{expandedType}, consumer.getDpsInputs(), ValueRange{expandedInit},
        maps, SmallVector<utils::IteratorType>(2, utils::IteratorType::parallel),
        [&](OpBuilder &b, Location loc, ValueRange args) {
          IRMapping mapping;
          for (auto [before, after] : llvm::zip_equal(
                   consumer.getBody()->getArguments(), args)) mapping.map(before, after);
          for (Operation &scalar : consumer.getBody()->without_terminator())
            b.clone(scalar, mapping);
          b.create<linalg::YieldOp>(loc, mapping.lookupOrDefault(
              consumer.getBody()->getTerminator()->getOperand(0)));
        });
    for (NamedAttribute a : consumer->getAttrs()) {
      StringRef name = a.getName().strref();
      if (name != "indexing_maps" && name != "iterator_types" &&
          name != "operand_segment_sizes" && name != "operandSegmentSizes")
        expanded->setAttr(a.getName(), a.getValue());
    }
    expanded->setAttr("hfusion.vf_plan_unit_statistic_axis", rw.getUnitAttr());
    Value collapsed = rw.create<tensor::CollapseShapeOp>(consumer.getLoc(),
        resultType, expanded.getResult(0), reassociation);
    rw.replaceOp(consumer, collapsed);
    ++promoted;
  }
  return promoted;
}

static bool groupBoundary(Operation *left, Operation *right) {
  if (left->getBlock() != right->getBlock() || !left->isBeforeInBlock(right)) return true;
  for (Operation *op = left->getNextNode(); op != right; op = op->getNextNode()) {
    if (!op) return true;
    if (isa<tensor::EmptyOp, arith::ConstantOp>(op) || descriptorOnly(op) || groupNode(op)) continue;
    return true;
  }
  return false;
}

// Mark a connected region for AV2's *existing* producer-to-consumer tiling.
// Unlike scalar cloning this can retain a last-axis reduction and broadcast in
// one VF. Only its op-count cap may be bypassed; all other original AV2 guards
// remain authoritative. No rank-1 -> rank-2 recomputation is introduced here.
static unsigned markReductionGroups(func::FuncOp function, StringRef plan,
                                    OpBuilder &builder,
                                    int64_t &unsupportedExtent) {
  if (plan != "reduce-pre" && plan != "reduce-post" && plan != "staged") return 0;
  SmallVector<linalg::GenericOp> reductions;
  function.walk([&](linalg::GenericOp op) {
    if (!supported(op, true) || op.getNumLoops() != 2 || op.getNumReductionLoops() != 1) return;
    SmallVector<unsigned> dims; op.getReductionDims(dims);
    if (dims.size() == 1 && dims[0] == 1) reductions.push_back(op);
  });
  unsigned groups = 0;
  for (linalg::GenericOp reduction : reductions) {
    if (reduction->hasAttr("hfusion.vf_plan_av2_group")) continue;
    SmallVector<Operation *> members{reduction.getOperation()};
    DenseSet<Operation *> seen;
    seen.insert(reduction.getOperation());
    for (size_t i = 0; i < members.size() && members.size() < 8; ++i) {
      Operation *current = members[i];
      SmallVector<Operation *> adjacent;
      if (plan != "reduce-post")
        for (Value operand : current->getOperands())
          if (Operation *producer = operand.getDefiningOp()) adjacent.push_back(producer);
      if (plan != "reduce-pre")
        for (Operation *consumer : current->getUsers()) adjacent.push_back(consumer);
      llvm::erase_if(adjacent, [&](Operation *op) { return op->getBlock() != reduction->getBlock(); });
      llvm::sort(adjacent, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
      for (Operation *op : adjacent) {
        if (members.size() >= 8) break;
        if (seen.contains(op) || op->getBlock() != reduction->getBlock() ||
            !groupNode(op) || op->hasAttr("hfusion.vf_plan_av2_group")) continue;
        if (auto generic = dyn_cast<linalg::GenericOp>(op))
          if (generic.getNumReductionLoops()) continue; // one original reduction tree/group
        Operation *left = current, *right = op;
        if (right->isBeforeInBlock(left)) std::swap(left, right);
        if (groupBoundary(left, right)) continue;
        seen.insert(op); members.push_back(op);
      }
    }
    if (members.size() < 2) continue;
    // The group would change the existing AV2 cap for these connected nodes.
    // Inspect its pre-reduction producers before publishing any group marker.
    // Purely post-reduction groups have no such producer and remain supported.
    for (Operation *member : members) {
      auto producer = dyn_cast<linalg::GenericOp>(member);
      if (producer && !producer.getNumReductionLoops() &&
          producer->isBeforeInBlock(reduction)) {
        unsupportedExtent = unsupportedFP32SweepExtent(producer);
        if (unsupportedExtent) return 0;
      }
    }
    auto id = builder.getStringAttr(function.getSymName().str() + ":plan-reduce:" + std::to_string(groups++));
    for (Operation *op : members) op->setAttr("hfusion.vf_plan_av2_group", id);
  }
  return groups;
}

// CUT-010. In the vector part of a mixed kernel, keep packed masks,
// reductions, broadcasts, short rows and multi-use producers as boundaries.
// A contraction can only eliminate a full-row float temporary. Never
// duplicate a producer, change a tile, or cross an original sync point.
static bool regularFloatMap(linalg::GenericOp op) {
  if (!supported(op, false) || op.getNumLoops() < 1)
    return false;
  auto result = cast<RankedTensorType>(op.getResult(0).getType());
  if (result.getRank() < 1 || result.getShape().back() % 64)
    return false;
  auto maps = op.getIndexingMapsArray();
  for (auto [index, type] : llvm::enumerate(op->getOperandTypes())) {
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      if (tensor.getShape() != result.getShape() || !maps[index].isIdentity())
        return false;
      type = tensor.getElementType();
    }
    if (!isa<FloatType>(type)) return false;
  }
  for (Operation &body : op.getBody()->without_terminator())
    for (Type type : body.getResultTypes())
      if (!isa<FloatType>(type)) return false;
  return true;
}

// VF-011: normalize the pointwise tail across a rank-only packing view.
// [M,N] -> [1,M,N/16,16] is a reassociation, not a transpose.
// Defer this view until after div and the original rounded cast.
// The existing rank-2 fusion logic then sees the complete numerator chain.
static unsigned fusePackedTail(func::FuncOp function, IRRewriter &rw) {
  auto ctx = rw.getContext();
  auto plain = [](linalg::GenericOp op, unsigned inputs, StringRef scalar) {
    if (!op || !op.hasPureTensorSemantics() || op.getNumLoops() != 4 ||
        op.getNumReductionLoops() || op.getNumDpsInputs() != inputs ||
        op.getNumDpsInits() != 1 || op->getNumResults() != 1 ||
        op->hasAttr("library_call") || scope::utils::isInCubeScope(op) ||
        op->hasAttr("hfusion.vf_preserve_reduction_edge") ||
        op->hasAttr(kPreservedStatistic) ||
        !op.getBody()->getArguments().back().use_empty()) return false;
    Block *body = op.getBody();
    if (!isa<linalg::YieldOp>(body->getTerminator()) ||
        body->getTerminator()->getNumOperands() != 1) return false;
    if (scalar.empty())
      return &body->front() == body->getTerminator() &&
             body->getTerminator()->getOperand(0) == body->getArgument(0);
    Operation &s = body->front();
    if (s.getNextNode() != body->getTerminator() ||
        s.getName().getStringRef() != scalar || !scalarLegal(s) ||
        s.getNumOperands() != inputs ||
        s.getResult(0) != body->getTerminator()->getOperand(0)) return false;
    for (unsigned i = 0; i < inputs; ++i)
      if (s.getOperand(i) != body->getArgument(i)) return false;
    return llvm::all_of(op.getIndexingMapsArray(),
                        [](AffineMap m){ return m.isIdentity(); });
  };
  SmallVector<linalg::GenericOp> tails;
  function.walk([&](linalg::GenericOp op) {
    if (plain(op, 1, "arith.truncf")) tails.push_back(op);
  });
  unsigned done = 0;
  for (auto castOp : tails) {
    auto div = castOp.getDpsInputs()[0].getDefiningOp<linalg::GenericOp>();
    if (!plain(div, 2, "arith.divf") || !div.getResult(0).hasOneUse() ||
        div->getBlock() != castOp->getBlock() || boundary(div, castOp)) continue;
    auto view = div.getDpsInputs()[0].getDefiningOp<tensor::ExpandShapeOp>();
    auto bc = div.getDpsInputs()[1].getDefiningOp<linalg::GenericOp>();
    if (!view || !plain(bc, 1, "") || !view.getResult().hasOneUse() ||
        !bc.getResult(0).hasOneUse() || view->getBlock() != div->getBlock() ||
        bc->getBlock() != div->getBlock() || !view->isBeforeInBlock(bc) ||
        !bc->isBeforeInBlock(div)) continue;
    // Do not move arithmetic across sync, copies, loop or memory boundaries.
    bool clean = true;
    for (auto *o = view->getNextNode(); o != div.getOperation(); o = o->getNextNode())
      if (o != bc.getOperation() && !isa<tensor::EmptyOp>(o)) {clean = false; break;}
    if (!clean) continue;
    auto flat = dyn_cast<RankedTensorType>(view.getSrc().getType());
    auto packed = dyn_cast<RankedTensorType>(view.getResult().getType());
    auto result = dyn_cast<RankedTensorType>(castOp.getResult(0).getType());
    auto denom = bc.getDpsInputs()[0];
    auto row = dyn_cast<RankedTensorType>(denom.getType());
    if (!flat || flat.getRank() != 2 || !flat.hasStaticShape() ||
        !flat.getElementType().isF32() || !packed || !result ||
        !result.getElementType().isF16() || !row || !row.getElementType().isF32() ||
        packed != bc.getResult(0).getType() || packed != div.getResult(0).getType() ||
        result.getShape() != packed.getShape()) continue;
    int64_t m = flat.getDimSize(0), n = flat.getDimSize(1);
    SmallVector<int64_t> shape{1, m, n / 16, 16}, rows{1, m};
    SmallVector<ReassociationIndices> groups{{0, 1}, {2, 3}};
    if (m < 1 || n < 64 || n % 64 || packed.getShape() != ArrayRef<int64_t>(shape) ||
        row.getShape() != ArrayRef<int64_t>(rows) || view.getReassociationIndices() != groups ||
        !bc.getIndexingMapsArray()[1].isIdentity() ||
        bc.getIndexingMapsArray()[0] != AffineMap::get(4, 0,
          {getAffineDimExpr(0,ctx), getAffineDimExpr(1,ctx)},ctx)) continue;
    auto producer = view.getSrc().getDefiningOp<linalg::GenericOp>();
    if (!producer || !regularFloatMap(producer) || !view.getSrc().hasOneUse() ||
        producer->getBlock() != view->getBlock() || boundary(producer, view)) continue;
    // Keep the reassociation outside the numerator chain so that a
    // sub/exp pair is still eligible for the hardware exp-difference op.
    auto insertion = producer;
    if (producer.getNumDpsInputs() == 1) {
      auto prev = producer.getDpsInputs()[0].getDefiningOp<linalg::GenericOp>();
      if (prev && prev->getBlock() == producer->getBlock() &&
          regularFloatMap(prev) && !boundary(prev,producer))
        insertion = prev;
    }
    if (auto *op = denom.getDefiningOp())
      if (op->getBlock() == insertion->getBlock() && !op->isBeforeInBlock(insertion)) continue;
    auto loc = div.getLoc();
    auto id = AffineMap::getMultiDimIdentityMap(2, ctx);
    SmallVector<utils::IteratorType> par(2, utils::IteratorType::parallel);
    rw.setInsertionPoint(insertion);
    Value small = rw.create<tensor::CollapseShapeOp>(loc,
        RankedTensorType::get({m}, row.getElementType()), denom,
        SmallVector<ReassociationIndices>{{0,1}});
    rw.setInsertionPoint(castOp);
    Value dest = rw.create<tensor::EmptyOp>(loc, flat.getShape(), flat.getElementType());
    auto broadcast = rw.create<linalg::GenericOp>(loc, TypeRange{flat},
        ValueRange{small}, ValueRange{dest},
        SmallVector<AffineMap>{AffineMap::get(2,0,{getAffineDimExpr(0,ctx)},ctx),id},par,
        [](OpBuilder &b, Location l, ValueRange a){b.create<linalg::YieldOp>(l,a[0]);});
    auto half = RankedTensorType::get(flat.getShape(),result.getElementType());
    Value init = rw.create<tensor::EmptyOp>(loc,half.getShape(),half.getElementType());
    auto tail = rw.create<linalg::GenericOp>(loc,TypeRange{half},
        ValueRange{view.getSrc(),broadcast.getResult(0)},ValueRange{init},
        SmallVector<AffineMap>{id,id,id},par,
        [&](OpBuilder &b,Location l,ValueRange a){
          IRMapping map;
          for (unsigned i=0;i<2;++i) map.map(div.getBody()->getArgument(i),a[i]);
          auto q=b.clone(div.getBody()->front(),map)->getResult(0);
          map.map(castOp.getBody()->getArgument(0),q);
          auto y=b.clone(castOp.getBody()->front(),map)->getResult(0);
          b.create<linalg::YieldOp>(l,y);
        });
    Value out=rw.create<tensor::ExpandShapeOp>(loc,result,tail.getResult(0),groups);
    rw.replaceOp(castOp,out);
    rw.eraseOp(div);rw.eraseOp(bc);rw.eraseOp(view);
    ++done;
  }
  return done;
}

static void run(Operation *operation, bool stackLimit) {
  auto function = dyn_cast<func::FuncOp>(operation);
  auto module = operation->getParentOfType<ModuleOp>();
  if (!function || !module || function.isExternal()) return;
  auto attr = module->getAttrOfType<StringAttr>(kCandidate);
  if (!attr || function->hasAttr(kSupportRejected) ||
      function->hasAttr("hfusion.vf_plan_applied") || analysis::isCubeFunc(function)) return;
  StringRef plan = attr.getValue();
  if (plan != "chain" && plan != "pressure-split" && plan != "reduce-pre" &&
      plan != "reduce-post" && plan != "staged") return;
  OwningOpRef<ModuleOp> scratch(ModuleOp::create(module.getLoc()));
  scratch.get()->setAttrs(module->getAttrs());
  auto clone = cast<func::FuncOp>(function->clone());
  scratch.get().getBody()->push_back(clone);
  IRRewriter rw(function.getContext());
  const bool mixed = function->hasAttr("hivm.part_of_mix");
  unsigned accepted = mixed && plan == "staged" ? fusePackedTail(clone, rw) : 0;
  unsigned preservedEdges = 0;
  unsigned replayCount = 0;
  // Certify origins before any candidate can fuse into the original reduction.
  // The proof predicate is unchanged. Certificates live only in this clone and
  // are transferred solely to a legal replacement of a certified consumer.
  // Erase every removed operation from the set before freeing it, so allocator
  // address reuse cannot turn an unrelated node into a statistic origin.
  DenseSet<Operation *> statisticOrigins;
  clone.walk([&](linalg::GenericOp op) {
    if (unitStatisticNode(op) &&
        hasCompleteStatisticOrigin(op.getResult(0), op->getBlock()))
      statisticOrigins.insert(op.getOperation());
  });
  uint64_t peak = 0;
  const bool deferred = ((regionOrder > 0 && regionOrder <= 4) || regionOrder == 7 || (regionOrder == 8 || regionOrder == 9 || regionOrder == 10)) && !mixed && plan == "staged";
  bool admitExternalUses = !deferred;
  // Each retry must follow at least one accepted contraction except for
  // the last attempt. Limit actual contractions to the original bound.
  const unsigned initialAccepted = accepted;
  for (unsigned step = 0; step < 512 && accepted - initialAccepted < 256; ++step) {
    SmallVector<linalg::GenericOp> consumers;
    clone.walk([&](linalg::GenericOp op) { consumers.push_back(op); });
    if (deferred && regionOrder >= 2)
      std::reverse(consumers.begin(), consumers.end());
    bool changed = false;
    for (linalg::GenericOp c : consumers) {
      for (Value input : c.getDpsInputs()) {
        auto p = input.getDefiningOp<linalg::GenericOp>();
        bool preserveProducer = false;
        bool replay = false;
        if (!p || !legal(p, c, plan, stackLimit, preserveProducer, replay)) continue;
        if (replay && (!admitExternalUses || replayCount >= 8)) continue;
        // Preserve a branch once all immediate single-result contractions
        // have been exhausted. Recomputing its scalar body is never legal.
        if (preserveProducer && !admitExternalUses) continue;
        if (mixed && (preserveProducer || !regularFloatMap(p) ||
                      !regularFloatMap(c) || !p.getResult(0).hasOneUse()))
          continue;
        auto merged = fuse(rw, p, c, preserveProducer);
        uint64_t candidatePeak = livePeak(merged);
        // A bounded alternative partition, not a purported hardware budget.
        // The complete-plan empirical model chooses it only after lowering.
        if ((plan == "pressure-split" && candidatePeak > 256) ||
            (replay && candidatePeak > 384)) {
          rw.eraseOp(merged); continue;
        }
        if (c.getNumReductionLoops() || feedsReduction(c.getResult(0))) {
          if (int64_t extent = unsupportedFP32SweepExtent(p)) {
            SmallVector<Operation *> preserved;
            if (extent == 1 && preservedStatisticBoundary(p, c, statisticOrigins, preserved)) {
              // The proposed short-statistic fusion is never committed.
              rw.eraseOp(merged);
              for (Operation *node : preserved)
                node->setAttr(kPreservedStatistic, rw.getUnitAttr());
              ++preservedEdges;
              continue;
            }
            rejectUnsupportedPreReductionTail(function, plan, extent,
                                               accepted + 1,
                                               "prevector-scalar-fusion");
            return;
          }
        }
        merged->setAttr("hfusion.vf_plan_region", attr);
        merged->setAttr("hfusion.vf_plan_live_scalar_bits", rw.getI64IntegerAttr(candidatePeak));
        bool retainsStatisticOrigin = statisticOrigins.contains(c.getOperation()) &&
                                      unitStatisticNode(merged);
        statisticOrigins.erase(c.getOperation());
        rw.replaceOp(c, ValueRange{merged.getResult(preserveProducer ? 1 : 0)});
        if (preserveProducer) {
          statisticOrigins.erase(p.getOperation());
          rw.replaceOp(p, ValueRange{merged.getResult(0)});
        } else if (p->use_empty()) {
          statisticOrigins.erase(p.getOperation());
          rw.eraseOp(p);
        }
        if (retainsStatisticOrigin) statisticOrigins.insert(merged.getOperation());
        if (replay) ++replayCount;
        ++accepted; peak = std::max(peak, candidatePeak);
        changed = true; break;
      }
      if (changed) break;
    }
    if (changed) {
      admitExternalUses = !deferred;
      continue;
    }
    if (admitExternalUses) break;
    admitExternalUses = true;
  }
  // A contracted cast/producer can leave its destination tensor.empty dead.
  // Erase only these side-effect-free destinations now so a second ordinary
  // preprocessing invocation does not change the candidate by delayed DCE.
  SmallVector<tensor::EmptyOp> deadDestinations;
  clone.walk([&](tensor::EmptyOp empty) {
    if (empty->use_empty()) deadDestinations.push_back(empty);
  });
  for (tensor::EmptyOp empty : deadDestinations) rw.eraseOp(empty);
  unsigned statisticPromotions = mixed ? 0 : promoteStatisticConsumers(clone, plan, rw);
  int64_t unsupportedExtent = 0;
  unsigned av2Groups = mixed ? 0 : markReductionGroups(clone, plan, rw, unsupportedExtent);
  if (unsupportedExtent) {
    rejectUnsupportedPreReductionTail(function, plan, unsupportedExtent,
                                     accepted + 1, "prevector-av2-group");
    return;
  }
  // Verify transaction before publishing even a diagnostic-only candidate.
  if (failed(verify(clone))) {
    function.emitWarning("VF plan candidate rejected: verifier failure; original retained");
    return;
  }
  if (accepted || av2Groups || statisticPromotions || preservedEdges)
    function.getBody().takeBody(clone.getBody());
  if (deferred)
    function->setAttr("hfusion.vf_region_search", rw.getI64IntegerAttr(regionOrder));
  function->setAttr("hfusion.vf_plan_applied", attr);
  function->setAttr("hfusion.vf_plan_contractions", rw.getI64IntegerAttr(accepted));
  function->setAttr("hfusion.vf_plan_preserved_statistic_edges",
                    rw.getI64IntegerAttr(preservedEdges));
  function->setAttr("hfusion.vf_plan_peak_scalar_bits", rw.getI64IntegerAttr(peak));
  function->setAttr("hfusion.vf_plan_av2_groups", rw.getI64IntegerAttr(av2Groups));
  function->setAttr("hfusion.vf_plan_statistic_promotions", rw.getI64IntegerAttr(statisticPromotions));
  function.emitRemark() << "VF_PLAN_CANDIDATE plan=" << plan << " contractions=" << accepted
      << " admitted=false reason=requires-complete-lowering-cost-selection";
}
} // namespace plan_candidate
