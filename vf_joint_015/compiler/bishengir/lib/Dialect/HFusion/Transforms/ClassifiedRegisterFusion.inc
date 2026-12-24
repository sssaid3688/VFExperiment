//===- ClassifiedRegisterFusion.inc - selected scalar-region fusion -------===//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Included by PreVectorizationFusion.cpp, inside its anonymous namespace.
// This implementation deliberately supports a narrow proved subset. Unknown
// layouts, scalar instructions, resources, or measurements preserve the input.

namespace classified_region {
namespace cost = mlir::analysis::vfmodel::classified;
static constexpr llvm::StringLiteral kRegion = "hfusion.vf_classified_region";
static constexpr llvm::StringLiteral kEdges = "hfusion.vf_classified_edges";
static constexpr llvm::StringLiteral kNode = "hfusion.vf_classified_node";

static cost::DType dtype(Type type) {
  if (type.isF16()) return cost::DType::F16;
  if (type.isBF16()) return cost::DType::BF16;
  if (type.isF32()) return cost::DType::F32;
  if (type.isInteger(32)) return cost::DType::I32;
  return cost::DType::Unknown;
}

static unsigned width(Type type) {
  if (type.isF16() || type.isBF16()) return 2;
  if (type.isF32() || type.isInteger(32)) return 4;
  return 0;
}

static cost::OpKind kind(Operation &op) {
  StringRef name = op.getName().getStringRef();
  if (name == "arith.addf" || name == "arith.addi") return cost::OpKind::Add;
  if (name == "arith.subf" || name == "arith.subi") return cost::OpKind::Sub;
  if (name == "arith.negf") return cost::OpKind::Neg;
  if (name == "arith.mulf" || name == "arith.muli") return cost::OpKind::Mul;
  if (name == "arith.divf") return cost::OpKind::Div;
  if (name == "math.exp") return cost::OpKind::Exp;
  if (name == "math.sqrt") return cost::OpKind::Sqrt;
  if (name == "math.rsqrt") return cost::OpKind::Rsqrt;
  if (name == "arith.extf" || name == "arith.truncf") return cost::OpKind::Cast;
  return cost::OpKind::Unknown;
}

// An identity-mapped, static one/two-dimensional tile makes scalar cloning exact:
// no broadcast expansion, reduction reassociation, or duplicated fanout work.
// Rank 2 is mechanism-only until its AV2 lane mapping is modelled below.
static bool supported(linalg::GenericOp op) {
  if (!op.hasPureTensorSemantics() || op->getNumResults() != 1 ||
      op.getNumDpsInits() != 1 || (op.getNumLoops() != 1 && op.getNumLoops() != 2) ||
      op.getNumReductionLoops() != 0 || scope::utils::isInCubeScope(op) ||
      op->hasAttr("library_call") ||
      op->hasAttr("hfusion.vf_preserve_reduction_edge"))
    return false;
  auto output = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!output || !output.hasStaticShape() || output.getRank() != op.getNumLoops() ||
      output.getNumElements() <= 0 || width(output.getElementType()) == 0)
    return false;
  auto maps = op.getIndexingMapsArray();
  for (auto [i, input] : llvm::enumerate(op.getDpsInputs())) {
    if (auto type = dyn_cast<RankedTensorType>(input.getType())) {
      if (!type.hasStaticShape() || type.getShape() != output.getShape() ||
          width(type.getElementType()) == 0 || !maps[i].isIdentity())
        return false;
    } else if (width(input.getType()) == 0 || maps[i].getNumResults() != 0) {
      return false;
    }
  }
  if (!maps.back().isIdentity() ||
      !op.getBody()->getArguments().back().use_empty())
    return false; // Never discard an accumulator's initial value.
  for (Operation &scalar : op.getBody()->without_terminator()) {
    if (isa<arith::ConstantOp>(scalar)) continue;
    if (scalar.getNumRegions() != 0 || scalar.getNumResults() != 1 ||
        kind(scalar) == cost::OpKind::Unknown ||
        width(scalar.getResult(0).getType()) == 0)
      return false;
    for (Value value : scalar.getOperands())
      if (width(value.getType()) == 0) return false;
  }
  return isa<linalg::YieldOp>(op.getBody()->getTerminator());
}

static bool hasBoundary(Operation *producer, Operation *consumer) {
  // Stronger than the legacy guard: selected edges may cross only other pure
  // tensor generics, empty tensors, and scalar constants. Any synchronization,
  // region, memory operation, call, or unknown operation blocks selection.
  for (Operation *op = producer->getNextNode(); op != consumer;
       op = op->getNextNode()) {
    if (!op) return true;
    if (isa<tensor::EmptyOp, arith::ConstantOp>(op)) continue;
    if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
      if (supported(generic)) continue;
    }
    return true;
  }
  return false;
}

static bool legalEdge(linalg::GenericOp producer, linalg::GenericOp consumer,
                      unsigned inputIndex, bool limitStack) {
  if (!supported(producer) || !supported(consumer) ||
      producer->getBlock() != consumer->getBlock() ||
      !producer->isBeforeInBlock(consumer) ||
      !producer->getResult(0).hasOneUse() ||
      inputIndex >= consumer.getNumDpsInputs() ||
      consumer.getDpsInputs()[inputIndex] != producer->getResult(0) ||
      hasBoundary(producer, consumer))
    return false;
  // Cap is the ONLY legacy restriction bypassed. The ordinary legality and
  // stack guards still run. The extra checks above cover top-level barriers,
  // external uses, output accumulators, exact indexing, and all scalar math.
  VFStackInfoBuilder stack(limitStack);
  return ElemwiseOpFuseControlFn(consumer.getDpsInputOperand(inputIndex),
                                /*maxFusedElementwiseOps=*/0, stack);
}

static linalg::GenericOp fuse(IRRewriter &rewriter,
                              linalg::GenericOp producer,
                              linalg::GenericOp consumer,
                              unsigned inputIndex) {
  SmallVector<Value> inputs;
  SmallVector<AffineMap> maps;
  DenseMap<Value, unsigned> inputNumber;
  auto add = [&](Value value, AffineMap map) {
    auto [entry, inserted] = inputNumber.try_emplace(value, inputs.size());
    if (inserted) { inputs.push_back(value); maps.push_back(map); }
    return entry->second;
  };
  auto pMaps = producer.getIndexingMapsArray();
  auto cMaps = consumer.getIndexingMapsArray();
  for (auto [i, input] : llvm::enumerate(producer.getDpsInputs())) add(input, pMaps[i]);
  for (auto [i, input] : llvm::enumerate(consumer.getDpsInputs()))
    if (i != inputIndex) add(input, cMaps[i]);
  maps.push_back(cMaps.back());
  rewriter.setInsertionPoint(consumer);
  auto result = rewriter.create<linalg::GenericOp>(
      consumer.getLoc(), consumer.getResultTypes(), inputs,
      consumer.getDpsInits(), maps, consumer.getIteratorTypesArray(),
      [&](OpBuilder &nested, Location, ValueRange arguments) {
        IRMapping mapping;
        for (auto [i, input] : llvm::enumerate(producer.getDpsInputs()))
          mapping.map(producer.getBody()->getArgument(i), arguments[inputNumber[input]]);
        for (Operation &scalar : producer.getBody()->without_terminator())
          nested.clone(scalar, mapping);
        Value produced = mapping.lookupOrDefault(
            producer.getBody()->getTerminator()->getOperand(0));
        for (auto [i, input] : llvm::enumerate(consumer.getDpsInputs()))
          mapping.map(consumer.getBody()->getArgument(i),
                      i == inputIndex ? produced : arguments[inputNumber[input]]);
        mapping.map(consumer.getBody()->getArguments().back(), arguments.back());
        for (Operation &scalar : consumer.getBody()->getOperations())
          nested.clone(scalar, mapping);
      });
  // Keep non-structural consumer metadata. Reconstructed indexing maps and
  // operand segments come from the builder, never the old operand list.
  for (NamedAttribute attribute : consumer->getAttrs()) {
    StringRef name = attribute.getName().strref();
    if (name == "indexing_maps" || name == "iterator_types" ||
        name == "operand_segment_sizes" || name == "operandSegmentSizes")
      continue;
    result->setAttr(attribute.getName(), attribute.getValue());
  }
  // clone(), rather than creating algebraic replacements, retains every cast
  // and rounding/overflow/fastmath attribute in its exact original order.
  return result;
}

static std::optional<uint64_t> bytes(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape()) return std::nullopt;
  uint64_t count = tensor.getNumElements(), size = width(tensor.getElementType());
  if (!size || count > UINT64_MAX / size) return std::nullopt;
  return count * size;
}

static cost::GraphFeatures graph(ArrayRef<linalg::GenericOp> operations,
                                const cost::Profile &profile) {
  cost::GraphFeatures graph;
  graph.legalityProved = true;
  graph.memoryAccountingProved = true;
  graph.sameLaunchGeometryProved = true;
  graph.sequentialIterations = 1;
  DenseMap<Value, SmallVector<size_t>> stored;
  DenseSet<Value> buffers;
  uint64_t peakVectorUpperBound = 0, ubUpperBound = 0;
  auto append = [&](cost::OpKind op, Type in, Type out, uint64_t units,
                    cost::Mask mask, ArrayRef<size_t> dependencies,
                    ArrayRef<size_t> dataDependencies) {
    cost::Node node;
    node.op = op; node.inputType = dtype(in); node.outputType = dtype(out);
    node.unitsPerIteration = units; node.repetitions = 1; node.mask = mask;
    node.predecessors.assign(dependencies.begin(), dependencies.end());
    node.dataPredecessors = std::vector<size_t>(dataDependencies.begin(), dataDependencies.end());
    graph.nodes.push_back(std::move(node));
    return graph.nodes.size() - 1;
  };
  SmallVector<size_t> stageFence;
  for (linalg::GenericOp op : operations) {
    if (op.getNumLoops() != 1) {
      graph.memoryAccountingProved = false; return graph;
    }
    uint64_t liveVectors = 0;
    auto outType = cast<RankedTensorType>(op.getResult(0).getType());
    uint64_t elements = outType.getNumElements();
    const Type elementType = outType.getElementType();
    // Mixed-width casts have different AV2 issue/lane mappings. Preserve them
    // in the mechanism transform, but fail closed in production estimation
    // until that mapping is independently calibrated and proved.
    for (Value value : op.getDpsInputs())
      if (getElementTypeOrSelf(value.getType()) != elementType) {
        graph.memoryAccountingProved = false; return graph;
      }
    for (Operation &scalar : op.getBody()->without_terminator())
      for (Type type : scalar.getResultTypes())
        if (type != elementType) {
          graph.memoryAccountingProved = false; return graph;
        }
    if (!profile.vectorBytes || profile.vectorBytes % width(elementType)) {
      graph.memoryAccountingProved = false; return graph;
    }
    const uint64_t lanes = profile.vectorBytes / width(elementType);
    const uint64_t chunks = elements / lanes + (elements % lanes != 0);
    const uint64_t bodySize = op.getBody()->getOperations().size();
    if (chunks > 8192 || bodySize + op.getNumDpsInputs() + 1 > 8192 / chunks) {
      graph.memoryAccountingProved = false; return graph;
    }
    // Count unique materialized tensor buffers once for a conservative UB
    // peak. This is an upper bound, not allocator output or physical traffic.
    SmallVector<Value> storage(op.getDpsInputs());
    storage.push_back(op.getResult(0));
    for (Value value : storage) {
      if (!isa<RankedTensorType>(value.getType()) || !buffers.insert(value).second) continue;
      auto count = bytes(value.getType());
      if (!count || ubUpperBound > UINT64_MAX - *count) {
        graph.memoryAccountingProved = false; return graph;
      }
      ubUpperBound += *count;
    }
    SmallVector<size_t> stageStores;
    for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
    SmallVector<size_t> scheduleRoot(stageFence);
    if (!stageStores.empty()) scheduleRoot.push_back(stageStores.back());
    DenseMap<Value, size_t> values;
    liveVectors = 2; // Conservative masks/predicate scratch allowance.
    uint64_t activeElements = std::min(lanes, elements - chunk * lanes);
    auto mask = activeElements == lanes ? cost::Mask::Full : cost::Mask::Tail;
    for (auto [i, input] : llvm::enumerate(op.getDpsInputs())) {
      if (op.getBody()->getArgument(i).use_empty()) continue;
      auto type = dyn_cast<RankedTensorType>(input.getType());
      if (!type) { ++liveVectors; continue; } // Captured scalar/broadcast.
      SmallVector<size_t> deps(scheduleRoot);
      SmallVector<size_t> dataDeps;
      if (stored.count(input)) { deps.push_back(stored[input][chunk]); dataDeps.push_back(stored[input][chunk]); }
      llvm::sort(deps); deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
      values[op.getBody()->getArgument(i)] = append(cost::OpKind::UBRead,
          type.getElementType(), type.getElementType(), activeElements * width(elementType), mask, deps, dataDeps);
      ++liveVectors;
    }
    for (Operation &scalar : op.getBody()->without_terminator()) {
      if (isa<arith::ConstantOp>(scalar)) { ++liveVectors; continue; }
      SmallVector<size_t> deps;
      for (Value operand : scalar.getOperands()) {
        if (values.count(operand)) deps.push_back(values[operand]);
      }
      llvm::sort(deps); deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
      SmallVector<size_t> dataDeps(deps);
      if (deps.empty()) deps.append(scheduleRoot.begin(), scheduleRoot.end());
      Type in = scalar.getNumOperands() ? scalar.getOperand(0).getType()
                                       : scalar.getResult(0).getType();
      values[scalar.getResult(0)] = append(kind(scalar), in,
          scalar.getResult(0).getType(), 1, mask, deps, dataDeps);
      ++liveVectors;
    }
    Value yielded = op.getBody()->getTerminator()->getOperand(0);
    SmallVector<size_t> deps;
    if (values.count(yielded)) deps.push_back(values[yielded]);
    SmallVector<size_t> dataDeps(deps);
    if (deps.empty()) deps.append(scheduleRoot.begin(), scheduleRoot.end());
    stageStores.push_back(append(cost::OpKind::UBWrite,
        outType.getElementType(), outType.getElementType(), activeElements * width(elementType), mask, deps, dataDeps));
    // A conservative live-set upper bound, not an assertion of allocation.
    // It includes every used input and every scalar result simultaneously.
    if (liveVectors > UINT64_MAX / profile.vectorBytes) {
      graph.memoryAccountingProved = false; return graph;
    }
    peakVectorUpperBound = std::max(peakVectorUpperBound, liveVectors * profile.vectorBytes);
    }
    stored[op.getResult(0)] = stageStores;
    // Unfused linalg operations lower to separate full-tile vector loops.
    // Fence the next stage behind ALL writes, not the textually last write.
    stageFence = std::move(stageStores);
  }
  graph.peakLiveVectorBytes = peakVectorUpperBound;
  graph.peakUBBytes = ubUpperBound;
  return graph;
}

static llvm::json::Value countJSON(cost::Count count) {
  if (!count || *count > INT64_MAX) return nullptr;
  return static_cast<int64_t>(*count);
}

static llvm::json::Object graphJSON(const cost::GraphFeatures &graph) {
  llvm::json::Array nodes;
  for (const auto &node : graph.nodes) {
    llvm::json::Array predecessors, data;
    for (size_t index : node.predecessors) predecessors.push_back(static_cast<int64_t>(index));
    if (node.dataPredecessors)
      for (size_t index : *node.dataPredecessors) data.push_back(static_cast<int64_t>(index));
    nodes.push_back(llvm::json::Object{
        {"op", cost::name(node.op)}, {"input_type", cost::name(node.inputType)},
        {"output_type", cost::name(node.outputType)}, {"mask", cost::name(node.mask)},
        {"units_per_iteration", countJSON(node.unitsPerIteration)},
        {"repetitions", countJSON(node.repetitions)},
        {"predecessors", std::move(predecessors)}, {"data_predecessors", std::move(data)}});
  }
  return llvm::json::Object{
      {"nodes", std::move(nodes)},
      {"sequential_iterations", countJSON(graph.sequentialIterations)},
      {"peak_live_vector_bytes", countJSON(graph.peakLiveVectorBytes)},
      {"peak_ub_bytes", countJSON(graph.peakUBBytes)},
      {"legality_proved", graph.legalityProved},
      {"memory_accounting_proved", graph.memoryAccountingProved},
      {"same_launch_geometry_proved", graph.sameLaunchGeometryProved},
      {"has_cube", graph.hasCube}, {"has_gather", graph.hasGather},
      {"has_reduction_broadcast", graph.hasReductionBroadcast}};
}

static void dumpGraphs(func::FuncOp function, linalg::GenericOp producer,
                       linalg::GenericOp consumer, unsigned inputIndex,
                       const std::vector<cost::Candidate> &candidates,
                       const cost::Decision &decision, const cost::Profile &profile,
                       const cost::Binding &binding, bool diagnosticBootstrap) {
  llvm::json::Array plans;
  for (const auto &candidate : candidates)
    plans.push_back(llvm::json::Object{{"id", candidate.id},
                                     {"graph", graphJSON(candidate.graph)}});
  auto pID = producer->getAttrOfType<StringAttr>(kNode);
  auto cID = consumer->getAttrOfType<StringAttr>(kNode);
  llvm::json::Object record{
      {"schema_version", 1}, {"function", function.getSymName().str()},
      {"edge_id", pID.getValue().str() + ".r0->" + cID.getValue().str() + ".in" + std::to_string(inputIndex)},
      {"target", binding.target}, {"compiler_identity", binding.compilerIdentity},
      {"profile_manifest_sha256", profile.measurementSha256},
      {"diagnostic_bootstrap", diagnosticBootstrap},
      {"device_timing_performed", false},
      {"model_scope", "local-tile/chunk-serialized/participating-UB-bound"},
      {"admitted", decision.admitted && !diagnosticBootstrap},
      {"reason", decision.reason}, {"predicted_gain_ns", decision.predictedGainNs},
      {"threshold_ns", decision.thresholdNs}, {"candidates", std::move(plans)}};
  // One machine-readable line; diagnostics never become a measurement receipt.
  llvm::errs() << "VF_CLASSIFIED_GRAPH " << llvm::json::Value(std::move(record)) << "\n";
}

// Defined after the portable profile API is included. No production default
// costs are provided: a missing, synthetic, or incorrectly bound file returns
// before cloning or generalization and preserves the original input exactly.
struct GeneralizeCandidate : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  using OpInterfaceRewritePattern<linalg::LinalgOp>::OpInterfaceRewritePattern;
  LogicalResult matchAndRewrite(linalg::LinalgOp op, PatternRewriter &rewriter) const override {
    if (isa<linalg::GenericOp, hfusion::LoadOp, hfusion::StoreOp,
            hfusion::GatherOp, linalg::FillOp>(op.getOperation()) ||
        !op.hasPureTensorSemantics() || (op.getNumLoops() != 1 && op.getNumLoops() != 2) ||
        op.getNumReductionLoops() != 0 || op->getNumResults() != 1 ||
        hfusion::isMatmulOps(op) || scope::utils::isInCubeScope(op))
      return failure();
    return success(succeeded(generalizeNamedOp(rewriter, op)));
  }
};

static void run(Operation *operation, bool stackLimit) {
  auto function = dyn_cast<func::FuncOp>(operation);
  auto module = operation->getParentOfType<ModuleOp>();
  if (!function || !module || function.isExternal()) return;
  auto skip = module->getAttrOfType<BoolAttr>("hfusion.vf_classified_skip");
  if ((skip && skip.getValue()) || analysis::isCubeFunc(function)) return;
  auto attr = [&](StringRef name) {
    auto value = module->getAttrOfType<StringAttr>(name);
    return value ? value.getValue().str() : std::string();
  };
  const bool testOnly = module->hasAttr("hfusion.vf_classified_test_only");
  const bool regionOnly = module->hasAttr("hfusion.vf_classified_region_only");
  auto diagnosticAttr = module->getAttrOfType<BoolAttr>("hfusion.vf_classified_diagnostics");
  const bool diagnostics = (diagnosticAttr && diagnosticAttr.getValue()) || testOnly;
  cost::Binding binding{attr("hfusion.vf_cost_target"), attr("hfusion.vf_cost_binding")};
  std::optional<cost::Profile> profile;
  bool diagnosticBootstrap = false;
  if (!testOnly && !regionOnly) {
    auto restricted = module->getAttrOfType<BoolAttr>("hfusion.vf_classified_restricted_caps");
    if (!restricted || !restricted.getValue()) {
      if (diagnostics) function.emitRemark("classified VF: retained original plan; baseline-materialization-unproved");
      return;
    }
    auto buffer = llvm::MemoryBuffer::getFile(attr("hfusion.vf_cost_profile"));
    if (!buffer) {
      if (diagnostics) function.emitRemark("classified VF: retained original plan; calibration file unavailable");
      return;
    }
    auto loaded = cost::parseClassifiedProfileOnce((*buffer)->getBuffer(), binding,
                                                  /*diagnosticBootstrap=*/diagnostics);
    if (!loaded.profile) {
      if (diagnostics) function.emitRemark() << "classified VF: retained original plan; " << loaded.reason;
      return;
    }
    profile = std::move(loaded.profile);
    diagnosticBootstrap = loaded.diagnosticOnlyBootstrap;
  }

  // Private scratch module gives a transactional transformation, while retaining
  // actual device-spec attributes for stack and architecture legality queries.
  // It never inserts temporary symbols into the live pass-manager module.
  OwningOpRef<ModuleOp> scratch(ModuleOp::create(module.getLoc()));
  scratch.get()->setAttrs(module->getAttrs());
  auto clone = cast<func::FuncOp>(function->clone());
  scratch.get().getBody()->push_back(clone);
  RewritePatternSet generalize(function.getContext());
  generalize.add<GeneralizeCandidate>(function.getContext());
  if (failed(applyPatternsGreedily(clone, std::move(generalize)))) {
    return;
  }
  OpBuilder builder(function.getContext());
  uint64_t ordinal = 0;
  clone.walk([&](linalg::GenericOp op) {
    op->setAttr(kNode, builder.getStringAttr(function.getSymName().str() +
        ":g" + std::to_string(ordinal++)));
  });
  IRRewriter rewriter(function.getContext());
  bool changed = false;
  unsigned accepted = 0;
  // Bounded greedy chain extension. Each decision compares the current legal
  // partition against exactly one contraction; no device timing or name lookup.
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    bool fusedOne = false;
    SmallVector<linalg::GenericOp> consumers;
    clone.walk([&](linalg::GenericOp op) { consumers.push_back(op); });
    for (linalg::GenericOp consumer : consumers) {
      if (!supported(consumer)) continue;
      for (auto [inputIndex, input] : llvm::enumerate(consumer.getDpsInputs())) {
        auto producer = input.getDefiningOp<linalg::GenericOp>();
        if (!producer || !legalEdge(producer, consumer, inputIndex, stackLimit)) continue;
        auto candidate = fuse(rewriter, producer, consumer, inputIndex);
        bool admit = testOnly || regionOnly;
        cost::Decision decision;
        if (!admit) {
          std::vector<cost::Candidate> candidates;
          candidates.push_back({"original-partition", graph({producer, consumer}, *profile)});
          candidates.push_back({"register-chain", graph({candidate}, *profile)});
          decision = cost::pick(candidates, 0, *profile, binding);
          if (diagnostics)
            dumpGraphs(function, producer, consumer, inputIndex, candidates,
                       decision, *profile, binding, diagnosticBootstrap);
          admit = decision.admitted && !diagnosticBootstrap;
        }
        if (!admit) {
          if (diagnostics) function.emitRemark() << "classified VF edge rejected: " << decision.reason;
          rewriter.eraseOp(candidate); continue;
        }
        auto pID = producer->getAttrOfType<StringAttr>(kNode);
        auto cID = consumer->getAttrOfType<StringAttr>(kNode);
        std::string edge = pID.getValue().str() + ".r0->" + cID.getValue().str() +
                           ".in" + std::to_string(inputIndex);
        SmallVector<Attribute> edges;
        for (auto op : {producer, consumer})
          if (auto old = op->getAttrOfType<ArrayAttr>(kEdges))
            edges.append(old.begin(), old.end());
        edges.push_back(builder.getStringAttr(edge));
        candidate->setAttr(kEdges, builder.getArrayAttr(edges));
        candidate->setAttr(kNode, cID);
        candidate->setAttr(kRegion, builder.getStringAttr(cID.getValue()));
        candidate->setAttr("hfusion.vf_classified_admission", builder.getStringAttr(
            testOnly ? "test-only-mechanism" : regionOnly ? "region-only-ablation" : decision.reason));
        candidate->setAttr("hfusion.vf_classified_model_scope", builder.getStringAttr(
            "local-tile/chunk-serialized/participating-UB-bound"));
        // This count covers the contracted edge only. It is static necessary UB
        // traffic at the linalg level, not a final-machine or profiler claim.
        auto edgeBytes = bytes(producer.getResult(0).getType());
        if (edgeBytes && *edgeBytes <= INT64_MAX / 2)
          candidate->setAttr("hfusion.vf_classified_edge_bytes", builder.getI64IntegerAttr(2 * *edgeBytes));
        if (!testOnly && !regionOnly) {
          candidate->setAttr("hfusion.vf_classified_predicted_gain_ns", builder.getF64FloatAttr(decision.predictedGainNs));
          candidate->setAttr("hfusion.vf_classified_profile_sha256", builder.getStringAttr(profile->measurementSha256));
        }
        if (diagnostics) function.emitRemark() << "classified VF selected " << edge
          << "; one scalar region, exact casts retained; actual lower-level traffic requires audit";
        rewriter.replaceOp(consumer, candidate.getResults());
        if (producer->use_empty()) rewriter.eraseOp(producer);
        changed = fusedOne = true; ++accepted;
        break;
      }
      if (fusedOne) break;
    }
    if (!fusedOne) break;
  }
  if (changed) {
    function.getBody().takeBody(clone.getBody());
    function->setAttr("hfusion.vf_classified_accepted_edges", builder.getI64IntegerAttr(accepted));
    if (regionOnly) function->setAttr("hfusion.vf_classified_region_only", builder.getUnitAttr());
  }
}
} // namespace classified_region
