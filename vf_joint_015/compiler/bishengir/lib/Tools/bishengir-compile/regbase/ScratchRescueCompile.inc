// Included inside BiShengIRCompileMain.cpp's anonymous namespace.
// Sixth attempt only. Existing five attempts and successful output paths are
// untouched. This transaction has no setters for computational options.
static std::optional<std::vector<std::string>> rescueArtifactArgs(
    const std::vector<std::string> &args,
    const std::map<std::string, std::string> &paths,
    const std::map<std::string, std::string> &oldPaths,
    bool allowBareOptionNames) {
  std::vector<std::string> result;
  for (size_t i = 0; i < args.size(); ++i) {
    StringRef arg(args[i]);
    // getHIVMCArgs may store bare option names; runExternalHIVMC prefixes them.
    if (arg.starts_with("-") || allowBareOptionNames) {
      auto pair = arg.ltrim('-').split('=');
      auto replacement = paths.find(pair.first.str());
      if (replacement != paths.end()) {
        auto old = oldPaths.find(pair.first.str());
        if (old == oldPaths.end()) return std::nullopt;
        if (arg.contains('=')) {
          if (pair.second != old->second) return std::nullopt;
        } else {
          // A separate token is a value ONLY if it exactly matches the value
          // already parsed into the last executed config. Never swallow a
          // following computational flag, an implicit value, or a positional
          // token whose role cannot be proved from that config.
          if (i + 1 >= args.size() || args[i + 1].empty() ||
              StringRef(args[i + 1]).starts_with("-") ||
              args[i + 1] != old->second) return std::nullopt;
          ++i;
        }
        result.push_back("--" + pair.first.str() + "=" + replacement->second);
        continue;
      }
    }
    result.push_back(args[i]);
  }
  return result;
}

// A small fixed bundle: optional metadata, optional feature+IR, then object.
// Prepare sibling temporary copies first, retain backend originals, and roll
// back any published sidecar if a later rename fails. Caller returns success
// only after the object (last entry) has committed.
static bool commitScratchArtifacts(
    const std::vector<std::pair<std::string, std::string>> &files,
    StringRef directory) {
  struct File {
    std::string target, temporary, backup;
    bool existed, published, eraseOptional;
  };
  std::vector<File> staged;
  for (const auto &file : files) {
    uint64_t size = 0;
    bool eraseOptional = file.first.empty();
    if (!eraseOptional &&
        (llvm::sys::fs::file_size(file.first, size) || !size)) return false;
    for (const auto &other : staged)
      if (other.target == file.second) return false;
    int fd = -1;
    SmallString<256> temporary;
    if (!eraseOptional) {
      if (llvm::sys::fs::createUniqueFile(file.second + ".scratch-rescue-%%%%%%",
                                        fd, temporary)) return false;
      llvm::sys::Process::SafelyCloseFileDescriptor(fd);
    }
    bool existed = llvm::sys::fs::exists(file.second);
    SmallString<256> backup(directory);
    llvm::sys::path::append(backup, "previous-" + std::to_string(staged.size()));
    if ((existed && llvm::sys::fs::copy_file(file.second, backup)) ||
        (!eraseOptional && llvm::sys::fs::copy_file(file.first, temporary))) return false;
    staged.push_back({file.second, temporary.str().str(), backup.str().str(),
                      existed, false, eraseOptional});
  }
  for (auto &file : staged) {
    std::error_code publishError = file.eraseOptional
        ? llvm::sys::fs::remove(file.target)
        : llvm::sys::fs::rename(file.temporary, file.target);
    if (publishError) {
      // Preserve all evidence, including backups. Never report success after
      // an I/O failure; report rollback failures explicitly as well.
      for (auto &prior : staged) {
        if (!prior.published) continue;
        std::error_code ec = prior.existed
            ? llvm::sys::fs::copy_file(prior.backup, prior.target)
            : llvm::sys::fs::remove(prior.target);
        if (ec) llvm::errs() << "SCRATCH_CAPACITY_ROLLBACK_IO_ERROR "
                             << prior.target << " " << ec.message() << "\n";
      }
      return false;
    }
    file.published = true;
  }
  return true;
}

static bool runScratchCapacityRescue(
    ModuleOp original, ModuleOp &committed,
    const BiShengIRCompileMainConfig &lastExecutedConfig,
    const std::shared_ptr<hivm::PlanMemoryAttempt> &lastAttempt,
    const std::vector<std::shared_ptr<hivm::PlanMemoryAttempt>> &history,
    std::shared_ptr<hivm::PlanMemoryAttempt> &activeAttempt) {
  if (!lastAttempt || !lastAttempt->admitsSixthAttempt() ||
      lastExecutedConfig.getEnableTuningMode() ||
      lastExecutedConfig.shouldEnableCPURunner() ||
      lastExecutedConfig.getOutputFile().empty() ||
      lastExecutedConfig.getOutputFile() == "-" ||
      lastExecutedConfig.getTritonMetadataOutput() == "--" ||
      getCompileFlow(lastExecutedConfig) != CompileFlow::Simd)
    return false;
  activeAttempt = std::make_shared<hivm::PlanMemoryAttempt>();
  activeAttempt->outerAttempt = 6;
  activeAttempt->permitScratchRescue = true;
  activeAttempt->expectedFailure = lastAttempt->failure;
  llvm::errs() << "SCRATCH_CAPACITY_RESCUE attempt=6 previous_attempt=5 function="
               << lastAttempt->failure->function << "\n";
  for (unsigned i = 0; i < lastAttempt->failure->attempts.size(); ++i) {
    const auto &capacity = lastAttempt->failure->attempts[i].front();
    llvm::errs() << "SCRATCH_CAPACITY_PREVIOUS seed=" << i
                 << " required_bits=" << capacity.requiredBits
                 << " available_bits=" << capacity.availableBits << "\n";
  }
  // The legacy loop may clear its Diagnostic vector when changing fallback
  // flags. Keep each failed attempt's rendered errors as separate evidence.
  for (const auto &previous : history)
    for (const auto &diagnostic : previous->diagnostics)
      llvm::errs() << "SCRATCH_CAPACITY_PREVIOUS_DIAGNOSTIC attempt="
                   << previous->outerAttempt << " " << diagnostic << "\n";

  BiShengIRCompileMainConfig retryConfig = lastExecutedConfig;
  // Separate output evidence, even on failure. Do not clean it automatically.
  llvm::SmallString<256> directory;
  if (llvm::sys::fs::createUniqueDirectory(
          lastExecutedConfig.getOutputFile() + ".scratch-rescue", directory)) {
    activeAttempt->rescueReason = "cannot-create-transaction-directory";
    return false;
  }
  llvm::SmallString<256> output(directory);
  llvm::sys::path::append(output, "kernel");
  retryConfig.setOutputFile(output.str().str());
  retryConfig.setSaveTemps(directory.str().str());
  auto artifact = [&](StringRef name) {
    SmallString<256> path(directory); llvm::sys::path::append(path, name);
    return path.str().str();
  };
  retryConfig.setVfPlanFeatureOutput(lastExecutedConfig.getVfPlanFeatureOutput().empty()
                                       ? "" : artifact("features.json"));
  retryConfig.setTritonMetadataOutput(lastExecutedConfig.getTritonMetadataOutput().empty()
                                       ? "" : artifact("metadata.json"));
  std::map<std::string, std::string> paths = {
      {"o", output.str().str()}, {"output", output.str().str()},
      {"save-temps", directory.str().str()},
      {"vf-plan-feature-output", retryConfig.getVfPlanFeatureOutput()},
      {"triton-metadata-output", retryConfig.getTritonMetadataOutput()}};
  std::map<std::string, std::string> oldPaths = {
      {"o", lastExecutedConfig.getOutputFile()}, {"output", lastExecutedConfig.getOutputFile()},
      {"save-temps", lastExecutedConfig.getSaveTemps()},
      {"vf-plan-feature-output", lastExecutedConfig.getVfPlanFeatureOutput()},
      {"triton-metadata-output", lastExecutedConfig.getTritonMetadataOutput()}};
  auto clArgs = rescueArtifactArgs(retryConfig.getClArgs(), paths, oldPaths, false);
  auto downstreamArgs = rescueArtifactArgs(retryConfig.getHIVMCArgs(), paths, oldPaths, true);
  if (!clArgs || !downstreamArgs) {
    activeAttempt->rescueReason = "unproved-artifact-argument-value-binding";
    return false;
  }
  retryConfig.setClArgs(std::move(*clArgs));
  retryConfig.setHIVMCArgs(std::move(*downstreamArgs));
  llvm::errs() << "SCRATCH_CAPACITY_ARTIFACT_DIRECTORY " << directory << "\n";

  OwningOpRef<ModuleOp> transaction(cast<ModuleOp>(original->clone()));
  auto finalPipeline = [&](mlir::PassManager &pm,
                           const BiShengIRCompileMainConfig &cfg) {
    regbase::buildFinalHIVMPipelinesForAttempt(pm, cfg, activeAttempt);
  };
  bool success = runModulePipeline(transaction.get(), regbase::buildBiShengHIRPipeline,
                                   retryConfig, "BiShengHIR-scratch-rescue");
  success = success && runModulePipeline(transaction.get(), finalPipeline,
                                         retryConfig, "HIVM-scratch-rescue", activeAttempt);
  success = success && activeAttempt->rescueCommitted &&
            !activeAttempt->unclassifiedError;
  success = success && runModulePipeline(transaction.get(),
      regbase::buildBiShengHIRAVEToLLVMPipeline, retryConfig, "SIMD-scratch-rescue");
  if (success) addBitcodeAttrsToModule(transaction.get(),
                                     retryConfig.getExecutablePath(), retryConfig);
  ModuleOp externalModule = transaction.get();
  success = success && succeeded(runExternalHIVMC(externalModule, retryConfig));
  success = success && !activeAttempt->unclassifiedError;
  if (!success) {
    llvm::errs() << "SCRATCH_CAPACITY_RESCUE_ROLLBACK "
                 << activeAttempt->rescueReason << "\n";
    return false;
  }
  // CANN and MeasuredPlanDispatch both use replace_extension, not appending .o.
  llvm::SmallString<256> stagedObject(output), targetObject(lastExecutedConfig.getOutputFile());
  llvm::sys::path::replace_extension(stagedObject, "o");
  llvm::sys::path::replace_extension(targetObject, "o");
  std::vector<std::pair<std::string, std::string>> files;
  if (!retryConfig.getTritonMetadataOutput().empty()) {
    // Original AIV compilation may legally omit this optional sidecar. An
    // absent new sidecar must clear, rather than inherit, stale old metadata.
    files.push_back({llvm::sys::fs::exists(retryConfig.getTritonMetadataOutput())
                         ? retryConfig.getTritonMetadataOutput() : "",
                     lastExecutedConfig.getTritonMetadataOutput()});
  }
  if (!retryConfig.getVfPlanFeatureOutput().empty()) {
    files.push_back({retryConfig.getVfPlanFeatureOutput() + ".mlir",
                     lastExecutedConfig.getVfPlanFeatureOutput() + ".mlir"});
    files.push_back({retryConfig.getVfPlanFeatureOutput(),
                     lastExecutedConfig.getVfPlanFeatureOutput()});
  }
  files.push_back({stagedObject.str().str(), targetObject.str().str()});
  if (!commitScratchArtifacts(files, directory)) {
    activeAttempt->rescueReason = "external-object-commit-failed";
    return false;
  }
  committed = transaction.release();
  activeAttempt->rescueReason = "complete-object-committed";
  llvm::errs() << "SCRATCH_CAPACITY_RESCUE_COMMIT object=" << targetObject
               << " merges=" << activeAttempt->merges.size() << "\n";
  return true;
}
