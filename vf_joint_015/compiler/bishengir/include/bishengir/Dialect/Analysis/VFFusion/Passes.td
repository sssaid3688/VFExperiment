//===- Passes.td - Scope pass definition file --------------*- tablegen -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#ifndef BISHENGIR_DIALECT_ANALYSIS_VFFUSION_PASSES_TD
#define BISHENGIR_DIALECT_ANALYSIS_VFFUSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def VFFusion : Pass<"vf-fusion", "mlir::ModuleOp"> {
  let summary = "VFusion Fuse operations";
  let description = [{
    This pass fuses operations based on the fusion kind strategies.

    Example:

    ```mlir
    module {
      func.func @test() {
        <fusible_operations>
        <infusible_operations>
        return
      }
    }
    ```

    will be transformed into:

    ```mlir
    module {
      func.func @test_fused_0() {
        <fusible_operations>
        return
      }
      func.func @test() {
        call @test_fused_0() : () -> ()
        <infusible_operations>
        return
      }
    }
    ```
  }];
  let constructor = "mlir::analysis::createVFFusionPass()";
  let dependentDialects = ["mlir::func::FuncDialect"];
  let options =
      [Option<"fusionMode", "fusion-mode", "::mlir::analysis::FusionMode",
              "analysis::FusionMode::MaxParallel",
              "Strategy of fusing operations",
              [{::llvm::cl::values(
               clEnumValN(analysis::FusionMode::AllOp, "all-op",
                          "Fuse all vector operations"),
               clEnumValN(analysis::FusionMode::MaxParallel, "max-parallel",
                          "Fuse operations for max parallel"),
               clEnumValN(analysis::FusionMode::UBAwareOp, "ub-aware-op",
                          "Fuse operations with UB budget awareness"),
               clEnumValN(analysis::FusionMode::UBAwareMaxParallel, "ub-aware-max-parallel",
                          "Fuse operations for max parallel with UB budget awareness"),
               clEnumValN(analysis::FusionMode::UBAwareMaxParallelV2Reduction, "ub-aware-max-parallel-v2-reduction",
                          "UB-aware max parallel with guarded reduction epilogues only"),
               clEnumValN(analysis::FusionMode::UBAwareMaxParallelV2, "ub-aware-max-parallel-v2",
                          "UB-aware max parallel with guarded reduction epilogues and cost fixes"),
               clEnumValN(analysis::FusionMode::UBAwareMaxParallelV3Classified, "ub-aware-max-parallel-v3-classified",
                          "Measured graph-classified register fusion with original UB-aware fallback"))}]>,
      Option<"classifiedCostProfile", "classified-cost-profile", "std::string", /*default=*/"\"\"",
              "Hardware and compiler-bound measured cost profile; missing/invalid profiles retain original selection">,
      Option<"prepareClassifiedOnly", "prepare-classified-only", "bool", /*default=*/"false",
              "Set classified module identity before pre-vectorization selection, without rewriting IR">,
      Option<"classifiedRegionOnly", "classified-region-only", "bool", /*default=*/"false",
              "Explicit mechanism ablation: legal register regions without calibrated selection">,
      Option<"classifiedRestrictedCaps", "classified-restricted-caps", "bool", /*default=*/"false",
              "Pipeline proof that requested HFusion caps are 1/0 for the modeled baseline">,
      Option<"structuralBoundaryRanking", "structural-boundary-ranking", "bool", /*default=*/"false",
              "Opt-in full-v2 structural boundary-saving ranking; not a latency model">,
      Option<"decisionDiagnostics", "decision-diagnostics", "bool", /*default=*/"false",
              "Emit deterministic JSON decisions for opt-in v2 fusion modes">,
      Option<"enableOutlineCF", "enable-outline-cf", "bool", /*default=*/"false",
              "Enable outlining control-flow operations">,
      Option<"enableOutlineMemref", "enable-outline-memref", "bool", /*default=*/"false",
              "Enable outlining memref operands">,
      Option<"enableOutlineArith", "enable-outline-arith", "bool", /*default=*/"false",
              "Enable outlining arith operations">,
      Option<"enableOutlineCube", "enable-outline-cube", "bool", /*default=*/"false",
              "Enable outlining cube operations">,
      Option<"maxVFParams", "max-vf-params", "int64_t", /*default=*/"58",
              "Maximum 16-bit function-parameter register budget for an outlined fused function; "
              "32-bit parameters consume 2 units, and -1 disables the limit">,
      Option<"enableVFStackLimit", "enable-vf-stack-limit", "bool", /*default=*/"false",
              "Enable conservative vector function stack slot limit">,
      Option<"enableRA", "enable-ra", "bool", /*default=*/"true",
             "Skip row-reduction (dim=0) sum ops in VF fusion">,
      Option<"enableAR", "enable-ar", "bool", /*default=*/"false",
             "Skip column-reduction (dim!=0) sum ops in VF fusion">
      ];
}

#endif // BISHENGIR_DIALECT_ANALYSIS_VFFUSION_PASSES_TD
