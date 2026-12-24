# VF-015 · VF 融合与代价模型

本目录收录 Ascend 950PR 上的 VF 融合实现、单算子学习型排序器、完整生成的解析调度器和配对计时。VF-015 沿用 VF-011 编译器的融合变换。模型选择发生在执行前，稳态计时排除首次编译。

## 在 CPU 上复核

从仓库根目录执行以下命令。Python 3.10 及以上版本即可，只用标准库。建议使用 Python 3.11。

```sh
python -B vf_joint_015/replay.py
python -B vf_joint_015/calibrated/train.py
```

第一条命令从逐候选特征重算单算子选择，核对查询分块，并从配对时间重建整模型统计。第二条命令读取 [26 个开发配置](calibrated/calibration.json)，使用其中 19 个有多个候选的配置构造 31 个训练对，复算 14 个系数并与部署权重核对。脚本不覆盖部署权重。公开训练数据仅保留特征、几何参数和设备时延。

[交互式结果](comparison.html) 下载后可在本地浏览器打开。[单算子汇总](calibrated/results/calibrated84/SUMMARY.md) · [消融结果](calibrated/results/calibrated84/ABLATION.md) · [逐次选择](calibrated/results/calibrated84/choices.csv) · [预填充 IR 分析](width_test/ir_width.md)

## 实现入口

| 功能 | 代码 | 在本轮实验中的作用 |
|---|---|---|
| 编译器 VF 融合 | [PreVectorizationFusion.cpp](compiler/bishengir/lib/Dialect/HFusion/Transforms/PreVectorizationFusion.cpp#L963) · [PlanCandidateFusion.inc](compiler/bishengir/lib/Dialect/HFusion/Transforms/PlanCandidateFusion.inc#L703) | HFusion 向量化前检查生产者和消费者，融合逐元素链、归约边界和符合条件的混合核尾部 |
| 低层特征 | [WholeKernelFeatures.h](compiler/bishengir/include/bishengir/Tools/bishengir-compile/regbase/WholeKernelFeatures.h) | 提取执行次数、UB 读写、同步与归约等信息 |
| 单算子 VF + CM | [候选生成](calibrated/space.py) · [打分及冻结权重](calibrated/cost.py) · [编译](calibrated/dispatch.py) · [选择和计时](calibrated/worker.py) | 比较 Staged、Chain、Reduce-Pre 和允许的分块变体。若预测分差不足 0.02 则保留默认 Staged |
| 整模型 B | [JIT 入口](e2e_aligned/adapter15.py) · [解析估计与 Attention 实现](e2e_aligned/candidate_plugin.py) | 估计最忙任务、总工作量和尾部空闲，选 Attention、向量与激活调度 |
| 整模型 C | [查询行数选择](width_test/width_policy.py) · [绑定与执行](width_test/run_width.py) | 保留规则 R 的解码，仅在预填充中比较 16、32、64 个查询行，并使用 B 的预填充向量及激活分块 |
| 消融 | [阶段规则 R](e2e_rule/run_rule.py) · [固定 64 行 D](width_test/static64.py) | 分别控制 Attention 阶段规则和查询行数 |

单算子的 Cost Model 在主机端对已验证候选打分。完整生成沿用固定 Staged，使用独立的解析模型。整模型加速不能直接归给单算子训练出的权重。

## 实测结果

单算子覆盖 14 类算子、每类 6 个形状，共 84 组、284 个计时臂、2,840 条设备计时。P0 关闭项目的 VF 变换，两侧均保留 HFusion 的两项限制。等价二进制且启动配置相同的方案按相同计时处理。

| 单算子对照 | 加速比 | 时延下降 |
|---|---:|---:|
| P0 → 固定 Staged | 1.7067× | 41.41% |
| 固定 Staged → VF + CM | 1.4219× | 29.67% |
| P0 → VF + CM | 2.4267× | 58.79% |

整模型使用 Mistral、DeepSeek、Yi、Llama、OLMo 和 Falcon 的 6B 或 7B 检查点。批量、输入长度、生成长度依次取 (1, 128, 32)、(4, 512, 64)、(16, 1024, 32)。每个请求先求十对时延比的中位数，再跨请求求等权几何平均。

| 独立配对 | 对照含义 | 请求数 | 全程时延下降 |
|---|---|---:|---:|
| [A → B](results/ab/cases.csv) | 原始固定 VF 调度对比 B | 18 | 9.51% |
| [R → B](results/rb/cases.csv) | 两侧复用相同的 Attention 选择，比较向量与激活调度 | 18 | 0.52% |
| [R → C](results/rc/cases.csv) | 保留因果裁剪和共享 KV 分组，仅优化预填充 | 18 | 3.18% |
| [D → C](results/dc/cases.csv) | 仅比较固定 64 行和 C 改选 32 行的请求 | 5 | 0.001% |

三组完整对照和五组补测共 590 对计时。R → C 剔除批量 16 的六组后，时延下降 0.63%。D → C 的其余 13 个请求选择相同，未另行计时。各轮使用独立的配对结果，不能相加估计 P0 → C 的提升。

![预填充策略的整段生成、首 token 与后续解码配对计时](figures/prefill_controls.png)

## 编译器和设备复现范围

- [编译器源文件](compiler/)按 AscendNPU-IR 的相对路径组织，包含 45 个修改或新增的文件，保留上游 [LICENSE](compiler/LICENSE) 与 [NOTICE](compiler/NOTICE)。源树的 Git 基准是 `2f377a7263f7259476646c2d3eed1a7f98334ce9`，LLVM 子模块为 `c195c1d8c3e5eecf126d38ef8b9fa5869379d97b`。基准来自实验机，未验证远端可获取性。部署版融合文件取自实际重新链接使用的源码。进入 `compiler/` 后运行 `sha256sum -c SHA256SUMS` 可核对文件。
- 实测使用 CANN 9.1.0-beta.3、带 Ascend 后端的 Triton 3.2.0、PyTorch 2.7.1、torch_npu、Transformers 4.56.2 和 FP16。固定编译器 `bishengir-compile` 的 SHA-256 为 `dcac5693302ac45b01f78d9188ce8341ab90db2bb295b2d8535671cd0364530f`。单独复制源文件不能保证编译器二进制相同。
- [设备实验说明](device/README.md)介绍原环境、路径还原和设备依赖。公开目录不含模型权重、私有输入、原始运行归档、设备二进制或用户路径。CPU 复核仅验证公开特征和计时表的一致性，无法替代设备执行与参考 logits 验证。
