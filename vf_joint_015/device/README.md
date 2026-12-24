# 设备实验源码与依赖

`runtime/` 包含发射上下文、前端保护、编译代理和 AIV 适配接口。`ops/` 包含算子接入、计时、输入检查与哨兵保护。单算子入口位于 [run015.py](../calibrated/run015.py)。[e2e_guarded](../e2e_guarded/) 是计时前五个模型使用的版本，[e2e_aligned](../e2e_aligned/) 补充了 Falcon 行尾保护。两版的原始调度和校验索引分别保留。

## 公共版本与实验机版本

为保留源文件校验逻辑，公开的设备源码中以 `@VF_…@` 表示私有路径。使用这些文件前应先还原。路径对应表放在仓库外部，JSON 键名不含两侧的 @ 符号。[校验索引](../source_hashes.json)记录原始源码及配置文件的 SHA-256。

| 键 | 含义 |
|---|---|
| VF_STUDY_ROOT、VF_OPS_ROOT | 原设备运行目录与算子适配器目录 |
| VF_011_HOME、VF_011_NAME、VF_013_HOME | 原编译器实验目录、目录名和 VF-013 输入目录 |
| VF_VENV、VF_CANN_ENV、VF_CANN_ROOT | Python 虚拟环境、CANN 初始化文件、CANN 目录 |
| VF_LOCK_ROOT、VF_SCRATCH_NAME | 原实验协作锁目录与临时目录名 |
| VF_WEIGHTS_ROOT | 模型检查点父目录 |

在原实验环境中，可用下列命令验证路径映射并将设备侧源码还原到仓库外的新目录。省略 `--out` 时仅检查，不写文件。

```sh
python -B vf_joint_015/restore_harness.py "$PRIVATE_MAP" --fixed-archive "$FIXED_ARCHIVE" --out "$NEW_PRIVATE_DIR"
```

还原器逐一检查 97 份文件的原始摘要。它只恢复已冻结的实验入口，不执行构建、装载模型或启动设备任务。其他路径或其他软件版本需要另行建立实验配置、绑定和摘要。不要通过关闭断言复用不匹配的清单。

## 原始设备输入

1. 单算子需要实验机的 VF-011 参考包 `vf011_fixed.zip`、VF-010 上游算子源、`model_native_config.json`、`candidate_manifest.json`、`assets.json`、目标编译器和对应运行环境。[参考计划](../calibrated/ref/plan.json)给出源文件摘要与原始启动参数。
2. 完整生成需要六个模型的检查点、原始提示词、目标信息、数值参考与 VF-013 输入索引。主流程先在 [campaign.py](../e2e_aligned/campaign.py) 构建并测量 A/B。R 使用对应主版本经过核验的构建、请求与输入绑定。C 的 [资格检查](../width_test/qualification.py) 先覆盖 32 个窗口和缓存预测，再由 [run_width.py](../width_test/run_width.py) 在真实请求上复核和计时。D 额外依赖这次 R/C 的结果记录。
3. 原始队列脚本绑定实验机的目录拓扑、协作锁、历史准入文件和设备编号。审计脚本依赖原始归档及其摘要。公开包仅提供源码、已筛选的数值表和[独立的 CPU 复核](../replay.py)，不包含这些大型外部输入。
