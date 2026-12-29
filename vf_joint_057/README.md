# VF-057　统一 VF 融合与校准代价模型

**从 [select57.py](select57.py#L39) 读起。** 单算子和完整模型的每个内核共用 `select(pool, ballot, rows)`。返回值中的 `events["Cr"]` 是校准后选中的实现，包含分区、二进制摘要和启动网格。最终是否保留原打分结果由 [guard57.py](guard57.py#L14) 决定。

本目录发布的是 VF‑033 联合选择器与 VF‑057 分差校准的组合。VF‑057 在原打分之后使用一个从开发配置估计的标量。原有向量打分权重、可选 VF 分区和调度空间在本次校准中保持不变。

## 在 CPU 上复核

在仓库根目录运行以下命令。使用 Python 3.11 或更新版本的标准库，保留断言。复核不需要联网、模型权重或 NPU。

```sh
python -B vf_joint_057/replay.py
python -B vf_joint_057/calibrate.py
python -B -m unittest vf_joint_057.test_policy
```

第一条命令从编译后的静态计数、候选网格和准入记录重建选择。先执行选择，再读取预期绑定和计时表。通过时输出 `PASS`。第二条命令从 36 个开发配置中筛选 27 个，重新计算校准量。第三条命令检查判断边界、绑定、缺失输入和名称无关性。

下面三个例子可独立运行。编号只供查找输入。

```sh
python -B vf_joint_057/replay.py --operator 64
python -B vf_joint_057/replay.py --program 19
python -B vf_joint_057/replay.py --program 174
```

| 实例 | 静态 W | 原打分 C | 校准后 Cr |
|---|---|---|---|
| 单算子 64 | 调度 7，offset | 调度 3，sink | 保留 C |
| 模型程序 19 | 16 个列块 | 64 个列块 | 分差 0.07308，选 W |
| 模型程序 174 | 36 个列块 | 71 个列块 | 分差 0.34159，保留 C |

## 代码入口

| 处理阶段 | 实现 |
|---|---|
| 初始候选与 TTIR 改写 | [frontier20.expand](selector/frontier20.py#L34) 读取迭代映射、布局和启动约束。[materialize](selector/frontier20.py#L311) 生成改写或常量映射。[dense33.py](selector/dense33.py) 检查连续访问和覆盖范围 |
| 编译器 VF 分区 | [PreVectorizationFusion.cpp](compiler/PreVectorizationFusion.cpp#L965) 在向量化前调用 [plan_candidate::run](compiler/PlanCandidateFusion.inc#L895)。[合法边](compiler/PlanCandidateFusion.inc#L508)、[合并计算体](compiler/PlanCandidateFusion.inc#L549)、[归约分组](compiler/PlanCandidateFusion.inc#L698) |
| 调度空间与静态选择 W | [policy33.py](selector/policy33.py) 依据各层编译准入证据恢复候选。[frontier20.py](selector/frontier20.py#L249) 与 [cost19.py](selector/cost19.py) 实现波次规则和贪心分区 |
| 代价打分 C | [cost21.decide](selector/cost21.py#L231) 共用同一候选集。[throughput27.py](selector/throughput27.py) 与 [context28.py](selector/context28.py) 先评价调度再比较分区。[affine_cost24.py](selector/affine_cost24.py) 对有访问证明的独立矩阵收缩评价分块 |
| 校准与绑定 Cr | [guard57.evaluate](guard57.py#L33) 读取原始分数和网格。[select_bank](select57.py#L69) 对接现有设备候选库，核对实际二进制与网格 |
| 参数 | [联合代价模型系数](selector/calibrated21.json) 与 [校准量估计](calibrate.py)。文件名中的数字对应模块的开发编号 |

### 校准判断

记分差为 `d = score(W) - score(C)`，预测代价越小越好。仅当程序为通过仿射访问检查的独立矩阵收缩、行数小于一个行块（`M < BM`）、且 C 的列块数多于 W 时使用校准。此时若 `d - E <= 0.025` 就选 W，其余情形保留 C。这个判断不读取算子名、模型名或测试时延。

开发数据每行包含预测对数收益和两种计时方式得到的实际对数收益。取两种实测值的较小值，从预测值中减去该值，将负误差截为零，再求均方根，得到 `E = 0.30799249016471475`。对应的切换分差约为 0.332992。该值使用对数代价单位。原始校准记录使用 Z 表示校准方案，本目录统一对外使用 Cr，避免与旧对照角色 Z 混淆。

## 复核范围与结果

实测平台为 Ascend 950PR、CANN 9.1.0-beta.3。P 是限制前端融合并关闭 VF 的 UB 受限基线。W 保留结构融合和静态调度。C 与 Cr 都允许改变独立矩阵分块。表中比值为左侧时延除以右侧时延。

| 工作负载 | P/W | P/C | P/Cr | W/C | W/Cr |
|---|---:|---:|---:|---:|---:|
| 28 个算子，84 个配置 | 2.9098× | 3.4957× | 3.4737× | 1.2014× | 1.1938× |
| 六个完整模型，18 条请求 | 2.4185× | 2.4192× | 2.4464× | 1.0002× | 1.0115× |

- 单算子按配置等权。对十轮配对比值取几何平均。Cr 在 3 个配置上改选 W，复用同轮中选定实现的计时。84 个配置覆盖 15 种形状。
- 完整模型为 DeepSeek、Falcon、Llama 2、Mistral、OLMo 和 Yi。三种请求形状依次为批量、输入长度、生成长度，分别为 `1×128×32`、`4×512×32`、`2×256×64`。各请求先取十轮配对比值中位数，再跨请求取几何平均。表中四种策略均来自同一次独立的校准补充实验。
- Cr 与 C 在 303 个模型内程序中有 18 个改选，影响 91,134 次调用，含 91,125 次解码调用。与 W 比较，Cr 在 18 条请求上均加快。与 C 比较，15 条加快，Falcon 的 3 条变慢。
- 校准规则的设计受首组解码表现启发。完整系统的 P/Cr 包括矩阵调度收益，不能单独用作向量融合的收益。这里仅报告已通过数值检查的首组输入。换输入、批量八和新增表达式的诊断均未混入。

[候选记录](data/menus.json.gz) 由合法性证据、静态计数器和对象摘要组成。复核覆盖 387 个输入、2,598 个调度及 4,795 个调度内候选条目。[预期选择](data/expected.csv) 独立核对每一个 P、W、C、Cr 的分区及二进制与网格组合摘要。[开发数据](data/development.csv)、[单算子计时](data/operators.csv)、[整请求计时](data/requests.csv) 和 [调用次数](data/calls.csv) 分开存放。

## 编译器源码与设备边界

[编译器组装脚本](compiler/overlay.py) 复用仓库已有的 [VF‑015 基础源码](../vf_joint_015/compiler/)，校验原始清单和两个更新的 HFusion 源文件。只传脚本名可做只读核对。另给一个尚不存在的输出路径可生成完整的编译器改动文件集，原目录保持原样。

```sh
python -B vf_joint_057/compiler/overlay.py
python -B vf_joint_057/compiler/overlay.py vf057-compiler-overlay
```

组装结果按 `bishengir/` 目录结构存放，可叠加到对应的 AscendNPU-IR 源码树。设备端编译仍需要匹配的上游源码、BiShengIR / MLIR 工具链、Ascend 运行库和原生候选库。编译器修改集中在预向量化入口和候选分区构造。原始许可和声明见 [LICENSE](compiler/LICENSE) 与 [NOTICE](compiler/NOTICE)。

发布版保留实测校准函数，调整选择器模块的包内导入，提供独立的 CPU 入口。复核从保存的候选证据开始，不重新编译 TTIR，也不启动设备或重新生成模型输出。未包含设备二进制、私有运行环境、提示词、原始文本和模型权重。
