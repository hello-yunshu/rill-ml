# RillML 1.9 v8.3 智能研究最终报告

## 结论

本研究在 `research/rillml-1.9-intelligence` 上真实实现、训练并评价了强简单恢复基线、多尺度记忆、Discounted LinUCB、TinyMLP scalar/multi-head、多目标线性模型、Temporal TinyTransformer 与教师/程序配对迁移。

**没有候选在 v8 或 Neural holdout 上达到预注册的“相对 strongSimple 至少 5% 改善、4/5 seeds 胜出”智能增量门槛。** 所有自动比较均为 `FAIL`；近零非劣没有被计为正向胜出。默认策略仍是 `shared`，本报告不构成默认变更或生产推荐。

工程可靠性与智能增量分开：真实 Rust 模型、优化器、历史和在线 head 均实际更新；但更强的模型复杂度没有转化为更好的综合决策。

## 正式身份

- 源码基线：`12a5430d33779ac8e4e39fbe0fe8dae92d562bfb`
- 协议 SHA256：`3f0c7737d32f359ddee709c652dee45f5b93f39b1ad95abbd780fb0da4f3634d`
- final freeze SHA256：`43b21d332ce9e4499abbc6d686ce89c5b7991899e8d98bd064ade385adf5a81e`
- final freeze binding：`ee330be22769304e42ec430a671f2f974860c80dc80532f53a1ed05d83ff3556`
- Validation manifests：v6 `9350053f…`；v8 `1d8039bf…`；Neural `c1708b0d…`
- 一次性 holdout manifests：v6 `50544cae…`；v8 `cf29e17e…`；Neural `e70c8a32…`
- Validation：两轮。额外注册变体仅 teacher/procedural 两个，未使用其余变体预算。
- Finalists（8）：`strong_simple`、`shared`、`context_ewma`、`linear_scalar`、`mlp_scalar`、`history_pooling`、`temporal_t1`、`temporal_t2`。
- 必需比较：11 组；`qualify_intelligence.py` exit 0，全部轨迹、冻结摘要、神经计数和比较清单通过。
- 隔离：`nonblind`，同一主 Agent 控制 evaluator 与候选；独立盲评 `INCONCLUSIVE`，不是 independent holdout PASS。

## 真实训练

| 模型 | 行/样本 | 有效权重 | accepted steps | 参数 |
|---|---:|---:|---:|---:|
| linear scalar | 9,084 | 1,572.5 | 9,084 | 25 |
| TinyMLP scalar | 9,084 | 1,572.5 | 9,084 | 209 |
| linear multi-head | 7,284 | 1,272.5 | 7,284 | 100 |
| TinyMLP multi-head | 7,284 | 1,272.5 | 7,284 | 468 |
| Temporal T0 | 1,000 episodes / 100,102 samples | 100,102 | 100,102 | 2,833 |
| teacher paired | 1,800 | 30 | 1,800 | 25 |
| procedural paired | 1,800 | 30 | 1,800 | 25 |

所有正式训练由 `tools/rillml-intelligence-train` 的纯 Rust trainer 完成，并验证 Runtime 可注入。参数、optimizer、initial state、训练 manifest 和 dev-only 签名 pack 随本报告归档。

**预注册语义偏差**：protocol 中 `linear_scalar` 的描述字段是 `optimizer=sgd,target=utility`，实际使用 Core AdaGrad + residual target；`mlp_scalar` 字段是 `residual=false`，实际使用 residual=true；`adaptive_memory` 的半衰期按 profile 缩放，并非注册的固定 1,600/60,000 ms。协议、Validation manifest 和 freeze 未在看到结果后改写；完整偏差见 `REGISTRATION-DEVIATIONS.json`。自动 `qualify_intelligence` 不比对这些描述字段与训练语义，因此本研究不能宣称“配置与预注册逐字一致”。匹配线性/MLP 的数据、权重、步数仍相同，且没有正向胜出。

Temporal round1 资产曾误用 shared 训练 manifest；冻结前发现，round2 已全部重绑真实 T0 manifest 并重跑 v6/v8/Neural Validation。round1 报告保留为诊断，不篡改或删除。

## v8 holdout

每个候选 45 个 episode（5 seeds × 9 个 kind/profile 组合）。下表为原始 episode macro regret 的描述性均值；正式 seed-win 和 family 守卫以 `metric-results.json` 为准。

| 候选 | macro regret | 相对 strongSimple |
|---|---:|---:|
| strong_simple | 0.08798 | — |
| context_ewma | 0.09708 | 未胜出 |
| shared | 0.09709 | 未胜出 |
| mlp_scalar | 0.12022 | 未胜出 |
| linear_scalar | 0.12117 | 未胜出 |
| temporal_t2 | 0.20800 | 未胜出 |
| history_pooling | 0.21612 | 未胜出 |
| temporal_t1 | 0.21612 | 未胜出 |

- 所有候选 vs strongSimple：`FAIL`，seed wins 均为 0。
- MLP scalar vs linear scalar：candidate 0.12022 vs control 0.12117，仅 1/5 seed wins，`FAIL`；不构成非线性智能增量。
- T2 vs T1：0.20800 vs 0.21612，1/5 seed wins；T2 vs pooling：1/5 seed wins；均 `FAIL`。
- T1 与 pooling 的决策指标相同；T1 没有 encoder/head 在线更新，只有真实 history revision。
- adaptiveMemory、discountedBandit、linear/multi-head MLP 因 Validation 的高负效用执行/大 regret 淘汰，未消耗 holdout；负面结果保留在 Validation 汇总。

## Neural holdout 与真实在线学习

| 比较 | candidate / baseline macro | seed wins | 结论 |
|---|---:|---:|---|
| contextEwma vs strongSimple | 0.08737 / 0.07094 | 0/5 | FAIL |
| shared vs strongSimple | 0.13409 / 0.07094 | 0/5 | FAIL |
| MLP scalar vs strongSimple | 0.13895 / 0.07094 | 0/5 | FAIL |
| MLP vs linear scalar | 0.13895 / 0.14059 | 2/5 | FAIL |
| T1 vs pooling | 0.14725 / 0.14725 | 0/5 | 无差异 |
| T2 vs pooling | 0.14515 / 0.14725 | 0/5 | FAIL |
| T2 vs T1 | 0.14515 / 0.14725 | 0/5 | FAIL |

Holdout 期间独立计数累计：MLP `mlpUpdates=20,296`；T2 `headUpdates=24,401`、`historyRevision=50,554`；T1/pooling `historyRevision=50,764`；encoder updates 全为 0。由此可确认负面性能并非“模型从未训练或在线更新”。

history_a/history_b 的 step-64 后 regret 已按 profile 保存在 `neural-history-and-counters.json`。strongSimple/context 在历史配对环境明显优于历史模型；没有证据表明 Transformer 学到了可迁移的隐藏符号。

## v6 holdout

8 个 finalist 均运行 test、OOD、counterfactuals 和 60 个 episodes，共 32 份原始报告。

| 候选 | test regret | OOD regret | episodes macro | CF passed |
|---|---:|---:|---:|---:|
| context_ewma | 0.03007 | 0.02838 | **0.03983** | 108/160 |
| shared | 0.03007 | 0.02838 | 0.11078 | 108/160 |
| strong_simple | 0.03558 | 0.03434 | 0.04453 | 102/160 |
| mlp_scalar | 0.08407 | 0.05408 | 0.08956 | 66/160 |
| linear_scalar | 0.06716 | 0.04067 | 0.09299 | 76/160 |
| temporal_t2 | 0.05835 | 0.04522 | 0.13840 | 86/160 |
| temporal_t1 / pooling | 0.05835 | 0.04522 | 0.13877 | 86/160 |

环境分工明确：strongSimple 的 all_degrade 约 0.0568，优于 context 的 0.1343；context 的 context_drift 约 0.0166，优于 strongSimple 的 0.1267。不能用一个总体均值宣称某策略在所有旧门槛胜出。

所有候选 counterfactuals 均未全对；旧 contextualIncrement、adaptiveIncrement、recoveryRisk、teacherIncrement 等仍需按原门禁分别裁决，本报告不将其写成 PASS。

**v6 探测契约冲突（原始 probe 轨）**：V83_EXECUTION 第46行要求旧 v6 holdout 使用 `--no-probes`，但全局注册协议为 `allow_probes=true`，`evaluate_v6.py` 会拒绝与协议不一致的 `--no-probes`。上述 32 份原始 v6 报告因此全部是 **probe-enabled** 结果；该轨不能写成 no-probe PASS。随后已另建独立 no-probe 研究轨并真实完成，见下节；原协议、freeze、holdout 和这些 probe-enabled 数字均未改写。

**Preview 内嵌训练 manifest 身份（R2）**：原评价 pack 的 `manifest.trainingManifestSha256` 曾统一复制历史 K05 shared 值 `ed23c518…`，不是本轮外部训练 manifest（例如 MLP `e262d44f…`、Temporal `b4fb0874…`）。根因是 v8.3 资产准备器未在签名前写入实际 SHA。后续已修复 `sign-model`：现在必须提供 `--training-manifest`，并在签名前后核对外部文件摘要；准备器也已改为先复制训练 manifest、写入真实 SHA 再签名。

另在独立 `.rillml-v83/r2-corrected/` 根生成并验证了 **8 finalist × 3 profiles = 24 份修正版副本**：包内/外部训练 SHA 全部一致，配置、模型 state 与训练 manifest 字节不变，签名及 initial/neural evidence 可加载。因 semantic asset identity 覆盖签名 manifest，修正版的 pack SHA 与 initial-state/durable SHA 均改变；它们是**未参与原 holdout 的新资产身份**。原 pack、initial evidence、final freeze 和全部评价报告保持不变，因此不能追溯宣称“原评价 pack 的内嵌出处已正确”，也不能把修正版替换进原报告。逐包新旧 SHA 见 `r2-corrected/receipt.json`，核验摘要见 `r2-corrected/verification.json`。

旧 `rillml-validation-driver.py aggregate` 仅接受 `allow_probes=false` 的训练回合报告，已对当前允许 probe 的报告真实返回 exit 2；旧 `verify-comparison` 也未伪造 no-probe round/result/commandEvidence，最终记录为不适用/未完成，而非通过。

## 独立 no-probe v6 修复轨

为消除 R1 的可执行契约冲突，后续另建 `../.rillml-v83-noprobe` 实验根和独立 registry，没有改写原全局协议、final freeze、v6 projection 或一次性 holdout。新协议为 `domain=validation, allow_probes=false, no_probes=true`，SHA256 `dc7e98a13d1422f675afb7b892f6afb63cf37f26a7ff0ccd1522ba632324ebda`。新 Validation manifest 为 `a4595ec4…`（600 行、5 个新 seed），新 holdout manifest 为 `60d471bd…`（test/OOD/CF/60 episodes × 8）。种子同时排除原 v6/v8/neural registry 已用值；首次 Validation 目录准备失败预留的五个 seed 也保留为 consumed，没有删除重试记录。

八个 finalist 的五项非协议资产逐一匹配原 v8.3 freeze，仅 `protocol_sha256` 替换为新 false 协议。该轨复用已冻结模型，不重新训练、不重新选模，也不是第三轮 Validation。8 份 Validation 报告均被仓库原版 `rillml-validation-driver.py aggregate` 接受；32 份 holdout 报告全部通过 manifest/六项 artifact 哈希、5 seeds、60 episodes、`probes=0/probe_cap=0`、trace 无 probe、步数及反馈 drain 守恒核验。这里的 `PASS` 仅指 no-probe 执行与证据完整性，不是智能增量 PASS。

| 候选 | test regret | OOD regret | episodes macro | CF passed | recovery windows | context reference |
|---|---:|---:|---:|---:|---:|---|
| context_ewma | 0.03461 | 0.02479 | 0.03855 | 90/160 | 0/5 | FAIL |
| shared | 0.03461 | 0.02479 | 0.10440 | 90/160 | 0/5 | FAIL |
| strong_simple | 0.03929 | 0.02967 | 0.05092 | 88/160 | 0/5 | FAIL |
| linear_scalar | 0.07187 | 0.03483 | 0.08945 | 72/160 | 0/5 | FAIL |
| mlp_scalar | 0.08847 | 0.04999 | 0.08954 | 71/160 | 0/5 | FAIL |
| history_pooling | 0.05980 | 0.04754 | 0.14770 | 74/160 | 5/5，但负效用执行率守卫失败 | FAIL |
| temporal_t1 | 0.05980 | 0.04754 | 0.14770 | 74/160 | 5/5，但负效用执行率守卫失败 | FAIL |
| temporal_t2 | 0.05980 | 0.04754 | 0.14738 | 74/160 | 5/5，但负效用执行率守卫失败 | FAIL |

contextual 列是按原 `frozenSimpleBaselineByKind` 对同一批新 episode 的 **Python no-probe 参考策略**计算；参考基线不是 Rust 候选证据。八候选均未满足原 contextual 全场景约束，context_drift 胜出数最高仅 1/5。pooling/T1/T2 虽在 5/5 seed 找到恢复窗口，但 stress 期负效用执行率达到 1.0，故 `recoveryRiskFormula` 仍为 `FAIL`。

原 `adaptiveIncrement` 的 paired-online↔paired-frozen 和 `teacherIncrement` 的 teacher↔paired 不在这八候选冻结队列中，标 `NOT_APPLICABLE`，不拿其它配对替代。尝试用保留的 K05 teacher/paired 原始训练证据补跑新 Validation 时，发现 `rill-adaptive-v71a` 在本机为不可执行的异构二进制（`exec format error`），current/same-snapshot adapter 均在首个 inspect 前失败，因此历史 `verify-comparison` 仍为 `NOT_RUN`；没有换 binary 冒充原冻结身份。完整身份、逐 seed 序号指标、报告 SHA 和失败尝试记录见 `noprobe-v6/`。

## 教师迁移

第二轮冻结权重、同 1,800 行/有效权重 30/steps 1,800 的配对 v8 Validation：

- teacher-paired macro regret：0.19515
- procedural-paired：0.18374
- teacher vs procedural：0/5 seed wins，5/5 regressions，`FAIL`。

没有教师知识增量。该结论仅针对本轮教师/程序配对表和合成评价，不否定其他教师数据或未来训练方案。

## 安全、部署、资源与限制

- `cargo test -p rill-intelligence`：57 passed。
- `cargo test -p rill-runtime`：全部测试目标通过，1 ignored；`--no-default-features` check 通过。
- S1 parity：六组 action/context × fast/agent/long 各 131/131 决策一致；风险轨道差异已单独归因，不冒充风险中性 parity。
- Agent：shared L1/L2 78 项检查及 wall-clock AG-A/E 通过；MLP 指定真实 stdio、幂等、重启及重启后更新通过。MLP 未跑完整 AG-B/C/D/F；L3/L4 `NOT_RUN`。
- Windows .87：真实 Release 构建、签名模型、学习反馈、重启 durable 一致、第二进程文件锁拒绝通过。
- Ubuntu .223：`/mnt/storage` 约 86–88 GiB 可用，独立 Release 构建通过。其 Python 3.14 无法逐位重现 mac/Python 3.15 的私有输入，评价器按设计拒绝；未跳过校验。无需新增 VHDX。
- Native/WASM：真实 WASM 执行四类模型前向和 accepted update；更新前 14/14 摘要相同，更新后存在平台浮点差异，最大绝对差约 `2.28e-11`。探针采用 `1e-9` 数值容差，但该容差不是协议预注册值，因此只能记为**数值近似一致；严格更新后 canonical SHA/逐位一致性未证明**。
- 新增 intelligence 组件实测编码 ≤64 KiB：最大 T2 约 23.8 KB。完整运行 state 还包含旧 ledger/request/checkpoint，实测文件可达数百 KB，不能宣称整个 scope 文件 ≤64 KiB。
- 同机 120 次只读预测诊断（含 Python transport）：context p95 1.034 ms；linearScalar 1.631 ms（1.58×，超过 1.3×目标）；T2 1.160 ms（1.12×）；MLP 0.642 ms；pooling 1.049 ms；T1 0.689 ms。该数据不是无争用生产 benchmark。
- 校准：未在决定前捕获并绑定 mean/lower90/upper90/timeout probability，因此 MAE、区间覆盖/宽度、Brier/ECE 均为 `NOT_RUN`；没有事后用 oracle 或权重反推补造。
- 独立 OS 账户、只读挂载、无网络、oracle 不可读的隔离未实测：`INCONCLUSIVE`。
- 真实消费者、真实工具收益、生产教师再分发权利和公开发布均未获证明/授权。

## 归档与复现边界

Git 分支包含 Rust 源码、测试、独立 trainer/WASM probe、协议/freeze、紧凑指标、真实模型参数与 dev-only 测试 pack。完整私有 holdout 行、原始逐决策 trace、运行时 state、临时签名私钥和大体积 work 目录保留在包外实验根，并由 `EVIDENCE-SHA256.json` 绑定。

禁止事项零执行：未合并 PR #57/main/master，未创建 tag/RC，未发布 workflow/Release/crates.io/PyPI/NPM，未更新正式 feed/index，未使用生产私钥。
