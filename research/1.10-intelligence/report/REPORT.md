# RillML 1.10 Intelligence Final v1.2 — 最终报告

- 日期：2026-12-17
- 基座：`rill-ml` main `14fabff`（1.9.0 发行后含发布工具修订）
- 协议：`research/1.10-intelligence/protocol/protocol.json`，SHA-256 `70537a6a…87607c`
- 结论：**`BLOCKED_NOT_RELEASED`**。研究与产品预验收已实际执行；L2 预注册晋升门槛未达到，
  独立 Holdout / 真实下游 / 受保护签名不可用，因此未发布 1.10.0，也未改动 1.9.0 资产。

## 1. 结论摘要

| 门禁 | 结果 | 证据 |
| --- | --- | --- |
| 数据 D01–D11 | PASS：6,336,000 训练步、1,267,200 Validation 步，全部质量门禁通过 | `evidence/D01…D11.json` |
| C1–C9 纠偏 | PASS（C1–C8 全部通过真实测量，C9 生命周期/攻击/隔离/资源通过） | `evidence/C1…C9.json` |
| L1 基础智能 | PASS：9 个 L1 候选 ×5 种子；最佳 LinUCB 0.8411；三种融合已交付 | `evidence/L1.json` |
| L2 神经模块 | **FAIL**：最佳 TinyMLP-residual 0.8592，对 LinUCB +3.02%（神经适用域 +4.46%），低于预注册 5% | `evidence/L2.json` |
| L3 完整研究 | PASS（已执行、未晋升）：T0–T3、多目标、SSL、容量筛选、持续学习防护 | `evidence/L3.json` |
| 产品行为预验收 | PASS（库 API、状态迁移、反馈攻击、100 实例资源） | `evidence/PRODUCT_PREFLIGHT.json` |
| 独立 Holdout | BLOCKED：无独立权限执行者 | `evidence/INDEPENDENT.json` |
| 真实下游 | BLOCKED：无授权真实环境 | `evidence/REAL_CONFIRM.json` |
| 发布 S6/PREPARE/PUBLISH/PUBLIC/CLOSURE | BLOCKED：无受保护审批与签名密钥 | 对应证据 |

证据检查器对真实清单的结论是 **fail-closed**：`L2: gate is not PASS/BLOCKED`，退出码 1。
这是预期结果——不允许在 L2 失败或 Holdout 缺失时放行发布。

## 2. 基座、恢复与保留

- 从 `origin/research/rillml-1.9-intelligence@8244c6e` 选择性移植 `crates/rill-intelligence`
  （bandit / memory / tensor / neural：canonical、common、history、mlp、pending、temporal），
  57 个 crate 测试全部通过。
- 未移植 v8.3 的 `tools/rillml-intelligence-train`：它依赖 main 上不存在的
  `rill_ml::adaptive` 与 `rill_runtime::AdaptiveRuntimeEngineV1`。1.10 实验框架围绕可移植
  crate 重建，见 `tools/rillml-intelligence-suite`。
- v8.3 语料与特征不在任何研究 ref 或 main 中，无法逐位恢复；1.10 语料由入库生成器按冻结协议
  重新生成，恢复结论为 `PARTIAL`，详见 `recovery/RECOVERY_AUDIT.json`。
- 1.9.0 不可变发行、既有 Rust/Zig、安全与性能脚本、Release 资产命名与 CI 门禁均未改动。

## 3. 数据与质量

| split | 轨迹 | 交互步 | 反馈条数 |
| --- | --- | --- | --- |
| train | 16,500 | 6,336,000 | 6,133,619 |
| validation | 3,300 | 1,267,200 | 1,227,102 |
| holdout | sealed | 未生成 | — |

- 11 个 family 的随机–oracle 差距 0.11–0.37，context gain 0.02–0.53，D03/D11 的 history
  gain 0.157/0.098；动作覆盖、单动作支配（≤0.8，D06 掩码豁免）、近重复 ≤1%、有效反馈率均通过。
- oracle 独立分片、`oracle_visible_to_training=false`；D10 的 train/validation 参数摘要不同。
- 流校验：train/validation 各 11 条轨迹、4,224 步逐位比较，`mismatches = 0`。
- 详细表见 `data/README.md`；入库夹具 `data/fixtures/smoke/`（704 步）用于检查器回归。

## 4. L1：基础智能与三种融合

预算 6,336,000 步/候选/种子，5 个配对种子，baseline `strong_simple`：

| 候选 | 主指标 | 神经域 | 相对 strong_simple | 95% CI | 种子胜 |
| --- | --- | --- | --- | --- | --- |
| discounted_linucb | 0.8411 | 0.8247 | +1.68% | (+1.27, +1.45) | 5/5 |
| residual_fusion | 0.8372 | 0.8186 | +1.16% | (+0.84, +1.04) | 5/5 |
| linear_residual | 0.8306 | 0.8194 | +0.41% | (+0.30, +0.36) | 5/5 |
| exp4 | 0.8167 | 0.8008 | −1.31% | (−2.01, −0.27) | 0/5 |
| gating | 0.8090 | 0.7891 | −2.23% | (−2.10, −1.53) | 0/5 |
| context_ewma | 0.8084 | 0.7861 | −2.38% | — | 0/5 |
| action_ewma | 0.8057 | 0.7851 | −2.57% | — | 0/5 |
| shared | 0.7983 | 0.7771 | −3.57% | — | 0/5 |

- 三种融合均已实现并交付；其中 residual fusion 有稳定正增量，EXP4/gating 在 5% 探测预算下
  被更强的 LinUCB 与 StrongSimple 压制。这是负结果，不回填。
- L1 正式交付：`discounted_linucb` 为 1.10 的最强简单策略参照。

## 5. L2：神经模块（未通过晋升门槛）

| 对比（6,336,000 步，5 种子） | 主指标 | 神经适用域 | 相对 LinUCB | 95% CI | 种子胜 |
| --- | --- | --- | --- | --- | --- |
| tiny_mlp_residual (h40, lr 0.1) | 0.8592 | 0.8615 | +3.02% | (+2.01, +3.00) | 5/5 |
| discounted_linucb | 0.8411 | 0.8247 | — | — | — |
| Validation（1,267,200 步） | 0.8593 | 0.8416 | +1.03% | (+0.44, +1.28) | 5/5 |

- 预注册门槛为 ≥5%（神经适用域 D02/D03/D04/D06）、≥4/5 种子为正、配对 95% 下界 >0。
  实际神经域 +4.46%，主指标 +3.02%，**未达标**，因此 L2 记为 FAIL，不晋升。
- 真实增量集中在 D02（非线性）：0.838 vs 0.722；D10（OOD）：0.815 vs 0.744；D06：0.864 vs 0.835。
  D03 顺序依赖（0.830 vs 0.841）与 D04（0.870 vs 0.865）没有超过 LinUCB。
- 25% 匹配预算下：TinyMLP-residual +2.32%，TinyMLP-direct +1.17%，transformer T0/T3 约 0%
  （+0.07%/−0.09%），pooling −5.20%，multihead −5.59%，SSL −1.5%。T0 与 T1 行为不同：
  T1 完全冻结、仅推进历史状态，得分 0.7557；T0 在线更新后 0.8404。
- 产品 API 已可用（`rill-intelligence` 公共类型 + `snapshot/restore`），但 IPC、签名权重与
  状态迁移的跨进程验证因无签名密钥与产品宿主而未完成，未算作 L2 通过条件之外的加分。

## 6. L3：完整研究（未晋升）

| 实验 | 结果 |
| --- | --- |
| T0 / T1 / T2 / T3 | 0.8404 / 0.7557 / 0.7813 / 0.8401（25% 预算，5 种子） |
| 多目标四头 | 0.7944；Brier 0.0755，ECE 0.0573（D09） |
| 自监督迁移 | ssl_transfer 0.8318，ssl_frozen 0.8323；在线微调没有带来增益 |
| 容量筛选 | 8→0.8397，40→0.8471，158→0.8288；选择 40 |
| 持续学习防护 | replay 0.8514（D05 0.8058），parameter anchor 0.7683（D05 0.6872），直接基线 0.8471（D05 0.8050） |
| 探测成本（D08） | ε=0.10 为 0.8107，ε≈0 为 0.8163：本预算下探测成本高于收益 |

- 容量筛选没有支持更大参数；参数锚定显著伤害 D05 漂移适应，已记录为负结果。
- 自监督 2×2 只完成了“预训练×在线微调/冻结”两格；无预训练的对照与跨分布迁移未完成，
  因此 L3 明确标注未完整覆盖，`promoted=false`。

## 7. C1–C9 纠偏与产品预验收

- C1：pooling 对 token 顺序严格不变（gap < 1e-12），transformer 对顺序敏感（gap > 1e-9）。
- C2：梯度真实、损失下降，residual 恒等误差 < 0.05，零权重样本无参数变化。
- C3：T0 编码器变化、T1 完全不变、T2 仅 head 变化、T3 有界全参数变化，逐项测量通过。
- C4：无反馈时 EXP4 权重不变；有反馈时改变；propensity 下限 0.0083 被遵守。
- C5：Brier 0.0755 / ECE 0.0573；探测成本如实报告（probe 0.8107 vs no-probe 0.8163）。
- C6：XOR held-out 1.00，线性 1.00，随机标签 0.50（256 训练 / 64 held-out）。
- C7：四头单位/掩码独立，NaN 目标被拒绝且状态不变。
- C8：相同当前观测、不同历史顺序 → transformer 预测变化、pooling 表示不变。
- C9：快照恢复复现决策；NaN/短向量恢复被拒绝且状态不变；跨实例隔离；`max_model_bytes=4,200`，
  决策 p95 10.4µs（1/10/100 实例），满足 64KiB / 1,000µs 资源门禁。

## 8. 证据检查器

- `tools/check_evidence.py` 在结构之外增加了语义校验：注册门禁集合、唯一且非空的证据文件、
  SHA-256 绑定、数据规模与质量、纠偏测量值、五个配对种子、≤2 轮 Validation、Holdout 单次
  独立访问、双审批、公开资产重下载。
- `tools/test_check_evidence.py` 的 18 个负例全部通过：缺门禁、重复 ID、空文件、摘要不符、
  路径越界、证据复用、FAIL 状态、L2 低于 5%、Holdout 二次访问、非独立执行者、必过门禁标
  BLOCKED、缺生命周期证据、oracle 泄漏、Validation 超轮次、单审批、资产未重下载等。
- 真实清单检查结果：`L2: gate is not PASS/BLOCKED`，退出码 1。签名与审批本身仍需受保护 CI
  验证；本检查器只证明结构、语义与阻断状态一致。

## 9. 阻断与下一步

| 阻断项 | 原因 | 解除条件 |
| --- | --- | --- |
| L2 晋升 | 神经适用域 +4.46% < 预注册 5% | 新版本重新预注册更强神经基线（如带显式顺序/门控结构），不得降低阈值 |
| 独立 Holdout | 本沙箱由开发者拥有全部种子与评估器写权限 | 由独立权限执行者一次性运行 sealed holdout，提交种子承诺与冻结摘要 |
| 真实下游 | 无授权真实 Xray/Mira 环境 | 在授权环境执行真实确认任务（≥20 任务） |
| 受保护签名/发布 | 无签名密钥、无 PREPARE/PUBLISH 审批 | 由受保护 CI 注入密钥并双人审批 |
| IPC/签名权重 | 无产品宿主与签名资产 | 与 L2 重新设计一起在宿主侧完成 |
| 自监督 2×2 剩余格 | 时间/算力预算内未执行 | 下一轮研究补齐，prior 不作证据 |

未做事项：未提升版本号、未打 tag、未生成 1.10.0 Release、未改 homebrew-mira、未重抽 Holdout、
未以自运行结果冒充独立评估。分支保留为 `integration/1.10-intelligence`，main 未被改写。

## 10. 复现与资源

- 构建：`cargo build --release --manifest-path tools/rillml-intelligence-suite/Cargo.toml`
- 数据/质量/流校验/正式扫描/统计/纠偏/预验收命令见 `README.md`。
- 资源：5 vCPU、约 9 GiB 内存；语料 1.6 GiB（不入库），正式扫描约 3.4 亿交互步，
  其中 transformer 20 次运行是主要开销；未使用外部采购或生产设备。
- 环境差异：Python 3.13.5（宿主基线记录为 3.14.7），Rust 1.96.0；这些差异不影响冻结协议与
  数据身份，但在此明确记录。
