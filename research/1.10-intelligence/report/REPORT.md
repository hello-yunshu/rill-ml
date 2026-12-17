# RillML 1.10 Intelligence · 执行结论（由 build_evidence.py 生成）

> **v1.6 追加（2026-12-18）**：以下 v1.2 正式记录（6.336M 交互步）保持原样，未重算。
> v1.6 只新增 dev2 单轮开发筛选与真实数据离线诊断，结论见
> [REPORT-dev2.md](REPORT-dev2.md)：dev2 预算下 `tiny_mlp_residual` 神经域相对
> `discounted_linucb` 为 +2.58%（5/5 胜出，95% 下界 -0.26%），四个 D03 机制变体均未超过
> 基线残差，全部候选未达 5%，按预注册规则不冻结、不进入开发验证、未接触 Holdout；
> Runtime 反馈闭环与真实导出模型的逐步一致性测试已通过。


生成时间协议：`1.2.0` / 协议 SHA-256 `70537a6a964046fb994607cf8ae791c94a9f3ddc06278958edefeca65d87607c`。
本文件由 `scripts/build_evidence.py` 从同一批结果直接生成，数字来自绑定的运行制品，
未手工填写。签名与审批由受保护流程独立核验，本文件不构成发布授权。

## 总体状态

| 维度 | 状态 |
| --- | --- |
| 研究完整性 | PASS（research 阶段记录 0 个错误） |
| 智能资格 (L1/L2/L3) | L1=PASS · L2=FAIL · L3=PASS |
| 独立评估 | BLOCKED |
| 真实下游 | BLOCKED |
| 产品就绪 | PASS |
| 发布状态 | S6=BLOCKED · PREPARE=BLOCKED · PUBLISH=BLOCKED · PUBLIC=BLOCKED · CLOSURE=BLOCKED |

## L1 基础智能

- 训练预算：6,336,000 交互步；候选数 9；运行数 45。
- 最强合格基线：`discounted_linucb`（块→family→种子等权得分 0.8255）。
- 三种融合交付：True（exp4, gating, residual_fusion）。

## L2 神经增强（5% 门槛）

- `tiny_mlp_residual` 相对 `discounted_linucb`：相对增益 4.46%，胜出种子 5/5，95% 区间下界 2.17%。
- 结论：未达到门槛，L2 状态 FAIL，未默认启用。

- 唯一一轮 Validation 已用于 5 个种子的正式对照；四个初始化×更新单元只评估同一个冻结最终候选，不用于选型，也不构成新一轮验证。按预算规则停止新增变体与调参，剩余的额外变体名额未使用，未再接触 Holdout。

| 验证单元 | 更新 | 主指标增益 | 神经域增益 |
| --- | --- | --- | --- |
| 随机初始化 + 在线 | 在线 | +1.11% | +2.54% |
| 预训练 + 在线 | 在线 | +1.78% | +3.92% |
| 预训练 + 冻结 | 冻结 | +0.27% | +0.34% |
| 随机初始化 + 冻结 | 冻结 | -0.19% | +0.67% |

| 预训练对照 | 口径 | 神经域增益 | 胜出 |
| --- | --- | --- | --- |
| 预训练 vs 随机 | 冻结对冻结 | -0.33% | 3/5 |
| 预训练 vs 随机 | 在线对在线 | +1.34% | 5/5 |

- 旧报告的「冻结 -9.17%」是冻结候选对在线基线，口径不一致，不能用于判断预训练是否有用；预训练效果只从同口径（冻结对冻结、在线对在线）的对照读取。
- 冻结单元不回写权重；晋升判定仍使用已注册的在线协议，冻结单元只用于诊断泛化。
- 1.9 实际可用 incumbent 按协议登记为 strong_simple；冻结单元与在线单元都与其同口径对照。

| 单元 | 冷启动 | 稳态 | 最差块 | 最差块后恢复 | 最差组 |
| --- | --- | --- | --- | --- | --- |
| 预训练 + 冻结 | 0.7648 | 0.7644 | 0.7644 | n/a | D11 |
| 预训练 + 在线 | 0.8520 | 0.8529 | 0.8520 | 0.8527 | D11 |
| 随机 + 冻结 | 0.7587 | 0.7579 | 0.7579 | n/a | D07 |
| 随机 + 在线 | 0.8455 | 0.8465 | 0.8455 | 0.8463 | D11 |

### 神经诊断（块级配对差，正值表示候选更好）

| family | 等预算差 | 全预算差 |
| --- | --- | --- |
| D02 | +0.1057 | +0.1261 |
| D03 | -0.0366 | -0.0117 |
| D04 | -0.0001 | +0.0037 |
| D06 | +0.0235 | +0.0290 |

- D03 时序退化差：-0.036598820805575014；D04 弱收益差：-5.605659973772158e-05。
- 最差 family：D03（-0.011727997224763862）。
- 验证落差（validation - train 全预算）：-0.019168752421253335。
- 未因诊断结果调整门槛或删除困难 family。

## L3 研究（可不晋升）

| 实验 | 运行数 | 结果 |
| --- | --- | --- |
| t0 | 5 | positive |
| t1 | 5 | negative |
| t2 | 5 | negative |
| t3 | 5 | positive |
| multi_objective | 5 | negative |
| self_supervised | 10 | negative |
| capacity | 15 | negative |
| continual_learning | 10 | negative |

## 旧表数字的来源与更正

- 4.46% 与 1.11% 可从本轮制品精确复现：前者是全预算神经域（D02/D03/D04/D06），后者是验证集产品主指标。
- 2.15%、3.02%、1.03% 无法从当前再生语料在任何已注册口径复现（等预算/全预算、D01–D09/D01–D11、神经域、运行级与块级均已核对），判定为旧语料时期数字，已废弃，不参与验收，也未倒推填数。
- 旧表按运行级均值口径汇总；本轮统一为「块 → family 等权 → 种子等权」并绑定制品，若与旧表不同以本轮为准。

## 统计口径

- 先按环境块聚合，再对 family 等权、对训练种子等权；相对增益 = 同口径均值差 / 基线均值。
- 区间为分层配对 bootstrap：重采样训练种子 → family → block，保留候选/基线配对。
- 重采样次数 10000，重采样种子 0x51eed001，family 级测试使用 Holm-Bonferroni 校正。

## 关键数字交叉核对

| 范围 | 指标 | 值 |
| --- | --- | --- |
| 产品主指标（全预算） | `tiny_mlp_residual` | 3.83%（胜出 5/5） |
| 神经域（全预算） | `tiny_mlp_residual` | 4.46%（胜出 5/5） |
| 神经域（等预算） | `tiny_mlp_residual` | 2.80%（胜出 5/5） |
| 验证集（产品主指标） | `tiny_mlp_residual` | 1.11%（胜出 5/5） |
| 验证集（神经域） | `tiny_mlp_residual` | 2.54%（胜出 5/5） |

## 门禁明细

### 数据与结构

| 门禁 | 状态 | 说明 |
| --- | --- | --- |
| D0 | PASS | main after the 1.9.0 release includes release-tooling revisions; the immutable 1.9.0 release and existing Rust/Zig, security and performance work are preserved. |
| D1 | PASS | 见 evidence/D1.json |
| D2 | PASS | 见 evidence/D2.json |
| D3 | PASS | 见 evidence/D3.json |
| D4 | PASS | 见 evidence/D4.json |
| D5 | PASS | 见 evidence/D5.json |
| D6 | PASS | 见 evidence/D6.json |
| D01 | PASS | 见 evidence/D01.json |
| D02 | PASS | 见 evidence/D02.json |
| D03 | PASS | 见 evidence/D03.json |
| D04 | PASS | 见 evidence/D04.json |
| D05 | PASS | 见 evidence/D05.json |
| D06 | PASS | 见 evidence/D06.json |
| D07 | PASS | 见 evidence/D07.json |
| D08 | PASS | 见 evidence/D08.json |
| D09 | PASS | 见 evidence/D09.json |
| D10 | PASS | 见 evidence/D10.json |
| D11 | PASS | 见 evidence/D11.json |

### 纠偏与阶段

| 门禁 | 状态 | 说明 |
| --- | --- | --- |
| C1 | PASS | 见 evidence/C1.json |
| C2 | PASS | 见 evidence/C2.json |
| C3 | PASS | 见 evidence/C3.json |
| C4 | PASS | 见 evidence/C4.json |
| C5 | PASS | 见 evidence/C5.json |
| C6 | PASS | 见 evidence/C6.json |
| C7 | PASS | 见 evidence/C7.json |
| C8 | PASS | 见 evidence/C8.json |
| C9 | PASS | 见 evidence/C9.json |
| S0 | PASS | 见 evidence/S0.json |
| S1 | PASS | 见 evidence/S1.json |
| S2 | PASS | 见 evidence/S2.json |
| S3 | PASS | 见 evidence/S3.json |
| S4 | PASS | 见 evidence/S4.json |
| S5 | BLOCKED | promotion qualification failed (neural relative gain >= 5%; product relative gain >= 5%); the recorded freeze is for reproducibility only and is not eligible for the Holdout |

### 智能与产品

| 门禁 | 状态 | 说明 |
| --- | --- | --- |
| L1 | PASS | 见 evidence/L1.json |
| L2 | FAIL | 见 evidence/L2.json |
| L3 | PASS | L2 gate did not reach the 5% threshold; L3 remains researched, not promoted |
| PRODUCT_PREFLIGHT | PASS | 见 evidence/PRODUCT_PREFLIGHT.json |

### 独立评估与发布

| 门禁 | 状态 | 说明 |
| --- | --- | --- |
| INDEPENDENT | BLOCKED | no independent-permission executor: this sandbox owns the seeds and can edit the evaluator, so a self-run holdout cannot count |
| REAL_CONFIRM | BLOCKED | no authorized real routing/device downstream environment in this sandbox |
| S6 | BLOCKED | no protected PREPARE/PUBLISH approval or signing key in this sandbox |
| PREPARE | BLOCKED | no protected PREPARE/PUBLISH approval or signing key in this sandbox |
| PUBLISH | BLOCKED | no protected PREPARE/PUBLISH approval or signing key in this sandbox |
| PUBLIC | BLOCKED | release not published; no public asset to re-download |
| CLOSURE | BLOCKED | release not produced; branch convergence is deferred |

## 阻断与未运行项

- `L2`：FAIL — 见证据文件
- `S5`：BLOCKED — promotion qualification failed (neural relative gain >= 5%; product relative gain >= 5%); the recorded freeze is for reproducibility only and is not eligible for the Holdout
- `INDEPENDENT`：BLOCKED — no independent-permission executor: this sandbox owns the seeds and can edit the evaluator, so a self-run holdout cannot count
- `REAL_CONFIRM`：BLOCKED — no authorized real routing/device downstream environment in this sandbox
- `S6`：BLOCKED — no protected PREPARE/PUBLISH approval or signing key in this sandbox
- `PREPARE`：BLOCKED — no protected PREPARE/PUBLISH approval or signing key in this sandbox
- `PUBLISH`：BLOCKED — no protected PREPARE/PUBLISH approval or signing key in this sandbox
- `PUBLIC`：BLOCKED — release not published; no public asset to re-download
- `CLOSURE`：BLOCKED — release not produced; branch convergence is deferred

## 复现

```bash
cargo build --release --manifest-path tools/rillml-intelligence-suite/Cargo.toml
research/1.10-intelligence/scripts/run_formal.sh generate
research/1.10-intelligence/scripts/run_formal.sh verify
research/1.10-intelligence/scripts/run_formal.sh train
research/1.10-intelligence/scripts/run_formal.sh validate
research/1.10-intelligence/scripts/run_formal.sh aggregate
research/1.10-intelligence/scripts/run_formal.sh product
research/1.10-intelligence/scripts/run_formal.sh evidence
```

Holdout 只能由独立权限执行者运行：`run_formal.sh holdout`（需要 `RILLML_HOLDOUT_EXECUTOR=independent`）。

## 诚实性声明

- 未降低 5% 门槛、未更换分母、未删除困难场景、未重复抽取 Holdout。
- 本沙箱没有独立权限执行者、受保护签名与审批、授权真实下游，因此相关门禁保持 BLOCKED。
- 未合并 main、未删除远端分支、未打标签、未发布。

## pre 阶段尚未满足的项

- L2: gate is not PASS
- S5: gate is not PASS
- INDEPENDENT: gate is not PASS
- REAL_CONFIRM: gate is not PASS
