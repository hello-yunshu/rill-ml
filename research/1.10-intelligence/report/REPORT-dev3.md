# RillML 1.10 · dev3 开发轮（由 build_evidence.py --dev3 生成）

本文件只描述 dev3 开发轮。历史 v1.2 的 6.336M 正式记录保持原样，未重算、未冒充。

## 轮次来源

| 项 | 值 |
| --- | --- |
| 数据版本 | `dev3`（历史记录为 `v1.2` / 6,336,000 交互步） |
| 协议 | `research/1.10-intelligence/protocol/protocol-dev-v17.json`（1.4.0-dev / FROZEN_DEV） |
| 协议 SHA-256 | `cb8e7e1286630952a147d2ead96fdc252c4e4fae337d003e2de6e2ede8b0970a` |
| generator SHA-256 | `a25e82913201b0ab45d8b21b72e4ce945b933020daa1cab4beea7837922ca5ec` |
| 账本轮次 | 1（来自 run-ledger.jsonl，不由文件存在推算） |
| split / 验证 split | `dev3` / `dev3-validation` |
| 预算（筛选 / 冻结后验证） | 1584000 / 1267200 交互步/种子 |
| 状态 | BLOCKED |

## 账本

| 项 | 值 |
| --- | --- |
| 记录数 | 40 |
| 成功 / 失败 | 40 / 0 |
| 轮次 | {'dev3-selection': 1} |
| 已登记实验 | 25 |
| 未登记运行 | 0 |

## 数据质量（冻结阈值原样）

| split | 全部 family 通过 | 偏差 |
| --- | --- | --- |
| `dev3` | True | — |
| `dev3-validation` | False | D01: single_action_dominance（gap=0.1528, dominance=0.8665） |

> 未改阈值、未重抽 split。偏差只作诊断记录；晋升判定仍按神经域双 5% 门槛执行。

### 关键 family 实测

| split | family | 随机/oracle 差距 | 单动作支配 | 通过 |
| --- | --- | --- | --- | --- |
| — | — | — | — | 本轮记录未保存逐 family 实测 |

## 候选（筛选，5 配对种子）

| 实验 | 候选 | 种子 | 轮次 | 预算 | 看过结果 | 重试自 | 制品 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dev3/dev3-screening/strong_simple/1101` | strong_simple | 1101 | 1 | 1584000 | False | — | `d55ee8888908…` |
| `dev3/dev3-screening/strong_simple/2202` | strong_simple | 2202 | 1 | 1584000 | False | — | `7dfccefd291e…` |
| `dev3/dev3-screening/strong_simple/3303` | strong_simple | 3303 | 1 | 1584000 | False | — | `9eb5aed1bca9…` |
| `dev3/dev3-screening/strong_simple/4404` | strong_simple | 4404 | 1 | 1584000 | False | — | `0bcc03dd11fb…` |
| `dev3/dev3-screening/strong_simple/5505` | strong_simple | 5505 | 1 | 1584000 | False | — | `2f77922d5438…` |
| `dev3/dev3-screening/discounted_linucb/1101` | discounted_linucb | 1101 | 1 | 1584000 | False | — | `c8ea15933aa4…` |
| `dev3/dev3-screening/discounted_linucb/2202` | discounted_linucb | 2202 | 1 | 1584000 | False | — | `6b2c1f382c6f…` |
| `dev3/dev3-screening/discounted_linucb/3303` | discounted_linucb | 3303 | 1 | 1584000 | False | — | `1963afb8dce6…` |
| `dev3/dev3-screening/discounted_linucb/4404` | discounted_linucb | 4404 | 1 | 1584000 | False | — | `b2ea1d73fefa…` |
| `dev3/dev3-screening/discounted_linucb/5505` | discounted_linucb | 5505 | 1 | 1584000 | False | — | `7af541920591…` |
| `dev3/dev3-screening/tiny_mlp_residual/1101` | tiny_mlp_residual | 1101 | 1 | 1584000 | False | — | `12defc98db37…` |
| `dev3/dev3-screening/tiny_mlp_residual/2202` | tiny_mlp_residual | 2202 | 1 | 1584000 | False | — | `38da36fce2ac…` |
| `dev3/dev3-screening/tiny_mlp_residual/3303` | tiny_mlp_residual | 3303 | 1 | 1584000 | False | — | `06096c16b127…` |
| `dev3/dev3-screening/tiny_mlp_residual/4404` | tiny_mlp_residual | 4404 | 1 | 1584000 | False | — | `c16b184f24f7…` |
| `dev3/dev3-screening/tiny_mlp_residual/5505` | tiny_mlp_residual | 5505 | 1 | 1584000 | False | — | `ecd182908ce7…` |
| `dev3/dev3-screening/mlp_capacity_small/1101` | mlp_capacity_small | 1101 | 1 | 1584000 | False | — | `00b4d01fb547…` |
| `dev3/dev3-screening/mlp_capacity_small/2202` | mlp_capacity_small | 2202 | 1 | 1584000 | False | — | `df9b51b56701…` |
| `dev3/dev3-screening/mlp_capacity_small/3303` | mlp_capacity_small | 3303 | 1 | 1584000 | False | — | `1ffd250bb180…` |
| `dev3/dev3-screening/mlp_capacity_small/4404` | mlp_capacity_small | 4404 | 1 | 1584000 | False | — | `277a04decfa0…` |
| `dev3/dev3-screening/mlp_capacity_small/5505` | mlp_capacity_small | 5505 | 1 | 1584000 | False | — | `708f6c5567ed…` |
| `dev3/dev3-screening/mlp_capacity_large/1101` | mlp_capacity_large | 1101 | 1 | 1584000 | False | — | `6145eeac5dad…` |
| `dev3/dev3-screening/mlp_capacity_large/2202` | mlp_capacity_large | 2202 | 1 | 1584000 | False | — | `494e48490806…` |
| `dev3/dev3-screening/mlp_capacity_large/3303` | mlp_capacity_large | 3303 | 1 | 1584000 | False | — | `edc2fc0682c9…` |
| `dev3/dev3-screening/mlp_capacity_large/4404` | mlp_capacity_large | 4404 | 1 | 1584000 | False | — | `597461980b9a…` |
| `dev3/dev3-screening/mlp_capacity_large/5505` | mlp_capacity_large | 5505 | 1 | 1584000 | False | — | `185d11e1f218…` |

## 选型（预注册规则）

- 规则：highest neural-domain relative gain among the registered candidates that also meets every registered gate (>=5%, >=4/5 paired seeds, hierarchical paired 95% lower bound > 0); ties break toward the pre-registered candidate order
- 指标：`neural_domain_relative_gain`
- 入选：`None`
- 未入选：`strong_simple` — relative gain below 5%; fewer than 4/5 paired seeds won; paired interval lower bound is not positive（相对增益 -3.58%，胜出 0/5，95% 下界 -4.15%）
- 未入选：`discounted_linucb` — relative gain below 5%; fewer than 4/5 paired seeds won; paired interval lower bound is not positive（相对增益 +0.00%，胜出 0/5，95% 下界 +0.00%）
- 未入选：`tiny_mlp_residual` — relative gain below 5%（相对增益 +3.33%，胜出 5/5，95% 下界 +0.53%）
- 未入选：`mlp_capacity_small` — relative gain below 5%（相对增益 +3.37%，胜出 5/5，95% 下界 +0.55%）
- 未入选：`mlp_capacity_large` — relative gain below 5%（相对增益 +3.29%，胜出 5/5，95% 下界 +0.51%）

## 容量档（dev3 轮，5 配对种子，导出文件字节）

| 档位 | 候选 | 导出字节 | 上限 | 相对增益 | 胜出 | 95% 下界 | 决策/学习 P95 µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 基线（神经域无模型对照） | `discounted_linucb` | — | 0 | -3.22% | 0/5 | -6.15% | 1/0 |
| 基线（协议登记：1.9 incumbent 强简单策略） | `strong_simple` | — | 0 | -6.69% | 0/5 | -9.07% | 0/0 |
| 32 KiB | `mlp_capacity_small` | 24204 | 32768 | +0.04% | 3/5 | -0.09% | 18/12 |
| 64 KiB | `mlp_capacity_large` | 45517 | 65536 | -0.04% | 2/5 | -0.12% | 44/27 |

> 本轮注册的容量档上限为 32 KiB, 64 KiB；未注册的更高档位没有独立成员（单隐层上限 `MAX_HIDDEN=192` 的最大导出落在 128 KiB 内，要形成更大的独立结构只能填充或提升硬上限，均未获批准），因此不产生更高档位的结论。
> 诊断导出 `mlp_capacity_small-1101.export.json` 的实际大小为 24204 B，档位按导出字节数归入上表；它同样未达 5% 门槛，因此不构成可交付的容量结论。
> 导出字节口径：五个种子的实际导出为 24144–24205 B；表内登记值取该档一次运行的导出字节。协议 v17 `capacity_tiers` 的预登记值（24,123 B / 45,511 B）是登记时点的一次测量，与 dev3 实测相差 81 B / 6 B，来源为序列化与种子差异；两档实测均未超过各自上限，档位归属不变。

## Runtime 对齐（真实导出）

- 角色：诊断用最佳残差导出（未通过预注册门槛，不构成冻结或交付）
- 导出：`research-artifacts/1.10-intelligence/dev-v17/formal/exports/mlp_capacity_small-1101.export.json`（24204 B，SHA-256 `71882dcbf71f…`）
- 一致性轨迹：`research-artifacts/1.10-intelligence/dev-v17/formal/exports/mlp_capacity_small-1101.conformance.json`；`cargo test -p rill-runtime --test intelligence_runtime residual_runtime_matches_training_conformance -- --ignored --exact` 显式运行并通过
- 五种子真实导出对照：5/5 个导出各有固定序列轨迹，逐种子测试 5/5 通过；日志 `research-artifacts/1.10-intelligence/dev-v17/formal/exports/conformance-5seeds.log`
- 导出模型可加载：True；生命周期检查：True；资源检查：True
- 产品集成：本轮未生成独立的产品集成制品；真实调用链由五种子真实子进程一致性回放覆盖（见上，5/5 通过）
- 1 实例：决策 P95 16.8 µs，学习 P95 10.1 µs
- 10 实例：决策 P95 17.1 µs，学习 P95 14.6 µs
- 100 实例：决策 P95 14.2 µs，学习 P95 10.3 µs

## 冻结清单

- 状态：`not written`
- 路径：`—`
- 种子承诺 SHA-256：`—`
- 唯一交付模型：`—`

## 边界

- 开发轮只用 `dev3` / `dev3-validation` 两个新 split；正式 Holdout 保持封存（`holdout_contacted=false`）。
- 旧 6.336M 记录不重算；本文件与 `evidence/manifest.json` 分开登记。

## 统计口径

- 筛选对照：预注册候选 vs `discounted_linucb`（神经域）与 `strong_simple`（产品主指标）；预算 1584000 交互步/种子，5 个配对模型种子。
- 相对增益 =（候选均值 − 基线均值）/ 基线均值；均值先按 block、再按 family 等权、最后按种子等权。
- 95% 下界 = 分层配对 bootstrap（种子→family→block，10,000 次重采样）；胜出按配对种子的候选均值比较。
- 容量档的对照基线是 `strong_simple`，只在导出字节不超过档位上限时计入结论。
- 统计范围：神经域 = D02/D03/D04/D06 四个 family；产品主指标 = 9 个 primary family。

## 阻断

- no candidate met the pre-registered selection rule
