# RillML 1.10 v1.6 · dev2 开发轮（由 build_evidence.py --dev2 生成）

本文件只描述 v1.6 dev2 开发轮。历史 v1.2 的 6.336M 正式记录保持原样，未重算、未冒充。

## 轮次来源

| 项 | 值 |
| --- | --- |
| 数据版本 | `dev2`（历史记录为 `v1.2` / 6,336,000 交互步） |
| 协议 | `research/1.10-intelligence/protocol/protocol-dev-v16.json`（1.3.0-dev / FROZEN_DEV） |
| 协议 SHA-256 | `cca23c008464164407af47d61abdf8c22ca5022e15fd3afff89a2f0a2ce87e3a` |
| generator SHA-256 | `2cc44e0baa64d757748fd878e7483a2e801fff7294106f63af45b32fdf90661a` |
| 账本轮次 | 1（来自 run-ledger.jsonl，不由文件存在推算） |
| split / 验证 split | `dev2` / `dev2-validation` |
| 预算（筛选 / 冻结后验证） | 1584000 / 1267200 交互步/种子 |
| 状态 | BLOCKED |

## 账本

| 项 | 值 |
| --- | --- |
| 记录数 | 64 |
| 成功 / 失败 | 64 / 0 |
| 轮次 | {'dev2-selection': 1, 'dev2-diagnostic-export': 1} |
| 已登记实验 | 55 |
| 未登记运行 | 0 |

## 数据质量（冻结阈值原样）

| split | 全部 family 通过 | 偏差 |
| --- | --- | --- |
| `dev2` | False | D09: random_oracle_gap（gap=0.0976, dominance=0.3744） |
| `dev2-validation` | False | D07: single_action_dominance（gap=0.2810, dominance=0.9264） |

> 未改阈值、未重抽 split。偏差只作诊断记录；晋升判定仍按神经域双 5% 门槛执行。

## 候选（筛选，5 配对种子）

| 实验 | 候选 | 种子 | 轮次 | 预算 | 看过结果 | 重试自 | 制品 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dev2/screening/strong_simple/1101` | strong_simple | 1101 | 1 | 1584000 | False | — | `2c79c4bd6505…` |
| `dev2/screening/strong_simple/2202` | strong_simple | 2202 | 1 | 1584000 | False | — | `4a8afc686660…` |
| `dev2/screening/strong_simple/3303` | strong_simple | 3303 | 1 | 1584000 | False | — | `9a4afaac60f6…` |
| `dev2/screening/strong_simple/4404` | strong_simple | 4404 | 1 | 1584000 | False | — | `626c676eb55a…` |
| `dev2/screening/strong_simple/5505` | strong_simple | 5505 | 1 | 1584000 | False | — | `ea0eb3732d35…` |
| `dev2/screening/discounted_linucb/1101` | discounted_linucb | 1101 | 1 | 1584000 | False | — | `f34394f22c16…` |
| `dev2/screening/discounted_linucb/2202` | discounted_linucb | 2202 | 1 | 1584000 | False | — | `9f66130519bc…` |
| `dev2/screening/discounted_linucb/3303` | discounted_linucb | 3303 | 1 | 1584000 | False | — | `d1e04d67fabe…` |
| `dev2/screening/discounted_linucb/4404` | discounted_linucb | 4404 | 1 | 1584000 | False | — | `c38395987af1…` |
| `dev2/screening/discounted_linucb/5505` | discounted_linucb | 5505 | 1 | 1584000 | False | — | `d4d3dc872863…` |
| `dev2/screening/tiny_mlp_residual/1101` | tiny_mlp_residual | 1101 | 1 | 1584000 | False | — | `52d6273227f0…` |
| `dev2/screening/tiny_mlp_residual/2202` | tiny_mlp_residual | 2202 | 1 | 1584000 | False | — | `da8e8f106f83…` |
| `dev2/screening/tiny_mlp_residual/3303` | tiny_mlp_residual | 3303 | 1 | 1584000 | False | — | `06dd3205fe59…` |
| `dev2/screening/tiny_mlp_residual/4404` | tiny_mlp_residual | 4404 | 1 | 1584000 | False | — | `c7c5bf7f634d…` |
| `dev2/screening/tiny_mlp_residual/5505` | tiny_mlp_residual | 5505 | 1 | 1584000 | False | — | `bde91a058151…` |
| `dev2/screening/tiny_mlp_residual_ms/1101` | tiny_mlp_residual_ms | 1101 | 1 | 1584000 | False | — | `ec5bb95c5268…` |
| `dev2/screening/tiny_mlp_residual_ms/2202` | tiny_mlp_residual_ms | 2202 | 1 | 1584000 | False | — | `d97a89f4a1cc…` |
| `dev2/screening/tiny_mlp_residual_ms/3303` | tiny_mlp_residual_ms | 3303 | 1 | 1584000 | False | — | `23b123332183…` |
| `dev2/screening/tiny_mlp_residual_ms/4404` | tiny_mlp_residual_ms | 4404 | 1 | 1584000 | False | — | `bd86875706dc…` |
| `dev2/screening/tiny_mlp_residual_ms/5505` | tiny_mlp_residual_ms | 5505 | 1 | 1584000 | False | — | `6df4280f6862…` |
| `dev2/screening/tiny_mlp_residual_gate/1101` | tiny_mlp_residual_gate | 1101 | 1 | 1584000 | False | — | `462b2727f35e…` |
| `dev2/screening/tiny_mlp_residual_gate/2202` | tiny_mlp_residual_gate | 2202 | 1 | 1584000 | False | — | `11ef031fbbbd…` |
| `dev2/screening/tiny_mlp_residual_gate/3303` | tiny_mlp_residual_gate | 3303 | 1 | 1584000 | False | — | `c6b7780a3e24…` |
| `dev2/screening/tiny_mlp_residual_gate/4404` | tiny_mlp_residual_gate | 4404 | 1 | 1584000 | False | — | `ac004ba6e858…` |
| `dev2/screening/tiny_mlp_residual_gate/5505` | tiny_mlp_residual_gate | 5505 | 1 | 1584000 | False | — | `cf6a7d55f7e4…` |
| `dev2/screening/tiny_mlp_residual_drift/1101` | tiny_mlp_residual_drift | 1101 | 1 | 1584000 | False | — | `047dde143824…` |
| `dev2/screening/tiny_mlp_residual_drift/2202` | tiny_mlp_residual_drift | 2202 | 1 | 1584000 | False | — | `38f15afab608…` |
| `dev2/screening/tiny_mlp_residual_drift/3303` | tiny_mlp_residual_drift | 3303 | 1 | 1584000 | False | — | `b86e1e799e19…` |
| `dev2/screening/tiny_mlp_residual_drift/4404` | tiny_mlp_residual_drift | 4404 | 1 | 1584000 | False | — | `340bc609860c…` |
| `dev2/screening/tiny_mlp_residual_drift/5505` | tiny_mlp_residual_drift | 5505 | 1 | 1584000 | False | — | `62e81ef5b5f2…` |
| `dev2/screening/tiny_mlp_residual_combo/1101` | tiny_mlp_residual_combo | 1101 | 1 | 1584000 | False | — | `e4b6029e7424…` |
| `dev2/screening/tiny_mlp_residual_combo/2202` | tiny_mlp_residual_combo | 2202 | 1 | 1584000 | False | — | `dd4c64427889…` |
| `dev2/screening/tiny_mlp_residual_combo/3303` | tiny_mlp_residual_combo | 3303 | 1 | 1584000 | False | — | `29ffb833ad80…` |
| `dev2/screening/tiny_mlp_residual_combo/4404` | tiny_mlp_residual_combo | 4404 | 1 | 1584000 | False | — | `363299ee84c1…` |
| `dev2/screening/tiny_mlp_residual_combo/5505` | tiny_mlp_residual_combo | 5505 | 1 | 1584000 | False | — | `761779d46788…` |
| `dev2/capacity/mlp_capacity_small/1101` | mlp_capacity_small | 1101 | 1 | 1584000 | False | — | `c8d385f95e8b…` |
| `dev2/capacity/mlp_capacity_small/2202` | mlp_capacity_small | 2202 | 1 | 1584000 | False | — | `f978db588de7…` |
| `dev2/capacity/mlp_capacity_small/3303` | mlp_capacity_small | 3303 | 1 | 1584000 | False | — | `65a8783f8306…` |
| `dev2/capacity/mlp_capacity_small/4404` | mlp_capacity_small | 4404 | 1 | 1584000 | False | — | `8fc625c8d323…` |
| `dev2/capacity/mlp_capacity_small/5505` | mlp_capacity_small | 5505 | 1 | 1584000 | False | — | `f384ed6ef914…` |
| `dev2/capacity/mlp_capacity_large/1101` | mlp_capacity_large | 1101 | 1 | 1584000 | False | — | `ac4f93c1b537…` |
| `dev2/capacity/mlp_capacity_large/2202` | mlp_capacity_large | 2202 | 1 | 1584000 | False | — | `adeaeee35d4c…` |
| `dev2/capacity/mlp_capacity_large/3303` | mlp_capacity_large | 3303 | 1 | 1584000 | False | — | `032d60d28d12…` |
| `dev2/capacity/mlp_capacity_large/4404` | mlp_capacity_large | 4404 | 1 | 1584000 | False | — | `4faf1c4cab31…` |
| `dev2/capacity/mlp_capacity_large/5505` | mlp_capacity_large | 5505 | 1 | 1584000 | False | — | `c7ab589bf503…` |
| `dev2/capacity/mlp_capacity_xl/1101` | mlp_capacity_xl | 1101 | 1 | 1584000 | False | — | `5368d3faf252…` |
| `dev2/capacity/mlp_capacity_xl/2202` | mlp_capacity_xl | 2202 | 1 | 1584000 | False | — | `fe71545c961f…` |
| `dev2/capacity/mlp_capacity_xl/3303` | mlp_capacity_xl | 3303 | 1 | 1584000 | False | — | `3f5afff471aa…` |
| `dev2/capacity/mlp_capacity_xl/4404` | mlp_capacity_xl | 4404 | 1 | 1584000 | False | — | `a07767253613…` |
| `dev2/capacity/mlp_capacity_xl/5505` | mlp_capacity_xl | 5505 | 1 | 1584000 | False | — | `7b4e5bf47dfa…` |
| `dev2/capacity/mlp_capacity_max/1101` | mlp_capacity_max | 1101 | 1 | 1584000 | False | — | `1a30e7c3557d…` |
| `dev2/capacity/mlp_capacity_max/2202` | mlp_capacity_max | 2202 | 1 | 1584000 | False | — | `0d850f9e2509…` |
| `dev2/capacity/mlp_capacity_max/3303` | mlp_capacity_max | 3303 | 1 | 1584000 | False | — | `e0ad9a5d17c4…` |
| `dev2/capacity/mlp_capacity_max/4404` | mlp_capacity_max | 4404 | 1 | 1584000 | False | — | `fef47c476920…` |
| `dev2/capacity/mlp_capacity_max/5505` | mlp_capacity_max | 5505 | 1 | 1584000 | False | — | `916f7d933cc8…` |

## 选型（预注册规则）

- 规则：highest neural-domain relative gain among the registered candidates that also meets every registered gate (>=5%, >=4/5 paired seeds, hierarchical paired 95% lower bound > 0); ties break toward the pre-registered candidate order
- 指标：`neural_domain_relative_gain`
- 入选：`None`
- 未入选：`strong_simple` — relative gain below 5%; fewer than 4/5 paired seeds won; paired interval lower bound is not positive（相对增益 -2.92%，胜出 0/5，95% 下界 -3.67%）
- 未入选：`discounted_linucb` — relative gain below 5%; fewer than 4/5 paired seeds won; paired interval lower bound is not positive（相对增益 +0.00%，胜出 0/5，95% 下界 +0.00%）
- 未入选：`tiny_mlp_residual` — relative gain below 5%; paired interval lower bound is not positive（相对增益 +2.58%，胜出 5/5，95% 下界 -0.26%）
- 未入选：`tiny_mlp_residual_ms` — relative gain below 5%; paired interval lower bound is not positive（相对增益 +2.57%，胜出 5/5，95% 下界 -0.24%）
- 未入选：`tiny_mlp_residual_gate` — relative gain below 5%; paired interval lower bound is not positive（相对增益 +1.20%，胜出 5/5，95% 下界 -1.06%）
- 未入选：`tiny_mlp_residual_drift` — relative gain below 5%; fewer than 4/5 paired seeds won; paired interval lower bound is not positive（相对增益 -1.64%，胜出 0/5，95% 下界 -5.24%）
- 未入选：`tiny_mlp_residual_combo` — relative gain below 5%; fewer than 4/5 paired seeds won; paired interval lower bound is not positive（相对增益 -0.89%，胜出 0/5，95% 下界 -3.11%）

## 容量四档（dev2，5 种子，导出文件字节）

| 档位 | 候选 | 导出字节 | 上限 | 相对增益 | 胜出 | 95% 下界 | 决策/学习 P95 µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 KiB | `mlp_capacity_small` | 24123 | 32768 | +2.88% | 5/5 | -0.04% | 15/9 |
| 64 KiB | `mlp_capacity_large` | 45511 | 65536 | +2.39% | 5/5 | -0.38% | 41/27 |
| 128 KiB | `mlp_capacity_xl` | 80129 | 131072 | +2.16% | 5/5 | -0.49% | 76/50 |
| 256 KiB | `mlp_capacity_max` | 114838 | 262144 | +1.13% | 4/5 | -1.80% | 112/75 |

> 256 KiB 档没有独立成员：单隐层上限 `MAX_HIDDEN=192` 的最大导出落在 128 KiB 内；要形成 >128 KiB 的独立结构只能填充或提升硬上限，均未获批准。
> 基准残差 h40 的实际导出为 32708 B，也在 32 KiB 上限内；但它同样未达 5% 门槛，因此不构成可交付的容量结论。

## Runtime 对齐（真实导出）

- 角色：诊断用最佳残差导出（未通过预注册门槛，不构成冻结或交付）
- 导出：`research-artifacts/1.10-intelligence/dev-v16/formal/exports/tiny_mlp_residual-1101.export.json`（32708 B，SHA-256 `aa381a173fb3…`）
- 一致性轨迹：`research-artifacts/1.10-intelligence/dev-v16/formal/exports/tiny_mlp_residual-1101.conformance.json`；`cargo test -p rill-runtime --test intelligence_runtime residual_runtime_matches_training_conformance` 通过
- 五种子真实导出对照：5/5 个导出各有固定序列轨迹，逐种子测试 5/5 通过；日志 `research-artifacts/1.10-intelligence/dev-v16/formal/exports/conformance-5seeds.log`
- 导出模型可加载：True；生命周期检查：True；资源检查：True
- 产品集成：`research-artifacts/1.10-intelligence/dev-v16/product/integration.json` passed=True，一致性 parity=True，真实子进程 IPC=True，实例数 100
- 1 实例：决策 P95 25.8 µs，学习 P95 16.9 µs
- 10 实例：决策 P95 26.5 µs，学习 P95 18.5 µs
- 100 实例：决策 P95 21.4 µs，学习 P95 15.8 µs

## 冻结清单

- 状态：`not written`
- 路径：`—`
- 种子承诺 SHA-256：`—`
- 唯一交付模型：`—`

## 边界

- 开发轮只用 dev2 / dev2-validation 两个新 split；正式 Holdout 保持封存（`holdout_contacted=false`）。
- 旧 6.336M 记录不重算；本文件与 `evidence/manifest.json` 分开登记。

## 阻断

- no candidate met the pre-registered selection rule
