# 冻结协议（v1.2）

- 文件：`protocol.json`
- SHA-256：`70537a6a964046fb994607cf8ae791c94a9f3ddc06278958edefeca65d87607c`
- 冻结日期：2026-12-17
- 状态：`FROZEN`，正式训练开始前写入；训练开始后未修改数据规模、种子、候选列表或阈值。

## 冻结内容

| 项 | 值 |
| --- | --- |
| 动作数 / 观测维 | 6 / 24（18 维上下文 + 6 维 action one-hot，由策略填入） |
| 训练 | 11 family × 1500 轨迹 × 384 步 = 6,336,000 交互步 |
| Validation | 11 × 300 × 384 = 1,267,200 步 |
| Holdout | 11 × 600 × 512，sealed；仅独立执行者可生成 |
| 模型种子 | 1101 / 2202 / 3303 / 4404 / 5505（五配对种子） |
| L1 预算 | 6,336,000 步/候选/种子 |
| L2/L3 神经预算 | 25%（1,584,000 步），并运行 25% 匹配预算 L1 参照；L2 入围者在 100% 预算上复核 |
| 主要指标 | 归一化效用 = 实现效用 / 同流 oracle 期望效用；D01–D09 等权 |
| 神经适用域 | D02 非线性、D03 顺序依赖、D04 周期隐状态、D06 冷启动（预注册子域） |
| 提升门槛 | 相对 ≥ 5%，≥ 4/5 种子为正，配对 bootstrap 95% 下界 > 0 |
| 统计 | 10,000 次 cluster bootstrap，cluster = family×block×model_seed；次要指标 Holm |
| 安全 | D08 风险违规率相对回退 ≤ 5%；决策 p95 ≤ 1,000µs；学习 p95 ≤ 5,000µs；模型 ≤ 64KiB；状态 ≤ 256KiB |
| 探索 | ε = 0.05；温度 0.2；p_min 0.02；D08 探测对照 ε = 0.10 |

## 预算如何确定（S0 规则）

S0 允许在 smoke/pilot 之后、正式训练之前，按实测吞吐与可用资源冻结最终预算。本协议在
5 vCPU 沙箱上测得：

| 候选族 | steps/s |
| --- | --- |
| L1 simple | ~608k |
| L1 LinUCB | ~330k |
| TinyMLP | ~26k |
| Pooling | ~97k |
| TinyTransformer | ~4k |

若 T0–T3 全部按 6.336M 步训练，单轮约 26 分钟/种子，20 次运行超过冻结的 96 小时墙钟预算的
可行区间，因此神经族在 25% 预算上做筛选（T0–T3 组内预算完全一致），L1 与最终入围者在
100% 预算上做最终比较。该决定写在 `budget_resolution` 字段，不涉及阈值或种子变更。

## 冻结后变更

无。`smoke` / `pilot` split 仅用于开发与吞吐测量，不进入正式结果；`fixture` 使用 `smoke`
种子盐的前 1 条轨迹 × 64 步，仅作为入库夹具。

## 复现身份

- generator 源码：`tools/rillml-intelligence-suite/src/env.rs`（SHA-256 写入每个
  `manifest-<split>.json` 的 `generator_source_sha256`）
- 协议 canonical SHA-256：写入同一个 manifest 的 `protocol_sha256`
- 语料分片 SHA-256：写入 manifest 的 `families[].shards[]`
- `verify-stream` 会按 seed 重建抽样轨迹并逐位比较 observable context 与 legal actions，
  本次 train 抽样 11 条轨迹 / 4,224 步，mismatches = 0。
