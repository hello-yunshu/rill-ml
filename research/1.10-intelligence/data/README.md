# D01–D11 数据与质量门禁

数据由冻结协议生成，语料本身不入库（`research-artifacts/` 已 gitignore），可用
下方命令按同一 generator + seed 位逐位重建。`data/fixtures/smoke/` 是入库的
最小夹具，用于检查器与单元测试。

## 规模

| split | trajectories | steps | feedback | 说明 |
| --- | --- | --- | --- | --- |
| train | 16500 | 6,336,000 | 6,133,619 | train split |
| validation | 3300 | 1,267,200 | 1,227,102 | validation split |

holdout 为 sealed，未在本沙箱生成；`protocol.dataset.holdout_sealed = true`，生成命令会在 split=holdout 时直接拒绝。

## 质量门禁（train / validation）

| family | random–oracle gap | context gain | history gain | dominance | 结果 |
| --- | --- | --- | --- | --- | --- |
| D01 | 0.236 / 0.214 | 0.536 / 0.432 | 0.000 / 0.000 | 0.75 / 0.54 | PASS |
| D02 | 0.252 / 0.242 | 0.314 / 0.322 | 0.000 / 0.000 | 0.33 / 0.31 | PASS |
| D03 | 0.191 / 0.215 | 0.219 / 0.256 | 0.157 / 0.137 | 0.52 / 0.51 | PASS |
| D04 | 0.155 / 0.149 | 0.175 / 0.210 | 0.000 / 0.000 | 0.37 / 0.37 | PASS |
| D05 | 0.239 / 0.160 | 0.391 / 0.307 | 0.000 / 0.000 | 0.60 / 0.40 | PASS |
| D06 | 0.193 / 0.190 | 0.325 / 0.301 | -0.030 / -0.030 | 0.50 / 0.38 | PASS |
| D07 | 0.217 / 0.209 | 0.422 / 0.393 | 0.000 / 0.000 | 0.60 / 0.56 | PASS |
| D08 | 0.178 / 0.130 | 0.329 / 0.211 | -0.019 / -0.027 | 0.70 / 0.47 | PASS |
| D09 | 0.112 / 0.101 | 0.144 / 0.124 | 0.000 / 0.000 | 0.53 / 0.50 | PASS |
| D10 | 0.248 / 0.221 | 0.357 / 0.406 | 0.000 / 0.000 | 0.28 / 0.36 | PASS |
| D11 | 0.253 / 0.264 | 0.304 / 0.360 | 0.098 / 0.086 | 0.45 / 0.33 | PASS |

train 总判定：`True`；validation 总判定：`True`。阈值来自
`protocol.thresholds`：随机–oracle 差距 ≥ 0.10、每动作覆盖 ≥ 1%、单动作支配 ≤ 0.8
（D06 因可用性掩码豁免）、近重复 ≤ 1%、有效反馈率 ≥ 0.5、context/history 信息增益 ≥ 0.05。

## Oracle 隔离

- oracle 轨迹写入 `oracle/<split>/<family>/`，每个 `OracleRecord` 显式标记
  `latent_visible_to_training = false` 与 `oracle_action_visible_to_training = false`；
  `train` 分片只含 observable context、behavior 动作和已送达反馈。
- `oracle` 只用于质量统计、regret 与离线诊断，训练与在线决策都不读取。
- D10 的 train/validation 参数摘要不同，`cross_split.train_eval_parameter_separation = true`。

## 重建与校验

```bash
cargo build --release --manifest-path tools/rillml-intelligence-suite/Cargo.toml
cd tools/rillml-intelligence-suite
./target/release/rillml-intelligence-suite generate --protocol ../../research/1.10-intelligence/protocol/protocol.json \
  --split train --out <corpus> --trajectories 1500 --steps 384 --blocks 5
./target/release/rillml-intelligence-suite quality --protocol <protocol> --dataset <corpus> --split train --strict --out <q.json>
./target/release/rillml-intelligence-suite verify-stream --protocol <protocol> --dataset <corpus> --split train --sample 1 --out <v.json>
```

流校验 `stream-train.json` 记录逐位比较的轨迹数与 mismatches；本次为 0。

