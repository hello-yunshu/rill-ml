# RillML 1.10 Intelligence Final v1.2 — 执行记录

本目录是 RillML 1.10 Intelligence 的协议、研究工具、证据与报告。基座为 `rill-ml` main
`14fabff`（1.9.0 发行后含发布工具修订）。1.9.0 不可变发行、既有 Rust/Zig、安全与性能成果
均未改动。

## 当前状态

`BLOCKED_NOT_RELEASED`

v1.6 开发轮（`protocol-dev-v16.json` / 1.3.0-dev / `FROZEN_DEV`）已实跑，结论见
[report/REPORT-dev2.md](report/REPORT-dev2.md)：

- Runtime 反馈闭环已落地：`Feedback.reward` 允许 null，`feedback_id` 去重、观察窗口成熟、
  过期/无效/缺失分流，inspect 暴露 outcome 计数与兼容矩阵；真实导出模型与训练端固定序列
  逐步一致（`residual_runtime_matches_training_conformance` 通过）。
- dev2 单轮开发筛选（11 family × 375 轨迹 × 384 步 × 5 种子，55 次运行，追加式账本）：
  `tiny_mlp_residual` 神经域相对 `discounted_linucb` +2.58%（5/5 胜出，95% 下界 -0.26%），
  四个 D03 机制变体（多尺度/误差门控/漂移遗忘/组合）未超过基线残差，全部候选未达 5% 门槛，
  按预注册规则**不冻结、不进入开发验证、不接触 Holdout**。
- 容量四档实测（导出文件字节）：32 KiB=24,123B、64 KiB=45,511B、128 KiB=80,129B、
  192 宽=114,838B；256 KiB 档没有独立成员（单隐层上限 192，最大导出仍 <128 KiB），
  四档相对增益分别 +2.88%/+2.39%/+2.16%/+1.13%，均未达 5%。
- 数据质量按冻结阈值原样记录两处偏差（dev2 D09 gap 0.0976<0.1；dev2-validation D07
  dominance 0.9264>0.8），未改阈值、未重抽 split。
- 真实数据离线诊断已完成：Mira 电量预测（H=30/60 分钟，四类模型 + 消融）与 OpenWrt
  无奖励回放（68 事件 / 7 boot / 8 提交全部配对）；私有汇总只写
  `research-artifacts/1.10-intelligence/realdata/`，不进入提交。
- 未提升版本号、未打 tag、未发布、未改 1.9.0 资产；正式 Holdout 仍封存。

历史 v1.2 正式记录（6.336M 交互步）保持不变：L1=PASS、L2=FAIL（4.46%）、L3=PASS，
见 [REPORT.md](report/REPORT.md) 与 `evidence/`；dev2 轮不重算、不冒充旧成绩。

## 目录

| 路径 | 内容 |
| --- | --- |
| `protocol/protocol.json` | 冻结协议（SHA-256 `70537a6a…87607c`）：数据规模、种子、候选、预算、阈值 |
| `recovery/RECOVERY_AUDIT.json` | 研究代码恢复审计与不可恢复项 |
| `scripts/run_formal.sh` | 正式实验编排（5 路并行，只读 train split） |
| `tools/check_evidence.py` | 证据检查器（结构 + 语义字段，fail-closed） |
| `tools/test_check_evidence.py` | 检查器正负例测试（34 个） |
| `tools/test_stage_acceptance.py` | 阶段验收回归（pre 允许未来发布项显式延后，post 仍要求全通过） |
| `tools/test_promotion.py` | 晋升资格负例（仅神经域过线、产品未过线、区间跨零、缺种子、错误模型、报告缺失） |
| `scripts/cell_profile.py` | 四格验证单元的冷启动/稳态/最差块/恢复/最差组摘要 |
| `data/fixtures/` | 可入库的小型 D01–D11 固定夹具 |
| `evidence/` | 各门禁证据与清单 |
| `report/REPORT.md` | 最终报告（结果、阻断、下一步） |
| `report/REPORT-dev2.md` | v1.6 dev2 单轮开发记录（账本、质量偏差、容量四档、Runtime 对齐） |
| `report/COMPATIBILITY.md` | Runtime 兼容矩阵与 `rill-incompatibleRuntime` 已证实/假设/待采证分支 |

## 复现

```bash
# 1. 构建研究工具（独立 workspace，不进入主 workspace 依赖树）
cd tools/rillml-intelligence-suite && cargo build --release

# 2. 数据（train 6,336,000 步；validation 1,267,200 步；holdout 由独立执行者生成）
./target/release/rillml-intelligence-suite generate \
  --protocol ../../research/1.10-intelligence/protocol/protocol.json \
  --split train --out <corpus> --trajectories 1500 --steps 384 --blocks 5

# 3. 质量门禁与流校验
./target/release/rillml-intelligence-suite quality \
  --protocol ../../research/1.10-intelligence/protocol/protocol.json \
  --dataset <corpus> --split train --strict --out <quality.json>
./target/release/rillml-intelligence-suite verify-stream \
  --protocol ../../research/1.10-intelligence/protocol/protocol.json \
  --dataset <corpus> --split train --sample 3 --out <stream.json>

# 4. 正式实验（统一入口，断点续跑）
scripts/run_formal.sh smoke        # 小规模冒烟，不作正式证据
scripts/run_formal.sh generate     # 生成 train/validation 语料
scripts/run_formal.sh verify       # 质量门禁、流校验、C1-C9 预验收
scripts/run_formal.sh train        # L1/L2/L3/capacity/reliability 正式运行
scripts/run_formal.sh validate     # 唯一一轮 Validation
scripts/run_formal.sh aggregate    # 块→family→种子的分层统计
scripts/run_formal.sh product      # 真实进程 IPC/重启/回滚集成测试
scripts/run_formal.sh evidence     # 生成证据与报告
scripts/run_formal.sh dev2         # v1.6 单轮开发选型（dev2/dev2-validation + 追加式账本）
scripts/run_formal.sh resume       # 只补跑缺失或失效的运行
scripts/run_formal.sh clean-dir <name>
scripts/run_formal.sh holdout      # 独立入口，需 RILLML_HOLDOUT_EXECUTOR=independent
scripts/run_formal.sh all

# 5. 统计比较（单独调用）
./target/release/rillml-intelligence-suite analyze --protocol <protocol> \
  --runs <dir> --baseline-runs <dir> --baseline discounted_linucb \
  --scope primary|neural|all --out <analysis.json>

# 6. 证据检查（research / pre / post 三阶段）
python3 tools/check_evidence.py evidence/manifest.json \
  --root evidence --repo-root ../.. --mode research --protocol protocol/protocol.json
python3 -m unittest discover -s tools -p "test_*.py"
```

语料与研究输出落在 `research-artifacts/1.10-intelligence/`（已 gitignore，可再生），不进入
发行资产，也不作为训练产物的唯一副本。

## 真实数据（私有离线诊断，不入库）

`realdata/` 只含通用代码与合成单测；输入从私有目录读取，输出写仓库外或
`research-artifacts/1.10-intelligence/realdata/`（gitignore）。

```bash
python3 realdata/mira_predict.py --data-dir <private> --out <mira_report.json>
python3 realdata/openwrt_replay.py --data-dir <private> --out <openwrt_report.json>
python3 -m unittest realdata/test_mira.py realdata/test_openwrt.py
```

Mira 只处理 mouse 组件，60/20/20 时间切分、H=30/60 分钟标签窗口、A/B/C/D 四类模型与
"仅历史 vs 历史+上下文"消融；OpenWrt 按 boot 回放并核对 reward=null、有效奖励 0、
奖励更新 0、学习参数不变。执行成功、未回滚、零置信度、持平电量都不转成奖励。

## 交接（本沙箱无权限项的命令与输入）

### 独立 Holdout 评价（INDEPENDENT，当前未接触）

输入：

- 冻结候选 `research-artifacts/1.10-intelligence/formal/models/tiny_mlp_residual-final-1101.export.json`
  （版本化导出，生产 Runtime 直接加载；SHA-256 记录在 `evidence/S5-freeze.json` 的 `model_sha256`）；
  回退 `discounted_linucb`。同一目录的 `.conformance.json` 是训练端固定序列的分数/动作/更新参考。
- 协议 `protocol/protocol.json`（SHA-256 `70537a6a…87607c`）与冻结记录 `evidence/S5-freeze.json`。
- 独立执行者按 v1.3 数据契约（`DATA_GENERATION.md`，随开发包提供）生成
  `research-artifacts/1.10-intelligence/holdout/manifest-holdout.json`，并在评价前记录种子承诺。

命令（每个预注册候选只评价一次，不得重抽）：

```bash
RILLML_HOLDOUT_EXECUTOR=independent scripts/run_formal.sh holdout
```

评价后由执行者把身份、访问记录与结果写入 `evidence/INDEPENDENT.json`，再执行
`scripts/run_formal.sh evidence` 重新生成 `evidence/manifest.json` 与报告。

### 真实下游配对确认（REAL_CONFIRM）

输入：事前冻结的任务清单、指标与安全阈值、配对单位（环境/轨迹）、候选与回退标识、模型摘要，
以及 IPC v3 请求流（Observe/Decide/Feedback/Inspect/Snapshot/Reset）。

```bash
cargo build --release -p rill-runtime --bin rill-intelligence-runtime
target/release/rill-intelligence-runtime --enabled \
  --model research-artifacts/1.10-intelligence/formal/models/tiny_mlp_residual-final-1101.export.json \
  --model-sha256 "$(python3 -c 'import json;print(json.load(open("research/1.10-intelligence/evidence/S5-freeze.json"))["model_sha256"])')" \
  --state-dir <state>
```

训练端与 Runtime 的一致性由固定序列对照保证：

```bash
RILLML_RESIDUAL_MODEL=<export.json> RILLML_RESIDUAL_CONFORMANCE=<conformance.json> \
  cargo test -p rill-runtime --test intelligence_runtime residual_runtime_matches_training_conformance
```

由授权方用真实任务驱动该进程并记录配对结果，写回 `evidence/REAL_CONFIRM.json`
（要求 `real_environment=true`、`tasks>0`）。

### 受保护发布

PREPARE/PUBLISH/PUBLIC/CLOSURE 需要受保护审批与签名密钥；本仓库不生成、不模拟签名。

## 边界

- 研究工具 `tools/rillml-intelligence-suite` 是独立 workspace，`publish = false`；主
  workspace 只新增内部基础 crate `crates/rill-intelligence`（`publish = false`），未扩大
  公开 crate 面。
- Oracle / latent 只写入 `oracle/` 独立分片，`training_visible_oracle = false`。
- 所有候选的探索预算、动作集、历史窗口和反馈权限一致；延迟反馈使用决策时快照。
- 本目录不含签名资产、不含真实设备凭据、不包含 Holdout 数据。
