# RillML 1.10 Intelligence Final v1.2 — 执行记录

本目录是 RillML 1.10 Intelligence 的协议、研究工具、证据与报告。基座为 `rill-ml` main
`14fabff`（1.9.0 发行后含发布工具修订）。1.9.0 不可变发行、既有 Rust/Zig、安全与性能成果
均未改动。

## 当前状态

`BLOCKED_NOT_RELEASED`

- 数据生成、质量门禁、C1–C9 纠偏、L1 三种融合、L2/L3 神经实验、产品行为预验收均已在本沙箱
  实际执行，结果与失败项见 [REPORT.md](report/REPORT.md) 与 `evidence/`。
- S5 之后的独立 Holdout、真实下游确认、受保护签名与 1.10.0 发布被阻断：本沙箱没有独立权限
  执行者、没有受保护审批与签名密钥、没有授权真实环境。未用自运行结果冒充独立 Holdout。
- 未提升版本号、未打 tag、未发布、未改 1.9.0 资产。
- 证据的 `source_sha` 绑定生成证据时的提交；v1.4 的 Runtime 直接加载版本化
  `tiny_mlp_residual-final-1101.export.json`，训练端与 Runtime 由固定序列一致性测试对照。
- L2 仍未达到 5% 门槛（4.46%），因此冻结仅用于复现，不具备 Holdout 资格；未接触 Holdout。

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
