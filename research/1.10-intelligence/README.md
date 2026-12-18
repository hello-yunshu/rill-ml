# RillML 1.10 Intelligence Final v1.7.1 — 执行记录

本目录是 RillML 1.10 Intelligence 的协议、研究工具、证据与报告。基座为 `rill-ml` main
`14fabff`（1.9.0 发行后含发布工具修订）。1.9.0 不可变发行、既有 Rust/Zig、安全与性能成果
均未改动。

## 当前状态

`BLOCKED_NOT_RELEASED`

v1.7.1 收官轮（`protocol-dev-v17.json` / 1.4.0-dev / `FROZEN_DEV`）已实跑，结论见
[report/REPORT-dev3.md](report/REPORT-dev3.md)：

- 生成器 `rillml-intelligence-generator-v1.3` 只改抽样，不改门槛：D07 参数抽样新增
  「单动作支配 >0.70 的抽样直接拒绝」（登记阈值仍是 0.8），D09 放大上下文符号项以满足
  0.1 的随机/oracle 差距下限。种子、阈值（0.8 / 0.1 / 信息增益 0.05）与选择规则均未改。
  改动的效果由 dev3 质量门禁登记：dev3 split 的 11 个 family 全部通过（`passed=true`），
  dev3-validation 只有 D01 单动作支配 0.8665 超过 0.8 阈值（见
  [evidence/dev3/DEV3.json](evidence/dev3/DEV3.json) 的 `data_quality`）。需要逐 family 实测值时，
  用 `scripts/run_formal.sh dev3` 从冻结协议重算，本目录不另存手工数字。
- 受控训练：5 个注册候选 × 5 个配对种子 × 1,584,000 步筛选（25 次），另有 15 次
  6,336,000 步全预算诊断（最优候选与两个 L1 参照各 5 个种子）。**没有任何候选达到预注册的
  5% 晋升门槛**，登记在案的筛选结果是 `tiny_mlp_residual` 神经域 +3.33%（5/5，95% 下界
  +0.53%）、`mlp_capacity_small` +3.37%（5/5，+0.55%）、`mlp_capacity_large` +3.29%
  （5/5，+0.51%）；容量档同口径为 32 KiB +0.04%（3/5，-0.09%）、64 KiB -0.04%（2/5，
  95% 下界 -0.12%）。全预算诊断的分析产物没有归档进证据树（生成器此前把它写到了
  仓库外的临时目录），因此本目录**不引用任何全预算数字**；需要时用
  `scripts/run_formal.sh dev3` 重新产生并归档后才能引用。
- 导出字节口径：协议 v17 预登记 24,123 B（32 KiB 档）/ 45,511 B（64 KiB 档），dev3 五个种子实测
  24,144–24,205 B，登记行取一次运行的 24,204 B / 45,517 B，差 81 B / 6 B；差异来自序列化与种子，
  两档实测均未超过 32,768 / 65,536 B 上限，档位归属不变（见 `report/REPORT-dev3.md`）。
- 由此 **1.10 不晋升神经能力**：稳定基础版作为 1.10.0 候选，实验能力默认关闭，稳定安装包
  不含实验权重（见 [evidence/base/BASE.json](evidence/base/BASE.json) 的
  `no_experimental_model_shipped`）。
- dev3-validation 中 D01 独立抽样出现 0.8665 单动作支配（>0.8 冻结门槛），因此该轮不能用于
  晋升，也未消耗验证运行；下一轮必须把参数平衡保护扩展到所有 family 后才能冻结候选。
- 辅助合成数据首批 2,000,000 步经 selection 适配器真实消费（有效 1,892,131、缺失 107,869、
  合法零奖励 946,378），缺失奖励 0 次更新；特征/动作/奖励语义与原生 24 特征 6 动作任务不
  兼容，未做强制映射或迁移权重。
- 稳定基础版有独立的验收路径 `tools/base_acceptance.py`（证据 `evidence/base/`，schema
  `rillml-base-acceptance-v3`）：默认关闭、坏模型拒绝、旧状态迁移（handler payload v1/v2 经生产
  decode 路径）、重启恢复、损坏状态回退、升级回滚、模型字节上限、preflight、正式包隔离、
  API/协议兼容与安全 profile 共 11 项。preflight 由仓库内提交的协议重新生成并归档，不依赖
  仓库外的私有产物；记录绑定源码 SHA 与代码树摘要，`--expect-source-sha HEAD` 接受
  「HEAD 本身或代码树相同的祖先提交」，因此包含证据的提交不会让记录失效，而任何发行代码改动都会。
  覆盖边界以 `report/COMPATIBILITY.md` 为准：没有旧二进制产出的快照夹具，也没有跨引擎层
  `state_schema_version` 的迁移。
- Runtime 反馈闭环、SemVer 与公开 API 基线、Windows 跨进程锁、资源与真实子进程调用链均已
  复验；正式 Holdout 仍封存，未提前使用。

历史 v1.6 dev2 轮（`protocol-dev-v16.json`）保持原样，未重算、未改写：
`tiny_mlp_residual` 神经域 +2.58%（5/5，95% 下界 -0.26%），容量四档均未达 5%，
未冻结、未进入开发验证、未接触 Holdout。

## 目录

| 路径 | 内容 |
| --- | --- |
| `protocol/protocol.json` | 冻结协议（SHA-256 `70537a6a…87607c`）：数据规模、种子、候选、预算、阈值 |
| `recovery/RECOVERY_AUDIT.json` | 研究代码恢复审计与不可恢复项 |
| `scripts/run_formal.sh` | 正式实验编排（5 路并行，只读 train split） |
| `tools/check_evidence.py` | 证据检查器（结构 + 语义字段，fail-closed）；`--mode base` 使用受审查的 `rillml-base-acceptance-v3` 必需项规范 |
| `tools/test_check_evidence.py` | 检查器正负例测试（34 个） |
| `tools/base_acceptance.py` | 稳定基础版独立验收：11 项必需项、严格 cargo 测试解析、可复现 preflight、正式包隔离 |
| `tools/test_base_mode.py` | 基础版门禁正负例（含「自造 checks 清单」复现、测试名拼错、制品复用、路径越界、旧代码树） |
| `tools/test_stage_acceptance.py` | 阶段验收回归（pre 允许未来发布项显式延后，post 仍要求全通过） |
| `tools/test_promotion.py` | 晋升资格负例（仅神经域过线、产品未过线、区间跨零、缺种子、错误模型、报告缺失） |
| `scripts/cell_profile.py` | 四格验证单元的冷启动/稳态/最差块/恢复/最差组摘要 |
| `data/fixtures/` | 可入库的小型 D01–D11 固定夹具 |
| `evidence/` | 各门禁证据与清单 |
| `evidence/base/` | 稳定基础版验收记录、可复现 preflight 与正式包清单（不依赖私有产物） |
| `report/REPORT.md` | 最终报告（结果、阻断、下一步） |
| `report/REPORT-dev3.md` | v1.7.1 dev3 单轮开发记录（账本、质量偏差、容量档、Runtime 对齐、统计口径） |
| `report/REPORT-dev2.md` | v1.6 dev2 单轮开发记录（账本、质量偏差、容量四档、Runtime 对齐） |
| `report/COMPATIBILITY.md` | Runtime 兼容矩阵与 `rill-incompatibleRuntime` 已证实/假设/待采证分支 |

## 复现

```bash
# 以下命令都在仓库根执行。
# 1. 构建研究工具（独立 workspace，不进入主 workspace 依赖树）
cargo build --manifest-path tools/rillml-intelligence-suite/Cargo.toml --release
SUITE=tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite

# 2. 数据（train 6,336,000 步；validation 1,267,200 步；holdout 由独立执行者生成）
$SUITE generate \
  --protocol research/1.10-intelligence/protocol/protocol.json \
  --split train --out <corpus> --trajectories 1500 --steps 384 --blocks 5

# 3. 质量门禁与流校验
$SUITE quality \
  --protocol research/1.10-intelligence/protocol/protocol.json \
  --dataset <corpus> --split train --strict --out <quality.json>
$SUITE verify-stream \
  --protocol research/1.10-intelligence/protocol/protocol.json \
  --dataset <corpus> --split train --sample 3 --out <stream.json>

# 4. 正式实验（统一入口，断点续跑）
research/1.10-intelligence/scripts/run_formal.sh smoke        # 小规模冒烟，不作正式证据
research/1.10-intelligence/scripts/run_formal.sh generate     # 生成 train/validation 语料
research/1.10-intelligence/scripts/run_formal.sh verify       # 质量门禁、流校验、C1-C9 预验收
research/1.10-intelligence/scripts/run_formal.sh train        # L1/L2/L3/capacity/reliability 正式运行
research/1.10-intelligence/scripts/run_formal.sh validate     # 唯一一轮 Validation
research/1.10-intelligence/scripts/run_formal.sh aggregate    # 块→family→种子的分层统计
research/1.10-intelligence/scripts/run_formal.sh product      # 真实进程 IPC/重启/回滚集成测试
research/1.10-intelligence/scripts/run_formal.sh evidence     # 生成证据与报告
research/1.10-intelligence/scripts/run_formal.sh dev2         # v1.6 单轮开发选型（dev2/dev2-validation + 追加式账本）
research/1.10-intelligence/scripts/run_formal.sh resume       # 只补跑缺失或失效的运行
research/1.10-intelligence/scripts/run_formal.sh clean-dir <name>
research/1.10-intelligence/scripts/run_formal.sh holdout      # 独立入口，需 RILLML_HOLDOUT_EXECUTOR=independent
research/1.10-intelligence/scripts/run_formal.sh all

# 5. 统计比较（单独调用）
$SUITE analyze --protocol <protocol> \
  --runs <dir> --baseline-runs <dir> --baseline discounted_linucb \
  --scope primary|neural|all --out <analysis.json>

# 6. 证据检查（research / pre / post 三阶段）
python3 research/1.10-intelligence/tools/check_evidence.py \
  research/1.10-intelligence/evidence/manifest.json \
  --root research/1.10-intelligence/evidence --repo-root . \
  --mode research --protocol research/1.10-intelligence/protocol/protocol.json
python3 -m unittest discover -s research/1.10-intelligence/tools -p "test_*.py"

# 7. 稳定基础版验收（11 项必需项；preflight 由提交的协议重新生成并归档）
python3 research/1.10-intelligence/tools/base_acceptance.py --repo . \
  --out research/1.10-intelligence/evidence/base/BASE.json
python3 research/1.10-intelligence/tools/check_evidence.py \
  research/1.10-intelligence/evidence/base/manifest.json \
  --root research/1.10-intelligence/evidence/base --repo-root . --mode base \
  --expect-source-sha "$(git rev-parse HEAD)"
```

基础版记录绑定两件事：生成时的源码 SHA（`--expect-source-sha`，发布前用最终 SHA 复验）和
**代码树摘要**（`code_tree_sha256`，覆盖 `crates/`、`src/`、`scripts/`、`models/`、`tools/` 等
发行代码路径）。记录无法写出包含它自己的提交，所以 `--expect-source-sha HEAD` 接受两种情形：
source SHA 就是 HEAD，或它是 HEAD 的祖先且两者之间发行代码树逐字节相同。因此只有文档或证据
提交不会让记录失效，而任何影响发行代码的改动都会让旧记录被拒绝——不需要靠人记住重新生成。

语料与研究输出落在 `research-artifacts/1.10-intelligence/`（已 gitignore，可再生），不进入
发行资产，也不作为训练产物的唯一副本。

> 复验边界：`base` 门禁（`evidence/base/`）只用仓库内提交的协议与源码即可复验；
> L1/L2/L3、C*、D* 等研究门禁按设计绑定 `research-artifacts/` 里的运行产物，干净工作区需要
> 先按上面的步骤重新生成这些产物才能复验。发行判断以受审查的 `base` 门禁与发布门禁为准，
> 研究门禁只用于记录实验结论。

## 真实数据（私有离线诊断，不入库）

`realdata/` 只含通用代码与合成单测；输入从私有目录读取，输出写仓库外或
`research-artifacts/1.10-intelligence/realdata/`（gitignore）。

```bash
# 以下命令都在仓库根执行。
python3 research/1.10-intelligence/realdata/mira_predict.py --data-dir <private> --out <mira_report.json>
python3 research/1.10-intelligence/realdata/openwrt_replay.py --data-dir <private> --out <openwrt_report.json>
python3 -m unittest discover -s research/1.10-intelligence/realdata -p "test_*.py"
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
RILLML_RESIDUAL_MODEL=$PWD/conformance/residual-replay.export.json \
RILLML_RESIDUAL_CONFORMANCE=$PWD/conformance/residual-replay.conformance.json \
  cargo test -p rill-runtime --test intelligence_runtime \
  residual_runtime_matches_training_conformance -- --ignored --exact
```

该测试默认 `#[ignore]`（没有导出模型时不会「静默通过」），只有显式 `--ignored` 且给出模型与轨迹才运行。两个变量必须是绝对路径：`cargo test` 以 crate 目录（`crates/rill-runtime`）为工作目录运行测试二进制，相对路径会读不到夹具。

覆盖缺口：CI 只在 `ubuntu-latest` 上带这两个夹具显式跑 `--ignored`（`residual conformance replay (committed fixture)` 步骤）；Windows / macOS 的 `test` 矩阵不跑回放（跳过而非通过）。回放验证的是训练端与 Runtime 的数值一致性，与换行规范化无关，因此这个缺口是平台覆盖缺口，不是通过证据；需要全平台覆盖时在本地按上面的命令在目标平台复跑。

由授权方用真实任务驱动该进程并记录配对结果，写回 `evidence/REAL_CONFIRM.json`
（要求 `real_environment=true`、`tasks>0`）。

### 受保护发布

PREPARE/PUBLISH/PUBLIC/CLOSURE 需要受保护审批与签名密钥；本仓库不生成、不模拟签名。

## 边界

- 研究工具 `tools/rillml-intelligence-suite` 是独立 workspace，`publish = false`；主
  workspace 的 `crates/rill-intelligence` 是 `rill-runtime` 的 Stable 组依赖 crate
  （`rill-runtime` 的公开类型引用它，因此随 1.10.0 一起发布到 crates.io），它的公开
  API 由 `api-baseline/rill-intelligence.txt` 固定；实验能力本身仍默认关闭、不随发行资产
  提供二进制。
- Oracle / latent 只写入 `oracle/` 独立分片，`training_visible_oracle = false`。
- 所有候选的探索预算、动作集、历史窗口和反馈权限一致；延迟反馈使用决策时快照。
- 本目录不含签名资产、不含真实设备凭据、不包含 Holdout 数据。
