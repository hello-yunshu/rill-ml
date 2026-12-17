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

## 目录

| 路径 | 内容 |
| --- | --- |
| `protocol/protocol.json` | 冻结协议（SHA-256 `70537a6a…87607c`）：数据规模、种子、候选、预算、阈值 |
| `recovery/RECOVERY_AUDIT.json` | 研究代码恢复审计与不可恢复项 |
| `scripts/run_formal.sh` | 正式实验编排（5 路并行，只读 train split） |
| `tools/check_evidence.py` | 证据检查器（结构 + 语义字段，fail-closed） |
| `tools/test_check_evidence.py` | 检查器负例测试（18 个真实负例） |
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

## 边界

- 研究工具 `tools/rillml-intelligence-suite` 是独立 workspace，`publish = false`；主
  workspace 只新增内部基础 crate `crates/rill-intelligence`（`publish = false`），未扩大
  公开 crate 面。
- Oracle / latent 只写入 `oracle/` 独立分片，`training_visible_oracle = false`。
- 所有候选的探索预算、动作集、历史窗口和反馈权限一致；延迟反馈使用决策时快照。
- 本目录不含签名资产、不含真实设备凭据、不包含 Holdout 数据。
