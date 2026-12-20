# RillML 1.11 云端智能策略研究（单机 dev 轮）

本目录是 RillML 1.11 智能策略的单机云端研究轮源码与报告目录。目标是在冻结的 1.10 基线上，用同一套外生随机流、反馈规则、交互预算和统计口径，比较基础组（B0/B1/B2）与特征/记忆/漂移增强组（F/M/FM/FMD），并单独评估 T0–T3 时序场景。**本轮只做研究与本地提交，不推广到运行时/设备端，不发布，不接触 holdout。**

## 目录

- `protocol/protocol-dev-v18.json`：预注册开发协议（在查看候选收益前冻结；`protocol/PROTOCOL.sha256` 为文件哈希）。
- `tools/research_cli.py`：统一入口：`probe`、`pilot`、`quality`、`smoke`、`screen`、`resume`、`report`。
- `tools/test_research_cli.py`：CLI/单元账本/断点恢复/报告生成端到端测试。
- `results/`：小体积汇总产物（`runs.csv`、`per_family.csv`、`summary.json`、各 `analysis_*.json`、`environment.json`、`tests-summary.json`）。
- `report/REPORT.md`：中文实验报告。
- 大体积运行产物（语料、逐单元日志、原始报告）写到仓库外独立运行目录，默认 `/workspace/rillml-1.11-runs`（可用 `--out-dir` 或 `RILLML_1_11_RUNS` 覆盖）。

## 协议要点

- 基线：tag `v1.10.0` 指向 `9dc3dabb75883d13185e70b8f05d2a22b2c7b5fc`；现有克隆的本地 `main` 为 `e5bfa50`（shallow 单提交），两者差异仅 `.github/workflows/pipeline.yml` 的 5 行版本文案与一个附件文档删除，无源码差异。研究分支 `research/1.11-intelligence` 直接基于 `v1.10.0`，未混用基线。
- 主任务族 D01–D11，旧口径主指标 D01–D09，神经域 D02/D03/D04/D06；D10 仅作 OOD 诊断，不纳入旧口径主指标。
- 独立研究场景 T0（无时序对照）、T1（趋势反转）、T2（突发漂移）、T3（周期复现）单独报告，不计入 D01–D11 指标。
- 配对种子：`1101, 2202, 3303, 4404, 5505`；正式筛选预算：每策略每种子 D01–D11 1,584,000 交互（375 轨迹/族 × 384 步），T0–T3 576,000 交互（375 轨迹/族 × 384 步）。
- 分组：
  - `B0` = `strong_simple`
  - `B1` = `discounted_linucb`（beta=0.5）
  - `B2` = `mlp_capacity_small`（h24 residual TinyMLP，seed xor 0x55）
  - `B2R` = 同架构无增强对照（研究 `WideMlp` h24/24 输入，与 B2 逐位一致）
  - `F` = B2 + 变化率(6) + 缺失掩码(6) + 观测新鲜度(2)（输入 38）
  - `M` = B2 + 短/中/长 EMA(18) + 波动(6)（输入 48）
  - `FM` = F + M（输入 62）
  - `FMD` = FM + 双侧 Page-Hinkley/CUSUM 漂移检测（64 样本参考窗、lambda=6.0、delta=0.5、冷却 64、遗忘收缩 0.5、单轨迹最多 8 次有界遗忘）
- 生成器 v1.4：对全部任务族使用独立固定 pilot 流（96×128）执行一致参数平衡检查，拒绝支配率 > 0.70 或随机-oracle 差距 < 0.105，最多 64 次确定性尝试并记录拒绝次数；正式 split 不择优重抽。
- 反馈规则：决策时快照；按实际到达顺序处理；重复反馈跳过；丢弃反馈不投递；缺失奖励不更新；合法零奖励更新一次。
- 环境外生随机流（split/family/block/trajectory）与策略探索随机流（model_seed）分离；同种子跨策略共享探索随机流。
- 每条轨迹开始时清空轨迹级时序状态（EMA/变化率/新鲜度/PH/去重环），已学参数在轨迹间保留以维持在线学习预算。

## 复现

```bash
export PATH="$HOME/.cargo/bin:$HOME/bin:$PATH"
export CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. 测试与构建
cargo test --locked --offline -p rill-intelligence -j 1
cargo test --offline --manifest-path tools/rillml-intelligence-suite/Cargo.toml -j 1
python3 -m unittest discover -s research/1.11-intelligence/tools -p 'test_*.py' -v
cargo build --release --offline --manifest-path tools/rillml-intelligence-suite/Cargo.toml -j 1

# 2. 预冻结数据质量与参数平衡（不查看候选收益）
python3 research/1.11-intelligence/tools/research_cli.py quality --out-dir /workspace/rillml-1.11-runs
python3 research/1.11-intelligence/tools/research_cli.py pilot --out-dir /workspace/rillml-1.11-runs

# 3. Probe / Smoke
python3 research/1.11-intelligence/tools/research_cli.py probe --out-dir /workspace/rillml-1.11-runs
python3 research/1.11-intelligence/tools/research_cli.py smoke --out-dir /workspace/rillml-1.11-runs

# 4. 正式 dev11 筛选（中断后可重复执行 resume）
python3 research/1.11-intelligence/tools/research_cli.py screen --out-dir /workspace/rillml-1.11-runs --budget 1584000 --research-budget 576000
python3 research/1.11-intelligence/tools/research_cli.py resume --out-dir /workspace/rillml-1.11-runs --budget 1584000 --research-budget 576000

# 5. 汇总报告
python3 research/1.11-intelligence/tools/research_cli.py report --out-dir /workspace/rillml-1.11-runs
```

说明：基线 `tools/rillml-intelligence-suite/Cargo.lock` 记录的 `rill-intelligence` 版本为 `0.1.0`，与 workspace `1.10.0` 不一致，`cargo ... --locked` 会真实报错；本轮未提交任何 lock 文件修改，实际构建使用 `--offline`（Cargo 仅临时更新路径包版本，结束前已还原）。

## 单元身份与断点恢复

- 每个单元的身份由代码哈希、协议 SHA-256、数据版本、候选、种子、预算、split、任务族、超参数确定；`spec.json` 记录完整命令与哈希。
- 单元完成后原子写入 `DONE.json`（含 spec 哈希与 report 哈希）；`resume`/`screen` 会校验哈希，完整则跳过，缺失/中断/哈希不符则重跑，避免重复计数。
- `smoke` 实测：同配置重复运行 trace 逐位一致（忽略计时）；中断后无 DONE，`resume` 重跑并与全新运行 trace 一致；再次调用返回 `skipped_complete`。

## 测试覆盖

- Rust（suite）：未来值扰动不改变过去决策；缺失/零奖励；延迟与重复反馈；跨轨迹重置；固定状态内存上限；PH 漂移与稳定对照；生成器拒绝上限与确定性；B2R/B2 逐位一致；WideMlp 与 1.10 TinyMLP 逐位一致。
- Rust（rill-intelligence）：原有 61 项测试。
- Python：单元身份、DONE 校验与篡改重跑、中断恢复、resume 跳过且不重复计数、tiny screen→report 全链路、旧命令兼容与 `--help`、生成器拒绝上限报告。
