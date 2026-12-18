# RillML 1.10 / v1.7.1 收官交付独立复核

- 复核对象：`hello-yunshu/rill-ml`，PR #64，分支 `integration/1.10-intelligence`，HEAD `b3f46b84455b416a7e155282a4f240e11cb40089`
- 复核时间：2026-12-18（Asia/Shanghai）
- 复核方式：只读。GitHub API 查 PR/分支/tag/release/CI；本地在 `/tmp/rillml-review` 以 detached worktree 检出 `b3f46b8` 跑测；未修改代码、未 push、未在 PR 留言
- 本地环境：Debian 13 x86_64，Rust 1.96.0，Python 3.13.5

## 一、结论总表

| 项 | 结论 | 摘要 |
| --- | --- | --- |
| 1. PR/分支/HEAD/tag/release/CI | **通过（CI 计数口径有偏差）** | PR 打开且未合并（draft）、分支存在、HEAD 与声明一致、无 1.10/v1.7.1 tag 或 release；CI 结论 success。但“44 项必需检查”是 commit 级而非 run 50251114022 级，且 21 项 skipped 中有 1 项不是发布专用 |
| 2. 5% 门槛、D07/D09 阈值与抽样规则、DEV3 数值自洽 | **不通过** | 5% 门槛与 D07/D09 阈值未放松；但 D07/D09 的生成器抽样规则实际有改动；`DEV3.json`/`REPORT-dev3.md` 中不存在 +4.75% 与 +2.09%，报告写的是 +3.33%/+0.53%，且 32 KiB 容量行是 +0.04%/-0.09% |
| 3. 稳定基础版独立验收（六项） | **通过（完整脚本有未验证项）** | 默认拒绝启动、坏模型 fail-closed、v2 迁移、重启保持、坏状态回滚、仓库不携带实验模型均通过；`base_acceptance.py` 因缺少私有 `research-artifacts/.../preflight-export.json` 整体为 FAIL，preflight 无法独立验证 |
| 4. 私有真实数据/派生参数 | **通过（有披露提示）** | 未发现原始 Mira/OpenWrt 数据、`research-artifacts` 或拟合参数入库；`CHANGELOG` 含 Mira 聚合 MAE 数值，属于私有数据派生摘要，不是原始数据/参数 |
| 5. `portable_lock.py` 锁行为测试 | **通过（Linux）/ Windows 无法验证** | Linux 4/4 通过；Windows `msvcrt` 分支本地无法实跑，仅见 CI Windows check 成功记录，未独立复现 |

## 二、逐项证据

### 1. PR、分支、HEAD、tag/release 与 CI

命令与输出摘要：

```bash
gh pr view 64 --repo hello-yunshu/rill-ml \
  --json state,isDraft,mergedAt,headRefOid,baseRefName,mergeable,mergeStateStatus
# {"state":"OPEN","isDraft":true,"mergedAt":null,
#  "headRefOid":"b3f46b84455b416a7e155282a4f240e11cb40089",
#  "baseRefName":"main","mergeable":"MERGEABLE","mergeStateStatus":"CLEAN"}

gh api repos/hello-yunshu/rill-ml/branches/integration%2F1.10-intelligence \
  --jq '{name:.name,sha:.commit.sha,protected:.protected}'
# {"name":"integration/1.10-intelligence",
#  "sha":"b3f46b84455b416a7e155282a4f240e11cb40089","protected":false}

git tag --points-at b3f46b8        # 空
gh release list --repo hello-yunshu/rill-ml --limit 5
# Rill ML 1.9.0  Latest  v1.9.0  2026-12-16T14:59:03Z
# 之后无 1.10/v1.7.1 tag 或 release；draft release 数为 0
```

CI：

```bash
gh run view 50251114022 --repo hello-yunshu/rill-ml \
  --json conclusion,headSha,headBranch,workflowName,status
# {"conclusion":"success","headSha":"b3f46b84455b416a7e155282a4f240e11cb40089",
#  "headBranch":"integration/1.10-intelligence","workflowName":"CI / Release","status":"completed"}

gh api 'repos/hello-yunshu/rill-ml/actions/runs/50251114022/jobs?per_page=100' --paginate
# 41 个 job：21 success + 20 skipped

gh api 'repos/hello-yunshu/rill-ml/commits/b3f46b8.../check-runs?per_page=100&filter=all' --paginate
# 65 个 check run：44 success + 21 skipped
```

结论：

- PR #64 为 **OPEN、draft、mergedAt=null**，未合并；分支存在，HEAD 与声明一致；`b3f46b8` 没有 tag；没有 1.10/v1.7.1 release。以上均与声明一致。
- CI 结论 **success** 与声明一致；PR 的 `statusCheckRollup` 也是 44 success / 21 skipped，无失败或 pending。
- **口径偏差 D1**：声明说“CI run 50251114022 的 44 项必需检查全部通过、21 项发布专用检查 skipped”。实际 run 50251114022 自身只有 **21 success / 20 skipped**；44/21 是把 6 个 workflow（CI、Docs、Fuzz、Linux musl Stable、Security audit、Cross-platform verification）的 commit 级 check run 合并后的数字。
- **口径偏差 D2**：21 项 skipped 中，`scheduled extended fuzz` 只在 `schedule`/`workflow_dispatch` 运行（`.github/workflows/fuzz.yml`），不是发布专用检查。按 run 50251114022 计，发布相关 skipped 是 20 项；按 commit 级计，是 20 项发布相关 + 1 项定时 fuzz。
- “必需检查”的具体名单无法独立读取：`GET /branches/main/protection` 返回 403（token 权限不足），`rulesets` 不可读；`integration/1.10-intelligence` 本身 `protected=false`。可确认的是所有非 skipped check 均为 success，且 GitHub 判定 `MERGEABLE/CLEAN`。

### 2. 5% 门槛、D07/D09 阈值与抽样规则、DEV3 数值

#### 2.1 5% 晋升门槛未放松：通过

```bash
grep -n 'min_normalized_utility_gain\|max_single_action_dominance\|min_random_oracle_gap\|min_information_gain' \
  research/1.10-intelligence/protocol/protocol.json \
  research/1.10-intelligence/protocol/protocol-dev-v17.json
# protocol.json:            0.05 / 0.8 / 0.1 / 0.05
# protocol-dev-v17.json:    0.05 / 0.8 / 0.1 / 0.05

# protocol-dev-v16.json 与 protocol-dev-v17.json 的 thresholds 对象逐字段相同
# check_evidence.py:98  MIN_GAIN = 0.05
```

`DEV3.json` 的 selection 也实际按 5% 拒绝：`tiny_mlp_residual` +3.33%、`mlp_capacity_small` +3.37%、`mlp_capacity_large` +3.29% 均因 “relative gain below 5%” 未入选，`selected=null`。5% 门槛没有被放松。

#### 2.2 D07/D09 阈值未变，但抽样规则实际有改动：阈值通过，抽样规则不通过

- 阈值未变：D07 单动作支配 `<=0.8`、D09 随机/oracle 差距 `>=0.1`、context/history 信息增益 `>=0.05`，在 `protocol.json` 与 `protocol-dev-v17.json` 中相同；`quality.rs` 仍从 protocol 读取这些阈值。
- D07 证据：`evidence/D07.json` 的 `dominant_action_share_train=0.601345`、`random_oracle_gap_train=0.217269`，PASS。
- D09 证据：`evidence/D09.json` 的 `context_gain_train=0.143562`、`random_oracle_gap_train=0.112493`，PASS。
- **但抽样规则已改**：
  - `tools/rillml-intelligence-suite/src/env.rs` 的 `select_params` 对 D07 增加拒绝采样：pilot dominance `>0.70` 时重抽，最多 64 次（代码注释明确写 “Thresholds are never changed”）。
  - `env.rs` 的 D09 机制把上下文符号项放大（`5.0*(c[0]-0.5)+4.2*sign*(c[1]-0.5)`），以让 `random_oracle_gap` 达到 0.1。
  - `protocol-dev-v17.json` 的 `dataset.generator_fix` 也明确登记：“D07 参数抽样拒绝单动作支配 >0.70 的退化抽样；D09 放大上下文符号项；阈值、种子与选择规则未改”。
- 因此：
  - “阈值未改”“种子未改”“候选选择规则未改”成立；
  - “D07/D09 抽样规则未被改动”**不成立**。改动是登记过的，不是隐藏改动，但用户要求的“抽样规则未改”这一条无法判定为通过。
- 另有两处叙述数字无法从已提交证据复现：README 写 “dev3 gap 0.1276 / dev3 dominance 0.3201”，但 `D09.json` 的 gap 是 0.112493、`D07.json` 的 dominance 是 0.601345；0.1276/0.3201 在证据目录中没有出现。它们可能是 pilot 流上的统计量，但文档没有标注口径。

#### 2.3 DEV3.json 与 REPORT-dev3.md 的数值自洽：不通过

`DEV3.json` 实际值（脚本摘要）：

```text
selection.selected = None
rejected strong_simple        delta=-3.581844%  ci_low=-4.147490%  wins=0/5
rejected discounted_linucb    delta= 0.000000%  ci_low= 0.000000%  wins=0/5
rejected tiny_mlp_residual    delta=+3.326899%  ci_low=+0.529652%  wins=5/5
rejected mlp_capacity_small   delta=+3.371817%  ci_low=+0.549436%  wins=5/5
rejected mlp_capacity_large   delta=+3.288822%  ci_low=+0.512535%  wins=5/5

capacity discounted_linucb    export=None   delta=-3.219780%  ci_low=-6.146825%  wins=0/5
capacity strong_simple        export=None   delta=-6.686297%  ci_low=-9.066993%  wins=0/5
capacity mlp_capacity_small   export=24204  delta=+0.043472%  ci_low=-0.094999%  wins=3/5
capacity mlp_capacity_large   export=45517  delta=-0.036851%  ci_low=-0.115414%  wins=2/5

conformance model_bytes = [24204, 24144, 24205, 24205, 24183]，范围 24144–24205
DEV3.json 中 "4.75" 出现次数：0；"2.09" 出现次数：0
```

`REPORT-dev3.md` 对应内容：

- 第 71 行：`入选：None`
- 第 74 行：`tiny_mlp_residual` 相对增益 **+3.33%**，胜出 5/5，95% 下界 **+0.53%**
- 第 75 行：`mlp_capacity_small` **+3.37%**，95% 下界 **+0.55%**
- 第 84–85 行：32 KiB `mlp_capacity_small` 导出 24204，相对增益 **+0.04%**，3/5，95% 下界 **-0.09%**；64 KiB `mlp_capacity_large` 导出 45517，相对增益 **-0.04%**，2/5，95% 下界 **-0.12%**

交付声明（`research/1.10-intelligence/README.md` 第 19–21 行、`CHANGELOG.md` 第 33–39 行、commit 9b0b42b message）写的是：

- 32 KiB 残差（`mlp_capacity_small`，24,144–24,205 B）**+4.75%**（5/5，95% 下界 **+2.09%**）
- 64 KiB `mlp_capacity_large`（45,517 B）**+3.29%**（screening）

结论：

- **导出字节数自洽**：24,144–24,205 B 来自 5 个 conformance seed 的 `model_bytes`；45,517 B 来自 `DEV3.json` 的 capacity 行，均可在证据中找到。
- **+4.75% / +2.09% 不在 `DEV3.json`，也不在 `REPORT-dev3.md`**。报告给出的最佳筛选值是 +3.33%（tiny_mlp_residual）和 +3.37%（mlp_capacity_small）；32 KiB 容量行是 +0.04%。因此“DEV3.json 与 REPORT-dev3.md 数值自洽（最优 +4.75%、95% 下界 +2.09%）”**不成立**。
- 若 +4.75% 来自 6.336M 全预算确认：`DEV3.json` 的 ledger 确有 40 条记录（25 条 screening + 15 条 `dev3-full`：`mlp_capacity_small`、`discounted_linucb`、`strong_simple` 各 5 种子），但 top-level `experiments` 只有 25 条 screening，`dev3-full` 只有账本条目、没有指标；全预算分析产物未入库。也就是说，该数字**可能存在于私有 `research-artifacts`，但已提交证据无法复现**。
- **口径混用**：32 KiB 的 +4.75% 看起来是全预算/神经域数字，64 KiB 的 +3.29% 明确写的是 screening；报告里同为 screening 的可比数字是 32 KiB +3.37% 对 64 KiB +3.29%。用 +4.75% 与 +3.29% 对比会夸大 32 KiB 的优势，且没有标注预算/指标口径。
- **报告生成标签残留**：`REPORT-dev3.md` 第 78 行容量表标题仍写 “dev2，5 种子”，第 111 行边界仍写 “开发轮只用 dev2 / dev2-validation 两个新 split”，但本文件是 dev3 报告。`build_evidence.py:1342` 也仍是硬编码 “dev2”。这属于文档/生成器的一致性问题。

### 3. 稳定基础版独立验收

本地构建与测试：

```bash
cargo test -p rill-runtime --test intelligence_runtime
# running 10 tests ... test result: ok. 10 passed; 0 failed

./target/debug/rill-intelligence-runtime \
  --model does-not-exist.export.json --model-sha256 000...000 --state-dir /tmp/nonexistent-state
# error: intelligence runtime requires --enabled (explicit opt-in)
# exit=2

find models -type f
# models/example-default/PROVENANCE.md
# models/example-default/model.json
# models/example-default/manifest.json
# 没有 export/intelligence 实验模型
```

`base_acceptance.py`（使用本地构建产物、故意不提供私有 artifacts）：

```text
status FAIL
default_off                          True   exit=2  error: intelligence runtime requires --enabled
bad_model_digest_fails_closed        True   exit=0
legacy_state_migrates                True   exit=0
restart_preserves_learning           True   exit=0
corrupt_state_keeps_previous_good    True   exit=0
preflight                            False  missing /tmp/no-such-artifacts/dev-v17/preflight-export.json
no_experimental_model_shipped        True   files=[models/example-default/manifest.json, model.json]
```

结论：

- 用户列出的六项全部通过：默认拒绝启动、坏模型 fail-closed、v2 状态迁移、重启保持、坏状态回滚、仓库不携带实验模型。
- **完整脚本不是 PASS**：第 7 项 preflight 需要 `research-artifacts/1.10-intelligence/dev-v17/preflight-export.json`，该目录被 `.gitignore` 排除，仓库内不存在。`check_evidence.py --mode base` 对已提交的 `evidence/base/manifest.json` 也会报 `base: artifact digest mismatch for preflight`。因此已提交 `BASE.json` 的 PASS（含 preflight 的 lifecycle/isolation/feedback_attacks/resources）无法在仓库内独立复现，只能标注为“未验证”。
- **v2 迁移的局限**：`legacy_state_migrates_to_the_current_schema` 使用测试内自定义的 `LegacyMigrator`，只证明引擎的迁移钩子可用；生产 `rill-intelligence-runtime` 启动时直接反序列化当前 `StatefulRuntimeSnapshotV3`，对旧格式读取失败会走 `.ok()` 忽略并重新开始，没有接入生产 migrator。如果“v2 状态迁移”要求产品路径迁移，该点只完成了测试路径，产品路径仍未闭环。

### 4. 仓库/提交中的私有真实数据与派生参数

命令与结果：

```bash
git ls-files | grep -c 'research-artifacts'        # 0
git ls-files research/1.10-intelligence/realdata
# README.md / mira_predict.py / openwrt_replay.py / test_mira.py / test_openwrt.py

find . -path ./target -prune -o -path ./.git -prune -o -type f \
  \( -name 'mira*.jsonl' -o -name 'openwrt*.jsonl' -o -name '*private*' \
     -o -name '*.sqlite' -o -name '*.db' \) -print
# 无输出

grep -rIn -E 'BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}' .
# 无输出

python3 -m unittest discover -s research/1.10-intelligence/realdata -p 'test_*.py'
# Ran 30 tests ... OK
```

- 未发现 Mira/OpenWrt 原始数据、真实设备标识、`research-artifacts` 或模型导出文件入库；`realdata` 目录只有通用代码、README 和合成单测。
- `data/fixtures/smoke/` 是 11 个 family 的最小合成夹具（generator v1.2，seed 固定），不是真实数据。
- **需要知悉**：`CHANGELOG.md` 第 55–57 行写入了私有 Mira 运行的聚合 MAE（0.996941 vs 1.284810、0.635402 vs 0.550000）。这不是原始数据或拟合参数，但属于私有数据派生摘要；若团队口径是“任何 Mira 派生值都不入库”，应移到仓库外。
- 轻微不一致：`protocol-dev-v17.json` 的 `capacity_tiers` 预登记 `exported_bytes` 为 24,123 / 45,511，而 `DEV3.json` 实测为 24,204 / 45,517。前者应明确标为 pre-registration estimate，避免被读成 dev3 实测值。

### 5. portable_lock.py 锁行为测试

```bash
python3 -m unittest discover -s research/1.10-intelligence/tools -p 'test_portable_lock.py' -v
# test_concurrent_duplicate_ledger_success_is_refused ... ok
# test_exclusive_lock_serialises_two_processes ... ok
# test_killed_holder_releases_the_lock ... ok
# test_retry_until_release_and_timeout_while_held ... ok
# Ran 4 tests in 1.503s  OK

python3 -m unittest discover -s research/1.10-intelligence/tools -p 'test_*.py'
# Ran 78 tests ... OK
```

- Linux `fcntl.flock` 分支 4/4 通过；并发串行化、超时、被 kill 的持有者释放锁、并发重复 ledger success 拒绝均验证。
- **Windows `msvcrt` 分支本地无法实跑**（当前环境为 Linux，无法加载 `msvcrt`）。CI 的 `intelligence evidence checker (windows-latest)` 为 success，但那是 CI 记录，不是本次独立复现；按用户要求标注为 **未验证**。

## 三、声明与实际不符清单

| 编号 | 声明 | 实际 | 影响 |
| --- | --- | --- | --- |
| D1 | CI run 50251114022 有 44 项必需检查全部通过 | 该 run 自身是 21 success / 20 skipped；44 success 是 commit 级 6 个 workflow 合并后的 check run 数 | 计数口径错误，易被读成单 run 有 44 项检查 |
| D2 | 21 项发布专用检查 skipped | commit 级 21 项 skipped 中有 1 项 `scheduled extended fuzz`（仅定时/手动触发），不是发布专用；run 级发布相关 skipped 是 20 项 | “发布专用”数量多算 1 项 |
| D3 | 32 KiB 残差 +4.75%（5/5，95% 下界 +2.09%） | `DEV3.json`/`REPORT-dev3.md` 无此数字；报告写 +3.33%/+0.53%，32 KiB 容量行 +0.04%/-0.09%；全预算分析未入库 | **核心交付数字无法从已提交证据复现** |
| D4 | 64 KiB +3.29% 与 32 KiB +4.75% 对比 | 64 KiB 明确是 screening；32 KiB +4.75% 未标预算，报告同口径 screening 为 +3.37%；预算/指标口径混用 | 对比不公平，易高估 32 KiB |
| D5 | “阈值、种子与选择规则未改”可被读成抽样未改 | D07 参数抽样增加 >0.70 拒绝、D09 上下文符号项放大；protocol-dev-v17 已登记 | 阈值/种子/选择规则确实未改，但“抽样规则未改”不成立 |
| D6 | 已提交 `evidence/base/BASE.json` 为 PASS，含 preflight | preflight 产物在 `research-artifacts`（gitignore，仓库不存在）；`check_evidence.py --mode base` 报 digest mismatch | 基础版验收的 preflight 项无法独立验证 |
| D7 | `REPORT-dev3.md` 是 dev3 报告 | 第 78 行容量表标题、第 111 行边界仍写 dev2；`build_evidence.py:1342` 硬编码 dev2 | 报告标签残留，数值口径易混淆 |
| D8 | README 的 dev3 gap 0.1276 / dominance 0.3201 | `D07.json` dominance=0.601345，`D09.json` gap=0.112493；0.1276/0.3201 未在证据中出现 | 叙述数字无已提交证据支撑，可能是 pilot 指标但未标注 |

## 四、未验证/受限项

1. **必需检查名单**：GitHub branch protection/rulesets API 403；`integration/1.10-intelligence` 未受保护。只能确认所有非 skipped check 为 success、PR `MERGEABLE/CLEAN`，不能独立列出“必需检查”集合。
2. **Windows `msvcrt` 锁分支**：本地 Linux 无法实跑；仅见 CI Windows check 成功记录。
3. **preflight/lifecycle/isolation/feedback_attacks/resources**：缺少 `research-artifacts/1.10-intelligence/dev-v17/preflight-export.json`，无法复算 digest 与内容。
4. **+4.75%/+2.09% 的全预算分析**：缺少 `analysis-dev3-neural.json`/全预算分析产物；只能确认 ledger 有 15 条 `dev3-full` 记录，无法复算指标。
5. **正式 Holdout / REAL_CONFIRM**：`INDEPENDENT.json`、`REAL_CONFIRM.json` 均为 BLOCKED，`holdout_contacted=false`；这是符合声明的未发布状态，不是本次缺陷。

## 五、结论与建议

**总体结论：不完全通过。** 1.10 不晋升神经能力、稳定基础版作为候选的结论有 5% 门槛和多项独立测试支撑；PR/分支/HEAD/tag/release 状态与声明一致；基础版六项验收可实际跑通；锁测试在 Linux 通过。但交付声明的两个关键数字口径与已提交证据不一致：

- CI 的 “44 项必需检查” 是 commit 级而非 run 50251114022 级，且 “21 项发布专用” 多算了 1 项定时 fuzz；
- **+4.75% / +2.09% 不在 `DEV3.json` / `REPORT-dev3.md`**，报告写的是 +3.33%/+0.53% 和 +0.04%/-0.09%；若来自全预算确认，应补齐全预算分析产物并明确预算/指标口径。

建议开发方在合并前做最小修正（不需要改代码逻辑）：

1. 把 CI 声明改为 “commit b3f46b8 的 44 项非 skipped check 全部 success；CI run 50251114022 为 21 success/20 skipped”，并把 `scheduled extended fuzz` 单列。
2. 在 `DEV3.json`/`REPORT-dev3.md` 中补上 +4.75%/+2.09% 对应的全预算分析（或把 README/CHANGELOG/commit message 改为报告中的 +3.33%/+0.53%），并明确 32 KiB 与 64 KiB 的预算/指标口径一致后再对比。
3. 明确写出 D07/D09 抽样规则已由 generator v1.3 改动（阈值未改），避免 “抽样未改” 的误读。
4. 修正 `REPORT-dev3.md` 的 dev2 残留标签，并在 `protocol-dev-v17` 中把 24,123/45,511 标为预登记估计值。
5. 若要声称基础版验收 PASS，需把 preflight 产物纳入证据（或把 BASE 的 preflight 标为未验证并从 PASS 条件中分离）；否则保留 “六项通过、preflight 未验证” 的表述。
