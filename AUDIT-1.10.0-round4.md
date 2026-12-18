# RillML 1.10.0 第四轮全量发布审计报告

- 审计对象：`hello-yunshu/rill-ml` PR #64，分支 `integration/1.10-intelligence`，HEAD `32d373c`
- 审计基线：`main` `14fabff`（PR 的 merge-base 与 base 分支最新提交一致）
- 审计日期：2026-12-18
- 审计方式：只读；临时 worktree 位于 `/tmp/audit-rillml`（LF）与 `/tmp/audit-crlf`（CRLF），未修改仓库、未 push、未在 PR 留言
- 结论：**不具备正式发布 1.10.0 的条件**。阻断 1（Windows 证据）已真实修复；但存在一个新的发布阻断项：`rill-runtime` 依赖了未发布的 `rill-intelligence 0.1.0`，受保护的 PREPARE/PUBLISH 打包与发布必失败。PR 仍为 draft，且 Release 阶段门禁在本次 PR run 中全部 skipped，尚未被实际执行。

---

## 一、阻断项

### B1（技术阻断，必须修复）：`rill-runtime` 依赖未发布 crate，1.10.0 无法打包/发布

**事实链**

1. `crates/rill-runtime/Cargo.toml` 新增依赖：

   ```toml
   rill-intelligence = { workspace = true }
   ```

   根 `Cargo.toml` 中该依赖为 `{ version = "0.1.0", path = "crates/rill-intelligence" }`。

2. `crates/rill-intelligence/Cargo.toml` 声明 `publish = false`；`release-plan.toml` 的 Stable 列表只有 4 个 crate；`release-scope.json` 的 `.crate` 资产也只有这 4 个；crates.io 上不存在 `rill-intelligence`（`https://crates.io/api/v1/crates/rill-intelligence` 返回 404，`rill-runtime` 最新仍是 1.9.0）。

3. 用发布 workflow 完全相同的 Stable-crate patch 参数，在干净 worktree 复现：

   ```bash
   cargo package --locked --all-features -p rill-runtime --no-verify --allow-dirty \
     --config 'patch.crates-io.rill-handler-api.path="/tmp/audit-rillml/crates/rill-handler-api"' \
     --config 'patch.crates-io.rill-runtime-protocol.path="/tmp/audit-rillml/crates/rill-runtime-protocol"' \
     --config 'patch.crates-io.rill-ml.path="/tmp/audit-rillml"' \
     --config 'patch.crates-io.rill-runtime.path="/tmp/audit-rillml/crates/rill-runtime"'
   ```

   实际输出（exit 101）：

   ```text
   error: failed to prepare local package for uploading
   Caused by:
     no matching package named `rill-intelligence` found
     location searched: crates.io index
     required by package `rill-runtime v1.10.0 (/tmp/audit-rillml/crates/rill-runtime)`
   ```

   同一命令加上 `--config 'patch.crates-io.rill-intelligence.path="/tmp/audit-rillml/crates/rill-intelligence"'` 后，打包成功（`Packaged 30 files, 590.6KiB`），说明缺失依赖就是唯一原因。

4. `cargo publish --locked --all-features --no-verify --dry-run -p rill-runtime`（同样的 4 个 patch）也以同一错误失败（exit 101）。发布循环虽然对 `failed to select a version|no matching package named` 重试 10 次，但 `rill-intelligence` 永远不会被发布，重试无意义，最终 `exit 1`。

5. 即使人为绕过打包，生成的 `rill-runtime-1.10.0.crate` 内 `Cargo.toml` 仍是：

   ```toml
   [dependencies.rill-intelligence]
   version = "0.1.0"
   ```

   crates.io 上不存在该包，因此**已发布的 `rill-runtime` 1.10.0 对下游也不可构建**。

**影响**

- `.github/workflows/pipeline.yml` 的 `package-check`（PREPARE 的第一个消费型门禁，`build-runtime` 的 `needs`）会直接失败，整个 PREPARE 树不会进入构建/签名阶段。
- `publish-approved` 的 crate 发布循环会在 `rill-runtime` 上失败。
- 因此 1.10.0 无法通过受保护的 PREPARE/PUBLISH 路径正式发布。

**最小修复清单**

任选其一，推荐方案 A：

- **方案 A（推荐）：把 `rill-intelligence` 变成已发布的 Preview crate。**
  1. 移除 `crates/rill-intelligence/Cargo.toml` 的 `publish = false`；
  2. 在 `release-plan.toml` 增加该 crate 的发布条目（建议独立 Preview 版本组，保持 0.1.0，不纳入 Stable 1.x 兼容承诺）；
  3. 在 `scripts/release_scope.py` / `release-scope.json` 增加 `crates/rill-intelligence-0.1.0.crate`，并调整 `excluded` 中“rill-intelligence ...”的表述；
  4. 在 `package-check` 与 `publish-approved` 的 patch 列表和发布顺序中，把 `rill-intelligence` 放在 `rill-runtime` 之前；
  5. 同步更新 `CHANGELOG`、`README`、`STABILITY.md` 的发布范围说明。
- **方案 B：把 `rill-intelligence` 的代码并入 `rill-runtime`（或私有模块），移除公开 crate 依赖。** 需要同时调整研究 suite 的依赖方式。

**修复后的必做复验**

- 用发布 workflow 的完全相同参数重新执行 `cargo package --locked --all-features -p rill-runtime`（需要带 `--verify` 的完整构建）；
- 重新生成 `research/1.10-intelligence/evidence/base/BASE.json`：`BASE_CODE_PATHS` 包含 `crates`，修改 `crates/rill-intelligence/Cargo.toml` 会改变 `code_tree_sha256`，旧 base 记录会立即变成 stale；
- 重新执行 `check_evidence.py ... --mode base --expect-source-sha HEAD` 与三平台 evidence checker；
- 若新增发布 crate，运行 `scripts/tests/test_release_scope.py`、`test_release_lock.py`、`test_release_admission.py`，并重新生成 `release-scope.json`。

### B2（流程阻断，合并前必须解除）：PR 仍为 Draft 且未合并

- `gh pr view 64` 显示 `isDraft: true`、`state: OPEN`、`mergeStateStatus: CLEAN`。
- 正式发布要求代码先进入 `main`；当前 PR 不满足“已合并”的发布前提。
- 这是流程状态，不是代码缺陷；与 B1 独立。B1 未修复前合并还会让 Auto Release 触发一个注定在 `package-check` 失败的 PREPARE。

### B3（范围型阻断，取决于“1.10.0”定义）：研究证据记录仍为 `BLOCKED_NOT_RELEASED`

- `research/1.10-intelligence/README.md` 明确写 `BLOCKED_NOT_RELEASED`。
- 顶层 manifest 中：
  - `L2` = `FAIL`（神经域相对增益未达预注册 5% 门槛；证据中 `promotion_gate_passed=false`）；
  - `S5`、`INDEPENDENT`、`REAL_CONFIRM` = `BLOCKED`；
  - `S6`、`PREPARE`、`PUBLISH`、`PUBLIC`、`CLOSURE` = `BLOCKED`。
- **按当前 `release-scope.json` 的定义**，1.10.0 是“stable base edition”，`excluded` 明确排除 `rill-intelligence`、神经权重和训练声明；README 也写明“发行判断以 base 门禁与发布门禁为准，研究门禁只用于记录实验结论”。在这个定义下，B3 不是发布阻断。
- **如果“正式发 1.10.0”被理解为发布/晋升 intelligence 神经能力，则 B3 是硬阻断**：L2 未过、独立 Holdout 未开启、真实下游未确认、发布/审计闭环未完成。发布说明不得把实验数值写成产品收益。

---

## 二、非阻断项

| 编号 | 事项 | 复核结果 | 建议 |
| --- | --- | --- | --- |
| N1 | 修复方称 `api-baseline/rill-runtime.txt` “只加 `MAX_MODEL_BYTES` 一行，其余未变” | **只在最后一个 baseline 刷新提交 `c91016a` 成立**（`1 added / 0 removed`）。整个 PR 相对 main 是 `36 added / 2 removed`，包含 `IntelligenceHandler`、`INTELLIGENCE_*` 常量等公开 API；`rill-runtime-protocol.txt` 为 `22 added / 1 removed`（v3 Feedback 预览字段）。CI `public API baseline` 真实 success，日志显示 4 个 Stable crate 均 matches baseline。 | 发布说明/审计记录不要用“只有一行”描述整个 PR；明确列出新增公开 API。 |
| N2 | v3 `Feedback.reward` 从 `f64` 改为 `Option<f64>`，semver-checks 仍报 “no semver update required” | 复现确认：`cargo-semver-checks 0.49.0` 没有 `enum_struct_variant_field_type_changed` 这类 lint（只有 field added/missing），因此这类字段类型变更不会被该版本门禁捕捉。`STABILITY.md` 明确 IPC V3 是 opt-in Preview，不改变冻结的 v1/v2，因此按项目政策可接受；但这是门禁盲区。 | 在 `STABILITY.md`/Cargo.toml 注释中显式记录 v3 字段类型可变；或升级/补充 lint。不要把它当作“无 API 变化”的证据。 |
| N3 | `CHANGELOG` 的 CI 口径引用旧 run | 引用的是 `run 50251114022`（21 success / 20 skipped，check 级 44 success / 21 skipped），与当前 HEAD 的 `run 50294539681` 数字相同，但不是同一次 run；最终 docs 提交后未更新。术语“44 required check runs”容易被读成“44 个必需检查全部通过”，实际是 65 个 check 中 44 个 success、21 个 skipped。 | 发布前改为引用最终 run，并写明“44 success / 21 skipped，skipped 不计为通过”。 |
| N4 | `intelligence-evidence` CI 只检查 `evidence/base` | 三个平台都真实执行了 110 个 Python 单测、5 个跨进程锁测试、probe 10 项和 base 记录校验；但 dev2/dev3 记录没有进 CI。本次审计在本地 CRLF worktree 独立验证了 dev2/dev3 VALID。 | 若 dev2/dev3 属于发布证据，加入 CI；否则在文档中明确它们只是研究记录。 |
| N5 | residual conformance replay 只在 ubuntu 执行 | workflow 中 `if: matrix.os == 'ubuntu-latest'`；windows-latest、windows-11-arm、macos-latest 对应步骤为 skipped，skipped 不计为通过。测试本身是平台中立的，跨平台未执行。 | 至少在 windows-latest 与 macos-latest 也执行；若确实只支持 Linux，写明理由。 |
| N6 | `run_formal.sh` 仍使用原始字节 SHA-256 | 该脚本第 428/458 行用 `hashlib.sha256(open(path, "rb").read())` 记录 log/manifest 摘要，而 evidence 检查器用 `content_digest` 做 LF 规范化；若研究产物在 Windows 上重新生成，可能出现摘要不一致。 | 研究产物统一为 Linux 生成，或把 `run_formal.sh` 的摘要也迁到 `content_digest`。 |
| N7 | `stable-package.json` 的 `runtime_binary` | 记录为 `present=false`、`sha256=null`、仅保留 `build_sha256`；`check_base_package` 接受这种形态。base 门禁证明的是“数据文件不含实验权重”，不绑定最终发布二进制。 | 在发布说明中明确：运行时分发二进制由 Release 的构建/签名/后验门禁负责，不由 base 记录证明。 |
| N8 | L2 的 provenance 工具链未记录 | `L2.json` 的 `provenance.toolchain` 为 `"unrecorded: rustc/cargo not on PATH"`；检查器只要求字符串非空。研究证据可追溯性偏弱。 | 研究归档时记录 rustc/cargo 版本；不影响 base 发布。 |
| N9 | `release-plan.toml` 顶部注释仍是 “RillML 1.5 release plan.” | 版本已改为 1.10.0，注释陈旧。 | 顺手修正。 |
| N10 | `README` 记录 `rill-intelligence-runtime`，但 `release-scope.json` 将其排除在 GitHub 资产之外 | 用户可从源码/crates.io 获得该实验二进制（前提是 B1 修复后 `rill-intelligence` 可解析），但 GitHub Release 资产不包含它。 | 在 README 明确“实验运行时不在正式 GitHub 资产中，需从源码构建或通过 crate 安装”。 |
| N11 | `research/1.10-intelligence/README.md` 的 `BLOCKED_NOT_RELEASED` 与 `CHANGELOG` 的 `[1.10.0] - 2026-12-18` 并存 | 两者分别描述“intelligence 研究记录”和“stable base 发行”，但容易被误读为同一件事。 | 在 CHANGELOG 1.10.0 顶部加一句“本版本为 stable base；intelligence 研究记录仍为 BLOCKED_NOT_RELEASED”。 |
| N12 | base 记录中的 `default_off.command` 含生成机绝对路径 `/workspace/rill-ml-nsdjxtmt/...` | 检查器只校验字段结构，不重跑该命令；记录本身不是“路径可直接复现”的。 | 不是私有数据泄漏，但建议记录相对路径或命令模板。 |

---

## 三、无法验证项

以下项本次无法在本地闭环，均有明确原因；不以 CI success 代替本地复现，也不把 skipped 当作通过。

| 项目 | 原因 | 现有证据 |
| --- | --- | --- |
| Rust 单测、clippy、fmt、cargo doc、semver-checks、`cargo public-api --verify` | 本机有 Rust 1.96 工具链，但没有 C 链接器（`cc` 不存在）。`cargo public-api` 实际报 `linker cc not found`，无法完成 rustdoc JSON 构建。 | CI run `50294539681` 中对应 job 均 success；`public API baseline` 日志显示 4 个 crate 全部 matches baseline。未在本地独立复现。 |
| Windows `msvcrt.locking` 真实行为 | Linux 上无法运行 Windows 分支。 | windows-latest 的 `Cross-process lock backend` 步骤 success，日志 `Ran 5 tests ... OK`；属于 CI 证据，不是本地复现。 |
| PREPARE / PUBLISH / PUBLIC / CLOSURE 及签名链路 | PR run 中这些 job 全部 skipped（20 个 skipped job 的一部分）；它们只在受保护的 `workflow_dispatch` 执行。 | 仅能静态核对 workflow 与 `release-scope.json`；无法验证真实资产命名、SHA256、签名、审批。 |
| 独立 Holdout、真实下游确认 | 按设计未接触；`INDEPENDENT`、`REAL_CONFIRM` 证据为 BLOCKED。 | 证据文件明确记录 broker；无法替执行者完成。 |
| L1/L3 等研究门禁 | 绑定 `research-artifacts/` 中可再生的数据集/运行产物，仓库内没有这些文件；`check_evidence --mode research` 实际报 `L1/L3: dataset_manifest: file missing`。 | 只有正式重跑 `run_formal.sh` 才能复验；本次不做，也不把缺失当成通过。 |
| `security_profile` 命令 | `python3 scripts/check_runtime_security_profile.py --target x86_64-unknown-linux-gnu` 需要 cargo/cc，本机失败。 | `api_protocol_compat`（`check_wit_abi.py`）本地实跑 exit 0，且输出的 SHA-256 与 BASE.json 记录的 `d28a848d...` 完全一致；security profile 只有记录中的 digest，未能本地重算。 |
| 发布者 Ed25519 私钥归属/签名有效性 | 私钥不在仓库；受保护环境中的 secret 无法审计。 | workflow 与 CHANGELOG 的公钥/Key ID 一致（`rillml-examples-2026-002` / `20ca447b...`），但“密钥确实由发布者持有”无法验证。 |

---

## 四、CI 口径核对（run 50294539681，SHA 32d373c）

### 4.1 Run 级

| 指标 | 数量 |
| --- | --- |
| jobs 总数 | 41 |
| success | 21 |
| skipped | 20 |
| failure | 0 |
| cancelled | 0 |
| run conclusion | success |

### 4.2 Check 级（该 SHA 聚合六个 workflow）

| 指标 | 数量 |
| --- | --- |
| check runs 总数 | 65 |
| success | 44 |
| skipped | 21 |
| failure | 0 |
| cancelled | 0 |

说明：

- skipped 包含 20 个受保护 Release 相关 job（`Release admission (same-SHA gates)`、`Prepare and sign release assets`、`PUBLISH approved prepared bytes`、`Post-release verify*` 等）和 `scheduled extended fuzz`；它们**不是通过**，不能作为发布证据。
- 三平台证据检查均为 success，且日志有真实执行内容：
  - windows-latest：`Ran 110 tests ... OK`、`Ran 5 tests ... OK`、`All 10 post-mode fixture checks passed`、`BASE RECORD VALID`；
  - macos-latest：同样 110/5/10/base 全过；
  - ubuntu-latest：同样 110/5/10/base 全过。
- `residual conformance replay (committed fixture)`：ubuntu success；windows-11-arm、windows-latest、macos-latest 为 skipped（`if: matrix.os == 'ubuntu-latest'`）。
- `public API baseline`：success；日志显示 `rill-ml`、`rill-runtime-protocol`、`rill-handler-api`、`rill-runtime` 均 matches baseline。
- `cargo semver-checks`：success；权威基线 1.5.6 与历史基线均 `no semver update required`。
- `Security audit`：success（wasmtime 48.0.12 通过 RUSTSEC 检查）。

---

## 五、修复方声明逐项复核

### 5.1 阻断 1（Windows 证据检查器）：**已真实修复，采信但已独立复现**

- `research/1.10-intelligence/tools/content_digest.py` 存在，策略为：UTF-8 文本把 `CRLF`/`CR` 规范化为 `LF` 后再 SHA-256；非 UTF-8 原始字节；`raw`/`raw_file` 用于字节契约（`--model-sha256`、原生构建产物）。
- `check_evidence.py`、`base_acceptance.py`、`build_evidence.py`、`aux_train.py`、`holdout_entry.py`、`probe.py` 以及 4 个以上测试文件确实引用 `content_digest`；`run_formal.sh` 是例外（见 N6）。
- **47/47 摘要一致**：顶层 manifest 44 条 + `dev2` 1 条 + `dev3` 1 条 + `base` 1 条 = 47；在 LF 与 CRLF 两种检出下逐条重算，`content_digest.file(path) == record["sha256"]` 全部成立，且顶层 44 条的 inline evidence 与归档 JSON 完全相等。
- **CRLF 检出下三份记录**：用 `git -c core.autocrlf=true worktree add` 创建 `/tmp/audit-crlf`，确认 `BASE.json` 为 210 个 CRLF；执行：
  - `base`（带 `--expect-source-sha HEAD`）→ `BASE RECORD VALID`，exit 0；
  - `dev2` → `DEV2 RECORD VALID`，exit 0；
  - `dev3` → `DEV2 RECORD VALID`（dev3 复用 dev2 检查器，配置为 dev3），exit 0。
- **probe.py**：CRLF 下实跑 10 个场景，正例返回 `[]`，8 个门禁组和“全部门禁”组均按预期报错，最后输出 `All 10 post-mode fixture checks passed. No release authorization.`，exit 0。
- **单测**：LF 与 CRLF 下均 `Ran 110 tests ... OK`（含 `test_portable_lock` 5 个测试在 POSIX 分支的实际执行）。
- **CI**：三个平台 evidence checker 均 success，日志有真实输出（不是只跑一个空步骤）。

结论：阻断 1 的修复真实有效，未发现“只改声明/跳过测试”的迹象。

### 5.2 阻断 2（API 基线）：**CI 真实绿，但“只加一行”的表述不成立；另有 B1**

- `c91016a` 对 `api-baseline/rill-runtime.txt` 的实际改动是 `1 added / 0 removed`，只有 `MAX_MODEL_BYTES` 一行。
- 但整个 PR 相对 `main` 是 `36 added / 2 removed`（`IntelligenceHandler`、`INTELLIGENCE_*` 常量、`Read` 路径规范化），`rill-runtime-protocol.txt` 是 `22 added / 1 removed`。修复方的“只加一行，其余未变”只能描述最后一个刷新提交，不能描述 PR 全量。
- CI `public API baseline` success 是真实的：日志中 4 个 Stable crate 全部 matches baseline。本地因缺少 `cc` 未能独立重跑 `cargo public-api --verify`（见“无法验证项”）。
- 更重要的是：基线暴露了 `rill-runtime` 对未发布 `rill-intelligence` 的依赖，B1 使发布路径不可行。

### 5.3 12 条非阻断声明（抽验）

| 声明 | 复核 |
| --- | --- |
| README 措辞 | 已更新为 1.10.0 stable base，明确实验默认关闭、未晋升。 |
| CHANGELOG v3/11 项 | `BASE.json` 恰有 11 个 check，SCHEMA 为 `rillml-base-acceptance-v3`；CHANGELOG 描述一致。 |
| realdata 命令 | `mira_predict.py --help`/`openwrt_replay.py --help` 与 README 一致；`realdata` 单测 `Ran 30 tests ... OK`。 |
| 模型摘要口径 | `content_digest.raw` 用于 `--model-sha256`/构建产物；文本证据用规范化摘要；`RUNTIME.md` 的 65,536 B 与代码 `MAX_MODEL_BYTES=65_536` 一致，研究 131,072 B 只出现在研究容量档。 |
| conformance `--ignored --exact` 进 CI | 已加入，但只在 ubuntu 执行；见 N5。 |
| corrupt_state 走 JSON 解析失败 | `corrupt_snapshot_file_is_rejected_without_overwrite` 使用截断 JSON，断言进程拒绝启动、原文件不变、`previous` 可恢复；测试存在且 CI 通过。 |
| CI 传 `--expect-source-sha` | workflow 中确有该参数，且 `fetch-depth: 0`；本地 CRLF 复验通过。 |
| 131072/65536 说明 | `RUNTIME.md` 与代码一致；研究 `mlp_capacity_xl=131072` 不在运行时上限内。 |
| `stable-package.json` 校验 | `check_base_package` 校验文件列表、逐文件摘要、负例（`.dat`/`.bin`）和二进制存在性字段；但 `runtime_binary.present=false`，见 N7。 |
| 差异数字由代码计算 | `build_evidence.py` 的 `_capacity_size_deviations` 计算偏差；REPORT-dev3 的 +81 B/+6 B 与 24123/24204、45511/45517 一致。 |
| `previous` 快照首次即生成 | 测试在一次请求后即断言 `runtime-snapshot.previous.json` 存在且可解析。 |
| Windows msvcrt 独立复现 | CI windows-latest 的 `test_portable_lock` 5 个测试真实 OK；本地 Linux 不能执行 msvcrt，属于 CI 证据。 |

---

## 六、全仓复扫结果

- **新回归**：未发现删除测试或削弱断言；`crates/` 与 `tests/` 的 diff 中删除的测试函数/断言计数为 0。新增 `#[ignore]` 只用于需要导出模型的 replay，且 CI ubuntu 用 `--ignored --exact` 真实执行。
- **门禁放宽**：未发现新增 `continue-on-error`、`|| true`、`exit 0` 或降低权限的改动。`release_admission._aggregate_run_status` 从“任意一次 success”改为“最新一次 run 决定”，属于收紧；新增测试覆盖“旧 success 被新 failure/cancelled 覆盖”的缺陷。
- **测试弱化**：base 检查器从“记录自述”改为受审查的 `BASE_REQUIRED` 固定清单，并校验 cargo 测试确实 `passed=1/failed=0/ignored=0`；这是加强，不是弱化。
- **证据/文档一致**：主要一致；存在 N1/N3/N9/N10/N11 等文档陈旧或口径不精确问题，均不改变代码事实。
- **私有数据**：未发现私有数据集、凭据、邮箱、IP、私钥入库；`research-artifacts/` 已被 `.gitignore` 排除，仓库内只有小型合成 smoke fixture（`.jsonl.gz`）。`BASE.json` 中有生成机绝对路径（N12），但不是私有数据泄漏。
- **Release 门禁**：workflow 具备 `Release admission`、`package-check`、`verify-prepared`、`PUBLISH`、`move-index-pointer`、post-release verify 等门禁；但本次 PR run 全部 skipped，未能执行。静态检查发现 B1 会使 `package-check` 必然失败。
- **版本一致性**：`Cargo.toml`、`release-plan.toml`、`release-control.json`、`release-scope.json`、`models/example-default/manifest.json` 均为 1.10.0；`scripts/tests/test_release_scope.py`、`test_release_lock.py`、`test_release_admission.py` 共 33 个测试通过。
- **依赖安全**：`wasmtime` 已到 48.0.12；Security audit success。

---

## 七、发布准入结论

### 结论：**不具备正式发布 1.10.0 的条件**

按当前 `release-scope.json` 的“stable base edition”定义，1.10.0 可以排除 intelligence 研究结果；在这个意义上，L2 FAIL、独立 Holdout 未做、真实下游未确认不是发布门禁。但即使按最窄的 stable-base 定义，仍有以下硬阻断：

1. **B1（必须修复）**：`rill-runtime` 依赖未发布的 `rill-intelligence 0.1.0`，PREPARE 的 `cargo package` 与 PUBLISH 的 `cargo publish` 均会失败；已用发布 workflow 相同 patch 参数复现 `no matching package named rill-intelligence found`（exit 101）。修复后还必须重新生成 base acceptance（`crates/` 变更会使 `code_tree_sha256` 失效）。
2. **B2（流程）**：PR #64 仍是 draft 且未合并，不满足正式发布前提。
3. **B3（范围澄清）**：若发布目标包含 intelligence/神经能力，则 L2 FAIL + INDEPENDENT/REAL_CONFIRM/PREPARE/PUBLISH/PUBLIC/CLOSURE BLOCKED 构成额外硬阻断；发布说明不得宣称神经收益。

### 最小修复顺序

1. 按 B1 的方案 A 或 B 修复 `rill-intelligence` 的发布/依赖关系；
2. 重新生成并复验 `evidence/base/BASE.json`（必须，因为 `crates/` 代码树会变）；
3. 用完整 `cargo package --verify` 复跑 4 个 Stable crate，确认 `rill-runtime` 不再依赖未发布包；
4. 更新 `release-scope.json`、`CHANGELOG`、README 的发布范围/CI 口径；
5. 解除 draft，合并到 main，等待 main push 的 CI/Cross-Platform/Security 同 SHA 全绿；
6. 触发受保护 PREPARE，核对 `PREPARED_ASSETS.json`、资产命名、SHA256、签名与 `PUBLIC`/`CLOSURE` 证据后，再触发 PUBLISH。

在 B1 修复并完成 base 记录再生成之前，**不应创建 `v1.10.0` 标签，也不应把本次 CI success 当作发布准入证据**。

---

## 附录：本次审计的关键命令与输出

```text
# 1) CRLF 检出
git -c core.autocrlf=true worktree add --detach /tmp/audit-crlf 32d373c
# BASE.json: CRLF count 210, LF count 210

# 2) CRLF 下三份记录
python3 research/1.10-intelligence/tools/check_evidence.py \
  research/1.10-intelligence/evidence/base/manifest.json \
  --root research/1.10-intelligence/evidence/base --repo-root . --mode base \
  --expect-source-sha "$(git rev-parse HEAD)"
# BASE RECORD VALID
python3 ... dev2 ... --mode dev2   # DEV2 RECORD VALID
python3 ... dev3 ... --mode dev3   # DEV2 RECORD VALID

# 3) probe
python3 research/1.10-intelligence/tools/probe.py
# All 10 post-mode fixture checks passed. No release authorization.

# 4) 47/47 摘要（LF 与 CRLF 均执行）
# total 47 bad 0

# 5) API 基线差异
git diff --numstat main...HEAD -- api-baseline/rill-runtime.txt
# 36  2  api-baseline/rill-runtime.txt
git show --numstat --format='' c91016a -- api-baseline/rill-runtime.txt
# 1  0  api-baseline/rill-runtime.txt

# 6) 阻断 B1 复现
cargo package --locked --all-features -p rill-runtime --no-verify --allow-dirty \
  --config 'patch.crates-io.rill-handler-api.path=".../crates/rill-handler-api"' \
  --config 'patch.crates-io.rill-runtime-protocol.path=".../crates/rill-runtime-protocol"' \
  --config 'patch.crates-io.rill-ml.path="..."' \
  --config 'patch.crates-io.rill-runtime.path=".../crates/rill-runtime"'
# error: failed to prepare local package for uploading
# no matching package named `rill-intelligence` found
# required by package `rill-runtime v1.10.0`
```

（报告中的 `/tmp/audit-rillml`、`/tmp/audit-crlf` 为临时 worktree，审计结束后清理；未改动 `/workspace/rill-ml-o5oc8k99` 的代码。）
