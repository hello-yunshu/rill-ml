# RillML 1.10 v1.7.1 · 第二轮全量独立审计（只读）

- 审计时间：2026-12-18（Asia/Shanghai）
- 审计对象：`hello-yunshu/rill-ml`，PR #64（draft），分支 `integration/1.10-intelligence`
- HEAD：`065c47f7c6bc1024b023f668420fc3fb27fcf701`（`13ee061` + `065c47f` 两个新提交）
- 审计方式：从零复核，只复用原始证据；未改代码、未 push、未在 PR 留言
- 本地环境：Debian 13 x86_64、Python 3.13、gh 已认证；本沙箱**没有 C 编译器/glibc 开发文件**（`cc`/`crt1.o` 缺失，apt 镜像不可达），因此 Rust 侧只能用 CI 结果与源码静态检查，不能本地编译运行

---

## 一、结论总览

| # | 审计项 | 结论 |
| --- | --- | --- |
| 0 | PR/分支/HEAD/tag/release 状态 | 通过 |
| 1 | `+4.75%/+2.09%` 彻底移除、DEV3 新数值、容量组、full 组路径 | 通过 |
| 2 | CI 口径（44 必需 check、run 50251114022 = 21 success/20 skipped、skipped 不算通过） | **不通过**（HEAD 的 CI 已红） |
| 3 | D07 `>0.70` 拒绝与 D09 符号项登记、阈值/种子/选择规则未变 | 通过 |
| 4 | `BASE.json` v2、preflight 重建复验、`IntelligenceHandler::decode` v1/v2、二进制级 v2 快照证据 | **不通过**（v1 接线成立；v2 无正向/二进制级证据，且文档过度声明） |
| 5 | CHANGELOG 无 Mira 派生 MAE、报告/README/DEV3.json 一致 | 通过（含 2 处口径瑕疵，见非阻断） |
| 6 | 「错误放行」修复的负例矩阵、cargo 严格解析、正式包内容扫描负例 | 通过 |
| 7 | 全仓：crate/测试、打包发布、权限安全、文档版本、未跟踪文件/凭据、历史缺陷 | 见第四节（含 4 条非阻断缺陷） |

**可以进入发布门禁吗：不可以。** 至少需要先修复 HEAD 的 CI 红灯（Windows 证据检查器失败、macOS 被取消），并在最终 SHA 上重新生成基础版验收记录后复验。

---

## 二、逐项证据

### 0. PR / 分支 / tag / release

```
$ gh pr view 64 --json isDraft,state,headRefOid,mergeStateStatus,mergeable
{"isDraft":true,"state":"OPEN","headRefOid":"065c47f7c6bc1024b023f668420fc3fb27fcf701",
 "mergeStateStatus":"UNSTABLE","mergeable":"MERGEABLE"}
$ gh release list --repo hello-yunshu/rill-ml --limit 5
Rill ML 1.9.0  Latest  v1.9.0  2026-12-16T14:59:03Z   （无 1.10 tag/release）
```

结论：PR 仍 draft/open，HEAD 与声明一致，无 1.10 tag 或 release。**通过**。

### 1. `+4.75% / +2.09%` 移除、DEV3 数值、容量组、full 组路径

**1.1 旧数字已彻底移除**

```
$ grep -rn "4\.75" .        # 仅命中无关表格 133.75–134.75 µs
$ grep -rn "2\.09" .        # 无命中
$ git log -S"4.75%" --oneline -- research CHANGELOG.md README.md
13ee061 fix(intelligence): bind the stable-base gate to a reviewed spec and archive its inputs
9b0b42b feat(intelligence): close the 1.10 controlled round ...
$ git show 9b0b42b:research/1.10-intelligence/README.md | grep -n "4\.75"
20:  神经域相对 `discounted_linucb` +4.75%（5/5，95% 下界 +2.09%），未达 5% 晋升门槛；
```

即：旧数字确实存在于 `9b0b42b`，在 `13ee061` 被删除；当前树、README、证据、生成器 `build_evidence.py` 均无残留。**通过**。

**1.2 DEV3 数值**

`research/1.10-intelligence/evidence/dev3/DEV3.json`（`selection.rejected`）：

| 候选 | relative_delta | ci_low | seed_wins | 报告/README 显示 |
| --- | --- | --- | --- | --- |
| `tiny_mlp_residual` | 0.0332689897 | 0.0052965215 | 5 | +3.33% / +0.53% |
| `mlp_capacity_small` | 0.0337181713 | 0.0054943606 | 5 | +3.37% / +0.55% |
| `mlp_capacity_large` | 0.0328882237 | 0.0051253456 | 5 | +3.29% / +0.51% |

容量组（`DEV3.json.capacity`）：

| 档 | export_bytes | limit | relative_delta | ci_low | wins | 报告显示 |
| --- | --- | --- | --- | --- | --- | --- |
| 32 KiB `mlp_capacity_small` | 24204 | 32768 | 0.0004347189 | -0.0009499911 | 3/5 | +0.04% / -0.09% |
| 64 KiB `mlp_capacity_large` | 45517 | 65536 | -0.0003685062 | -0.0011541384 | 2/5 | -0.04% / -0.12% |

`REPORT-dev3.md`、`research/1.10-intelligence/README.md`、`CHANGELOG.md` 与 `DEV3.json` 四处一致。**通过**。

**1.3 full 组路径 bug**

```
$ git diff b3f46b8 065c47f -- research/1.10-intelligence/scripts/build_evidence.py
-            collect("full", name, paths["finalist"], DEV2_SPLIT, full_steps)
+            collect("full", name, paths["full"], DEV2_SPLIT, full_steps)
+        "full": root / "formal" / "full",
```

同时 `scripts/run_formal.sh` 的 dev3 分支确实把全预算运行写入 `formal/full`（第 679、752、755 行），路径两侧已对齐。**通过**。

### 2. CI 口径 —— 不通过

**2.1 开发者引用的旧口径本身可复现（针对上一 SHA）**

```
$ gh api repos/.../commits/b3f46b8.../check-runs --jq 分组
{"total":65,"groups":[{"c":"skipped","n":21},{"c":"success","n":44}]}
$ gh run view 50251114022 --json jobs   # 该 run 的 headSha = b3f46b8
41 个 job：21 success / 20 skipped
```

即「commit 级 44 个 success check run」「run 50251114022 = 21 success / 20 skipped」对 `b3f46b8` 成立；`CHANGELOG.md` 第 96 行也明确写了「skipped 不算通过」。

**2.2 HEAD 上的 CI 已经变红（阻断）**

```
$ gh run list --commit 065c47f --json workflowName,conclusion
CI / Release        failure
Cross-Platform      success
Linux musl Stable   success
Security audit      success
Docs                success
Fuzz                success

$ gh api repos/.../commits/065c47f.../check-runs
{"total":65,"groups":[{"c":"success","n":42},{"c":"failure","n":1},
                      {"c":"cancelled","n":1},{"c":"skipped","n":21}]}   # queued=0
```

失败 job 与原因（原始日志）：

```
job: intelligence evidence checker (windows-latest)  -> failure
step: Stable-base acceptance record (reviewed spec)
+ python3 research/1.10-intelligence/tools/check_evidence.py ... --mode base
base: archived record digest mismatch
##[error]Process completed with exit code 1.
```

macOS 同名 job 状态为 `cancelled`，按口径不计通过。

**2.3 Windows 失败根因（本地可复现，高置信）**

`check_evidence.py` 的 `digest()` 用 `path.read_bytes()` 做字节级 SHA-256（第 209 行），`code_tree_digest()` 也直接读工作区文件字节（第 192 行）。把证据目录换成 CRLF 后本地复现了同一条错误：

```
$ # 将 evidence/base/*.json 全部转为 CRLF 后运行
base: archived record digest mismatch
exit=1
```

Windows runner 的 `core.autocrlf=true` 会把文本文件检出为 CRLF，因此 JSON 摘要与代码树摘要在 Windows 必然不一致；`.gitattributes` 中没有 `* text=auto eol=lf` 之类的规范化，这个平台缺陷在 `b3f46b8` 时还没暴露（当时该 job 通过），是新增提交引入/暴露的回归。

结论：**不通过**。开发者「44 项必需检查全部通过」只对旧 SHA 成立，HEAD 现状是 42 success / 1 failure / 1 cancelled / 21 skipped，且其中两个非 success 都属于基础版证据门禁本身。

### 3. D07 / D09 登记与阈值、种子、选择规则 —— 通过

- `protocol-dev-v17.json.dataset.generator_fix`：`"D07 参数抽样拒绝单动作支配 >0.70 的退化抽样（阈值仍为 0.8）；D09 放大上下文符号项以满足 0.1 随机/oracle 差距；阈值、种子与选择规则未改"`；`dataset.generator` 升为 `rillml-intelligence-generator-v1.3`。
- 生成器源码 `tools/rillml-intelligence-suite/src/env.rs` 第 306 行确实存在 `if dominance <= 0.70 { return params; }` 的拒绝逻辑；D09 分支（第 526 行）有「比 v1.2 更强的上下文符号项」实现与注释。
- 结构化对比 v16 → v17：`thresholds` 12 个字段**逐字未变**（`min_normalized_utility_gain=0.05`、`min_seed_wins=4`、`min_random_oracle_gap=0.1`、`max_single_action_dominance=0.8`、`min_information_gain=0.05` 等）；`model_seeds` 仍为 `[1101,2202,3303,4404,5505]`；`dev3_selection.rule` 与 `dev2_selection.rule` 字符串完全相同。
- `DEV3.json.generator_sha256 = a25e8291…` 与当前 `env.rs` 的 `sha256sum` 完全一致。

补充（非阻断）：`REPORT-dev3.md` 本身没有描述 D07/D09 生成器改动，只在 README/CHANGELOG/protocol 登记。

### 4. 基础版证据（BASE.json v2 / preflight / decode 迁移）—— 不通过

**4.1 BASE.json 已升 v2：通过**

```
$ python3 .../check_evidence.py evidence/base/manifest.json --root evidence/base --repo-root . --mode base
BASE RECORD VALID (structure + semantics; signatures and approvals are not verified)
```

记录 `schema = rillml-base-acceptance-v2`，10 项必需项齐全；检查器把「自造 checks 清单」变成固定规范（`BASE_REQUIRED`），旧 v1 schema 被拒。

**4.2 仅凭仓库内协议重建 preflight：无法验证**

- `base_acceptance.py` 的 `preflight()` 确实用仓库内 `protocol.json` + 仓库内 suite 二进制重新生成并归档（`PREFLIGHT_COMMAND`），`check_evidence.py` 只校验归档件摘要、协议摘要与 4 个 section。
- 但本沙箱没有编译器（`error: linker cc not found`，且无 `crt1.o`、apt 镜像不可达），无法重建；CI 也**不运行** `base_acceptance.py`（只运行检查器）。因此「重建可复验」这一条本轮**无法验证**，只能确认命令与输入都在仓库内、没有私有路径。

**4.3 生产 `IntelligenceHandler::decode` 的 v1/v2 迁移：v1 成立，v2 无正向证据**

- 代码已接线：`decode()` 对 `schemaVersion == 1` 做 `LegacyState` 迁移，对 `2` 与 `3` 都接受并把 `schema_version` 归一到 3（`crates/rill-runtime/src/handler/intelligence.rs` 第 394–483 行）。
- v1 有正向单测 `version_one_state_migrates`（断言迁移后 `schemaVersion == 3`），CI 的 `test (*)` 四个平台均通过。
- **v2 只有负向用例**（`corrupt_state_and_schema_mismatch_fail_closed` 用非法 v2 state 断言拒绝），没有任何「合法 v2 state 迁移成功」的测试。
- **二进制级 v2 快照迁移完全没有证据**：`legacy_state_migrates_to_the_current_schema`（BASE.json 的 `legacy_state_migrates` / `upgrade_rollback` 两项正是它）用的是**测试自己实现的 `LegacyMigrator`**，输入是 `{"schemaVersion":0}`，走的是引擎的迁移钩子，**不是生产 handler 的 v1/v2 JSON 迁移**，也不是「旧二进制写出的快照文件」。
- 文档没有如实标注这个缺口：`README.md` 第 397 行写「旧 schema 状态的迁移与回滚都在 `BASE.json` 的稳定基础版验收中逐项验证」；`COMPATIBILITY.md` 写「Handler 状态 v1/v2 迁移到 v3 … 已由 cargo test 覆盖」。这两处都超出实际证据。

结论：**不通过**（接线成立、v1 有证据；v2 正向与二进制级证据缺失，且被文档表述为已逐项验证）。

### 5. CHANGELOG / README / DEV3.json 一致性 —— 通过（附瑕疵）

```
$ grep -rn "MAE" CHANGELOG.md | head
520:  implementations for mean, population variance, EW mean, MAE, MSE, linear
1803:  models by rolling MAE and tracks the current best with `SwitchReason`
```

CHANGELOG 的 1.10.0 段落已无 Mira 派生 MAE 数值，并明确「私有真实数据回放不属于本仓库发布内容」。报告、README、`DEV3.json` 三方数值一致（见 1.2）。

瑕疵（非阻断）：
1. `protocol-dev-v17.json.capacity_tiers` 预登记 `exported_bytes` 为 24,123 / 45,511 / 32,708，而实际证据为 24,204 / 45,517 / 32,708，预登记值与实测值未对齐（措辞写的是「实测」）。
2. README 声称 dev3 split「11 个 family 全部通过」，但 `DEV3.json.data_quality` 没有逐 family 明细，`REPORT-dev3.md` 也写「本轮记录未保存逐 family 实测」；生成器已改为写入 `families` 字段，但已提交的记录是旧格式，未来重跑才会补齐。

### 6. 「错误放行」修复 —— 通过

**6.1 伪造 checks（两种摘要）都被拒（本地原始输出）**

```
# 把 checks 换成 [{"name":"made_up","passed":true}]，保留旧 sha256
base: archived record digest mismatch

# 重算 BASE.json 的 sha256 并同步 manifest 内联证据
base: unknown checks not in the reviewed spec: made_up
```

**6.2 负例矩阵（均被拒）**

```
schema_v1      -> base: schema must be the reviewed rillml-base-acceptance-v2
missing        -> base: missing required checks: default_off
duplicate      -> base: duplicate checks: default_off
type_error     -> base: check failed: default_off        # passed="true" 字符串
path_escape    -> base: base.preflight: outside repository root
stale SHA      -> base: stale acceptance record (source SHA differs from HEAD)
```

```
$ python3 -m unittest tools.test_base_mode -v
Ran 27 tests ... OK
（含 test_invented_check_list_is_rejected / ..._with_recomputed_digest_is_rejected /
  test_duplicate_check_is_rejected / test_missing_check_is_rejected /
  test_stale_source_sha_is_rejected / test_stale_code_tree_is_rejected /
  test_reused_artifact_is_rejected / test_zero_match_cargo_summary_is_rejected 等）
```

**6.3 cargo 汇总行严格解析**

```
good        -> {'passed': 1, 'failed': 0, 'ignored': 0, 'measured': 0, 'filtered_out': 9}
zero-match  -> AcceptanceError test bad_model_digest_fails_closed did not run (filter matched nothing)
ignored     -> AcceptanceError test x did not report ok
```

`parse_cargo_test_output` 要求出现 `test <name> ... ok` 且汇总行 `1 passed; 0 failed; 0 ignored; 0 measured`，否则失败——测试名拼错、过滤零命中、被 ignore 都不会因 exit 0 而放行。

**6.4 正式包内容扫描（`.dat` 改名 / `.bin` 换扩展名）**

`package_isolation()` 把摊平后的正式包复制两份，分别写入 `residual-weights.dat` 与 `residual-weights.bin`，用内容标记扫描并要求命中；记录里 `negative_renamed_hits` / `negative_extension_hits` 均已产生，`BASE.json` 的 `renamed_copy_rejected` / `extension_swap_rejected` 为 true，检查器要求两者都为 true。**通过**（负例内容是合成标记而非真实权重，见非阻断）。

---

## 三、全仓范围检查

### 3.1 crate 与测试

- 11 个 crate（`rill-handler-api` / `rill-intelligence` / `rill-runtime` / `rill-runtime-protocol` / 7 个 Preview/binding crate），全仓 `#[test]` 共 **1,275** 个。
- HEAD 的 `test (ubuntu-latest)`、`test (macos-latest)`、`test (windows-latest)`、`test (windows-11-arm)`、各 Stable Gate、CodeQL、RustSec、MSRV、Python/WASM/FFI 均 **success**；唯一失败是上文的 Windows 证据检查器。
- 本沙箱**无法本地跑 Rust**：
  ```
  error: linker `cc` not found
  ls: cannot access '/usr/lib/x86_64-linux-gnu/crt1.o': No such file or directory
  apt: mirrors.volces.com 网络不可达
  ```
  因此 Rust 侧结论以 CI 为准，并标注「本地未运行」。

### 3.2 打包与发布脚本

- `python3 scripts/release_scope.py --version 1.10.0 --output /tmp/scope-gen.json` 与仓库内 `release-scope.json` **逐字节一致**（diff 为空）。
- `python3 scripts/check_action_pins.py` → `PASS action-refs (163 references)`。
- `python3 scripts/platform_consistency.py` → `PASS platform-consistency`。
- `python3 scripts/check_product_surface.py` → 全部 PASS（版本 1.10.0、release-plan、文档、CLI 面）。
- `python3 -m unittest discover -s scripts/tests` → **187 tests OK**。
- `PREPARE` / `PUBLISH` 分别绑定环境 `rillml-release-prepare` / `rillml-release-publish`；顶层 `permissions: contents: read`；无 `pull_request_target`；secrets 只在发布 job 出现；`pipeline.yml` 在 PUBLISH 前逐字节校验 `PREPARED_ASSETS.json`、scope 摘要与 PREPARE run 身份。

### 3.3 权限与安全边界（本轮新发现，非阻断）

1. **损坏快照文件不是 fail-closed**：`crates/rill-runtime/src/bin/rill-intelligence-runtime.rs` 第 90–96 行
   ```rust
   let restored = std::fs::read(snapshot_path(&args.state_dir))
       .ok()
       .and_then(|bytes| serde_json::from_slice::<StatefulRuntimeSnapshotV3>(&bytes).ok());
   ```
   文件不可读或 JSON 不可解析时被**静默忽略**，进程以初始状态启动，并在下一个请求把损坏文件覆盖掉。这与 `README.md` 第 395/397 行、`RUNTIME.md` 第 78 行「状态损坏同样拒绝；快照损坏时保留上一份可用状态」不符。影响面：实验二进制、opt-in 才启用；不会影响稳定版默认行为，但会造成静默的状态丢失而不是拒绝启动。
2. **`max_model_bytes` 未在代码强制**：protocol 登记模型上限 64 KiB（dev 协议 128 KiB），`IntelligenceHandler::load` 只校验 SHA-256 与 schema，未校验字节上限；二进制在 `load` 之前 `std::fs::read` 整个文件。
3. 结论：不构成对稳定版的越权/绕过，但属于「协议声明与实现不一致」。

### 3.4 文档与版本一致性

- 版本 1.10.0 已同步到 `Cargo.toml`（workspace + 4 个内部依赖）、`Cargo.lock`、`release-plan.toml`、`release-control.json`、`release-scope.json`、`handlers/echo-handler`、`models/example-default`、`tools/rill-pack-zig/version.txt`、中英 README、ROADMAP、SECURITY；仅剩的 `1.9.0` 引用都是历史说明。
- 两处口径冲突（非阻断）：
  1. `REPORT.md` 写「1.9 实际可用 incumbent 按协议登记为 `strong_simple`」，`protocol-dev-v17.json` 的 `discounted_linucb` 注释写「this is also the actual 1.9 incumbent behaviour」。
  2. `RECOVERY_AUDIT.json.frozen_inputs` 仍登记 generator `v1.2`（历史记录，可接受）。
- `CHANGELOG.md` 已出现 `## [1.10.0] - 2026-12-18` 的带日期条目，但 1.10 尚未发布、PR 仍是 draft（`release-control.json` 自己也说明 dated changelog 不能触发发布）。

### 3.5 未跟踪文件、数据与凭据

- worktree `git status` 干净（仅有我运行测试产生的 `__pycache__`，已被 ignore）。
- 凭据扫描（AWS key / GitHub token / PEM 私钥 / Slack token）**无命中**；无 `.env`、无 `.dat/.bin/.export.json` 被跟踪。
- `research/1.10-intelligence/realdata/` 只含通用代码与合成夹具，无真实观测/派生参数；`REPORT.md` 的 L2 数字 4.46% / 2.17% 与 `evidence/L2.json`（`ci_relative_low = 0.0217446`）一致，未被替换成旧数字。
- `research-artifacts/` 已 gitignore；干净工作区下 `--mode research` 检查会因 `manifest-train.json` 缺失而失败（README 已声明这是设计边界，不是缺陷）。

### 3.6 历史遗留缺陷（本轮发现）

1. `README.md` 第 143 行的 `python3 -m unittest realdata/test_mira.py realdata/test_openwrt.py` **在仓库根不可运行**（`ModuleNotFoundError: mira_predict`）；`cd realdata && python3 -m unittest test_mira.py test_openwrt.py` 才能跑（30 tests OK）。
2. `residual_runtime_matches_training_conformance` 在缺少 `RILLML_RESIDUAL_MODEL` 环境变量时打印 "skipped" 并 `return`，CI 里显示为 **success** 但并未真正执行；「五种子真实导出 5/5」的证据日志在 gitignore 的 `research-artifacts/`，干净工作区无法复核。
3. `scripts/release_admission.py::_aggregate_run_status` 对同一 SHA「任一 run success」即判 success，会掩盖同 SHA 上的失败 run（设计选择，非绕过：仍要求 main 分支 push、受保护环境与 PREPARE/PUBLISH 审批）。
4. Windows 行尾敏感摘要（见第 2.3 节）本身也是历史遗留：`17d7ef1` 只修了 UTF-8 读写，没有修换行。

### 3.7 portable_lock（Linux）

```
$ python3 -m unittest tools.test_portable_lock -v
Ran 4 tests ... OK
（并发串行化、超时、被杀持锁者释放、重复 ledger 拒绝）
```

Windows 的 `msvcrt.locking` 分支本沙箱**未验证**。

---

## 四、阻断级问题（必须修复后才能进发布门禁）

1. **HEAD 的 CI 不是绿的**：`CI / Release` run `50266101384` 结论 `failure`；`intelligence evidence checker (windows-latest)` 失败（`base: archived record digest mismatch`），`intelligence evidence checker (macos-latest)` 被取消。因此「六项修正已通过 CI」不成立。
2. **证据摘要是行尾敏感的**：`digest()` / `code_tree_digest()` 用 `read_bytes()`，Windows 检出为 CRLF 必然失败；需要按换行规范化后再哈希，或用 `git ls-files -s`/`git hash-object` 的 blob 摘要，并补 `.gitattributes`。
3. **基础版记录与 HEAD 不同源**：`BASE.json.provenance.source_sha = 13ee061`，HEAD 为 `065c47f`；按 README 的 `--expect-source-sha HEAD` 复验会得到 `base: stale acceptance record (source SHA differs from HEAD)`。发布前必须在最终 SHA 重新生成并复验。
4. **基础版门禁的「旧状态迁移/回滚」证据名不副实**：实际用例是测试自定义 migrator + `schemaVersion:0`，没有覆盖生产 `IntelligenceHandler::decode` 的 v1/v2 迁移，也没有二进制级 v2 快照迁移证据；而 README/COMPATIBILITY 把它写成「逐项验证 / 已覆盖」。

## 五、非阻断问题

1. 合法 v2 state 的正向迁移单测缺失（只有非法 v2 被拒的用例）。
2. 损坏快照文件在启动时被静默忽略并覆盖，与「拒绝并保留上一份可用状态」的文档不符。
3. `max_model_bytes`（64 KiB / dev 128 KiB）未在加载路径强制。
4. realdata 文档给出的 unittest 命令在仓库根不可运行。
5. `REPORT.md` 与 protocol v17 对「1.9 incumbent」表述冲突。
6. `capacity_tiers` 预登记字节数（24,123 / 45,511）与实测（24,204 / 45,517）未对齐。
7. dev3「11 family 全通过」在记录中没有逐 family 明细（生成器已加字段，旧记录未重生成）。
8. `release_admission` 的同 SHA「任一 success」聚合策略偏宽。
9. 1.10.0 的 CHANGELOG 已带日期但尚未发布。
10. `residual_runtime_matches_training_conformance` 无环境变量时静默通过；真实导出 5/5 证据不可在干净工作区复核。
11. Windows `msvcrt` 锁分支未验证。

## 六、发布门禁判断

**不具备进入发布门禁的条件。** 建议的放行前置条件：

1. 修复行尾敏感摘要并让 `intelligence evidence checker` 在 ubuntu / windows / macOS 三平台全绿（不允许 cancelled/skipped 充当通过）；
2. 在最终发布 SHA 上重新运行 `base_acceptance.py` 生成 `BASE.json`，再用 `--expect-source-sha <最终SHA>` 复验通过；
3. 要么补齐「生产 decode v2 正向迁移 + 二进制级 v2 快照迁移」的证据，要么把 README / COMPATIBILITY 中的「逐项验证 / 已覆盖」改为「v1 已验证、v2 与二进制级快照迁移未验证」；
4. 修正损坏快照的 fail-closed 行为或同步修改文档；
5. 更新 CHANGELOG 里的 CI 统计为当前 SHA 的真实状态。

---

## 七、证据与限制

- 已执行：Python 单测 100（research tools）+ 27（base mode）+ 187（scripts/tests）+ 4（portable lock）+ 30（realdata，需在 `realdata/` 目录下）；`check_evidence --mode base` 通过；负例矩阵、伪造摘要、CRLF 复现、`release_scope` 复算、`check_action_pins`、`platform_consistency`、`check_product_surface`、`compileall`、`bash -n` 全部通过。
- 未执行（环境阻断）：`cargo build/test`、`base_acceptance.py` 重建、`run_formal.sh dev3`、Windows/macOS 本地复验。上述项在本报告中一律标注为「无法验证」，未以静态阅读替代运行结论。
- 本地临时 worktree 位于 `/tmp/rillml-review2`（已检出 `065c47f`），审计结束后移除；工作区源码未做任何修改。
