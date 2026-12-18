# RillML 1.10 v1.7.1 · 第三轮全量独立审计（只读）

- 审计时间：2026-12-18（Asia/Shanghai）
- 审计对象：`hello-yunshu/rill-ml`，PR #64（draft），分支 `integration/1.10-intelligence`
- HEAD：`7c72e7b37a136269bf41a7b15815875ddbde52f1`
  - `9b969ba`：代码与门禁（摘要平台化、迁移证据、非阻断项）
  - `7c72e7b`：按新规范重新生成的基础版证据（4 个 evidence/base 文件）
- 审计方式：从零复核原始证据；未改代码、未 push、未在 PR 留言
- 本地环境：Linux x86_64、Python 3.13、gh 已认证；本沙箱没有 C 编译器/glibc 开发文件，
  Rust 侧**只在 CI 运行结果与源码静态检查层面验证**，本地不编译。Python 侧可本地实跑。
- 所有 CI 结论以 `7c72e7b` 的真实运行结果为准，queued/in_progress/cancelled/skipped 均不计通过。

---

## 一、结论总览

| # | 审计项 | 结论 |
| --- | --- | --- |
| 0 | 前置：`7c72e7b` 的 `CI / Release` run 是否结束、是否绿 | **不通过（阻断）**：run 50273112670 已完成且为 `failure` |
| 1 | Windows 摘要修复（LF 规范化、二进制/模型原始字节、三平台同值、windows checker 真绿、摘要全量重算） | **不通过（阻断）**：规范化只改了一半，Windows 单元测试 35 errors + 2 failures |
| 2 | `--expect-source-sha` 新语义（正例/负例）与 `BASE.json` 同源复验 | **通过**（机制成立；但 CI 从不传该参数，见非阻断 N7） |
| 3 | 迁移证据（删净 LegacyMigrator/schema 0、走生产 decode、upgrade_rollback、文档一致） | **部分通过 / 文档口径不通过**：核心证据成立，根 README 仍写「逐项验证」 |
| 4 | 非阻断项复查（9 个子项） | 6 项通过、2 项不通过、1 项无法验证（逐条见下） |
| 5 | 全仓复扫（门禁、阈值、伪证、超范围声明） | **不通过**：新增公开常量未更新 API 基线，`public API baseline` 红灯 |

**能否进入发布门禁：不能。** HEAD 上有 2 个必需的失败 check（Windows 证据检查器、公开 API 基线），
且其中 Windows 一项正是本轮声明「已修复、待 CI 证实」的那一项——CI 证实的结论是**未修好**。

---

## 二、前置：CI 真实状态（先于一切结论）

```
$ gh run view 50273112670 --json status,conclusion
{"status":"completed","conclusion":"failure"}

$ gh run view 50273112670 --json jobs --jq '[.jobs[].conclusion]|group_by(.)|map({(.[0]//"null"):length})|add'
{"failure":2,"skipped":20,"success":19}

$ gh run view 50273112670 --json jobs --jq '.jobs[]|select(.conclusion=="failure")|"\(.conclusion)\t\(.name)"'
failure  intelligence evidence checker (windows-latest)
failure  public API baseline

$ gh api --paginate "repos/hello-yunshu/rill-ml/commits/7c72e7b.../check-runs?per_page=100" --jq '[.check_runs[].conclusion]|group_by(.)|map({(.[0]//"null"):length})|add'
{"failure":2,"skipped":21,"success":42}
```

同一 SHA 的其余工作流：`Docs`、`Fuzz`、`Linux musl Stable`、`Security audit`、
`Cross-Platform Verification` 均 success（Cross-Platform 的 LoongArch/RISC-V/FreeBSD 门禁最终也 success）。
所以「5 个工作流绿」不能替代 `CI / Release` 的结论：**run 级与 commit 级都是失败**。

其他状态：

```
$ gh pr view 64 --json isDraft,state,headRefOid
{"headRefOid":"7c72e7b37a136269bf41a7b15815875ddbde52f1","isDraft":true,"state":"OPEN"}
$ gh release list --limit 3   # 最新仍是 Rill ML 1.9.0（v1.9.0），无 1.10 tag/release
```

---

## 三、逐项证据

### 1. Windows 摘要修复 —— 不通过（阻断）

**1.1 规范化本身已实现，且方向正确**

`research/1.10-intelligence/tools/check_evidence.py` 新增 `digest_text()`：
UTF-8 可解码内容先把 `\r\n`/`\r` 折叠为 `\n` 再 SHA-256；非 UTF-8 才按原始字节。
`digest()` 与 `code_tree_digest()` 都改用它。

**1.2 我用 CRLF 工作树做了等价复现（本地原始输出）**

```
# 把 7c72e7b 工作树中 674 个 UTF-8 文本文件全部转为 CRLF 后：
code_tree_crlf 24ce00292eb3709a3bd634dffbae597121d45e712dc9973cf02d9b1dac5d2af1
# 与 BASE.json 记录的 code_tree_sha256 完全一致

$ python3 research/1.10-intelligence/tools/check_evidence.py \
    research/1.10-intelligence/evidence/base/manifest.json \
    --root research/1.10-intelligence/evidence/base --repo-root . --mode base \
    --expect-source-sha 7c72e7b37a136269bf41a7b15815875ddbde52f1
BASE RECORD VALID (structure + semantics; signatures and approvals are not verified)
exit=0

# 同一份 BASE.json：
raw   0c91ccd13b5650f0f46160e975dfa89127b0066dbe993ae8a79afb0eb5525adb
norm  c090923549f341301ea5353a606dbb6ef383fd6b05687b4531530cd0178c5c16
lf-eq c090923549f341301ea5353a606dbb6ef383fd6b05687b4531530cd0178c5c16
```

即：检查器本体在 LF/CRLF 下确实同值，macOS 与 Ubuntu 的 `intelligence evidence checker`
也都 success。基础版记录本身**不是**这次 Windows 红灯的原因。

**1.3 但 Windows 作业仍红，原因是规范化只做在检查器一侧**

```
job 155060214974  intelligence evidence checker (windows-latest)
step: Checker unit tests (positive and negative fixtures)   -> failure
2026-12-18T10:10:04Z Ran 103 tests in 31.819s
2026-12-18T10:10:04Z FAILED (failures=2, errors=35)
check_evidence.EvidenceError: L2: run digest mismatch
AssertionError: ['DEV2: evidence digest mismatch'] != []
##[error]Process completed with exit code 1.
```

后续三个 step（含新增的 msvcrt 锁后端、probe、基础版记录）全部 `skipped`。

根因可本地精确复现：测试夹具仍用**原始字节**哈希，而检查器已用**规范化**哈希，Windows 上
`write_text` 会把 `\n` 写成 `\r\n`，两边必然不等：

```
fixture sha (raw bytes) : d8b04a95ac8f6ebb754f2567d677142939890259b9facc2629436023638eef9e
checker digest (LF-norm): 5e36b6560513586ced65eca0e8b025fe88edbcab82ba2cb67a5fcb2d7b202383
match: False
```

仍在使用原始字节哈希、且与检查器交互的文件（8 处）：

| 文件:行 | 用途 | 后果 |
| --- | --- | --- |
| `tools/test_check_evidence.py:25` | 夹具写记录/artifacts 后算 sha | Windows 34 个用例 ERROR |
| `tools/test_stage_acceptance.py:29` | `block()` 改写记录后算 sha | Windows 1 个用例 ERROR |
| `tools/test_run_ledger.py:35` | DEV2 记录夹具 | Windows 2 个用例 FAIL |
| `tools/probe.py:26` | 三阶段探针 | 修好单测后该 step 仍会在 Windows 失败（同一根因） |
| `scripts/build_evidence.py:60` | 证据生成器 | 若在 Windows 生成，记录会与检查器自相矛盾 |
| `tools/aux_train.py:58`、`tools/holdout_entry.py:65`、`tools/test_holdout_entry.py:23` | 辅助/封存工具 | 跨平台潜在不一致 |

结论：`digest()`/`code_tree_digest()` 的 LF 规范化**通过**；但「`intelligence evidence checker
(windows-latest)` 真的绿」**不通过**，且 `probe.py`/生成器仍未迁移，属于同一缺陷的未完成修复。

**1.4 「二进制/模型仍按原始字节」的说法不成立**

`digest_text` 对**所有能按 UTF-8 解码**的文件都做换行归一化，而 `models/example-default/model.json`
是 UTF-8 JSON，因此模型摘要（以及 `stable-package.json` 里的模型 sha）是**换行不敏感**的，
不是原始字节 SHA-256。只有非 UTF-8 的二进制才走原始字节。运行时加载模型用的是 Rust 侧原始字节
SHA-256，两者语义已经分叉（见 N4）。

**1.5 受影响摘要记录是否全部重算**

`9b969ba..7c72e7b` 只改 4 个文件：`BASE.json`、`manifest.json`、`preflight.json`、
`stable-package.json`；全仓搜索旧摘要均无残留引用，`manifest.json` 内联证据与 `BASE.json`
逐字一致（检查器也校验了这一点）。这一子项**通过**。

---

### 2. `--expect-source-sha` 新语义 —— 通过

`BASE.json.provenance.source_sha = 9b969ba`，HEAD = `7c72e7b`；两者之间只有 4 个 evidence 文件，
`BASE_CODE_PATHS` 内文件零差异：

```
$ git diff --stat 9b969ba 7c72e7b -- Cargo.toml Cargo.lock crates src scripts models tools \
    handlers schemas tests conformance benches examples platform-support.toml \
    state-schema-manifest.toml release-plan.toml release-scope.json release-control.json
（空输出）
```

**正例（HEAD 本身）**：

```
$ ... --mode base --expect-source-sha 7c72e7b37a136269bf41a7b15815875ddbde52f1
BASE RECORD VALID (structure + semantics; signatures and approvals are not verified)
exit=0
```

**正例（证据提交后的纯文档提交）**——在独立副本中追加 `NOTES.md` 并提交：

```
HEAD=e53499a1f0b7b1da8755c285c12dfb0fba55cd74
BASE RECORD VALID (...)
exit=0
```

**负例（后代提交改动了发行代码）**——同一副本中只改 `platform-support.toml`：

```
HEAD=9716f1bd1eed3a1369ab702727ecfe48aa796fe5
base: stale acceptance record (source SHA predates HEAD with a changed code tree)
exit=1
```

**负例（非祖先 SHA）**：

```
$ ... --expect-source-sha 065c47f7c6bc1024b023f668420fc3fb27fcf701
base: stale acceptance record (source SHA predates HEAD with a changed code tree)
exit=1
```

单元测试也覆盖了这两条（`test_source_sha_from_an_older_docs_commit_is_accepted` /
`test_source_sha_before_a_code_change_is_rejected`），Linux 下 27 个用例全过。
结论：新语义**成立**。

附注：
- CI 的 `Stable-base acceptance record` 步骤（`.github/workflows/pipeline.yml`）**没有传**
  `--expect-source-sha`，所以该机制在 CI 中从未被执行；README 写的「发布前用最终 SHA 复验」
  目前没有自动化脚本落地（N7）。
- 新语义依赖 `git merge-base` 的完整历史；在 `fetch-depth: 1` 的浅克隆里会 fail-closed（安全，
  但会误拒），本次沙箱浅克隆能通过是因为 `9b969ba` 在同一浅历史内。

---

### 3. 迁移证据 —— 核心通过，文档口径不通过

**3.1 删净测试内 `LegacyMigrator` 与 schema 0：通过**

```
$ grep -rn "LegacyMigrator|schemaVersion\": 0|StatefulStateMigratorV1" --include=*.rs --include=*.md --include=*.json .
./docs/STATE_LIFECYCLE_V3.md:22:  (仅文档描述引擎迁移 API)
./crates/rill-runtime/src/stateful.rs:409,780,850  (生产 trait 与 API)
./crates/rill-runtime/src/lib.rs:57  (公开导出)
```

测试文件里已无 `LegacyMigrator`，也无 `{"schemaVersion":0}` 夹具。

**3.2 两个 legacy 用例确实走生产 `IntelligenceHandler::decode`：通过**

- 测试用 `StatefulStateSnapshotV2::new(3, 0, payload)`：引擎层 schema 为当前值 3，
  handler payload 才是 v1/v2，因此不会在 `snapshot.validate` 处被 schema 拦下。
- 第一次 `inspect`/`decide` 走到 `stateful.rs:1418` 的
  `handler.handle(&event_json, &partition.snapshot.state, ...)`，`IntelligenceHandler::handle`
  第一行就是 `Self::decode(current_state)`（`handler/intelligence.rs:837`）。
- `decode` 对 `schemaVersion==1` 走 `LegacyState` 迁移、对 `2` 接受并把 `schema_version`
  归一到 3（第 421–493 行）。
- 断言 `summary["handler"]["updates"] == 2` 证明旧 payload 被读入且未被重置；随后
  `decide` 成功且 generation+1，证明迁移后可继续决策。
- CI 的 `test (windows-latest, stable)` 与 `test (ubuntu-latest, stable)` 均 success，
  说明这两个新用例在真实 Rust 环境编译并运行通过。

**3.3 `upgrade_rollback` 含 v2 迁移与损坏快照不覆盖：通过**

`BASE.json` 中 `upgrade_rollback = [legacy_v2_handler_state_migrates_on_restore,
corrupt_snapshot_file_is_rejected_without_overwrite]`；后者启动真实二进制，断言：

```
assert!(!started, "a corrupt snapshot must not start the runtime");
assert!(stderr.contains("refusing to start"));
assert_eq!(std::fs::read(&snapshot).unwrap(), truncated);      // 拒绝的文件原样保留
assert_eq!(std::fs::read(&previous).unwrap(), previous_bytes); // 上一份可用快照保留
```

**3.4 文档一致性：不通过（仍有超范围表述）**

已修正：
- `RUNTIME.md` 删除了「逐项验证」，明确写出「引擎层 schema 只接受当前值，旧值被拒绝；
  没有由旧二进制产出的快照夹具」。
- `research/1.10-intelligence/README.md`、`report/COMPATIBILITY.md` 补了同样的边界，
  并说明 `residual_runtime_matches_training_conformance` 默认 `#[ignore]`。

未修正（超范围声明仍在）：
- 根 `README.md`（中文）第 397 行：「旧 schema 状态的迁移与回滚都在
  `research/1.10-intelligence/evidence/base/BASE.json` 的稳定基础版验收中**逐项验证**」。
- 根 `README.en.md` 第 404 行：「legacy-schema migration and rollback are **verified item by item**
  in `.../BASE.json`」。
- `CHANGELOG.md` 第 67 行仍写 `rillml-base-acceptance-v2` 与「ten required items」，
  与实际的 v3 / 11 项不符。

这三处正是上一轮要求「不再出现『逐项验证/已覆盖』」的点，说明修复只覆盖了 research 子目录。

---

### 4. 非阻断项复查

| 子项 | 结论 | 证据/说明 |
| --- | --- | --- |
| 损坏快照拒绝启动且保留上一份可用快照 | **通过（有限定）** | 二进制在读取阶段 fail-closed；`persist` 会轮转 `runtime-snapshot.previous.json`；测试同时断言文件未被覆盖、previous 可手工还原。限定：previous 副本只在**第二次**成功持久化后才存在，首次写入后损坏则没有副本 |
| `MAX_MODEL_BYTES=65536` 在 `load` 强制 | **通过** | `handler/intelligence.rs:60` 定义，`:308` 在 digest 校验后、解析前拒绝；`protocol/protocol.json` 的 `max_model_bytes` 也是 65536 |
| `model_size_capped` 成为必需项 | **通过** | 已加入 `BASE_CARGO_TESTS`，`BASE_REQUIRED` 经并集自动包含；BASE.json 有该项且 `filtered_out=12` |
| realdata 命令可在仓库根跑 | **部分不通过** | `python3 research/.../realdata/mira_predict.py --help` 与 `openwrt_replay.py --help` 均 exit 0；但 README 里的 `python3 -m unittest research/1.10-intelligence/realdata/test_mira.py ...` 在根目录**失败**：`ModuleNotFoundError: No module named 'research.1'`。可用 `python3 -m unittest discover -s research/1.10-intelligence/realdata -p "test_*.py"`（30 tests OK） |
| REPORT 与 protocol v17 表述一致 | **通过** | 报告新增「基线（神经域无模型对照）/（协议登记：1.9 incumbent）」；容量表与 DEV3.json 数值一致 |
| 字节差异如实登记 | **通过** | README 与 REPORT 写明预登记 24,123/45,511 与实测 24,204/45,517 差 81 B/6 B，并给出种子范围 24,144–24,205（DEV3.json `runtime_alignment.conformance_seeds` 5 条：24204/24144/24205/24205/24183，可对上） |
| `release_admission` 改为最近一次 run 判定并有正负例 | **通过** | `_aggregate_run_status` 按 `(createdAt, databaseId)` 取最新；新增「最新 failure 覆盖旧 success」「最新 cancelled 阻断」用例；`python3 -m unittest discover -s scripts/tests -p "test_release_admission.py"` → 24 tests OK |
| conformance 是否 `#[ignore]` | **通过（有代价）** | 第 565 行 `#[ignore = "needs an exported residual model..."]`，且环境缺失时改为 panic 而非静默 return；但 CI 中没有任何作业用 `--ignored` 跑它，REPORT 的「5/5 通过」只能依赖仓库外日志 |
| Windows `msvcrt` 的 CI 后端断言是否真的执行 | **不通过** | 断言已写好（`test_backend_matches_the_platform`），但 Windows 作业在「Checker unit tests」就失败，`Cross-process lock backend` 步骤 `skipped`，断言**未执行** |

---

### 5. 全仓复扫

**5.1 门禁与阈值没有被放宽**

```
$ git diff 065c47f 7c72e7b | grep -E "^[-+].*(MIN_GAIN|MIN_SEED_WINS|BOOTSTRAP|TOLERANCE|threshold)"
（无命中；唯一命中是 preflight 的 learn_p95_us 数值变化）
```

- `MIN_GAIN=0.05`、`MIN_SEED_WINS=4`、bootstrap 参数、`BASE_CODE_PATHS`、`BASE_REQUIRED`
  均未变；`BASE_SCHEMA` 由 v2 升 v3 属受审查规范升级（旧记录会被拒，属收紧）。
- `release_admission` 由「任一 success」收紧为「最近一次 run」。
- `pipeline.yml` 只新增了跨平台锁后端步骤，未删除/跳过任何既有门禁。

**5.2 但出现一个新增的必需失败：公开 API 基线未随代码更新**

```
job 155060215240  public API baseline -> failure
$ python3 scripts/generate_api_baseline.py --verify
FAIL: public API mismatch for rill-runtime
  baseline: api-baseline/rill-runtime.txt
  ok: rill-ml matches baseline
  ok: rill-runtime-protocol matches baseline
  ok: rill-handler-api matches baseline
##[error]Process completed with exit code 1.
```

`crates/rill-runtime/src/lib.rs` 新增并导出了 `pub const MAX_MODEL_BYTES`，但
`api-baseline/rill-runtime.txt` 没有重新生成（该文件仍只有
`INTELLIGENCE_STATE_SCHEMA_VERSION` 等旧条目）。这是本轮代码改动直接造成的门禁红灯，
属于必须在发布前修掉的问题，而不是「历史遗留」。

**5.3 证据没有被伪造，但有几处不可复验字段**

- `BASE.json`/`manifest.json`/`preflight.json`/`stable-package.json` 的摘要全部自洽，
  检查器在 LF 与 CRLF 下都通过；没有发现复用旧摘要或指向仓库外私有产物的路径。
- `stable-package.json.runtime_binary.sha256` 是开发机 `target/debug` 构建产物的哈希，
  检查器**不校验**该字段，也不校验 `files[]` 列表，因此它不是可复验的发布证据。
- `BASE.json.default_off.command` 记录了开发机绝对路径
  （`/workspace/rill-ml-nsdjxtmt/...`、`/tmp/tmplsxnxt2d/state`）；检查器只校验
  `arguments_complete/state_written/exit_code/message`，不执行该命令，所以不影响通过，
  但属于环境痕迹。
- `dev3` 的 `product_integration.passed = false` 被如实保留，README/REPORT 也说明「本轮未生成
  独立产品集成制品」，没有超范围声明。

**5.4 仍需人工看的点**

1. `corrupt_state_is_rejected_and_previous_good_is_kept` 的损坏快照是
   `StatefulStateSnapshotV2::new(1, 9, b"{...")`：引擎期望 schema=3，实际会先在
   `validate_state_bytes` 处因 **schema 不匹配**被拒，而不是因内容损坏被拒。该必需项名义上
   证明「坏状态回退」，实际上只证明了「旧 schema 被拒」；同 schema 的坏 payload 没有对应用例
   （进程级损坏已由新用例覆盖，所以整体风险可控）。
2. `digest_text` 对模型 JSON 做换行归一化，与运行时「模型原始字节 SHA-256」不一致（N4）；
   `stable-package.json` 里的模型/文件 sha 是归一化值，用系统 `sha256sum` 在 Windows 检出上
   核对会得到不同结果。
3. `scripts/build_evidence.py` 生成的报告文字把 `24,123/45,511/81/6` **硬编码**在代码里；
   协议一旦变动，报告会说出错误数字。
4. `protocol/protocol.json` 的 `max_model_bytes=65536` 与 `protocol-dev-v17.json` 的 `131072`
   不一致：研究协议允许的模型可能被运行时硬上限拒绝；当前 64 KiB 档实测 45,517 B 不受影响。
5. 报告中的「五种子 5/5 一致性回放通过」引用的 `research-artifacts/...conformance-5seeds.log`
   被 gitignore，仓库内只有 `conformance_log_sha256`，无法独立复验。

---

## 四、阻断级问题

| 编号 | 问题 | 证据 |
| --- | --- | --- |
| B1 | `7c72e7b` 的 `CI / Release` run 50273112670 失败；Windows 证据检查器红灯（35 errors + 2 failures） | `FAILED (failures=2, errors=35)`、`L2: run digest mismatch`、`DEV2: evidence digest mismatch`；后续步骤全 skipped |
| B2 | 公开 API 基线未更新，`public API baseline` 红灯 | `FAIL: public API mismatch for rill-runtime`（新增 `MAX_MODEL_BYTES` 未进 `api-baseline/rill-runtime.txt`） |
| B3 | 「Windows 摘要修复已完成」的声明与实际不符：规范化只落在 `check_evidence.py`/`base_acceptance.py`，夹具、探针、生成器仍有 8 处原始字节哈希；即使修好单测，`probe.py` 在 Windows 仍会因同一根因失败 | 上述文件行号 + 本地 raw/norm 复现 |

B1 与 B3 是同一根因的不同表现；B2 是独立的门禁红灯。三者都必须在最终 SHA 上修完并重新跑绿。

## 五、非阻断问题

| 编号 | 问题 |
| --- | --- |
| N1 | 根 `README.md` / `README.en.md` 仍写「逐项验证」/`verified item by item`，覆盖范围超出实际证据 |
| N2 | `CHANGELOG.md` 仍写 `rillml-base-acceptance-v2` 与「ten required items」，与 v3/11 项不符 |
| N3 | README 的 realdata 单测命令在仓库根不可执行（`ModuleNotFoundError: No module named 'research.1'`），应改为 `unittest discover` |
| N4 | 「模型/二进制按原始字节」不成立：UTF-8 JSON 模型被换行归一化，与运行时原始字节摘要语义分叉 |
| N5 | conformance 测试 `#[ignore]` 后无 CI 作业显式 `--ignored` 运行；REPORT 的 5/5 结论只看仓库外日志 |
| N6 | `corrupt_state_is_rejected_and_previous_good_is_kept` 实际因 schema 不匹配被拒，未验证同 schema 内容损坏 |
| N7 | CI 从不向检查器传 `--expect-source-sha`；新语义只有手工/文档路径，浅克隆下会 fail-closed |
| N8 | `protocol-dev-v17.json` 的 `max_model_bytes=131072` 与运行时/发行协议 65536 不一致 |
| N9 | `stable-package.json` 的 `runtime_binary.sha256`、`files[]` 不被检查器校验；`default_off.command` 含开发机绝对路径 |
| N10 | 报告生成器硬编码 24,123/45,511/81/6，协议变更后文字会失真 |
| N11 | `previous` 快照只在第二次成功持久化后才存在，首次写入即损坏时无「上一份可用快照」可回滚 |

## 六、本地实跑清单（Linux，供复核）

| 命令 | 结果 |
| --- | --- |
| `python3 -m unittest discover -s research/1.10-intelligence/tools -p "test_*.py"` | 103 tests OK |
| `python3 -m unittest -v test_portable_lock`（在 tools 目录） | 5 tests OK（断言 fcntl；msvcrt 分支未在本地执行） |
| `python3 -m unittest discover -s scripts/tests -p "test_release_admission.py"` | 24 tests OK |
| `python3 -m unittest discover -s research/1.10-intelligence/realdata -p "test_*.py"` | 30 tests OK |
| `check_evidence.py --mode base`（LF 与 CRLF 工作树各一次） | 均 `BASE RECORD VALID` |
| `--expect-source-sha` 正例 ×2 / 负例 ×2 | 与第 2 节一致 |

Rust 用例未在本地运行（沙箱无 C 编译器）；其结论取自 CI 的
`test (ubuntu-latest/windows-latest/macos-latest/windows-11-arm, stable)`，这些作业均 success。

## 七、结论

- 第三轮的实际状态比第二轮有真实进步：摘要规范化方向正确、`--expect-source-sha` 的正负例都成立、
  迁移证据已从「测试内 migrator」换成生产 `decode`、文档边界更诚实、`release_admission` 收紧。
- 但 **HEAD 的 CI 仍是红的**，且红的正是「Windows 摘要修复」与「新增公开常量」两处本轮改动；
  「修复已由 CI 证实」这一声明不成立。
- 在 B1/B2/B3 修完、并在最终 SHA 上重新跑出全绿（且 skipped 仍不计通过）之前，
  **不具备进入发布门禁的条件**。
