# RillML 1.9.0 最终发行轮（v9.1 契约）执行报告

- 日期：2026-12-16（Asia/Shanghai）
- 发行源：`main` @ `b870180477371b887e5a209e8270a9d3b642b351`
- Tag：`v1.9.0`（annotated `02d6de43…` → `b870180`），Release 发布于 `2026-12-16T14:59:03Z`
- 最终状态：**RELEASED_PARTIAL** —— v1.9.0 已公开出版（不可变 Tag、22 个资产、4 个 crate），但 stable 频道指针未推进，因为 `riscv64gc-unknown-linux-gnu` 的外部宿主冒烟可复现失败。

## 1. 本轮实际执行链

### 1.1 发行身份重建（这是本轮的主要工作量）

原候选 `21a8420` 在维护者轮换发布者密钥后失效，`main` 依次前进，每次前进都使“同 SHA 门禁 + 预检摘要”绑定作废。本轮逐一定位并修复了三个真实缺陷：

| 提交 | 原因 | 结果 |
|---|---|---|
| `7883696` | 维护者的 4 个 `[skip ci]` 提交使 `b6e29fc` 上不存在 push 触发的 CI/Security/Cross-Platform；`scripts/release_admission.py` 只接受 `event=push` 且 `headBranch=main` 的运行，Security audit 又是强制门禁 | 追加一条 CHANGELOG 事实记录（密钥轮换），使该 SHA 具备可用的三条 push 门禁 |
| `7cf366e` | PREPARE 在“收集运行时第三方许可证”处失败关闭：`windows-link 0.2.1`、`windows-sys 0.61.2` 是 Windows-only 依赖，Linux 宿主不会解包其源码，且其归档内许可证文件名为小写 | 在 `scripts/release-licenses/UPSTREAM_SOURCES.json` 中按精确字节钉住这两个版本的 `license-mit` / `license-apache-2.0`（含归档 sha256 记录），并同步更新 `scripts/tests/test_release_licenses.py` 的来源计数断言 |
| `b870180` | PUBLISH 的 `verify-prepared` 用 `.name` 比对工作流名，但 `pipeline.yml` 设有 `run-name:`，运行 API 的 `.name` 实际是 “Prepare v1.9.0” | 改为按 `.path == .github/workflows/pipeline.yml` 识别，语义更准确 |

维护者自身的三次提交（`9f03d77` 轮换密钥、`02e8ce0` 重命名 key id 并加历史密钥回退、`c456359` 将轮换密钥绑定到备份种子）被保留未改动，仅在其后追加上述修复。

### 1.2 同 SHA 门禁（`b870180`）

| 工作流 | 运行 | 结果 |
|---|---|---|
| CI / Release | 49799567234 | success（attempt 1） |
| Security audit | 49799567356 | success |
| Cross-Platform Verification | 49799567230 | success |
| Linux musl Stable（补充） | 49799567216 | success |
| Docs（补充） | 49799567281 | success |

预检快照：[PREFLIGHT_b870180.json](file:///workspace/rill-ml-ty10wer0/release-evidence/PREFLIGHT_b870180.json)，sha256 `8a8e98a0178b3733c3b3bc80a71d31edcf9a029f93024088d1c645ffea76740d`，仓库变量 `RILLML_PREFLIGHT_SHA256` 已设为该值（发行期间曾临时移除该变量以阻止 Auto Release 抢跑派发，发行后已恢复）。`release-scope.json` 仍为 `4dd4f3f5…`，`release_scope.py` 在新 SHA 上可逐字节复现，发行闭包未变。

### 1.3 PREPARE（受保护环境 `rillml-release-prepare`）

- run `49807761586`，attempt 1 因 macOS aarch64 作业被跑步机取消（步骤列表为空，非代码问题）而失败；attempt 2 只重跑该作业后整体 success。
- 18 个运行时目标全部构建成功，签名与验签完成，`PREPARED_ASSETS.json` 共 26 条记录。
- 制品摘要 `a56316973b83dbd321180090faa3113acafca2a3ba73ba4e58515a956ab267cc`；本轮在独立沙箱把 73 MB 制品按分片重新下载并重算，摘要一致。

### 1.4 PUBLISH（受保护环境 `rillml-release-publish`）

- run `49825669831`：admission success → verify-prepared success（sha256 绑定 `a563169…`）→ 批准后创建 Tag、上传 22 个资产、发布 4 个 crate。
- 发行后验证：15 个逐目标宿主冒烟中，`riscv64gc-unknown-linux-gnu` **可复现失败**（attempt 1 与 attempt 2 均 7/8 通过，`handshake` 阶段运行时关闭 stdout，stderr 为空）。
- 因该作业失败，`Promote verified signed index pointer` 与 `Notify OpenWrt feed` 按设计被跳过，stable 指针未推进。

## 2. U7 公开发行物验收

证据：[u7/U7_VERIFICATION.json](file:///workspace/rill-ml-ty10wer0/release-evidence/u7/U7_VERIFICATION.json)、[u7/PREPARED_ASSETS.json](file:///workspace/rill-ml-ty10wer0/release-evidence/u7/PREPARED_ASSETS.json)、[u7/stable-index.json](file:///workspace/rill-ml-ty10wer0/release-evidence/u7/stable-index.json)

- **下载与哈希**：从公开 Release 实下 9 个资产（索引、SBOM、许可证包、模型包、handler 包、macOS 清单、linux-x86_64 运行时），全部与冻结清单**逐字节一致**（9/9，0 不匹配）。
- **运行**：`rill-runtime-1.9.0-linux-x86_64 --version` → `rill-runtime 1.9.0`；其 sha256 `23db478d6cf961a93b214ae73c86dcf112740c102df914f65f5f7441fdb617a0` 同时出现在冻结清单与签名索引中。
- **签名索引**：`stable-index.json`（channel `stable`，15 条 artifact，`publisherKeyId = rillml-examples-2026-002`）用 Python 按 `rill-pack verify-index` 的完全相同路径（`canonical_json` = 递归键排序紧凑 JSON，Ed25519 `verify_strict`）独立验签 **PASS**。
- **crates.io**：`rill-handler-api` / `rill-runtime-protocol` / `rill-ml` / `rill-runtime` 的 `1.9.0` 归档均 HTTP 200。
- **未验证**：本沙箱无原生 C 工具链（无 gcc/cc/clang、非 root、apt 不可用），zig-cc 变通方案编译 `rill-runtime` 失败，故本地 `cargo install rill-runtime@1.9.0` 未能完成；同 SHA 的 CI `cargo install` 冒烟通过、PUBLISH 也逐 crate 重建并与冻结归档做了字节比对。

## 3. 门禁结论

M01–M06、M08–M10、M13、P10、P13：**PASS**。
M07、M11、M12、M14、M15：**PARTIAL**（原因逐条见 `FINAL_EVIDENCE.json`）。
`RELEASED_AND_CLOSED` 不予声明：stable 指针未推进、riscv64gc 运行时冒烟失败。

## 4. 未决事项

1. **RISCV64-01（唯一新发现的产品级问题）**：已发布的 `riscv64gc-unknown-linux-gnu` 运行时在 QEMU 用户态下握手即关闭 stdout（7/8 通过，stderr 空），两次复现。签名、哈希、打包均正确，问题在运行时行为或仿真假设，需单独排查后才能推进 stable 指针。
2. **SANDBOX-01（证据限制）**：本沙箱无 C 工具链，无法本地复跑 crates.io 安装。

## 5. 与上轮报告的关系

U0–U5 与 U6A 的结论沿用不变（U1 为负结果归档、不晋升不消耗 Holdout；U3 仅保留已合入的摘要复用；U2 Zig 分工由同 SHA 跨平台门禁覆盖）。上一版的 `BLOCKED_NOT_RELEASED` 阻断（缺少 `RILL_SIGNING_KEY_HEX` / `CARGO_REGISTRY_TOKEN`）已由维护者解决，本轮改为定位并修掉三个发行流水线自身缺陷后完成出版。
