# Zig 原生化收敛、深度整改与主线合并任务

> 执行对象：Trae Goal / Codex 等开发 Agent。以最新 GitHub 源码和可复现的实际测试为准。本文是开发与验收契约，不代表整改已完成。

## 1. 总体目标

| 仓库 | 最终目标 |
| --- | --- |
| `hello-yunshu/rill-ml` | 完善 Zig 打包工具，验收后合并 `main` |
| `hello-yunshu/rill-xray-agent` | 完善 Zig 原生运行时，验收后合并 `main` |
| `hello-yunshu/mira-mouse` | 正式放弃 Zig 重写，清理试点代码及开发残留 |

本轮不扩大 Zig 重写范围，不进行无关架构重构，不追求形式上的原生化覆盖率。目标是安全、稳定、可维护、可持续构建的生产主线代码，而非仅仅通过编译或有限的 smoke test。

允许在满足全部条件后分别通过 PR 合并 `main`。两个项目独立验收，RillML 可先合并。

**禁止发布正式版本、创建正式发布 Tag、发布正式资产、触发下游正式更新。** 合并前检查自动发布工作流；无法保证不触发发布时，先完成发布隔离，不得冒险合并。

## 2. 当前代码基线

| 仓库 | 审计时 main | Zig 候选 HEAD | 候选分支 |
| --- | --- | --- | --- |
| rill-ml | `50175cd54fce` | `59b54fe70ab7` | `trae/agent-b3a7da0eeb3f1515` |
| rill-xray-agent | `bc6dc3e715bb` | `f01f5d715590` | `trae/agent-dd3fefb891e86868` |
| mira-mouse | `1ce860577232` | `7281ab6a590c` | `trae/agent-8ed5ed89aaf442b8` |

开始前重新 fetch，核对最新 main、候选分支、PR、CI、工作树与未提交变更。以上 SHA 仅用于定位审计证据；如 HEAD 已更新，基于最新代码核对问题是否仍然存在，不重复修复已解决的问题，不覆盖其他 Agent 的有效成果，不将旧审计基线覆盖到主线。

审计时 RillML 候选没有可用的 check runs；Rill Xray Agent 的 source gate、RillML remote consumer GNU/musl 成功，但两个 PID1 job 失败。Mira Mouse 的试点未进入当时的 main。

## 3. 统一 Zig 工具链

RillML 和 Rill Xray Agent 使用最新正式稳定版 Zig。上一轮审计指定目标为 **0.17.1**；执行前从官方 https://ziglang.org/download/ 核实该版本及当前最新稳定版，若已更新或指定版本不可获得，采用官方实际可获得的最新稳定版，并在报告记录准确版本与原因。

- 锁定确切版本、官方来源及下载摘要/签名；不使用浮动 `latest`、nightly 或未经验证的镜像。
- 不再维护 Zig 0.14.x、0.16.x 源码兼容层。
- 完整迁移新版标准库、I/O、文件系统、内存容器、线程及构建系统，不仅修改版本字符串。
- 默认生产构建采用 `ReleaseSafe`，覆盖 Debug；禁止使用 `ReleaseFast` 掩盖错误。
- Zig 原生工具链和 RillML 的 `cargo-zigbuild` C 交叉编译工具链职责独立。若现有 Rust 交叉编译链不能安全升级，独立锁定其工具版本，不造成 Rust Runtime 回退。

## 4. Mira Mouse：正式放弃 Zig 重写

### 4.1 技术路线

明确终止 Zig 试点：不再用 Zig 重写 `mira-plugin-cli`、插件打包签名、HID、Runtime、Tauri 或其他产品组件，不增加 Zig 构建依赖，不为已放弃的试点专门重构 Rust CLI 的 HID 依赖。保持既有 Rust、TypeScript、Tauri 技术路线。

### 4.2 清理范围

核对并清理仅属于 Zig 试点的内容：

- `zig-pilot/`、Zig 源码、试点构建脚本、专用 Rust oracle、互验脚本；
- `.zig-cache`、`zig-cache`、`zig-out`、试点二进制、临时数据、测试产物；
- Zig 专用配置、依赖、工作流、文档、环境变量引用、开发任务；
- 专门用于该试点且不再使用的本地 worktree、开发分支及 PR。

原有 Rust 插件工具、正式测试、正常使用的 `MIRA_PLUGIN_CLI` 配置能力不属于清理范围。清理前确认文件归属及工作树是否存在用户未提交内容；不要直接执行全局 `git clean -fdx`，不要删除无关缓存或其他项目的 Zig 工具链。

### 4.3 Git 清理

检查 `trae/agent-8ed5ed89aaf442b8` 相对最新 `main` 的完整差异。

若仅包含废弃试点：不合并；关闭对应废弃 PR；记录最后 SHA；安全删除明确属于本试点的远端、本地分支及不再使用的 worktree。若混有有效开发成果，先分离保护再清理；无法确认归属时保留并报告，不删除。

禁止 force push main、改写公共历史、删除其他正在使用的分支。若 main 本来没有 Zig 试点内容，不制造无意义的空提交。

### 4.4 插件仓库联动

检查 `hello-yunshu/mira-mouse-plugins` 是否存在废弃 Zig 二进制引用、专用发布流程、签名依赖或试点待合并修改。若没有实际改动，记录无需修改，不制造额外提交。保持正式 Rust 插件打包与签名流程正常。

### 4.5 验收

- main 不包含废弃 Zig 实现，产品构建不新增 Zig 依赖。
- 废弃试点 PR、专用分支与本地残留已按归属清理。
- Rust 插件工具、插件发布链路、既有用户与正式版本不受影响。
- 仅运行受影响范围的必要回归，不重复做整个 Mira Mouse 的全面审计。

## 5. RillML：完善 Zig 打包工具

### 5.1 最终架构

Rust 保留模型推理、WASM Runtime、Handler 执行、Release Index 签名/验证、原 `rill-pack` 参考实现。Zig 负责 `create`、`verify` / `inspect`、`create-handler`、`inspect-handler`、包格式解析、canonical JSON、ZIP、Ed25519。

本轮不重写核心、不改变现有公共协议。Zig 成为普通打包构建入口默认实现，Rust 保留显式参考与回退。正式发布资产生成及 Release Index 签名暂沿用 Rust，避免修改已存在的发布摘要契约。对于 Zig CLI 不支持的 `sign-index` / `verify-index`，明确保留 Rust 路径与文档，不让普通入口无声丢失既有能力。

### RL-01：强制 Zig CI（P1）

现有 `--impl auto` 可能回退 Rust 后通过。新增真正的 Zig 专项 CI：

- `scripts/build-rill-pack.sh --impl zig` 强制构建；验证实际产物身份及 manifest 中的 implementation。
- 独立构建 Rust Reference；使用当前源码，不以旧缓存或现成二进制代替实际构建。
- 校验工具版本、目标架构、产物摘要；禁止将 Rust 回退计为 Zig 通过。
- 普通用户入口可保留 auto 回退，正式 Zig 合并门禁不得隐式回退。

### RL-02：等价测试假通过（P1）

重点：`scripts/rill-pack-parity.sh`。现有关键命令失败后可能继续、空输出可能被视为等价，SKIP 不一定导致失败。

新增 `--strict` 模式（目前不能假定已存在）：检查每个关键命令退出码、输出文件存在且有效、预期内容及数目；两个失败程序的空输出绝不能通过；必要测试零 SKIP；缺少 Zig、Rust Reference 或 oracle 直接失败；记录实际二进制 SHA256；负向测试必须验证失败类别，不将崩溃视为成功。保留至少 120,000 个浮点序列化差异样本，补充异常与边界输入。

### RL-03：JSON 重复字段契约（P1）

重点：`tools/rill-pack-zig/src/json.zig`、`rill_pack.zig`；参考 `crates/rill-runtime/src/package.rs`、`handler_package.rs`。

Zig 通用解析器后者覆盖前者，与 Rust `serde_json::Value` 可一致，但强类型 Manifest / Checksums 可能拒绝重复字段。区分通用数据和强类型协议文档，在类型验证前保留重复字段信息并按参考契约检查；不得无条件更改普通模型 JSON 语义。增加重复字段、重复未知字段、签名结构异常的 Rust↔Zig 对照测试。

### RL-04：UTF-8 与 JSON 健壮性（P1）

检查原始字符串字节路径及文档级校验，补齐非法 UTF-8、截断字符、过长编码、孤立代理项、控制字符、深层嵌套、非法浮点、超大整数、重复键、大对象资源消耗测试。合法输入 canonical / pretty JSON 字节契约保持一致。

可优先采用新版 Zig 标准库，但必须通过实际差异测试证明行为正确，不能凭 API 名称认定等价。

### RL-05：ZIP 解析与资源安全（P1）

重点：`tools/rill-pack-zig/src/zip.zig`（尤其中央目录与 Local Header），`rill_pack.zig`（归档限制）。

修复/验证：EOCD 结构一致性、Central Directory 声明范围、Local Header 一致性、偏移量与长度溢出（尤其 32 位）、文件数量限制生效时机、压缩比及实际解压长度、CRC32、重复条目、ZIP64 支持边界、目录项、路径、资源耗尽。

尽早执行数量及资源限制，避免先解析完整恶意目录再拒绝；避免不必要的二次复杂度遍历。优先可信标准库组件，但不破坏包格式。对于 Rust 与 Zig 的异常输入差异，区分既有兼容行为与应由双方共同收紧的安全规则，不能擅自接受 Rust 明确拒绝的包。

### RL-06：CLI 契约完整性（P1）

重点：`tools/rill-pack-zig/src/main_rill_pack.zig` 与 Rust Clap CLI。

检查子命令参数白名单、未知参数、重复参数、必填项、缺失值、`--help`、`--version`、退出码、stdout/stderr、已有脚本的实际命令格式。帮助文本不必逐字相同，行为必须兼容。检查输出文件写入原子性及失败残留，避免产生不完整的签名包。不得泄漏签名种子。

### RL-07：SemVer 比较（P2，合并前修复）

重点：`tools/rill-pack-zig/src/semver.zig`。修复超过固定整数宽度的纯数字预发布标识符被当成字符串比较的问题。先比较数字长度，再比较同长度字典序，不依赖固定宽度整数转换。与 Rust `semver` 差异测试。

### RL-08：CI 触发路径（P1）

检查 `.github/workflows/cross-platform.yml`、`linux-musl.yml` 及相关 gate；加入 `tools/rill-pack-zig/**` 和必要构建/测试配置路径。仅修改 Zig 源码也必须触发对应验证；普通文档变更不必触发所有跨平台测试。

### RL-09：发布资产契约（P1）

Zig/Rust 可能生成签名内容一致但 DEFLATE 容器字节不同的 ZIP；不要求不同压缩器生成整包字节完全相同，不混用文件 SHA256，索引绑定实际生成资产。正式资产继续可信 Rust 路径，不修改已发布资产及摘要。

使用公开历史签名模型包及 Handler 包开展双向验签，检查合法资产兼容性、错误密钥、篡改、Ed25519 严格性差异。严格验证差异需有明确安全决策及测试，不要求接受不合法签名。测试只使用测试密钥；不需要生产私钥，不将真实私钥提交到仓库或日志。

### RL-10：性能与体积（P2）

优化静态二进制体积、构建耗时、JSON 内存分配、ZIP 处理、临时内存；测试辅助程序与正式产物隔离。原试点 musl 产物较 Rust 大，需如实记录。正确性优先，不强制所有指标超越 Rust，不关闭安全检查。

### 5.2 RillML 验收

- 最新稳定 Zig Debug / ReleaseSafe 实际构建。
- Zig ↔ Rust 双向严格互验、历史签名资产验证、关键测试零 SKIP。
- JSON、ZIP、SemVer、CLI 正负向及模糊测试；修复全部 P1 和 SemVer 差异。
- 依据现有 `platform-support.toml` 和正式支持契约做跨平台回归，不扩大平台承诺。
- Rust Runtime、Handler、Release Index 无回退。
- 路径触发正确，源码与产物身份可追溯，必要 CI 通过。
- 平台实际实现必须如实标记，Rust 平台通过不得冒充 Zig 平台通过；未验证的平台明确限制，必要平台门禁不得跳过。

满足全部条件后独立创建 PR 并合并 `main`，不发布正式版本。

## 6. Rill Xray Agent：原生运行时正式整改

### 6.1 最终架构

| 组件 | 本轮主线实现 |
| --- | --- |
| Runtime | Zig |
| Agent | Zig |
| Auto Evaluate | Zig |
| Root Policy | Zig，严格权限验收 |
| Apply | 保留完整 Python 执行器 |
| 操作员 CLI | Python |
| RillML 生命周期管理 | 保留现有可信实现 |

不追求完全移除 Python。Apply 低频且权限敏感，当前 Zig 执行器尚未完成，不得进入正式执行入口；可以隔离研究代码或清理无维护价值的未完成实现。保留 Python 的必要回退与参考能力。

### RX-01：生产 IPC 鉴权（P0）

审计时两个 PID1 job 均为 54 PASS / 32 FAIL：

- Ubuntu 24.04：https://github.com/hello-yunshu/rill-xray-agent/actions/runs/49307412677/job/151715499487
- Debian 12：https://github.com/hello-yunshu/rill-xray-agent/actions/runs/49307412677/job/151715498715

日志反复出现 `forbiddenPeer` / `peer uid not allowed`，升级无法恢复 `observe-only` 工作模式。

直接原因：`zig/src/runtime_service.zig` 仅从命令行构建 UID allowlist，而 `systemd/rill-xray-agent-runtime.service` 未传入 UID；Python `peer_auth.py` 原本动态解析 root、当前进程 UID、服务账户及额外授权操作员。

恢复生产动态 UID 解析及原有授权契约。合法 root / 服务身份可访问，未授权拒绝，显式空列表拒绝全部访问，`SO_PEERCRED` 获取失败 fail-closed。区分未配置与显式空列表，不硬编码服务账户 UID，不用 `--allow-open` 修复生产鉴权。

修复后完整重跑两套 PID1；不能假定 32 项失败均由此导致，逐项关闭剩余问题。

### RX-02：审计链完整性（P0）

重点：`zig/src/audit.zig`、`health.zig`。现有检查点以文件名、长度、序号、链头为主，历史内容等长变化可能不被发现；运行中 `verify()` 可能直接返回缓存。

- 恢复原有完整性契约；区分完整验证与增量验证，不能将后者无条件宣称为前者。
- 检查点不能无条件替代历史内容验证；索引损坏、丢失、内容异常时重新完整校验。mtime/长度不能单独作为完整性证明。
- 运行中异常需被检测，完整性失败时阻止推荐/应用，高风险操作前满足原安全验证契约。
- 处理跨进程写入、Python 回退、缓存失效、旧事件重复提交、提交与索引更新的崩溃顺序。
- 如增量算法暂无法证明安全，生产先采用完整验证；不得降低检查强度来获得性能数字。

测试：检查点建立后同长度历史内容修改、运行中损坏、segment 替换、截断与追加、索引异常、链尾不完整写入、重复事件、断电/SIGKILL、Python 与 Zig 交替运行。

### RX-03：WAL 恢复（P0）

重点：`zig/src/operation.zig`，对照 `python/rill_xray_agent/operation.py`。当前 `recoverOne` 多处 `catch {}` 可能吞掉状态写入、Ledger 修复、审计事件提交失败并仍删除 intent、报告 recovered。

关键错误必须传播；未完整恢复不得删除 intent 或生成错误 terminal；unresolved 保留可诊断原因，后续危险操作保持全局隔离；状态、Ledger、audit、必要持久化全部完成后才 recovered。检查目录 fsync、删除、恢复顺序及操作 ID / 恢复路径的合法性。恢复应有明确互斥边界，避免与执行事务竞态。

全阶段故障注入：intent、state commit、ledger commit、audit event、terminal commit、intent cleanup；覆盖 ENOSPC、权限异常、只读文件系统、I/O 错误、SIGKILL、重启。与 Python 恢复语义对照，不得清除测试现场来制造成功。

### RX-04：Ledger 指针生命周期（P0）

重点：`zig/src/runtime_service.zig`。初始化时 `OperationLog.init(..., &rt_state.ledger)` 引用局部对象，随后复制 `rt_state` 到最终服务对象，存在悬垂指针风险。

先创建稳定地址的服务状态，再初始化内部引用；明确所有权、生命周期；检查类似跨模块指针、slice、缓存引用。Debug / ReleaseSafe 及长期请求验证，不依赖临时局部对象地址。

### RX-05：RillML 安装身份验证（P0）

`rillmlStatus()` 目前可能仅凭 `state.json.currentVersion` 报告 `active`、`verified=true`。恢复 Python `RillMLRuntimeManager.native_status()` 的可信契约：安装 Manifest、二进制及必要文件 SHA256、版本、目标架构、libc、Runtime API、发布资产身份、安装树完整性；缺失、损坏、无法验证应 unavailable，不得把版本字段等同于验签成功。

允许复用原可信组件，避免重新发明不完整验证链。RillML 继续消费外部预编译依赖，不擅自在 Agent 内构建 RillML。

### RX-06：常驻服务内存（P1）

明确进程级分配器与请求级 Arena，检查响应对象、JSON、UUID、路径、序列化、文件读取、状态、缓存及 worker 生命周期；请求结束释放临时资源，长期缓存有容量上限与失效/释放机制。不得使用空 `releaseAlloc` 或无界 Arena 掩盖泄漏。

至少 100,000 次混合 IPC 请求与 12 小时持续运行；并发读写、周期状态更新、长审计链；记录 RSS 曲线、文件描述符数、线程数；区分正常预热缓存增长与持续无界增长。固定测试条件，记录采样方法和负载。

### RX-07 / RX-08：IPC 超时及优雅退出（P1）

重点：`zig/src/ipc.zig`、`main_runtime.zig`。原 Python socket 有 5 秒超时并等待工作线程；Zig 当前阻塞 read/write、detach worker 后直接释放 Server。

恢复至少等价的有界读写超时、请求总生命周期、消息体积及并发额度；避免慢连接占满槽位；停止接收新请求，安全完成或隔离正在执行的事务，等待工作线程结束后释放 Server/共享对象及 socket。拒绝路径也不得无限阻塞。

测试空连接、慢连接、超大消息、部分帧、断开、并发饱和、退出时存在活动事务、重启恢复。禁止 worker 访问已释放对象。

### RX-09：并发安全（P1）

已有 WAL 和审计文件锁不等于所有共享状态安全。检查 AuditLog 缓存、OperationLog、RuntimeState、ClosedLedger、AutoPolicy、RouteHistory、access-log 追加及轮转、退出协同。

采用明确进程内同步与单写者事务模型，保留跨进程文件锁，记录锁顺序、避免死锁；日志追加/轮转需要原子性或等价同步保障。不引入不必要的复杂无锁算法。

### RX-10：跨架构安装（P1）

当前通用 `rill_payload` 含 x86_64 ELF，其他架构存在独立构建资产但安装选择不完整。建立 x86_64-linux-musl、aarch64-linux-musl、arm-linux-musleabihf 对应目标映射（以实际正式平台契约为准）。

按架构选择、校验版本与 SHA256、资产身份及执行能力；不支持的架构明确拒绝或使用已验证 Python 回退。安装、升级、启动、健康检查、失败回退、卸载构成完整事务。QEMU 不只测 `--help`、health；覆盖实际受影响的安装及调用路径。ARM ABI 必须与目标一致。

OpenWrt musl 可执行不等同于完整 procd/UCI 安装支持；没有正式契约不得将跨编译宣称为 OpenWrt 产品支持。

### RX-11：恢复完整 Apply（P1）

正式 Apply 入口恢复完整 Python 实现，或可信调度层调用原实现；`native_executor_unavailable` 不得成为正式能力回退。保留 Release Gate、Root Policy Gate、Generation Gate、Spool 校验、Root Transaction、幂等及恢复回滚。

生产 Release Capability 锁定不代表可以省略解锁路径测试。仅在隔离环境验证允许执行时的行为，禁止在真实生产宿主擅自解锁危险能力。

### RX-12：文件及权限安全（P1）

重点：`zig/src/fsutil.zig`。先检查 symlink 再普通 open 存在竞态；I/O 异常可能被当作不存在。重点保护 Root Policy、WAL、Audit、Apply Spool、RillML 安装树、可信 Manifest、锁文件、权限敏感目录。

使用适当的 NOFOLLOW、目录描述符相对操作、打开后类型/所有权验证；区分缺失、无权限、损坏及 I/O 错误；不能把不可读目录当作空目录，不能吞掉安全关键错误。仅针对权限敏感路径整改，避免无关重构。

### RX-13：升级与回退（P1）

验证 Python 正式主线 → Zig、Zig → Python 回退、Zig → 后续 Zig。保留状态、原工作模式、连续审计链、WAL、Ledger、配置；升级失败恢复原服务与有效数据。

不要求兼容多个旧 Zig 开发包，但必须保护已存在的正式 Python 主线用户及数据。不得通过清空数据目录实现升级通过。

### RX-14：正式 Zig CI 与资格证据（P1）

新增真正源码构建门禁：最新稳定 Zig、Debug / ReleaseSafe、单测、Python ↔ Zig 等价、IPC 并发、WAL 故障注入、审计链异常、多架构构建及执行、Ubuntu 24.04/Debian 12 PID1、安装/升级/回退、源码与产物身份校验。

禁止将 Python Source Gate 成功视为 Zig 通过；禁止删除、弱化或跳过原有门禁。两个 PID1 CI 必须恢复全通过。

Canonical Qualification Subject 若需要外部正式资产或签名，使用实际可信材料重建对应提交的资格证据；缺失时如实报告并阻止依赖该证据的合并。不得伪造签名、借用不对应当前提交的旧证据，或把实验结果表述为正式资格。

### RX-15：产物与分发体积（P2）

优化 CI 可复现构建、按架构分发、非必要二进制副本、统一 Manifest 与 SHA256、辅助工具隔离；不提交缓存及无意义的中间产物。

遵守现有宿主集成、Canonical Manifest、`PACKAGE_SHA256SUMS`、bundle 及上下游资产同步契约，不因减少体积而破坏安装链，不改写 Git 历史。

## 7. 性能验收

以下是原试点报告中的参考数据，不代表已独立复现：

| 指标 | Python 基线 | 原 Zig 试点 | 优化预算 |
| --- | ---: | ---: | --- |
| 启动 | 108.70 ms | 5.19 ms | 尽量 ≤20 ms |
| 空载 RSS | 23.14 MB | 1.77 MB | 尽量 ≤5 MB |
| 10k 审计追加 | 123.75 ms | 7.80 ms | 尽量 ≤20 ms |
| 10k 全量验证 | 95.98 ms | 599.37 ms | 尽量接近或优于 Python |
| 热状态 health | 92.54 ms | 1.65 ms | 同等安全语义下保持低延迟 |

同时记录长期内存、线程和文件描述符稳定性。相同设备、数据集、编译条件和安全语义下比较；分别记录语言收益与算法收益。若安全与性能冲突，以安全为先。上述数字是优化预算而非允许牺牲正确性的硬性门禁；如指标无法复现或原始报告单位/场景不同，说明并给出真实数据。

## 8. 可用环境与自主解决阻碍

| 环境 | 建议分工 |
| --- | --- |
| Ubuntu `.223` | Zig/Rust、Docker、QEMU、Linux CI 复现、故障注入、长期运行 |
| Windows `.87` | Hyper-V Linux 虚拟机、隔离测试及补充平台验证 |
| MacBook Pro 本机 | RillML macOS 构建、工具开发、补充测试 |
| GitHub Actions | 强制 CI、当前源码构建、主线合并资格 |
| 可用 OpenWrt 测试设备 | 仅在具备访问条件时做资源受限及实际受支持能力验证 |

不要求本机优先或所有测试集中一台机器；按现有资源和实际可用性选择。主动检查 SSH、工具链、权限、容器/虚拟机；单一环境缺失依赖时切换其他已有环境，在授权测试环境补齐依赖，利用 Docker、QEMU、Hyper-V 或 GitHub Actions 解决阻碍。不得擅自获取生产权限、破坏宿主配置、暴露密钥。

环境阻碍无法解决时，明确影响的验收项与证据，不将未执行项目标记为通过，不绕过必需门禁。已有证据有效、覆盖充分且对应最终代码时复用，不做无意义重复审计。

## 9. 执行顺序与并行策略

允许使用子 Agent 并行独立仓库，每个仓库有明确负责人及整合机制，避免多个 Agent 修改同一文件。

1. Mira Mouse 试点清理。
2. 两个项目迁移最新稳定 Zig。
3. RillML 协议、解析、CLI 与严格互验门禁整改。
4. Rill Xray Agent P0 鉴权、审计链、WAL、Ledger、RillML 身份验证。
5. Agent IPC、并发、内存、安装、升级回退及资格验证。
6. 受影响范围回归、故障注入、长期稳定性与性能验证。
7. 整理代码、构建产物、文档和真实证据。
8. 分别创建 PR，满足条件后合并对应 main，并检查合并后的必要 CI。

两个仓库独立推进，不需要强制同步合并。RillML 可以先完成；Agent 不因 RillML 已合并降低自身门禁。

## 10. 合并前硬性条件

### RillML

- [ ] 最新稳定 Zig 实际 Debug / ReleaseSafe 构建成功，锁定可信工具链。
- [ ] RL-01 至 RL-09 合并阻断问题关闭，SemVer 差异修复。
- [ ] 严格双向互验全部通过，必要测试零 SKIP。
- [ ] 历史签名资产验签、异常输入、差异及模糊测试通过。
- [ ] Rust 核心及现有正式平台支持无回退。
- [ ] 必要 GitHub CI 通过，证据与最终 HEAD 一致，无未解释安全差异。
- [ ] 正式发布链路未改变，自动发布隔离已确认。

### Rill Xray Agent

- [ ] RX-01 至 RX-05 全部关闭。
- [ ] IPC、内存生命周期、并发及文件权限问题关闭。
- [ ] WAL 全阶段恢复及审计链完整性测试通过。
- [ ] Ubuntu 和 Debian PID1 全部通过，原必要安全门禁全部通过。
- [ ] 多架构实际安装、升级、回退与卸载验证通过。
- [ ] Python Apply 完整，解锁路径仅在隔离环境测试通过。
- [ ] RillML 可信安装状态验证正确。
- [ ] 100,000 次混合请求及 12 小时稳定性测试通过。
- [ ] 源码、分发二进制与必要资格证据身份一致。
- [ ] 自动发布隔离已确认。

### Mira Mouse

- [ ] Zig 试点正式终止，无废弃 Zig 代码进入 main。
- [ ] 无废弃 Zig 构建依赖、专用试点残留、废弃 PR 或无必要的试点分支。
- [ ] 原 Rust 工具与产品功能、插件链路正常。
- [ ] 未误删其他有效代码、未提交变更或在用分支。

## 11. Git 操作及发布限制

- 不 force push main、不绕过保护规则，通过独立可审查 PR 合并。
- 合并前重新确认最新 main；主线变化时重新整合并做必要增量回归，证据绑定最终待合并 HEAD。
- 合并后确认 main 的必要 CI，发现回归按既有安全流程处置。
- 不发布正式版本、Release、正式 Tag，不提高正式版本号触发发布，不触发正式下游包更新。
- 检查 `auto-release`、`pipeline` 以及下游同步工作流；必要时先隔离发布触发，仍无法确保安全则保持 PR 不合并。
- 任一关键门禁失败、缺少必要资格证据或缺乏合并权限时，保留分支与 PR，明确阻碍，不强行合并。

## 12. 最终交付

每仓库分别提交简洁可验证的报告：初始与最终 SHA、实际 Zig 版本、整改编号与源码位置、改动范围、已关闭及未关闭问题、实际环境、测试命令/结果、CI 链接、性能对比、是否具备合并资格、PR 地址、实际合并状态、正式发布状态。

Mira Mouse 额外记录清理的文件/配置/分支/PR、最后试点 SHA、插件仓库是否需要修改、有效成果保护情况、主线 Rust 技术路线保持情况。

不生成大量重复审计文档，以源码、真实测试与 CI 证据作为完成依据。最终状态：RillML 与 Rill Xray Agent 在全部门禁满足后合并 main；Mira Mouse 完成试点清理；三个仓库均不发布正式版本。未达到条件的仓库保持未合并并给出明确阻碍及可执行的后续事项。

---

## 附录：Trae Goal 模式启动词

将本文件保存为 `ZIG_MAINLINE_CONVERGENCE.md`，在 Trae Goal 模式使用下列启动词：

```text
/goal

完整执行 ZIG_MAINLINE_CONVERGENCE.md 中的跨仓库开发任务。

本轮目标是 Zig 技术路线收敛，而非扩大重写范围。

1. RillML：采用官方最新稳定 Zig（核对文档目标版本），修复全部合并阻断问题，完成严格双向互验、跨平台及 CI 验证，满足条件后合并 main。
2. Rill Xray Agent：采用同一稳定 Zig，重点修复生产鉴权、审计链完整性、WAL 恢复、Ledger 生命周期、内存、IPC、跨架构安装、升级回退及可信 RillML 安装验证。保留完整 Python Apply，满足全部安全门禁后合并 main。
3. Mira Mouse：正式放弃 Zig 重写，不合并试点代码；确认没有其他有效成果后，安全清理废弃分支、PR、试点源码及构建残留，确保 mira-mouse-plugins 不受影响。

允许使用子 Agent 并行开发。充分利用 Ubuntu .223、Windows .87、MacBook Pro 本机、GitHub Actions 及其他可用测试环境；不要因单一环境受阻而停止整个任务。

以最新 GitHub 源码为基准，不重复修复已解决问题，不覆盖其他 Agent 的有效成果，不进行无意义重复审计。先保证功能、安全和持久化契约，再优化性能。禁止通过跳过测试、弱化门禁、吞掉错误或隐式回退 Rust 制造通过结果。

满足合并条件后分别通过 PR 合并主线，任何关键门禁未关闭时不得强行合并。严禁发布正式版本、创建正式发布 Tag、触发正式资产发布或下游正式更新。检查自动发布触发条件，确保合并不会意外发布。

持续自主推进开发、测试、问题修复及验收，直至达到文档规定的完成条件；提交与最终 HEAD 一致的真实、可复现证据，无法完成的事项必须明确记录阻碍。
```
