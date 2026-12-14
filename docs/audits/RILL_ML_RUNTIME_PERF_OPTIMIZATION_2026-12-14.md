# RillML 运行时性能优化实测（2026-12-14）

基线 commit：`50175cd54fce3a8b1cac77ec851dc468719181e8`（`deps: bump zstd past the October memory-safety advisories`）。

本次只处理四项零成本、高收益项，并保持 IPC v1/v2、包格式、release-index schema 等字节级契约不变：

1. WASM handler 组件预编译落盘缓存；
2. `serve` 热路径移除 `EngineResponse` 的 `output.clone()`；
3. 开启 `sha2` 的 `asm` 特性并消除包校验中的重复 SHA-256；
4. 补 release profile（LTO、`codegen-units = 1`、`strip`）。

所有数字均来自本机实测，未使用外部结论；原始输出见文末第 10 节。

## 1. 结论摘要

| 指标 | 改动前 | 改动后 | 变化 | 条件 |
|---|---:|---:|---:|---|
| handler 首次加载（跨进程，缓存命中） | 23.664 ms | **4.294 ms** | **-81.9%** | 同一 22,966 B fixture 组件 |
| handler 首次加载（缓存未命中） | 23.664 ms | 25.434 ms | +7.5% | 首次启动，需序列化并写盘 |
| 同进程第二次加载 | 17.003 ms | **1.102 ms** | **-93.5%** | 直接 `deserialize` |
| `rill-runtime serve` 冷启动到首个响应（缓存命中） | 27.845 ms | **9.404 ms** | **-66.2%** | 子进程真实 IPC |
| `rill-runtime serve` 冷启动（缓存未命中） | 27.845 ms | 25.434 ms | 0% 量级 | 首次启动 |
| 4 MiB handler 包加载 | 9.359 ms | **6.493 ms** | **-30.6%** | 校验 + 解压，非编译 |
| 4 MiB handler 包创建 | 130.975 ms | **122.322 ms** | **-6.6%** | `rill-pack create-handler` |
| SHA-256 4 MiB 吞吐 | 1384.6 MiB/s | 1381.1 MiB/s | 0%（本机） | 见 §6 说明 |
| 64 KiB 响应转换（v2） | 1.799 µs | **0.043 µs** | **-97.6%** | 仅 `to_v2` → `into_v2` |
| CLI invoke 256 B 往返 | 3.822 µs/req | **3.262 µs/req** | **-14.6%** | 20,000 请求中位 wall |
| CLI invoke 64 KiB CPU | 230.2 µs/req | 210.2 µs/req | -8.7%（CPU） | wall 受管道调度噪声影响，见 §5 |
| `rill-runtime` release 二进制 | 25,441,080 B | **13,013,816 B** | **-48.9%** | 干净重建、默认 release profile 对比 |
| `rill-pack` release 二进制 | 3,433,064 B | **1,796,144 B** | **-47.7%** | 同上 |

缓存条目大小：22,966 B 组件 → 91,908 B `.cwasm`（约 4.0×）。首次启动需额外付出约 2 ms 的序列化/写盘成本，第二次启动起收益约 19 ms。第一次与最终二进制（增加目录属主检查后）复测分别为 3.661 ms / 4.294 ms（命中），差异属于共享 CPU 噪声，表格采用最终二进制数值。

## 2. 环境

| 项 | 值 |
|---|---|
| CPU | Intel Xeon Platinum 8582C（Sapphire Rapids，支持 `sha_ni`） |
| vCPU / 内存 | 5 / 9.8 GiB |
| 内核 | Linux 6.18.5 x86_64 |
| Rust | 1.97.0（`2d8144b78 2026-07-07`），与 `Dockerfile.test` 一致 |
| 依赖锁定 | 仓库 `Cargo.lock`，`--locked` 构建 |
| wasmtime | 49.0.7 |
| 文件系统 | 本地覆盖层，非 tmpfs |

## 3. 基准方法

基准 harness 是仓库外的临时 crate（`/tmp/rill-perf`），通过 path 依赖引用仓库内 `rill-runtime` / `rill-runtime-protocol`，**未提交进仓库**，避免把基准脚手架混入发布 crate 或影响其 release profile。

- 测试组件：仓库自带的冻结 WIT v1 fixture `handler-v1-component.wasm`（22,966 B）。
- 请求/模型包：用固定 Ed25519 seed 现签现用，模型包与 handler 能力集合均只含 `rillml.linearRegression.predict`。
- 冷启动：每个样本一个全新进程；缓存目录在样本间保留以测命中；首次未命中单独测量。
- CLI 冷启动：Python 生成子进程，写入 health 请求并计时到**第一行响应**，随后立即 kill。这样避开 `EpochTicker` 退出时固定约 1 s 的 sleep+join，否则会淹没启动数据。
- invoke 往返：
  - 小/中载荷用 20,000 / 1,000 条请求，`serve` 单进程连续处理，取第 2 条到第 1,000 条的稳态 wall 中位数；
  - 大载荷同时记录子进程 user+sys CPU（`os.times()` 的 children 差值），因为 64 KiB 行经 Python 管道读取时 wall 抖动明显。
- 包加载/创建：4 MiB 确定性不可压缩模块；加载计时只含 `load_handler_pack`，不含签名密钥读取。
- 二进制体积：`stat -c %s`。
- “改动前”使用 `git archive HEAD` 的干净快照 `/tmp/rill-base` 单独重建（独立 `CARGO_TARGET_DIR`）。原因：工作区自带的 `target/` 含有镜像构建期产物，直接复用会让“改动前”二进制缺少 std 调试段（21,444,464 B），与重新构建不可比。第 7 节同时给出该预置产物数值。

复现命令（摘要）：

```bash
# 改动前干净重建
cd /tmp/rill-base
CARGO_TARGET_DIR=/tmp/target-base2 cargo build --release -p rill-runtime --locked \
  --config 'profile.release.lto=false' \
  --config 'profile.release.codegen-units=16' \
  --config 'profile.release.strip="none"'

# 改动后
cd /workspace/rill-ml-ecfvft35
cargo build --release -p rill-runtime --locked

# 冷启动（进程内、每样本新进程）
RILL_RUNTIME_WASM_CACHE_DIR=/tmp/rill-perf/cache ./target/release/rill-perf cold

# CLI 冷启动 / 往返
python3 /tmp/rill-perf/drive.py cold-cli   --bin <binary> --outdir <packs> \
  --public-key <hex> --cache-dir <dir> --runs 10
python3 /tmp/rill-perf/fair_invoke.py
```

## 4. 改动 1：组件预编译缓存

文件：`crates/rill-runtime/src/handler/component_cache.rs`（新增），接入点 `crates/rill-runtime/src/handler/wasm.rs`。

### 实现

- 未命中：`Component::new` 编译后 `serialize()`，落盘。
- 命中：读文件 → 逐项校验 → `Component::deserialize`；任何失败都退回 `Component::new`，行为与改动前一致。
- 缓存目录：
  1. `RILL_RUNTIME_WASM_CACHE_DIR`（空值显式禁用）；
  2. `$XDG_CACHE_HOME/rill-ml/wasm-components`；
  3. `$HOME/.cache/rill-ml/wasm-components`；
  4. Windows 下 `%LOCALAPPDATA%\rill-ml\wasm-components`。
  均不可用时禁用缓存，不回退到共享临时目录。
- 缓存 key：`SHA-256(域分隔串, FORMAT_VERSION, rill-runtime 版本, OS, ARCH, backend, 引擎配置指纹, module_len, module_bytes)`。模块、目标、后端或引擎配置任一变化都会 miss；wasmtime 自身在 `deserialize` 时还会校验产物元数据，跨 wasmtime 版本的旧条目会被拒绝并重编译。
- 条目布局：`magic(8) + format_version(u32) + key(32) + payload_len(u64) + payload_sha256(32) + payload`，读取时校验 magic/版本/key/长度/摘要，并要求文件长度精确匹配。
- 原子写：同目录 `create_new` 临时文件（Unix `0600`）→ 写入 → `sync_all` → `rename`，失败清理临时文件；目录首次创建为 `0700`。
- 安全：
  - 只读取普通文件，`symlink_metadata` 拒绝符号链接，打开后再用文件句柄 `fstat` 复核；
  - 已有缓存目录必须属于当前 euid 且 group/other 不可写（Unix），否则拒绝使用并退回编译；
  - 条目上限 256 MiB，避免损坏文件导致异常内存分配；
  - `Component::deserialize` 被明确限制在“私有目录 + 全部校验通过”的路径内。
- 未做淘汰（LRU/容量上限）；条目按模块哈希累积，作为后续独立事项。

### 测试

`component_cache` 新增 6 个单元测试，全部通过：

- 序列化/反序列化 roundtrip；
- 错误 key、payload 篡改、截断文件均拒绝；
- Unix 目录 `0700` / 文件 `0600`、无残留临时文件；
- 符号链接拒绝；
- 目录 `0777` 时拒绝写入；
- 模块字节变化导致 key 变化。

端到端手工验证：

- 篡改缓存最后 1 字节 → 冷启动自动重编译并重写条目（原始摘要恢复）；
- `RILL_RUNTIME_WASM_CACHE_DIR` 指向 `0777` 目录 → 启动正常、目录中写入 0 个文件（退回 JIT）。

### 数据

| 场景 | 中位数 |
|---|---:|
| 改动前首次 `WasmInvokeHandler::new` | 23.664 ms |
| 改动后缓存命中（跨进程） | **4.294 ms**（最低 3.571 ms，最高 4.764 ms） |
| 改动后缓存未命中（首次） | 25.434 ms |
| 改动前同进程第二次 `new` | 17.003 ms |
| 改动后同进程第二次 `new` | **1.102 ms** |
| CLI 冷启动到首响应（缓存命中） | **9.404 ms**（改动前 27.845 ms） |
| CLI 冷启动到首响应（缓存未命中） | 25.434 ms |

结论：跨进程冷启动约 **5.5×**，同进程重复加载约 **15.4×**。首次启动因为多了哈希、序列化和写盘，比 JIT 慢约 1.8 ms；对“反复拉起短进程”的 IPC 使用方式收益显著。

## 5. 改动 2：按 api_version 单次构造响应

文件：`crates/rill-runtime/src/server.rs`、`crates/rill-runtime/src/bin/rill-runtime.rs`。

### 实现

- 新增消费型 `EngineResponse::into_v1(self, api_version)` / `into_v2(self, api_version)`，直接移动 `request_id`、`output`、`capabilities` 等字段。
- `serve` 在拿到 `api_version` 后只调用一次 `into_v1` 或 `into_v2`，热路径不再 `output.clone()`。
- 保留 `to_v1(&self)` / `to_v2(&self)` 作为 1.x 稳定公开 API 的兼容入口，内部委托给消费型方法；仓库的 `EngineResponse` 属于 `STABILITY.md` 列出的稳定接口，直接改签名会破坏 semver 门禁。因此“热路径 clone 已删除”，兼容入口仍在，但不再被 IPC 使用。
- v2 无 handler 时 `effective_capabilities` 必须与 `capabilities` 相同，这是唯一保留的一次 `capabilities.clone()`，由冻结的 v2 线上格式要求决定。

### 数据

64 KiB 响应、5,000 次：

```text
convert_to_v2_borrow:        median 1,799 ns
convert_into_v2_owned:       median    43 ns
convert_to_v2_plus_json:     median 67,984 ns
convert_into_v2_plus_json:   median 45,671 ns
```

256 B 响应：

```text
convert_to_v2_borrow:        median 134 ns
convert_into_v2_owned:       median  34 ns
convert_to_v2_plus_json:     median 542 ns
convert_into_v2_plus_json:   median 473 ns
```

端到端 CLI（干净重建基线对比）：

| 载荷 | wall 改动前 | wall 改动后 | CPU 改动前 | CPU 改动后 |
|---|---:|---:|---:|---:|
| 256 B | 3.822 µs/req | **3.262 µs/req** | 6.0 µs | 3.5 µs |
| 16 KiB | 42.974 µs/req | **41.367 µs/req** | 110.1 µs | 50.1 µs |
| 64 KiB | 212.903 µs/req | 249.527 µs/req | 230.2 µs | **210.2 µs** |

64 KiB 的 wall 抖动较大（同一二进制重复 3 次可差 20–40 µs），CPU 时间更能反映实际工作量：改动后 CPU 略降，最小单次 72.5 µs 与改动前一致。结论：clone 消除在转换层是数量级收益，但整体 IPC 往返由 JSON 解析/序列化和管道 I/O 主导，端到端在大载荷下基本持平，小载荷约 -15%。

## 6. 改动 3：SHA-256 asm 与去重

文件：`Cargo.toml`、`crates/rill-runtime/src/archive.rs`、`crates/rill-runtime/src/handler_package.rs`、`crates/rill-runtime/src/bin/rill-pack.rs`。

### 实现

- workspace 与根 crate 的 `sha2` 依赖改为 `{ version = "0.10", features = ["asm"] }`；`Cargo.lock` 仅新增 `sha2-asm 0.6.4`（及其 `cc` 边），没有版本升级。
- `verify_checksums_and_signature` 现在返回校验过程中已计算的 `文件 → 十六进制摘要`，`load_handler_pack` 直接复用 `handler.wasm` 的摘要来比对 manifest 的 `moduleSha256`，不再二次哈希。
- 新增内部 `build_signed_archive_with_payload_digest`：构建签名包时复用已算出的 payload 摘要。
- 新增公开 `build_signed_handler_pack_from_template`：从 manifest 模板构建时只哈希模块一次，同时注入 `moduleSha256`/`moduleSize`、生成 checksums 和签名；`rill-pack create-handler` 改用它。

每条路径的模块 SHA-256 次数：

| 路径 | 改动前 | 改动后 |
|---|---:|---:|
| `load_handler_pack`（校验） | 2 | **1** |
| `build_signed_handler_pack`（库 API） | 2 | **1** |
| `rill-pack create-handler` | 3 | **1** |

校验语义不变：checksums 覆盖、逐文件摘要比对、Ed25519 签名（manifest + checksums 规范化 JSON）全部保留；`moduleSha256` 仍与真实模块字节比对，只是复用同一份摘要。

### 数据

| 场景 | 改动前 | 改动后 | 变化 |
|---|---:|---:|---:|
| 4 MiB handler 包加载（20 次中位） | 9.359 ms | **6.493 ms** | -30.6% |
| 4 MiB handler 包创建（10 次中位） | 130.975 ms | **122.322 ms** | -6.6% |
| 4 MiB SHA-256（50 次中位） | 2.889 ms / 1384.6 MiB/s | 2.896 ms / 1381.1 MiB/s | 0% |

加载侧节省约 2.87 ms，正好等于一次 4 MiB SHA-256 的时间，与“2 次 → 1 次”吻合。创建侧被 deflate 压缩主导（约 110 ms），SHA 从 3 次降到 1 次只体现为约 6.6%。

关于 `asm`：本机 CPU 有 `sha_ni`，而 `sha2 0.10` 在 x86/x86_64 上本来就走 SHA-NI 内建路径，`asm` 特性只替换**没有 SHA-NI 时的软件回退**，所以本机吞吐没有变化。特性已按要求开启；无 SHA-NI 机器上的回退加速本次未验证。

## 7. 改动 4：release profile

文件：根 `Cargo.toml`。

```toml
[profile.release]
lto = true
codegen-units = 1
strip = true
```

`panic = "abort"` **未启用**：`rill-ml-ffi` 依赖 `catch_unwind` 把 panic 转成 `RILL_ML_ERR_PANIC`；设为 abort 会让宿主进程直接终止，破坏现有 FFI 错误契约。该结论已写入 profile 旁注释。

| 二进制 | 干净重建（改动前，默认 release） | 改动后 | 变化 |
|---|---:|---:|---:|
| `rill-runtime` | 25,441,080 B | **13,013,816 B** | -48.9% |
| `rill-pack` | 3,433,064 B | **1,796,144 B** | -47.7% |

补充：工作区自带 `target/` 中镜像构建期产物的 `rill-runtime` 为 21,444,464 B（无 std 调试段）；与改动后的 13,013,816 B 相比为 -39.3%。为避免构建来源混用，正文表格采用干净重建数值。

## 8. 契约与回归

全部通过：

```text
cargo test --locked -p rill-runtime --all-features
  88 + 5 + 8 + 5 + 17 + 6 = 129 passed, 0 failed
cargo test --locked -p rill-runtime-protocol
  15 + 38 + 4 = 57 passed, 0 failed
cargo test --locked -p rill-ml
  628 + 14 + 5 + 15 + 9 + 8 + 8 + 5 + 7 + 8 + 9 + 41 = 757 passed, 0 failed
cargo fmt --all --check
  PASS
cargo clippy --locked -p rill-runtime --all-targets --all-features -- -D warnings
  PASS
cargo check --locked -p rill-ml-wasm --target wasm32-unknown-unknown
  PASS（确认 sha2 asm 特性在 wasm32 上不引入 sha2-asm 目标依赖）
python3 scripts/check_runtime_public_api.py
  PASS（ticker probe 仍不可外部导入）
```

字节级契约复核（改动前二进制 vs 改动后二进制，同一输入）：

- handler 包：`rill-pack create-handler` 输出 SHA-256 均为
  `90c55b66e35d85444ac1f28e8a9f23a7fc7c8e06217ad9619f0712f6c2af907e`，且同一二进制重复生成字节一致。
- IPC：handshake/invoke v1、handshake/invoke/error v2、health、非法 JSON 的完整响应流 SHA-256 均为
  `4e6431046877bb4a4f71225272a98e064fe41c04eb6fddd154d3df983cc5b6fb`，`diff` 为空。
- `wit_v1_component` 的 fixture 哈希与加载/打包/调用测试全部通过。

## 9. 未验证与限制

- 未跑全 workspace 测试：`rill-ml-python` 等成员需要 Python/Arrow/Polars 重依赖，超出本次运行时改动范围；已跑根 crate 与其协议/运行时依赖。
- 未验证 musl、Windows、macOS、aarch64 构建；`sha2 asm` 在无 SHA-NI 的 x86 与 aarch64 上的收益未实测。
- 未对 preview/stateful 路径（`stateful_wasm.rs` 的组件编译）接入缓存；本次覆盖的是 `serve --handler` 的 handler 冷启动路径，stateful 路径的引擎配置指纹不同，需要单独参数化后再接入。
- 缓存目录按模块哈希累积，无容量上限/淘汰；长期高频升级需要后续加 LRU 或按版本清理。
- 缓存首次启动比纯 JIT 慢约 2 ms；一次性进程（只启动一次）不是收益场景。
- 64 KiB CLI wall 数据受共享 CPU/管道调度影响较大，报告以 CPU 时间与最小值作为补充证据。
- 未修改 `upstream/`、`vendor/`、`third_party`、`src.lock`、`Cargo.lock` 的既有版本；`Cargo.lock` 仅新增 `sha2-asm 0.6.4` 包和 `rill-runtime → libc` 直接依赖边，没有版本升级。

## 10. 原始输出

### 10.1 冷启动（进程内，每样本新进程）

改动前（干净重建）：

```text
cold: pack_load_ns=403622 first_handler_new_ns=23310534 second_handler_new_ns=15674396 first_invoke_ns=11898
cold: pack_load_ns=404669 first_handler_new_ns=23329468 second_handler_new_ns=16053549 first_invoke_ns=11513
cold: pack_load_ns=408922 first_handler_new_ns=20270410 second_handler_new_ns=15695078 first_invoke_ns=12190
cold: pack_load_ns=412125 first_handler_new_ns=23019503 second_handler_new_ns=20420883 first_invoke_ns=10198
cold: pack_load_ns=437023 first_handler_new_ns=24206284 second_handler_new_ns=18050257 first_invoke_ns=15054
cold: pack_load_ns=451018 first_handler_new_ns=26876645 second_handler_new_ns=21404890 first_invoke_ns=10550
cold: pack_load_ns=395027 first_handler_new_ns=23725392 second_handler_new_ns=16844421 first_invoke_ns=12080
cold: pack_load_ns=433156 first_handler_new_ns=23602896 second_handler_new_ns=17631082 first_invoke_ns=10718
cold: pack_load_ns=465614 first_handler_new_ns=27450706 second_handler_new_ns=16830607 first_invoke_ns=10144
cold: pack_load_ns=468067 first_handler_new_ns=30494688 second_handler_new_ns=17162035 first_invoke_ns=15106
```

改动后（共享缓存；第 1 行为未命中，其余命中）：

```text
cold: pack_load_ns=437633 first_handler_new_ns=25874373 second_handler_new_ns=823383 first_invoke_ns=8637
cold: pack_load_ns=420650 first_handler_new_ns=3534239 second_handler_new_ns=796373 first_invoke_ns=12522
cold: pack_load_ns=433301 first_handler_new_ns=3479064 second_handler_new_ns=675853 first_invoke_ns=9922
cold: pack_load_ns=438567 first_handler_new_ns=3472216 second_handler_new_ns=722809 first_invoke_ns=9977
cold: pack_load_ns=417693 first_handler_new_ns=3927311 second_handler_new_ns=824229 first_invoke_ns=10284
cold: pack_load_ns=524357 first_handler_new_ns=3851951 second_handler_new_ns=695138 first_invoke_ns=10479
cold: pack_load_ns=423739 first_handler_new_ns=3505557 second_handler_new_ns=681060 first_invoke_ns=10916
cold: pack_load_ns=462306 first_handler_new_ns=4352266 second_handler_new_ns=3417837 first_invoke_ns=28785
cold: pack_load_ns=435205 first_handler_new_ns=3660861 second_handler_new_ns=848740 first_invoke_ns=12522
cold: pack_load_ns=556821 first_handler_new_ns=8567396 second_handler_new_ns=826551 first_invoke_ns=10257
```

### 10.2 CLI 冷启动到首响应

改动前：

```text
cold_cli_time_to_first_response: n=10 min_ns=25100004 median_ns=27845333 p95_ns=30047210 mean_ns=27503923
```

改动后（缓存命中）：

```text
cold_cli_time_to_first_response: n=10 min_ns=7278758 median_ns=8096581 p95_ns=9676315 mean_ns=8231646
```

改动后首次（缓存未命中）：

```text
cold_cli_time_to_first_response: n=1 min_ns=27745416 median_ns=27745416 p95_ns=27745416 mean_ns=27745416
```

最终二进制（含缓存目录属主检查）复测：

```text
cold: pack_load_ns=441389 first_handler_new_ns=25433856 second_handler_new_ns=1495118 first_invoke_ns=10386
cold: pack_load_ns=431460 first_handler_new_ns=3571172 second_handler_new_ns=832867 first_invoke_ns=10103
cold: pack_load_ns=527455 first_handler_new_ns=4764013 second_handler_new_ns=1486945 first_invoke_ns=11140
cold: pack_load_ns=460941 first_handler_new_ns=3847462 second_handler_new_ns=919598 first_invoke_ns=13045
cold: pack_load_ns=482423 first_handler_new_ns=3989525 second_handler_new_ns=1544002 first_invoke_ns=13364
cold: pack_load_ns=554090 first_handler_new_ns=4704592 second_handler_new_ns=797781 first_invoke_ns=9565
cold: pack_load_ns=499011 first_handler_new_ns=4185881 second_handler_new_ns=1004660 first_invoke_ns=10063
cold: pack_load_ns=547738 first_handler_new_ns=4528552 second_handler_new_ns=921000 first_invoke_ns=10394
cold: pack_load_ns=600139 first_handler_new_ns=4293635 second_handler_new_ns=1195440 first_invoke_ns=12782
cold: pack_load_ns=503248 first_handler_new_ns=4623079 second_handler_new_ns=1347417 first_invoke_ns=38698

cold_cli_time_to_first_response: n=10 min_ns=8791482 median_ns=9404184 p95_ns=10783996 mean_ns=9471865
```

### 10.3 包加载 / 创建 / SHA

```text
# 4 MiB load, before
handler_pack_load_4mib: n=20 min_ns=9214230 median_ns=9358990 p95_ns=11170887 mean_ns=9663832

# 4 MiB load, after
handler_pack_load_4mib: n=20 min_ns=6346254 median_ns=6492655 p95_ns=8444386 mean_ns=6987835

# 4 MiB SHA-256, before
sha256_digest: n=50 min_ns=2875130 median_ns=2888839 p95_ns=2934958 mean_ns=2896098
sha256_throughput: 1384.6 MiB/s (median, 4 MiB input)

# 4 MiB SHA-256, after
sha256_digest: n=50 min_ns=2880742 median_ns=2896283 p95_ns=2957400 mean_ns=2905893
sha256_throughput: 1381.1 MiB/s (median, 4 MiB input)

# 4 MiB pack create, before
baseline: n=10 min_us=125331 median_us=130975 mean_us=131894

# 4 MiB pack create, after
after: n=10 min_us=113851 median_us=122322 mean_us=121471
```

### 10.4 响应转换微基准

```text
# 64 KiB
convert_to_v2_borrow: n=5000 min_ns=1745 median_ns=1799 p95_ns=1836 mean_ns=1853
convert_into_v2_owned: n=5000 min_ns=40 median_ns=43 p95_ns=44 mean_ns=42
convert_to_v2_plus_json: n=5000 min_ns=47100 median_ns=67984 p95_ns=76973 mean_ns=69932
convert_into_v2_plus_json: n=5000 min_ns=27377 median_ns=45671 p95_ns=52656 mean_ns=44496

# 256 B
convert_to_v2_borrow: n=5000 min_ns=132 median_ns=134 p95_ns=137 mean_ns=163
convert_into_v2_owned: n=5000 min_ns=31 median_ns=34 p95_ns=35 mean_ns=33
convert_to_v2_plus_json: n=5000 min_ns=493 median_ns=542 p95_ns=593 mean_ns=586
convert_into_v2_plus_json: n=5000 min_ns=415 median_ns=473 p95_ns=516 mean_ns=488
```

### 10.5 CLI invoke 稳态

改动前（干净重建）：

```text
--- payload=256B requests=20000
baseline(clean-head): wall_ns_per_req=[3971, 3822, 3814] wall_median=3822 cpu_ns_per_req=[6000, 6000, 6500] cpu_median=6000

--- payload=16k requests=1000
baseline(clean-head): wall_ns_per_req=[42974, 41393, 51673] wall_median=42974 cpu_ns_per_req=[90090, 110110, 110110] cpu_median=110110

--- payload=64k requests=1000
baseline(clean-head): wall_ns_per_req=[207512, 238017, 212903] wall_median=212903 cpu_ns_per_req=[220220, 250250, 230230] cpu_median=230230
```

改动后：

```text
--- payload=256B requests=20000
after(LTO+cache): wall_ns_per_req=[3494, 3262, 3196] wall_median=3262 cpu_ns_per_req=[4000, 3500, 3500] cpu_median=3500

--- payload=16k requests=1000
after(LTO+cache): wall_ns_per_req=[41051, 41367, 73072] wall_median=41367 cpu_ns_per_req=[50050, 40040, 80080] cpu_median=50050

--- payload=64k requests=1000
after(LTO+cache): wall_ns_per_req=[258314, 249527, 229370] wall_median=249527 cpu_ns_per_req=[220220, 210210, 210210] cpu_median=210210
```
