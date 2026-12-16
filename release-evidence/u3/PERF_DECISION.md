# U3 — 性能优化逐项裁决（最终 1.9.0 候选）

基线：`main` @ `21a842037ddd2913bdb55ad9511c0368c7c65ba0`（本机 Linux x86_64，Rust 1.96.0，release profile 默认）。
对照分支：`perf/runtime-2026-12-14` @ `97cc9d6350d8f39922b1c8ad9cb59d027b03ff43`（基于 wasmtime 49.x 的旧基准环境）。

| ID | 项 | 裁决 | 依据 |
|---|---|---|---|
| P1 | 已验证摘要复用（SHA256 去重） | ACCEPT（已合入 main） | `df7fa65 fix(runtime): reject ambiguous archives and reuse verified digests` 已在 main 祖先中；校验和流程认证过的 digest 直接用于 manifest module 摘要比对，未引入 caller 自报摘要。CHANGELOG 记录的本地 4 MiB handler inspect 中位数 18.37 ms → 11.14 ms（-39.3%）为该次提交的实测，本轮未重测，不对外扩大结论。 |
| P2 | Wasm 磁盘编译缓存（unsafe `Component::deserialize`） | EXCLUDE（完全不纳入） | main 树中不存在 `component_cache.rs`，`grep -rn "Component::deserialize|deserialize_file|component_cache" crates/` 无任何命中；perf 分支的 438 行实现依赖“缓存目录可信写入”假设，本轮无法在 Unix/Windows 上用句柄级 owner/ACL/TOCTOU 证据证明可信来源与并发安全，按契约排除，保留安全 JIT 原路径。 |
| P3 | IPC 消费型 `into_v1/into_v2`（减少 clone） | EXCLUDE（本版不纳入） | main 仅有 `EngineResponse::to_v1/to_v2`；perf 分支 server.rs 改动基于 wasmtime 49.0.x 环境与旧基线，本轮无同机、同 target/profile 的 v1/v2 冷启动与稳态 IPC 配对实测，无法满足“主指标 ≥5% 改善且其它关键指标退化 ≤10%”的事前准入，故不纳入 1.9.0，留在 perf 分支归档。 |
| P4 | release profile（LTO / codegen-units / strip） | EXCLUDE（保持默认） | main 无 `[profile.release]` 覆盖（仅 `[profile.bench] lto/codegen-units`）。没有最终二进制体积/启动/稳态的同机 A/B 实测，不改公开符号与调试承诺。 |
| P5 | `sha2` asm / SHA-NI | EXCLUDE | workspace 仅 `sha2 = "0.10"` 默认特性，无 asm 开关；历史上 x86 SHA-NI 无收益，不为性能新增依赖或目标特性门禁。 |

## 本轮实测（可复核）

- `cargo +1.96.0 build --release --locked -p rill-runtime --bin rill-pack`：成功，二进制 `rill-pack` = 2,523,528 bytes（2.41 MiB），`rill-pack --version` → `rill-pack 1.9.0`。
- `cargo +1.96.0 fmt --all --check`：通过。
- `cargo +1.96.0 clippy --workspace --all-targets --locked -- -D warnings`：通过。
- `cargo +1.96.0 test --workspace --locked`：全部 test binary 通过，0 failed。
- 未执行项（不计收益）：IPC v1/v2 配对基准、cache hit/miss 分离基准、LTO A/B。按契约“因测量噪声/缺证据无法判定则不主张收益”，全部归档。

结论：1.9.0 只保留已经有真实证据且已合入的 P1；P2 作为安全项完全排除；P3/P4/P5 不纳入、不延长研发。
