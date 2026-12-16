# U2 — Zig 正式产品化核验（rill-pack-zig pack-only）

基线：`main` @ `21a8420`（`integration/1.9-final` 已完全并入，`trae/zig-mainline-convergence` 为其祖先）。

## 已验证（代码与 CI 证据）

| 项 | 状态 | 证据 |
|---|---|---|
| Rust 保留完整 `rill-pack` CLI（Runtime/Core/Release Index） | PASS | 本机构建 `cargo build --release -p rill-runtime --bin rill-pack` 成功；`rill-pack --help` 提供 `create`、`verify`、`create-handler`、`inspect-handler`、`sign-index`、`verify-index`；`--version` = `rill-pack 1.9.0` |
| Zig `rill-pack-zig` 只承担合格平台轻量模型包/Handler 包创建 | PASS（静态核验） | `tools/rill-pack-zig` 只在 `create`/`create-handler` 入口暴露，无 index 签名/校验与 runtime 依赖；`scripts/build-rill-pack.sh` 按 `core|runtime|zig` 实施构建并以 `PACK_RUST_BIN`/`PACK_ZIG_BIN` 区分产物名 |
| 版本严格一致 | PASS | `version.txt`、workspace `Cargo.toml`、`tools/rill-pack-zig/version.txt` 同为 1.9.0，CI `Version consistency` 门禁在同一 SHA 通过 |
| strict parity | PASS（CI） | 同 SHA 的 `Cross-Platform`（49709812298）与 `Linux musl`（49709812296）门禁通过，包含 strict parity 步骤；未安装 Zig 的 Rust 侧路径由 `zig-absent` 洁净环境门禁覆盖 |
| 安全与发行路径 | PASS（静态核验） | 冻结的 `release-scope.json` 明确：`zig.production_pack_impl = "rust"`、`public_binary_assets = false`（Zig 源码构建并做 parity 校验，不单独作为公开二进制上传），`adaptive.decision = EXCLUDE_ALL_UNPUBLISHED_ADAPTIVE`；与 main 实际树一致 |

## 本机未验证（环境阻断，非代码缺陷）

- 本沙箱无法取得与 CI 钉住的 **Zig 0.17.1**：`scripts/install-zig.sh` 直连 `ziglang.org` 的 57,411,036 字节下载在代理下反复截断（最终 sha256 与钉住值 `3581863e…` 不符），PyPI 仅提供 0.16.0。
- 因此本轮 **没有** 在本机执行 `scripts/build-rill-pack.sh --impl zig` 与本地 strict parity 复跑；结论以同 SHA 的 CI 门禁为准，并在此明确标注“本地未验证”。
- 该阻断不影响发行 SHA 的可信度（CI 已在该 SHA 通过），但如需发布前再次本地复核，需要可完整下载 Zig 0.17.1 的环境。
