# Runtime 兼容矩阵（RillML 1.10 v1.6）

本文件只描述本仓库可验证的 Runtime 界面。设备侧 Performance Manager 里的
`rill-incompatibleRuntime` 字符串不在本仓库，因此这里把**已证实**、**可复现假设**与
**待采证**分开，不用 `smart-state` schema 反推 Runtime 版本。

## 一、实际支持的界面

| 维度 | 稳定通道（默认） | 预览通道（显式 opt-in） |
| --- | --- | --- |
| IPC 版本 | v1 / v2，`RUNTIME_API_VERSION = 2`（`MIN_RUNTIME_API_VERSION = 1`） | v3，`RUNTIME_API_VERSION_V3 = 3`，`channel = "preview"` |
| 启动开关 | 默认 Handler ABI v2 | `rill-intelligence-runtime --enabled --model <export> --model-sha256 <hex> --state-dir <dir>` |
| Handler ID | — | `rillml.intelligence.discounted-linucb` / `rillml.intelligence.tiny-mlp-residual` |
| 能力 | ABI v2 `capabilities` | `["decide", "feedback"]` |
| 模型 schema | 旧版 bandit JSON | `rillml-intelligence-residual` / `schemaVersion = 2`；只读迁移 `rillml-intelligence-model-v1`；`kind = tiny_mlp_residual` |
| 模型校验 | — | 文件 SHA-256 必须等于 `--model-sha256`，否则拒绝加载 |
| 状态 schema | Handler payload v1/v2 由生产 `IntelligenceHandler::decode` 迁移到 v3 | Runtime 快照引擎层 `state_schema_version` 只接受当前值（旧的引擎层 schema 快照被拒绝，不做跨引擎 schema 迁移）；Handler 状态 `state_schema_version = 3` |
| 特征契约 | — | 24 维：`context = 0..18`、`action one-hot = 18..24`、`normalization = none`；握手哈希由 `INTELLIGENCE_FEATURE_SCHEMA` 派生（SHA-256 `3e39d941f4d80ed95fc421bd6e31c2464af241d65b5af340e57104a89c870cdb`） |
| 动作编码 | — | 6 个动作，one-hot 槽位 18..24；动作 ID 由请求携带 |
| 超时/上限 | — | 请求 5000 ms、关闭 2000 ms、快照 2000 ms；`max_model_state_bytes = 262144`、`max_snapshot_bytes = 524288`；模型文件上限 65,536 B（稳定协议 `max_model_bytes`，运行时 `MAX_MODEL_BYTES` 强制），研究协议 dev17 的 131,072 B 只用于研究导出，不改变运行时上限 |

## 二、失败关闭与降级

| 条件 | 行为 |
| --- | --- |
| 未传 `--enabled` | 进程拒绝启动（exit 2），不加载模型 |
| 模型摘要不匹配 / 模型不可解析 / 版本过高 | 拒绝加载（`InvalidModel`），不进入决策 |
| 未知 handler / unsupported capability | `UnsupportedCapability`（不可重试） |
| IPC 版本不在支持集合 | `IncompatibleApiVersion`（不可重试） |
| 未知 `decisionId` | `UnknownDecision`（不可重试） |
| 反馈窗口未成熟 | `learned = false`，`reason = window_not_matured`，`retryable = true`，不提交状态 |
| 超过 7 天窗口 | 标记 `expired`，不更新 |
| 重复 `feedback_id` | 去重，不产生第二次更新 |
| handler 超时 / trap / 输出过大 | `HandlerTimeout` / `HandlerTrap` / `HandlerOutputTooLarge`，状态保持不变 |

`is_retryable` 只覆盖 `StateMismatch`、`HandlerTimeout`、`Internal`。

## 三、对 8 次真实 episode 的解释

观测（私有回放，未入库）：8 次 `conservative.action` 全部为
`nic.ring.floor`、`mode = conservative`、`source = core-fallback`、`confidence = 0`、
`learningStage = cold`、`reason = rill-incompatibleRuntime`；`validatedOutcomeCount = 0`，
`validatedSamples = 0`；事件中无 reward 字段、无事务 ID。

- **已证实**：本仓库的 Runtime 对上述界面之外的一切输入 fail-closed；不存在"未知版本静默降级为学习"的路径。以上由 `cargo test -p rill-runtime` 的版本、摘要、迁移、隔离、超时与重复反馈用例覆盖。
  迁移的覆盖边界写清楚：`legacy_v1_handler_state_migrates_on_restore` / `legacy_v2_handler_state_migrates_on_restore`
  把 v1/v2 handler payload 送进生产 decode 路径（不是测试内 migrator）；**没有**由旧二进制产出的快照夹具，
  也没有跨引擎层 `state_schema_version` 的迁移用例——引擎层只接受当前 schema，旧值被拒绝。
  损坏快照由 `corrupt_snapshot_file_is_rejected_without_overwrite` 证明：进程拒绝启动、文件保持原样、
  上一份可用快照（`runtime-snapshot.previous.json`）保留，需显式回滚而不是静默重置。
- **可复现假设**：设备侧适配器在握手时命中了本仓库支持集合之外的组合——最可能是（a）未以 `--enabled` 启动或未提供模型摘要；（b）`handlerId`/能力集合与适配器期望不一致；（c）模型或状态 schema 版本高于本地构建；（d）IPC 版本不在 v1/v2/v3 预览集合。
- **待采证**：字符串由 Performance Manager 发出，其判定条件不在本仓库；需要设备侧握手日志（版本、handlerId、capabilities、modelSha256、stateSchemaVersion）。没有该记录前，不把它归因为模型质量或策略收益问题。
- **未做假设**：`smart-state-v2` 的 `schemaVersion` 与 Runtime 版本无对应关系；导出数据未携带该字段时按 unavailable 处理。

## 四、验证命令

```bash
cargo test -p rill-runtime --lib --test intelligence_runtime --test runtime_process
RILLML_RESIDUAL_MODEL=<export.json> RILLML_RESIDUAL_CONFORMANCE=<conformance.json> \
  cargo test -p rill-runtime --test intelligence_runtime \
  residual_runtime_matches_training_conformance -- --ignored --exact
research/1.10-intelligence/scripts/run_formal.sh product
```

`residual_runtime_matches_training_conformance` 默认被标记为 ignored（避免无导出模型时"静默通过"），
只在显式 `--ignored` 且提供导出模型与轨迹时运行，逐步对照训练端分数与动作（1e-9）；
`runtime_process` 覆盖真实子进程 IPC、重启与迁移。真实下游配对
（REAL_CONFIRM）仍需设备侧任务与受保护执行者，本沙箱未运行。
