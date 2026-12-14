# v8.3 独立 Review 记录

## Review 1（fresh context，只读）

- 范围：协议/freeze、训练身份、代码与 artifacts、v6/v8 已完成报告、预算、禁止项、报告措辞。
- 建议：核心研究真实性 PASS；AC-8/9 当时 BLOCKED；若立即签署最终验收则 FAIL。
- 已确认：协议 SHA `3f0c…`、freeze `43b2…`、8 finalists、11 comparisons、两轮 Validation、一次三域 holdout 生成；真实 Rust T0/T1/T2 与 100,102 steps；未见伪造训练、重抽或禁止发布行为。
- Findings:
  1. R1 v6 `--no-probes` 文字与 `allow_probes=true` 注册协议冲突；32 份 v6 报告均 probe-enabled。已披露，旧 no-probe 门禁 NOT_RUN，不判 PASS。
  2. R2 Preview 内嵌 `trainingManifestSha256` 为历史 `ed23c518…`，与本轮外部训练 manifest 不符。已披露，未在 freeze 后换 pack；内嵌出处链 NOT_VERIFIED。
  3. R3 scalar/MLP/memory 描述参数与实际训练/配置存在偏差，已另列 REGISTRATION-DEVIATIONS。
- 当时 pending：Neural 21/24 报告、最终 metric-results、最终资源独占测量、证据索引和提交。

## Closure

- Neural 24/24 与 v8 40/40 episode 报告已通过 `qualify_intelligence.py`，exit 0，生成 `metric-results.json`；Review 的 pending 项已由后续完整证据消除。
- 资源在评价结束后独占重测；仍是 Python transport 诊断，不冒充生产 p95 认证。
- R1 后续已按用户批准另开独立 no-probe 轨道：false 协议、独立 seed registry、新 Validation 与一次新 holdout；8 份 Validation 报告通过旧 driver aggregate，32 份 holdout 报告通过零探测/身份/反馈完整性核验。原 probe 轨、协议、freeze 和 holdout 未被改写。R1 的“无法执行 `--no-probes`”已修复；这不是原 adaptive/teacher 配对或所有旧智能门禁的 PASS。
- 历史 K05 `verify-comparison` 仍未完成：保留的 `rill-adaptive-v71a` 在本机 `exec format error`，未用其他 binary 顶替；原 paired-online/paired-frozen 与 teacher/paired holdout 比较也未纳入新八候选冻结队列。
- R2 后续已修复根因并生成 24 份独立修正版：签名强制绑定外部训练 manifest，修正版包内/外部 SHA、签名和 initial/neural evidence 均验证通过。原评价 pack/freeze/报告未改写，原精确评价字节的内嵌出处仍 NOT_VERIFIED；修正版未参与原 holdout，不能冒充原冻结资产。
- 本 Review 不对未实测的独立 OS 隔离、真实 Agent 收益、校准、L3/L4、生产许可作通过声明。

**最终状态：研究执行与负面结果可复核；no-probe 冲突与 R2 的未来签名/修正版副本已闭环，但原评价 pack 的历史出处、历史训练 comparison、独立隔离及其他列明限制仍不能写成全 AC PASS。**
