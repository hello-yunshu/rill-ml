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
- R1/R2 无法在不改变冻结身份、不重开 holdout 的情况下“修复为通过”。本轮选择保留原始结果并明确限制，而不是覆盖、重抽或伪称旧门禁通过。后续若需要正式 AC-1/7/8/9 全 PASS，应在新的研究回合修复 pack 训练哈希，并为 no-probe v6 建立独立协议/数据/评价；这需要用户决定是否另开工作。
- 本 Review 不对未实测的独立 OS 隔离、真实 Agent 收益、校准、L3/L4、生产许可作通过声明。

**最终状态：研究执行与负面结果可复核；严格验收存在上述 DISCLOSED/BLOCKED 限制，不能写成全 AC PASS。**
