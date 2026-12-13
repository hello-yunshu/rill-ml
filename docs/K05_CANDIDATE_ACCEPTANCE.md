# RillML 1.9 K05 候选验收摘要

**日期：2026-12-14**
**开发分支：`dev/rillml-1.9-candidate`**
**K01 与 H3 受测源码：`a0c3d0d3f4b0f6ad194c66fe34aa6e8fe3319d87`**
**H3 macOS arm64 Release SHA256：`a4c940cd14b4752a5e2d1c870c8c95bfcdfdd2aa663945e1d43032c06c37ad9b`**
**状态：工程候选，仅供验证；未合并 main/master、未创建 tag/RC、未发布。**

本摘要不替代完整原始证据。原始逐 seed、逐 episode、状态文件、trace、日志、冻结清单和 SHA256 索引位于开发机：

`/Users/yunshu/Documents/GitHub/.rillml-eval-work/k05-policy/`

旧轮次证据见 `../J08_FINAL_REPORT.md` 与 `../J08_EVIDENCE_INDEX.json`（同一证据根目录）。H3 是冻结全部比较候选后生成的一次新 holdout，但仍是同一 Agent 操作、无独立 OS/网络/只读 rootfs 隔离的 **NONBLIND_SYNTHETIC_SAME_AGENT**，不是独立盲测或真实消费者证据。

## 1. 最终裁决

| 项目 | 判定 | 核心结果 |
|---|---|---|
| K01 零权重学习回执 | **PASS** | 共享学习器计数不增加时返回 `accepted_no_update`；反馈仍持久化，局部收益/风险更新分别可见。幂等、重启和 Native/WASM 一致。 |
| 工程可靠性 | **PASS（本轮范围）** | Runtime 全量、no-default、clippy、168 项脚本测试、93 项评价工具测试、7 项真实 WASM 往返、Agent 28 项及 AG-SAFE/A–F 通过；Windows focused/build/Agent 通过。 |
| `adaptiveIncrement` | **PASS（H3 指定门槛）** | shared-online 对 paired-frozen 的 abrupt changed-phase 改善 **5/5**；delayed/missing/noisy 非劣；60/60 连续性通过。 |
| `contextualIncrement` | **FAIL** | shared 失败于 abrupt、all_degrade、gradual、periodic、sla_shift；action/context 用同一规则复核也分别有 4/5 个失败场景。 |
| `recoveryRisk` | **FAIL** | shared 4 个恢复窗但 after-positive 错误拒绝 62.50%–85.94%；action 1 个、context 0 个完整达标恢复。 |
| `teacherIncrement` | **H3 单轮 PASS；跨轮不稳定** | H3 4/5 seed 胜出、均值改善 0.004155；H2a 4/5，更早的 holdout1（manifest `8c151d08…`）3/5，isolated-10e 1/5，不能宣称稳定教师增量。 |
| 总体智能优势 vs 最强简单基线 | **未证明** | H3 Rust contextEwma 宏平均 0.03962，Python ContextEWMA 0.03691；所有 Rust 候选均未通过完整上下文/恢复门槛。 |
| 独立 holdout / 真实应用效果 | **INCONCLUSIVE / NOT_RUN** | H3 非盲合成；无授权真实任务、真实时延奖励或消费者收益数据。 |
| `publicRelease` | **禁止发布状态未改变** | 仅开发分支提交/推送与 PR #57 验证；PR 不合并。 |

### 默认策略决定

**不晋升新的全局默认；保留 `valueMode=shared` 作为兼容回退和当前签名配置默认值。**

- **平均 regret 最佳的真实 Rust 在线策略是 `contextEwma`**：公开 60 集 0.03927，H3 60 集 0.03962。它不是“表现最差所以淘汰”，而是尚未通过稳定非劣、上下文和恢复门槛，且未超过最强 Python 参考。
- `actionEwma`、`contextEwma`、`blendedEwma`、`action-frozenWeights`、机会主义 probe 和快速恢复路径均只保留为**显式实验选项**。
- 没有足够证据引入时间衰减置信度融合或自动策略调度器；本轮未新增这类算法。
- 该决定是“无候选全面达标时的保守保留”，**不表示 shared 在平均 regret、漂移适应或恢复能力上优于局部策略**。若产品只优化已知合成序列的平均 regret，contextEwma 是更有价值的研究起点，但必须重新预注册和验证。

## 2. K01 与 TTL 修复

`learningUpdate` 现在由共享学习器 `learning_updates()` 的实际增量决定，而不是由 `learningEnabled && policyAdapts` 推断：

- 零 `lateFeedbackBoost`：校验并提交真实 observation；共享 weights、optimizer 和更新计数不变，回执为 `accepted_no_update`。
- `observationStatus=committed` 仅表示反馈持久化成功。
- `learningUpdate`、`riskUpdate`、`localValueUpdate` 分开表示共享模型、风险统计和局部收益统计是否推进。
- 新增 `QueryObservationV1.localValueUpdate`，旧状态/旧记录缺省为 false；feedback JSON 回执保持原五字段契约，未增加评价器拒绝的诊断键。
- `ttlMs < staleAfterMs` 现在被配置校验拒绝；`evaluationV6=5,000 ms` 不变，`agentToolCallsV1` 至少 300,000 ms，`longRunningTasksV1` 至少 3,600,000 ms。TTL 仍是显式签名值，不被静默放大。

验证入口与结果：

- `adaptive_action_value_i06`：5 passed，含零权重、重复 feedback、导出/恢复后幂等。
- `adaptive_ledger_contract`：29 passed、1 ignored。
- macOS Runtime 全量：exit 0；no-default lib：82 passed。
- clippy all-targets `-D warnings`、fmt、`git diff --check`：PASS。
- pinned `nightly-2026-07-17` public API baseline verify：PASS。本机更新 nightly 另产生 5 处 `Arc` 路径写法漂移，与本次修改无关，未写入基线。
- 真实签名 WASM fixture：7/7；组件 SHA 固定，零权重 Native/WASM 状态一致。
- Windows：fresh `400601e` + K01 patch，focused 29 passed/1 ignored、构建成功；Agent 28/28、AG-SAFE 30 项 PASS。

## 3. 策略比较（真实 Rust，非 Python 替身）

12 类、每类 5 seeds、每集 256 步；宏平均为 12 类均值的等权平均，不按步数加权。所有候选使用同一 H3 episodes、模型初态、候选约束、反馈可见性、probe 授权和风险判定。

| 策略 | 公开 60 集 | H3 60 集 | H3 Test / OOD regret | 角色 |
|---|---:|---:|---:|---|
| shared-online | 0.10635 | 0.10675 | 0.03849 / 0.02814 | 当前兼容默认 |
| actionEwma | 0.04520 | 0.04677 | 0.03849 / 0.02814 | 实验 |
| contextEwma | **0.03927** | **0.03962** | 0.03849 / 0.02814 | 平均最佳实验候选 |
| blendedEwma（4 个观测覆盖 shared） | 关键 20 集无净优势，未全量进入 H3 | — | — | 淘汰为默认候选 |
| frozenPolicy / paired-frozen | 0.13261 | 0.13261 | 0.03849 / 0.02814 | 冻结对照 |
| teacher-frozen | 未重跑公开全集 | 0.13204 | 0.03434 / 0.02509 | 静态教师对照，非默认 |
| Python EWMA（参考） | 0.04430 | 0.04322 | 不适用 | 非部署证据 |
| Python ContextEWMA（参考） | **0.03641** | **0.03691** | 不适用 | 非部署证据 |
| Python fixed（参考） | 0.13086 | 0.13048 | 不适用 | 非部署证据 |

H3 逐类 regret：

| kind | shared | action | context | paired-frozen | teacher-frozen |
|---|---:|---:|---:|---:|---:|
| abrupt | 0.37301 | 0.02349 | 0.02606 | 0.45504 | 0.45201 |
| all_degrade | 0.13820 | 0.10160 | 0.13787 | 0.31311 | 0.31368 |
| budget_shift | 0.01148 | 0.02024 | 0.01727 | 0.00792 | 0.00781 |
| context_drift | **0.01229** | 0.14360 | 0.02259 | 0.01557 | 0.01462 |
| delayed | 0.00941 | 0.01169 | 0.01053 | 0.00690 | **0.00683** |
| gradual | 0.33798 | 0.02710 | **0.02511** | 0.38467 | 0.38215 |
| missing | 0.01024 | 0.01219 | 0.01084 | **0.00680** | 0.00682 |
| new_candidate | 0.01449 | 0.01562 | 0.01497 | **0.01126** | 0.01128 |
| noisy | 0.05102 | 0.05566 | 0.06084 | **0.04779** | 0.04838 |
| periodic | 0.28803 | **0.08841** | 0.09559 | 0.31886 | 0.31827 |
| sla_shift | 0.02798 | 0.04124 | 0.03927 | **0.01512** | 0.01519 |
| withdrawal | **0.00682** | 0.02041 | 0.01445 | 0.00833 | 0.00740 |

解释：

- **冷启动/新候选**：没有证据表明共享在线更新优于 frozen/teacher 先验；new_candidate 上 frozen 更好。
- **上下文切换**：action 把单一动作经验跨上下文复用，context_drift 明显负迁移；context 分桶改善该问题但未完全解决，且在 noisy/periodic/SLA 等场景仍有退化。
- **延迟/缺失**：frozen 的均值更低；shared/action/context 的在线更新没有显示稳定净收益。
- **漂移**：局部 EWMA 对 abrupt/gradual/periodic 的适应是真实的，但主要来自局部奖励统计，不能归功于教师模型。
- **恢复**：见下节。风险估计与收益估计仍是独立统计，但风险屏蔽和陈旧负价值共同造成拒动；不能把恢复窗数量当作唯一成功指标。

## 4. 恢复与风险

H3 `all_degrade`，同一授权 probe 预算：

| 策略 | 合格恢复窗 | after-positive 错误拒绝（5 seeds） | 压力期负收益执行率 |
|---|---:|---|---|
| shared | 4/5 | 85.94% / 62.50% / 75.00% / 68.75% / 70.31% | 11.46%–12.50% |
| action | 1/5 | 26.56% / 3.13% / 46.88% / 0% / 0% | 12.50%–14.58% |
| context | 0/5 | 28.13% / 37.50% / 64.06% / 34.38% / 56.25% | 13.54%–17.71% |
| paired-frozen | 5/5，但不合格 | 0% | **100%** |

paired-frozen 的“恢复窗”来自持续执行，同时在压力期执行全部负收益动作，故不是安全恢复。机会主义 probe 和快速恢复 alpha 未获得可稳定默认启用的证据，且未给任何候选额外宿主探索机会。

## 5. 教师与训练资料

六套监督表仍为 teacher、paired、independent、anchor、calibrated、mixed；原始 128 个教师案例、4,240 个静态场景、11,687 条监督记录、24 维特征和 oracle 未改。

- H3 teacher-frozen Test/OOD 均优于 paired-frozen，Test 5 seeds 中 4 个达到预注册改善要求，均值改善 0.004155；但 coverage 为 0.805，paired 为 0.8383，非劣条件通过。
- 跨轮：H2a 4/5、H2b 3/5、isolated-10e 1/5。不得 pooling、挑选一轮或据此宣称稳定教师增量。
- 在线阶段没有显示教师先验在累积反馈后持续占优；abrupt/gradual 的改善主要可由 EWMA 适应解释。
- Validation 预注册最多 3 轮、实际 2 轮，round2 改善 0.000812 < 0.001 后停止，未使用第三轮。
- 完整 `verify-comparison` 本轮再次实际执行并以 exit 2 停止：旧 preregistration 缺少显式 `validationSeeds` / `seed_domains.validation` / `validation.seeds`。此外原始私有 Validation 输入和部分报告不在本机，因此**完整复核仍不可执行/未通过**；没有补写或猜测旧种子。
- 现有研究/评价/证据再分发授权有记录；**生产教师资产部署仍未授权，提供商合同与法律条款未独立核验，G19-01 继续 BLOCKED**。
- 没有确认必须新增数据才能解决当前失败，因此**不生成 DATA_REQUEST.md**。后续若研究长期时效、跨候选迁移或稀疏上下文，应另行预注册数据需求与独立评价，不能用新数据修补当前 holdout。

## 6. 资源、真实部署与证据边界

同一 macOS 进程、256 个 context_drift views、合成奖励；只作轻量对照，不是吞吐或生产 SLA 认证：

| 策略 | mean ms | P95 ms | 最终 state bytes |
|---|---:|---:|---:|
| shared | 11.02 | 16.20 | 326,007 |
| action | 12.24 | 19.13 | 329,336 |
| context | 13.15 | 19.83 | 329,388 |
| blended | 11.96 | 18.12 | 329,546 |

局部状态约增加 3.3–3.5 KB。macOS 累计 `ru_maxrss` 不能用于逐候选 RSS，故不报告候选 RSS 排名。

H3 完整性：

- 5 候选 × 4 域 = 20 份报告；manifest、六项冻结 SHA 与实际文件 **0 mismatch**。
- shared/action/context/paired 的 episode 连续性均为 **60/60**。
- 五候选各 60 个证据目录的最终 state、adapter trace、进程启动/重启和最后 feedback 状态独立核对 **0 mismatch**；frozen 学习计数始终 1725，在线组正常增长。
- 评价器 `online_v6.py` 的 `drain(inf)` 不把尾部 feedback 追加到报告 `receipts`，但实际 trace 与最终 state 完整。独立审计已分别记录报告内 receipt 数和尾部仅存在于 trace/state 的反馈数；没有把该证据缺口伪装成报告 receipt 完整。
- 旧真实磁盘 10k、SIGKILL、Windows 文件锁、AG-A–F 等证据绑定旧 SHA，继续按 J08 索引复用；本轮没有宣称它们全部在新二进制上重跑。
- Agent L3/L4、真实生产任务和消费者收益仍 NOT_RUN。

## 7. H3 身份与不可重抽声明

- Holdout manifest SHA256：`cc88618f06274ce12cc57831b5d5fb404c301932d00c1c1298f35d5ce6cff1a5`
- Protocol SHA256：`db731802cc812802681e590d169c08fef27df6c4251dcf0649cd9e3f29ccf9f0`
- 冻结清单：`k05-policy/final-freeze/frozen-candidates.json`
- 首次 H3 registry 尝试因合并重复的历史 registry 触发数据防重复检查，**在写出 holdout 前失败**，保留为 `failed_before_output`；随后使用连续历史 registry 和该失败预留成功生成一次 H3。没有按成绩重抽、覆盖或删除失败记录。
- H2a（manifest `25f1dc…`，五候选旧二进制）与 H2b（`a454e5…`，三候选修复后二进制）是不同数据/初态/二进制轮次，不得 pooling。H3 也不与它们合并计算教师胜率。

后续研究应优先解决：陈旧负价值与风险屏蔽导致的长期拒动、上下文分桶的有效性/稀疏迁移、以及恢复期间有界探索的成本；不是继续增加全局学习率或把 EWMA 适应归功于教师。任何新算法都需要重新预注册并在独立 Validation 上选择参数。
