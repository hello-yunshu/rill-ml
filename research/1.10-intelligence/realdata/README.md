# 私有真实数据工具（RillML 1.10 v1.7.1）

本目录只放**通用代码与纯合成夹具**。真实快照、派生明细与拟合参数一律不进入仓库：

- 输入只从受权私有目录读取（默认 `/tmp/private-v16`，含 `mira.jsonl`、
  `mira_intervals.jsonl`、`openwrt_events.jsonl`、`openwrt_state.jsonl`）。
- 输出只写仓库外的 `/tmp/rillml-real-v16/`。
- `test_mira.py` / `test_openwrt.py` 只构造内存与临时目录中的合成数据，不读取真实目录。

## mira_predict.py

只处理 `componentId=mouse`（receiver 固定/重复上报不作独立训练）。按 mouse 相对时间
60/20/20 切分 train/valid/test；每个起点预测 H=30/60 分钟后的电量降幅，标签取同段首个
达到 `t0+H` 的观测（最多晚 10 分钟），窗口跨界与路径含非 candidate 区间一律丢弃。历史
特征只累计起点之前已到达的相邻区间，标签终点只用于事后评估。

模型（纯 Python 标准库）：A 持平基线、B 滚动放电率、C 岭回归（正规方程 + 高斯消元）、
D 两阶段（逻辑回归门控 × 正降条件岭回归幅度）。标准化与参数只在训练部分拟合；报告
固定预测（train→valid/test）、4 块 3 折前向验证（清除跨折重叠目标）与**延迟更新**
（只在标签成熟 `t_label <= t0` 后按到达顺序更新，预测时未来标签不可见）。消融对比
"仅历史特征" 与 "历史 + 上下文（dpi/缺失掩码等）"。指标含全体/持平/正降 MAE、偏差、
Brier、覆盖率、正降与零降比例、缺失率、实际时距偏差、被拒原因计数、不重叠窗口复核、
按日块均值±标准误与 bootstrap，以及长间隔/回升敏感性（放宽路径仅作诊断）。

`recommendation` 只在 valid 段按 `MAE_all` 选模型，test 段只用于如实报告；test 不优于
持平基线时给出持平回退，不做阈值调参。

```bash
python3 mira_predict.py \
  --data-dir /tmp/private-v16 \
  --out /tmp/rillml-real-v16/mira_report.json
```

## openwrt_replay.py

按 boot 分桶逐事件回放状态机（boot 之间时间不可比较，boot 内乱序事件拒绝），完整对象
去重后统计 refresh / invalidated / commit / applied / rollback / orphan 与时间差，并把
commit 与 conservative.action 一一配对。状态文件按上下文统计 `validatedSamples`、按候选
统计 attempt / success / failure / rollback / validatedOutcomeCount。输出 `per_boot`、
`totals`、`ambiguities`、`compat_matrix`、`acceptance`。

证据必须分列，不能互相替代：

- `log_observation`：历史日志里有什么。历史快照没有学习参数与调用轨迹，学习参数状态
  显式标 `UNKNOWN`，**禁止**由"字段不存在"推导"未变化"。
- `controlled_replay`：受控插桩回放（合成夹具 + 真实事件序列驱动，均标注为受控回放）。
  在唯一奖励入口计数 `reward_entry_calls`，只对学习参数取
  `learning_params_sha256_before/after`（不含计数器、状态、拓扑、时间戳）；缺失奖励
  （null/无字段）0 次调用、哈希不变；显式数值零奖励恰好 1 次更新。
- `device_state`：真实设备状态导出（`openwrt_state.jsonl`）的计数与 schema 情况。

约束：执行成功、未回滚、零置信度、持平电量、超时都不是奖励；reward 缺失保持 null，只有
显式数值零才计为有效奖励；状态导出没有 `schemaVersion` 字段时验收项显式标为 unavailable，
不伪造为 3。

```bash
python3 openwrt_replay.py \
  --data-dir /tmp/private-v16 \
  --out /tmp/rillml-real-v16/openwrt_report.json
```

## 测试

```bash
python3 -m unittest discover -s research/1.10-intelligence/realdata -p "test_*.py" -v
```

覆盖：缺失奖励零调用、合法零奖励恰好一次、历史学习参数 UNKNOWN、受控回放三类证据分列、
boot 隔离与乱序拒绝、跨分割边界丢弃、未来值扰动不改变当下预测、延迟更新只在标签成熟后
更新、时距偏差与回升/长间隔敏感性。

## 边界

- 只有单一设备组、约 30.8 天的相对时间快照；窗口重叠、日块数量少，结果只作离线诊断，
  不构成续航提升、耗尽时间或独立泛化声明。
- 不把 Mira 降幅注入策略 reward，不把 Mira 表映射为候选动作。
- 受控回放只证明奖励入口契约与哈希范围，不等同于真实设备学习状态。
- 换环境且无私有包时只跑合成夹具，并明确真实任务未运行。
