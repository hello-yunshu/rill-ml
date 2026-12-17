# 私有真实数据工具（RillML 1.10 v1.6）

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
固定预测（train→valid/test）与 4 块 3 折前向验证（清除跨折重叠目标）。消融对比
"仅历史特征" 与 "历史 + 上下文（dpi/缺失掩码等）"。指标含全体/持平/正降 MAE、偏差、
Brier、覆盖率、正降与零降比例、缺失率、不重叠窗口复核、按日块均值±标准误与 bootstrap。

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

约束：执行成功、未回滚、零置信度、持平电量都不是奖励；reward 缺失保持 null，只有显式数值
零才计为有效奖励；状态导出没有 `schemaVersion` 字段时验收项显式标为 unavailable，不伪造为 3。

```bash
python3 openwrt_replay.py \
  --data-dir /tmp/private-v16 \
  --out /tmp/rillml-real-v16/openwrt_report.json
```

## 测试

```bash
python3 -m unittest test_mira test_openwrt -v
```

## 边界

- 只有单一设备组、约 30.8 天的相对时间快照；窗口重叠、日块数量少，结果只作离线诊断，
  不构成续航提升、耗尽时间或独立泛化声明。
- 不把 Mira 降幅注入策略 reward，不把 Mira 表映射为候选动作。
- 换环境且无私有包时只跑合成夹具，并明确真实任务未运行。
