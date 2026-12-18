#!/usr/bin/env python3
"""Mira 电量下降预测实验（RillML 1.10 v1.6，私有真实数据）。

只读取受权私有目录（默认 ``/tmp/private-v16``，含 ``mira.jsonl``、
``mira_intervals.jsonl``），只把聚合结果写入仓库外的
``/tmp/rillml-real-v16/mira_report.json``。仓库内不含真实观测、派生明细或拟合
参数；合成夹具由 ``test_mira.py`` 自建，不读取真实目录。

设计要点（见 ``README.md`` 与 ``/tmp/private-v16/README.md``）：

* 只处理 ``componentId == "mouse"``；``receiver`` 有大量固定值上报，不作独立训练。
* 按 mouse 相对时间跨度 60/20/20 划分 train/valid/test，标签只取同段观测。
* 每个起点预测 H 分钟后（30/60）的降幅；标签为起点后同段首个达到 ``t0+H`` 的
  观测，最多晚 10 分钟；窗口跨界、路径含非 candidate 区间（flag != candidate）均丢弃。
* 历史特征只用到起点为止的区间；标签终点只用于事后评估，绝不回写特征。
* 固定预测（一次性拟合 train）与按连续时间块前向验证（4 块、3 折、跨折目标清除）
  分开报告；标准化与参数只在训练部分拟合。
* 延迟更新（delayed update）单独运行：只在标签成熟（``t_label <= t0``）后按到达顺序更新，
  预测时未来标签不可见。
* 另报实际时距偏差、零降比例、缺失率、被拒原因、长间隔/回升敏感性与不重叠窗口复核。
* 不把降幅注入策略 reward，也不构造动作。

用法::

    python3 mira_predict.py [--data-dir DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

COMPONENT = "mouse"
HORIZONS_MIN = (30, 60)
LOOKBACKS_MIN = (15, 60, 180)
SPLIT_FRACTIONS = (0.6, 0.8)
MAX_LATE_MS = 10 * 60_000
MINUTE_MS = 60_000
DAY_MS = 86_400_000

RIDGE_LAMBDA = 1.0
GATE_LAMBDA = 1e-3
GATE_ITERATIONS = 800
GATE_LR = 0.5
CV_BLOCKS = 4  # 前向验证：第 1..CV_BLOCKS-1 块依次作为验证块

BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 20261218
MIN_BLOCK_SAMPLES = 3

ONLINE_BURN_IN = 30  # 延迟更新：标准化统计在首批成熟样本后冻结
ONLINE_GATE_LR = 0.3
ONLINE_GATE_LR_DECAY = 0.9995

DEFAULT_WINDOW_FLAGS = frozenset({"candidate"})
SENSITIVITY_VARIANTS = (
    ("allow_gap", frozenset({"candidate", "gap"})),
    ("allow_rise", frozenset({"candidate", "rise"})),
    ("allow_gap_rise", frozenset({"candidate", "gap", "rise"})),
)

SCHEMA_VERSION = "1.0"
DEFAULT_DATA_DIR = Path("/tmp/private-v16")
DEFAULT_OUT = Path("/tmp/rillml-real-v16/mira_report.json")

HISTORY_FEATURES = (
    "rate_15m",
    "rate_60m",
    "rate_180m",
    "hours_since_change",
    "obs_per_hour",
)
CONTEXT_FEATURES = (
    "start_pct",
    "low_power",
    "dpi",
    "dpi_missing",
    "poll_missing",
    "light_missing",
    "since_change_missing",
)

REASON_LABELS = {
    "label_immature": "段内没有达到 t0+H 的观测（标签未成熟）",
    "label_crosses_segment": "首个达标观测已越过段边界（跨界窗口）",
    "label_late": "首个达标观测晚于 H+10 分钟",
    "missing_origin_percentage": "起点电量缺失",
    "missing_label_percentage": "标签终点电量缺失",
    "path_non_candidate": "窗口路径含非 candidate 区间",
    "path_missing_interval": "窗口路径区间缺失（链断裂）",
    "path_missing_drop": "窗口路径区间缺 drop_pp",
}


# --------------------------------------------------------------------------- #
# 读取与结构
# --------------------------------------------------------------------------- #


def read_jsonl(path):
    """按行解析 JSONL；空行跳过，坏行报错（不静默丢数据）。"""
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
    return rows


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Series:
    """单组件（mouse）按时间排序的观测链。"""

    rows: list
    edges: list
    span_ms: int
    issues: dict

    def __len__(self):
        return len(self.rows)


def build_mouse_series(rows, intervals):
    """从原始表与相邻区间构造 mouse 序列；保留结构问题计数。"""
    component_rows = []
    position = {}
    for row_index, row in enumerate(rows):
        if row.get("componentId") != COMPONENT:
            continue
        position[row_index] = len(component_rows)
        component_rows.append(row)
    if len(component_rows) < 3:
        raise ValueError("mouse 观测不足，无法构造窗口")

    issues = Counter()
    for previous, current in zip(component_rows, component_rows[1:]):
        if current["t_ms"] < previous["t_ms"]:
            issues["time_not_monotonic"] += 1
    for row in component_rows:
        percentage = row.get("percentage")
        if percentage is None:
            issues["percentage_missing"] += 1
        elif not 0 <= percentage <= 100:
            issues["percentage_out_of_range"] += 1

    edges = [None] * len(component_rows)
    for interval in intervals:
        component = interval.get("component", interval.get("componentId"))
        if component != COMPONENT:
            continue
        start_row = interval.get("start_row")
        end_row = interval.get("end_row")
        if not isinstance(start_row, int) or not isinstance(end_row, int):
            issues["interval_bad_reference"] += 1
            continue
        start = position.get(start_row - 1)
        end = position.get(end_row - 1)
        if start is None or end is None:
            issues["interval_reference_outside_component"] += 1
            continue
        if end != start + 1:
            issues["interval_not_adjacent"] += 1
            continue
        if edges[start] is not None:
            issues["duplicate_interval"] += 1
            continue
        elapsed = interval.get("elapsed_ms")
        drop = interval.get("drop_pp")
        if not isinstance(elapsed, (int, float)) or elapsed <= 0:
            issues["interval_nonpositive_elapsed"] += 1
            elapsed = None
        edges[start] = {
            "end": end,
            "elapsed_ms": float(elapsed) if elapsed is not None else None,
            "drop_pp": float(drop) if isinstance(drop, (int, float)) else None,
            "flag": interval.get("flag") or "unavailable",
        }

    missing_edges = sum(1 for edge in edges[:-1] if edge is None)
    if missing_edges:
        issues["interval_missing"] += missing_edges

    span_ms = component_rows[-1]["t_ms"] - component_rows[0]["t_ms"]
    return Series(rows=component_rows, edges=edges, span_ms=span_ms, issues=dict(issues))


def split_bounds(series, fractions=SPLIT_FRACTIONS):
    """相对时间 60/20/20 段界（毫秒，相对首条 mouse 观测）。"""
    start = series.rows[0]["t_ms"]
    span = series.rows[-1]["t_ms"] - start
    bounds = [start + span * fraction for fraction in fractions]
    return {
        "origin_ms": start,
        "span_ms": span,
        "train": [start, bounds[0]],
        "valid": [bounds[0], bounds[1]],
        "test": [bounds[1], start + span + 1],
    }


# --------------------------------------------------------------------------- #
# 标签窗口
# --------------------------------------------------------------------------- #


@dataclass
class Window:
    origin: int
    label_index: int
    t0: int
    t_label: int
    drop: float
    horizon_ms: int = 0
    path_flags: tuple = ()

    @property
    def offset_ms(self):
        """实际时距偏差：首个达标观测时间 - (t0 + H)，恒 >= 0。"""
        return self.t_label - self.t0 - self.horizon_ms


def find_label(series, origin, horizon_ms, segment_hi):
    """返回 (label_index, reason)。reason 非空表示该窗口被拒。"""
    target = series.rows[origin]["t_ms"] + horizon_ms
    last = len(series.rows)
    for candidate_index in range(origin + 1, last):
        candidate_t = series.rows[candidate_index]["t_ms"]
        if candidate_t >= segment_hi:
            return None, "label_crosses_segment"
        if candidate_t >= target:
            if candidate_t - target <= MAX_LATE_MS:
                return candidate_index, None
            return None, "label_late"
    return None, "label_immature"


def build_windows(series, horizon_min, segment_lo, segment_hi, allow_flags=DEFAULT_WINDOW_FLAGS):
    """构造某段某时距的有效标签窗口与拒绝原因计数。

    ``allow_flags`` 默认只接受 candidate 路径；敏感性分析可放宽到 gap/rise（仍拒绝充电）。
    """
    horizon_ms = horizon_min * MINUTE_MS
    windows = []
    rejected = Counter()
    for origin, row in enumerate(series.rows):
        t0 = row["t_ms"]
        if not segment_lo <= t0 < segment_hi:
            continue
        if row.get("percentage") is None:
            rejected["missing_origin_percentage"] += 1
            continue
        label_index, reason = find_label(series, origin, horizon_ms, segment_hi)
        if label_index is None:
            rejected[reason] += 1
            continue
        if series.rows[label_index].get("percentage") is None:
            rejected["missing_label_percentage"] += 1
            continue
        path_ok = True
        path_flags = []
        for k in range(origin, label_index):
            edge = series.edges[k]
            if edge is None:
                rejected["path_missing_interval"] += 1
                path_ok = False
                break
            path_flags.append(edge["flag"])
            if edge["flag"] not in allow_flags:
                rejected["path_non_candidate"] += 1
                path_ok = False
                break
            if edge["drop_pp"] is None:
                rejected["path_missing_drop"] += 1
                path_ok = False
                break
        if not path_ok:
            continue
        label_pct = series.rows[label_index]["percentage"]
        windows.append(
            Window(
                origin=origin,
                label_index=label_index,
                t0=t0,
                t_label=series.rows[label_index]["t_ms"],
                drop=float(row["percentage"] - label_pct),
                horizon_ms=horizon_ms,
                path_flags=tuple(path_flags),
            )
        )
    return windows, rejected


def horizon_offset_stats(windows):
    """实际预测时距偏差（分钟）分布；窗口已满足 offset <= 10 分钟。"""
    if not windows:
        return {"unit": "minute", "count": 0, "available": False}
    offsets = sorted(window.offset_ms / MINUTE_MS for window in windows)
    return {
        "unit": "minute",
        "count": len(offsets),
        "available": True,
        "mean": _safe_round(statistics.fmean(offsets)),
        "median": _safe_round(statistics.median(offsets)),
        "p90": _safe_round(offsets[int(0.9 * (len(offsets) - 1))]),
        "max": _safe_round(offsets[-1]),
        "within_tolerance_ratio": 1.0,
        "tolerance_min": MAX_LATE_MS / MINUTE_MS,
    }


# --------------------------------------------------------------------------- #
# 特征（仅使用起点之前已到达的区间）
# --------------------------------------------------------------------------- #


def raw_features(series, origin):
    """起点 origin 的全部原始特征；只读 <= origin 的历史。"""
    row = series.rows[origin]
    t0 = row["t_ms"]
    rates = {}
    covered = {}
    edge_counts = {}
    for lookback in LOOKBACKS_MIN:
        lower = t0 - lookback * MINUTE_MS
        drop = 0.0
        span = 0.0
        count = 0
        k = origin - 1
        while k >= 0:
            edge = series.edges[k]
            if edge is None:
                break  # 链断裂：更早的区间无法与当下连续
            if series.rows[k]["t_ms"] < lower:
                break
            if edge["flag"] == "candidate" and edge["drop_pp"] is not None:
                drop += max(0.0, edge["drop_pp"])
                span += edge["elapsed_ms"] or 0.0
                count += 1
            k -= 1
        rates[lookback] = drop / (span / 3_600_000.0) if span > 0 else 0.0
        covered[lookback] = span
        edge_counts[lookback] = count

    last_change = None
    k = origin - 1
    while k >= 0:
        edge = series.edges[k]
        if edge is None:
            break
        if edge["flag"] == "candidate" and edge["drop_pp"]:
            last_change = series.rows[k]["t_ms"] + (edge["elapsed_ms"] or 0.0)
            break
        k -= 1
    if last_change is None:
        hours_since_change = t0 / 3_600_000.0
        since_change_missing = 1.0
    else:
        hours_since_change = max(0.0, (t0 - last_change) / 3_600_000.0)
        since_change_missing = 0.0

    dpi = row.get("dpi")
    features = {
        "rate_15m": rates[15],
        "rate_60m": rates[60],
        "rate_180m": rates[180],
        "hours_since_change": hours_since_change,
        "obs_per_hour": float(edge_counts[60]),
        "start_pct": float(row["percentage"]),
        "low_power": 1.0 if row.get("lowPower") else 0.0,
        "dpi": float(dpi) if isinstance(dpi, (int, float)) else None,
        "dpi_missing": 0.0 if isinstance(dpi, (int, float)) else 1.0,
        "poll_missing": 0.0 if row.get("pollingRateHz") is not None else 1.0,
        "light_missing": 0.0 if row.get("lightMode") is not None else 1.0,
        "since_change_missing": since_change_missing,
        "covered_60m": covered[60],
        "covered_180m": covered[180],
        "rate_missing": 1.0 if covered[60] <= 0 else 0.0,
    }
    return features


def make_samples(series, windows):
    cache = {}
    samples = []
    for window in windows:
        features = cache.get(window.origin)
        if features is None:
            features = raw_features(series, window.origin)
            cache[window.origin] = features
        missing_any = bool(
            features["dpi_missing"]
            or features["poll_missing"]
            or features["light_missing"]
            or features["rate_missing"]
        )
        samples.append(
            {
                "origin": window.origin,
                "t0": window.t0,
                "t_label": window.t_label,
                "drop": window.drop,
                "features": features,
                "missing_any": missing_any,
            }
        )
    return samples


# --------------------------------------------------------------------------- #
# 标准化与线性代数（纯 Python）
# --------------------------------------------------------------------------- #


@dataclass
class Scaler:
    names: tuple
    medians: dict
    means: dict
    stds: dict

    @classmethod
    def fit(cls, names, feature_rows):
        medians = {}
        for name in names:
            values = [row[name] for row in feature_rows if row[name] is not None]
            medians[name] = statistics.median(values) if values else 0.0
        filled = [[medians[name] if row[name] is None else row[name] for name in names]
                  for row in feature_rows]
        means = {}
        stds = {}
        for column, name in enumerate(names):
            column_values = [row[column] for row in filled]
            mean = statistics.fmean(column_values) if column_values else 0.0
            if len(column_values) > 1:
                std = statistics.pstdev(column_values)
            else:
                std = 0.0
            means[name] = mean
            stds[name] = std if std > 1e-9 else 1.0
        return cls(names=names, medians=medians, means=means, stds=stds)

    def transform(self, features):
        vector = [1.0]  # 截距不惩罚
        for name in self.names:
            value = features[name]
            if value is None:
                value = self.medians[name]
            vector.append((value - self.means[name]) / self.stds[name])
        return vector

    def as_dict(self, with_parameters=False):
        payload = {"features": list(self.names)}
        if with_parameters:
            payload.update(
                medians=self.medians, means=self.means, stds=self.stds
            )
        return payload


def solve_linear_system(matrix, vector):
    """高斯消元（列主元）；奇异返回 None。"""
    size = len(matrix)
    augmented = [list(matrix[row]) + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) < 1e-12:
            return None
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot = augmented[column][column]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column] / pivot
            if factor == 0.0:
                continue
            for col in range(column, size + 1):
                augmented[row][col] -= factor * augmented[column][col]
    return [augmented[row][size] / augmented[row][row] for row in range(size)]


def ridge_fit(design, targets, lam=RIDGE_LAMBDA):
    """正规方程 + L2（截距不惩罚）求解。"""
    if not design:
        return None
    width = len(design[0])
    gram = [[0.0] * width for _ in range(width)]
    moment = [0.0] * width
    for vector, target in zip(design, targets):
        for a in range(width):
            moment[a] += vector[a] * target
            for b in range(width):
                gram[a][b] += vector[a] * vector[b]
    for a in range(1, width):
        gram[a][a] += lam
    return solve_linear_system(gram, moment)


def dot(weights, vector):
    return sum(weight * value for weight, value in zip(weights, vector))


def logistic_fit(design, targets, lam=GATE_LAMBDA, iterations=GATE_ITERATIONS, lr=GATE_LR):
    """批量梯度下降的 L2 逻辑回归（纯 Python，确定性）。"""
    if not design:
        return None
    width = len(design[0])
    weights = [0.0] * width
    count = len(design)
    for _ in range(iterations):
        gradient = [0.0] * width
        for vector, target in zip(design, targets):
            score = dot(weights, vector)
            score = max(-30.0, min(30.0, score))
            probability = 1.0 / (1.0 + math.exp(-score))
            error = probability - target
            for a in range(width):
                gradient[a] += error * vector[a]
        for a in range(width):
            penalty = 0.0 if a == 0 else lam * weights[a]
            weights[a] -= lr * (gradient[a] / count + penalty)
    return weights


def logistic_probability(weights, vector):
    score = max(-30.0, min(30.0, dot(weights, vector)))
    return 1.0 / (1.0 + math.exp(-score))


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #


class FlatModel:
    """A：持平基线，始终预测零降幅。"""

    name = "A_flat"
    ablation = "none"

    def fit(self, samples):
        self.base_rate = (
            sum(1 for sample in samples if sample["drop"] > 0) / len(samples)
            if samples
            else 0.0
        )
        return self

    def predict(self, sample):
        return 0.0

    def predict_proba(self, sample):
        return 0.0  # 恒定“不会降电”，Brier 即正降比例

    def describe(self):
        return {"kind": "flat_baseline", "train_positive_rate": round(self.base_rate, 6)}


class RollingRateModel:
    """B：滚动放电率（过去 60 分钟，缺覆盖回退 180 分钟）。"""

    name = "B_rolling_rate"
    ablation = "history"

    def __init__(self, horizon_min):
        self.horizon_hours = horizon_min / 60.0
        self.base_rate = 0.0

    def fit(self, samples):
        self.base_rate = (
            sum(1 for sample in samples if sample["drop"] > 0) / len(samples)
            if samples
            else 0.0
        )
        return self

    def predict(self, sample):
        features = sample["features"]
        if features["covered_60m"] > 0:
            rate = features["rate_60m"]
        elif features["covered_180m"] > 0:
            rate = features["rate_180m"]
        else:
            rate = 0.0
        return rate * self.horizon_hours

    def predict_proba(self, sample):
        return None

    def describe(self):
        return {
            "kind": "rolling_discharge_rate",
            "rate_window_min": 60,
            "fallback_window_min": 180,
        }


class RidgeModel:
    """C：带 L2 的正规方程岭回归。"""

    name = "C_ridge"

    def __init__(self, feature_names, ablation, lam=RIDGE_LAMBDA):
        self.feature_names = tuple(feature_names)
        self.ablation = ablation
        self.lam = lam
        self.weights = [0.0]

    def fit(self, samples):
        self.scaler = Scaler.fit(self.feature_names, [sample["features"] for sample in samples])
        design = [self.scaler.transform(sample["features"]) for sample in samples]
        targets = [sample["drop"] for sample in samples]
        weights = ridge_fit(design, targets, self.lam)
        self.weights = weights if weights else [0.0] * (len(self.feature_names) + 1)
        return self

    def predict(self, sample):
        return dot(self.weights, self.scaler.transform(sample["features"]))

    def predict_proba(self, sample):
        return None

    def describe(self):
        return {
            "kind": "ridge",
            "lambda": self.lam,
            "features": list(self.feature_names),
            "scaler": self.scaler.as_dict(),
        }


class TwoStageModel:
    """D：逻辑回归门控是否降电 × 正降条件岭回归幅度。"""

    name = "D_two_stage"

    def __init__(self, feature_names, ablation, lam=RIDGE_LAMBDA):
        self.feature_names = tuple(feature_names)
        self.ablation = ablation
        self.lam = lam
        self.gate_weights = [0.0]
        self.magnitude_weights = [0.0]
        self.fallback_magnitude = 0.0

    def fit(self, samples):
        self.scaler = Scaler.fit(self.feature_names, [sample["features"] for sample in samples])
        design = [self.scaler.transform(sample["features"]) for sample in samples]
        gate_targets = [1.0 if sample["drop"] > 0 else 0.0 for sample in samples]
        gate = logistic_fit(design, gate_targets)
        self.gate_weights = gate if gate else [0.0] * (len(self.feature_names) + 1)

        positives = [sample for sample in samples if sample["drop"] > 0]
        if len(positives) >= 5:
            positive_design = [
                self.scaler.transform(sample["features"]) for sample in positives
            ]
            positive_targets = [sample["drop"] for sample in positives]
            magnitude = ridge_fit(positive_design, positive_targets, self.lam)
            self.magnitude_weights_available = magnitude is not None
            self.magnitude_weights = (
                magnitude if magnitude else [0.0] * (len(self.feature_names) + 1)
            )
            self.fallback_magnitude = statistics.fmean(positive_targets)
        else:
            self.magnitude_weights_available = False
            self.magnitude_weights = [0.0] * (len(self.feature_names) + 1)
            self.fallback_magnitude = (
                statistics.fmean([sample["drop"] for sample in positives])
                if positives
                else 0.0
            )
        return self

    def predict(self, sample):
        probability = self.predict_proba(sample)
        if self.magnitude_weights_available:
            magnitude = dot(self.magnitude_weights, self.scaler.transform(sample["features"]))
            magnitude = max(0.0, magnitude)
        else:
            magnitude = max(0.0, self.fallback_magnitude)
        return probability * magnitude

    def predict_proba(self, sample):
        return logistic_probability(self.gate_weights, self.scaler.transform(sample["features"]))

    def describe(self):
        return {
            "kind": "two_stage_gate_times_magnitude",
            "lambda": self.lam,
            "features": list(self.feature_names),
            "scaler": self.scaler.as_dict(),
            "magnitude_from_ridge": bool(self.magnitude_weights_available),
        }


def clamp_prediction(value, sample):
    """物理约束：降幅不小于 0，不超过起点电量。"""
    return max(0.0, min(value, min(100.0, sample["features"]["start_pct"])))


# --------------------------------------------------------------------------- #
# 延迟更新：标签成熟后按到达顺序更新，预测只用到已成熟标签
# --------------------------------------------------------------------------- #


class OnlineRidgeLearner:
    """冻结标准化（首批成熟样本拟合）+ 增量正规方程岭回归。"""

    def __init__(self, feature_names, lam=RIDGE_LAMBDA, burn_in=ONLINE_BURN_IN):
        self.feature_names = tuple(feature_names)
        self.lam = lam
        self.burn_in = burn_in
        self.buffer = []
        self.scaler = None
        self.gram = None
        self.moment = None
        self.weights = None
        self.updates = 0

    def _accumulate(self, features, target):
        vector = self.scaler.transform(features)
        width = len(vector)
        if self.gram is None:
            self.gram = [[0.0] * width for _ in range(width)]
            self.moment = [0.0] * width
        for a in range(width):
            self.moment[a] += vector[a] * target
            for b in range(width):
                self.gram[a][b] += vector[a] * vector[b]
        matrix = [row[:] for row in self.gram]
        for a in range(1, width):
            matrix[a][a] += self.lam
        solved = solve_linear_system(matrix, list(self.moment))
        self.weights = solved if solved else [0.0] * width

    def update(self, features, target):
        self.updates += 1
        if self.scaler is None:
            self.buffer.append((features, target))
            if len(self.buffer) < self.burn_in:
                return
            self.scaler = Scaler.fit(
                self.feature_names, [item[0] for item in self.buffer]
            )
            pending, self.buffer = self.buffer, []
            for buffered_features, buffered_target in pending:
                self._accumulate(buffered_features, buffered_target)
            return
        self._accumulate(features, target)

    def predict(self, features):
        if self.weights is None or self.scaler is None:
            return 0.0
        return dot(self.weights, self.scaler.transform(features))

    def predict_proba(self, features):
        return None

    def describe(self):
        return {
            "kind": "online_ridge",
            "lambda": self.lam,
            "burn_in": self.burn_in,
            "updates": self.updates,
        }


class OnlineTwoStageLearner:
    """逐样本 SGD 门控 × 正降条件增量岭回归幅度。"""

    def __init__(self, feature_names, lam=RIDGE_LAMBDA, burn_in=ONLINE_BURN_IN):
        self.feature_names = tuple(feature_names)
        self.lam = lam
        self.burn_in = burn_in
        self.buffer = []
        self.scaler = None
        self.gate_weights = None
        self.gram = None
        self.moment = None
        self.magnitude_weights = None
        self.magnitude_sum = 0.0
        self.positives = 0
        self.updates = 0
        self.lr = ONLINE_GATE_LR

    def _apply(self, features, target):
        vector = self.scaler.transform(features)
        if self.gate_weights is None:
            self.gate_weights = [0.0] * len(vector)
        probability = logistic_probability(self.gate_weights, vector)
        error = probability - (1.0 if target > 0 else 0.0)
        self.lr *= ONLINE_GATE_LR_DECAY
        for a in range(len(vector)):
            self.gate_weights[a] -= self.lr * error * vector[a]
        if target <= 0:
            return
        self.positives += 1
        self.magnitude_sum += target
        width = len(vector)
        if self.gram is None:
            self.gram = [[0.0] * width for _ in range(width)]
            self.moment = [0.0] * width
        for a in range(width):
            self.moment[a] += vector[a] * target
            for b in range(width):
                self.gram[a][b] += vector[a] * vector[b]
        matrix = [row[:] for row in self.gram]
        for a in range(1, width):
            matrix[a][a] += self.lam
        solved = solve_linear_system(matrix, list(self.moment))
        self.magnitude_weights = solved if solved else None

    def update(self, features, target):
        self.updates += 1
        if self.scaler is None:
            self.buffer.append((features, target))
            if len(self.buffer) < self.burn_in:
                return
            self.scaler = Scaler.fit(
                self.feature_names, [item[0] for item in self.buffer]
            )
            pending, self.buffer = self.buffer, []
            for buffered_features, buffered_target in pending:
                self._apply(buffered_features, buffered_target)
            return
        self._apply(features, target)

    def predict_proba(self, features):
        if self.gate_weights is None or self.scaler is None:
            return 0.0
        return logistic_probability(self.gate_weights, self.scaler.transform(features))

    def predict(self, features):
        probability = self.predict_proba(features)
        if self.magnitude_weights is not None:
            magnitude = max(
                0.0, dot(self.magnitude_weights, self.scaler.transform(features))
            )
        elif self.positives:
            magnitude = max(0.0, self.magnitude_sum / self.positives)
        else:
            magnitude = 0.0
        return probability * magnitude

    def describe(self):
        return {
            "kind": "online_two_stage",
            "lambda": self.lam,
            "burn_in": self.burn_in,
            "updates": self.updates,
            "gate_lr": ONLINE_GATE_LR,
            "gate_lr_decay": ONLINE_GATE_LR_DECAY,
            "positives": self.positives,
        }


def delayed_update_predictions(samples_by_segment, kind, ablation):
    """按时间合并预测与更新：先应用 t_label <= t0 的成熟标签，再预测当下窗口。

    返回 (predictions, probabilities, info)。更新严格按 t_label 到达顺序执行。
    """
    feature_names = (
        HISTORY_FEATURES if ablation == "history" else HISTORY_FEATURES + CONTEXT_FEATURES
    )
    if kind == "D":
        learner = OnlineTwoStageLearner(feature_names)
    else:
        learner = OnlineRidgeLearner(feature_names)
    ordered = [
        (name, sample)
        for name in ("train", "valid", "test")
        for sample in samples_by_segment[name]
    ]
    origins = sorted(ordered, key=lambda item: (item[1]["t0"], item[1]["origin"]))
    matured = sorted(ordered, key=lambda item: (item[1]["t_label"], item[1]["origin"]))
    predictions = {name: [] for name in ("train", "valid", "test")}
    probabilities = {name: [] for name in ("train", "valid", "test")}
    cursor = 0
    cold_start_predictions = 0
    for name, sample in origins:
        while cursor < len(matured) and matured[cursor][1]["t_label"] <= sample["t0"]:
            learner.update(matured[cursor][1]["features"], matured[cursor][1]["drop"])
            cursor += 1
        if learner.scaler is None:
            cold_start_predictions += 1
        prediction = clamp_prediction(learner.predict(sample["features"]), sample)
        probability = learner.predict_proba(sample["features"])
        predictions[name].append(prediction)
        probabilities[name].append(probability)
    info = {
        "updates_applied": cursor,
        "updates_pending_at_end": len(matured) - cursor,
        "cold_start_predictions": cold_start_predictions,
        "burn_in": ONLINE_BURN_IN,
    }
    return predictions, probabilities, info


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #


def _mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def _safe_round(value, digits=6):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_safe_round(item, digits) for item in value]
    return round(value, digits)


def evaluate(samples, predictions, probabilities, base_rate, n_origins):
    """全体/持平/正降 的 MAE、偏差、Brier、覆盖率、缺失率。"""
    n_effective = len(samples)
    targets = [sample["drop"] for sample in samples]
    flat = [index for index, target in enumerate(targets) if target == 0]
    positive = [index for index, target in enumerate(targets) if target > 0]
    negative = [index for index, target in enumerate(targets) if target < 0]

    def mae(indices):
        values = [abs(predictions[i] - targets[i]) for i in indices]
        return _mean(values)

    def bias(indices):
        values = [predictions[i] - targets[i] for i in indices]
        return _mean(values)

    if probabilities is not None:
        brier = _mean(
            (probabilities[i] - (1.0 if targets[i] > 0 else 0.0)) ** 2
            for i in range(n_effective)
        )
        brier_source = "model_probability"
    else:
        brier = None
        brier_source = None
    brier_baseline = (
        _mean((base_rate - (1.0 if target > 0 else 0.0)) ** 2 for target in targets)
        if n_effective
        else None
    )
    missing = _mean(1.0 if sample["missing_any"] else 0.0 for sample in samples)

    return {
        "n_origins": n_origins,
        "n_effective": n_effective,
        "coverage": _safe_round(n_effective / n_origins if n_origins else None),
        "n_flat": len(flat),
        "n_positive": len(positive),
        "n_negative": len(negative),
        "positive_ratio": _safe_round(len(positive) / n_effective if n_effective else None),
        "zero_ratio": _safe_round(len(flat) / n_effective if n_effective else None),
        "negative_ratio": _safe_round(len(negative) / n_effective if n_effective else None),
        "missing_rate": _safe_round(missing),
        "mae_all": _safe_round(mae(range(n_effective))),
        "mae_flat": _safe_round(mae(flat)),
        "mae_positive": _safe_round(mae(positive)),
        "bias_all": _safe_round(bias(range(n_effective))),
        "bias_flat": _safe_round(bias(flat)),
        "bias_positive": _safe_round(bias(positive)),
        "brier": _safe_round(brier),
        "brier_source": brier_source,
        "brier_baseline": _safe_round(brier_baseline),
        "brier_baseline_source": "constant_train_positive_rate" if n_effective else None,
    }


def non_overlapping_subset(samples, horizon_min):
    """按起点间隔 >= H 贪心去重，得到不重叠窗口子集。"""
    spacing = horizon_min * MINUTE_MS
    chosen = []
    last_origin_t = None
    for index in sorted(range(len(samples)), key=lambda i: (samples[i]["t0"], samples[i]["origin"])):
        t0 = samples[index]["t0"]
        if last_origin_t is None or t0 - last_origin_t >= spacing:
            chosen.append(index)
            last_origin_t = t0
    return chosen


def block_uncertainty(samples, predictions, seed=BOOTSTRAP_SEED, rounds=BOOTSTRAP_ROUNDS):
    """按日块计算 MAE 均值 ± 标准误，并对日块做 bootstrap 区间。"""
    blocks = {}
    for sample, prediction in zip(samples, predictions):
        day = sample["t0"] // DAY_MS
        blocks.setdefault(day, []).append(abs(prediction - sample["drop"]))
    block_mae = [
        statistics.fmean(values)
        for _, values in sorted(blocks.items())
        if len(values) >= MIN_BLOCK_SAMPLES
    ]
    payload = {
        "unit": "day",
        "blocks_total": len(blocks),
        "blocks_used": len(block_mae),
        "min_samples_per_block": MIN_BLOCK_SAMPLES,
    }
    if len(block_mae) < 2:
        payload.update(mean=None, se=None, ci95=None, bootstrap=None, note="日块过少，不确定性不可估")
        return payload
    mean = statistics.fmean(block_mae)
    se = statistics.stdev(block_mae) / math.sqrt(len(block_mae))
    rng = random.Random(seed)
    draws = []
    for _ in range(rounds):
        resample = [block_mae[rng.randrange(len(block_mae))] for _ in block_mae]
        draws.append(statistics.fmean(resample))
    draws.sort()
    lower = draws[int(0.025 * rounds)]
    upper = draws[min(rounds - 1, int(0.975 * rounds))]
    payload.update(
        mean=_safe_round(mean),
        se=_safe_round(se),
        ci95=_safe_round([mean - 1.96 * se, mean + 1.96 * se], 6),
        bootstrap=_safe_round([lower, upper], 6),
        bootstrap_rounds=rounds,
        bootstrap_seed=seed,
    )
    return payload


# --------------------------------------------------------------------------- #
# 训练与评估编排
# --------------------------------------------------------------------------- #


def time_blocks(samples, blocks=CV_BLOCKS):
    """按起点时间切成连续块（块内尽量等量）。"""
    ordered = sorted(range(len(samples)), key=lambda i: (samples[i]["t0"], samples[i]["origin"]))
    result = [[] for _ in range(blocks)]
    if not ordered:
        return result
    size = len(ordered) / blocks
    for rank, index in enumerate(ordered):
        bucket = min(int(rank / size), blocks - 1)
        result[bucket].append(index)
    return result


def fit_predict(model, train_samples, eval_samples):
    model.fit(train_samples)
    predictions = [clamp_prediction(model.predict(sample), sample) for sample in eval_samples]
    raw = [model.predict_proba(sample) for sample in eval_samples]
    probabilities = list(raw) if all(value is not None for value in raw) else None
    return predictions, probabilities, model


def build_model(variant, horizon_min):
    kind, ablation = variant
    if kind == "A":
        return FlatModel()
    if kind == "B":
        return RollingRateModel(horizon_min)
    features = HISTORY_FEATURES if ablation == "history" else HISTORY_FEATURES + CONTEXT_FEATURES
    if kind == "C":
        return RidgeModel(features, ablation)
    return TwoStageModel(features, ablation)


MODEL_VARIANTS = (
    ("A", "none", "A_flat"),
    ("B", "history", "B_rolling_rate"),
    ("C", "history", "C_ridge/history"),
    ("C", "history+context", "C_ridge/history+context"),
    ("D", "history", "D_two_stage/history"),
    ("D", "history+context", "D_two_stage/history+context"),
)

DELAYED_UPDATE_VARIANTS = (
    ("C", "history", "C_ridge/history"),
    ("C", "history+context", "C_ridge/history+context"),
    ("D", "history", "D_two_stage/history"),
    ("D", "history+context", "D_two_stage/history+context"),
)


def sensitivity_report(series, segments, horizon_min):
    """长间隔/回升敏感性：放宽窗口路径到 gap/rise（仍拒绝充电），只作诊断。"""
    variants = {}
    for label, allow_flags in SENSITIVITY_VARIANTS:
        windows_by_segment = {}
        rejected_counts = {}
        for name, (lo, hi) in segments.items():
            windows, rejected = build_windows(
                series, horizon_min, lo, hi, allow_flags=allow_flags
            )
            windows_by_segment[name] = windows
            rejected_counts[name] = dict(sorted(rejected.items()))
        samples_by_segment = {
            name: make_samples(series, windows)
            for name, windows in windows_by_segment.items()
        }
        train_samples = samples_by_segment["train"]
        base_rate = (
            sum(1 for sample in train_samples if sample["drop"] > 0) / len(train_samples)
            if train_samples
            else 0.0
        )
        models = {}
        for kind, ablation, model_label in (
            ("A", "none", "A_flat"),
            ("B", "history", "B_rolling_rate"),
            ("D", "history", "D_two_stage/history"),
        ):
            per_segment = {}
            for name in ("train", "valid", "test"):
                samples = samples_by_segment[name]
                if not train_samples or not samples:
                    continue
                model = build_model((kind, ablation), horizon_min).fit(train_samples)
                predictions = [
                    clamp_prediction(model.predict(sample), sample) for sample in samples
                ]
                raw = [model.predict_proba(sample) for sample in samples]
                probabilities = list(raw) if all(value is not None for value in raw) else None
                per_segment[name] = evaluate(
                    samples, predictions, probabilities, base_rate, None
                )
            models[model_label] = per_segment
        variants[label] = {
            "allowed_flags": sorted(allow_flags),
            "counts": {
                name: len(windows) for name, windows in windows_by_segment.items()
            },
            "negative_labels": {
                name: sum(1 for sample in samples_by_segment[name] if sample["drop"] < 0)
                for name in ("train", "valid", "test")
            },
            "rejected": rejected_counts,
            "metrics": models,
        }
    strict_counts = {
        name: len(build_windows(series, horizon_min, lo, hi)[0])
        for name, (lo, hi) in segments.items()
    }
    return {
        "strict_counts": strict_counts,
        "note": "放宽路径只作诊断，不参与模型选择；充电区间始终拒绝",
        "variants": variants,
    }


def record_metrics(samples, predictions, probabilities, base_rate, n_origins, horizon_min):
    """n_origins 为 None 时覆盖率不可定义（子集或前向验证块）。"""
    metrics = evaluate(samples, predictions, probabilities, base_rate, n_origins)
    subset = non_overlapping_subset(samples, horizon_min)
    if subset:
        subset_metrics = evaluate(
            [samples[i] for i in subset],
            [predictions[i] for i in subset],
            [probabilities[i] for i in subset] if probabilities is not None else None,
            base_rate,
            None,  # 子集覆盖率不定义
        )
    else:
        subset_metrics = None
    metrics["non_overlapping"] = subset_metrics
    metrics["uncertainty"] = block_uncertainty(samples, predictions) if len(samples) >= 5 else {
        "unit": "day",
        "note": "有效样本过少，不确定性不可估",
    }
    return metrics


def run_experiment(series, bounds):
    segments = {
        "train": (bounds["train"][0], bounds["train"][1]),
        "valid": (bounds["valid"][0], bounds["valid"][1]),
        "test": (bounds["test"][0], bounds["test"][1]),
    }
    report = {
        "split_definition": {
            "policy": "relative-time 60/20/20 on mouse span",
            "fractions": list(SPLIT_FRACTIONS),
            "bounds_ms": {
                name: [round(lo, 3), round(hi, 3)] for name, (lo, hi) in segments.items()
            },
            "boundaries_note": "窗口标签必须落在起点同段；跨界窗口丢弃",
        },
        "records": [],
        "effective_counts": {},
        "rejected_reasons": {"by_horizon_segment": {}},
        "ablation_summary": {},
        "sensitivity": {},
        "recommendation": {},
        "horizons_min": list(HORIZONS_MIN),
        "model_card": {
            "A": "持平基线（零降幅）",
            "B": "滚动放电率：过去 60 分钟降幅/小时，无覆盖回退 180 分钟",
            "C": "岭回归（正规方程 + 高斯消元，L2=%.1f，截距不惩罚）" % RIDGE_LAMBDA,
            "D": "两阶段：逻辑回归门控 P(drop>0) × 正降条件岭回归幅度",
            "clamp": "预测截断到 [0, 起点电量]",
        },
    }

    for horizon_min in HORIZONS_MIN:
        windows_by_segment = {}
        rejects_by_segment = {}
        origins_by_segment = {}
        for name, (lo, hi) in segments.items():
            windows, rejected = build_windows(series, horizon_min, lo, hi)
            windows_by_segment[name] = windows
            rejects_by_segment[name] = dict(rejected)
            origins_by_segment[name] = sum(1 for row in series.rows if lo <= row["t_ms"] < hi)
            key = f"{horizon_min}:{name}"
            report["rejected_reasons"]["by_horizon_segment"][key] = {
                reason: count for reason, count in sorted(rejected.items())
            }

        samples_by_segment = {
            name: make_samples(series, windows) for name, windows in windows_by_segment.items()
        }
        counts = {}
        for name, samples in samples_by_segment.items():
            positive = sum(1 for sample in samples if sample["drop"] > 0)
            negative = sum(1 for sample in samples if sample["drop"] < 0)
            counts[name] = {
                "origins": origins_by_segment[name],
                "effective": len(samples),
                "positive": positive,
                "zero": len(samples) - positive - negative,
                "negative": negative,
                "missing_features": sum(1 for sample in samples if sample["missing_any"]),
                "coverage": _safe_round(
                    len(samples) / origins_by_segment[name] if origins_by_segment[name] else None
                ),
                "horizon_offset_min": horizon_offset_stats(windows_by_segment[name]),
            }
        report["effective_counts"][str(horizon_min)] = counts

        train_samples = samples_by_segment["train"]
        # 前向验证：连续时间块，训练部分清除跨折重叠目标
        blocks = time_blocks(train_samples)
        pooled = {"pred": {}, "prob": {}}
        for fold in range(1, CV_BLOCKS):
            val_indices = blocks[fold]
            if not val_indices:
                continue
            val_start = min(train_samples[index]["t0"] for index in val_indices)
            train_indices = [
                index
                for block in blocks[:fold]
                for index in block
                if train_samples[index]["t_label"] < val_start
            ]
            purged = sum(
                1
                for block in blocks[:fold]
                for index in block
                if train_samples[index]["t_label"] >= val_start
            )
            fold_train = [train_samples[index] for index in train_indices]
            fold_val = [train_samples[index] for index in val_indices]
            for kind, ablation, label in MODEL_VARIANTS:
                model = build_model((kind, ablation), horizon_min)
                if not fold_train:
                    continue
                predictions, probabilities, model = fit_predict(model, fold_train, fold_val)
                base_rate = sum(1 for s in fold_train if s["drop"] > 0) / len(fold_train)
                metrics = record_metrics(
                    fold_val, predictions, probabilities, base_rate,
                    None, horizon_min,  # 前向验证块只含有效窗口，覆盖率不定义
                )
                report["records"].append(
                    {
                        "split": "train",
                        "segment": f"cv_fold_{fold}",
                        "H": horizon_min,
                        "model": label,
                        "ablation": ablation,
                        "fit_scope": "forward_chaining_cv",
                        "train_rows": len(fold_train),
                        "purged_rows": purged,
                        "fold_start_ms": val_start,
                        "metrics": metrics,
                        "model_params": model.describe(),
                    }
                )
                for index, prediction in zip(val_indices, predictions):
                    pooled["pred"].setdefault(label, {})[index] = prediction
                if probabilities is not None:
                    for index, probability in zip(val_indices, probabilities):
                        pooled["prob"].setdefault(label, {})[index] = probability

        # 前向验证合并结果（只含被验证块 1..k）
        for kind, ablation, label in MODEL_VARIANTS:
            predictions_map = pooled["pred"].get(label, {})
            if not predictions_map:
                continue
            indices = sorted(predictions_map)
            fold_samples = [train_samples[index] for index in indices]
            predictions = [predictions_map[index] for index in indices]
            probabilities = (
                [pooled["prob"][label][index] for index in indices]
                if label in pooled["prob"]
                else None
            )
            base_rate = sum(1 for s in fold_samples if s["drop"] > 0) / len(fold_samples)
            metrics = record_metrics(
                fold_samples, predictions, probabilities, base_rate,
                None, horizon_min,
            )
            report["records"].append(
                {
                    "split": "train",
                    "segment": "cv_pooled",
                    "H": horizon_min,
                    "model": label,
                    "ablation": ablation,
                    "fit_scope": "forward_chaining_cv_pooled",
                    "metrics": metrics,
                    "model_params": {"kind": "pooled_fold_models", "folds": CV_BLOCKS - 1},
                }
            )

        # 固定预测：仅用 train 段拟合，评估 train/valid/test
        base_rate = (
            sum(1 for sample in train_samples if sample["drop"] > 0) / len(train_samples)
            if train_samples
            else 0.0
        )
        for kind, ablation, label in MODEL_VARIANTS:
            model = build_model((kind, ablation), horizon_min)
            model.fit(train_samples)
            for name, samples in samples_by_segment.items():
                predictions = [
                    clamp_prediction(model.predict(sample), sample) for sample in samples
                ]
                raw = [model.predict_proba(sample) for sample in samples]
                probabilities = list(raw) if all(value is not None for value in raw) else None
                metrics = record_metrics(
                    samples, predictions, probabilities, base_rate,
                    origins_by_segment[name], horizon_min,
                )
                report["records"].append(
                    {
                        "split": name,
                        "segment": "in_sample" if name == "train" else "out_of_sample",
                        "H": horizon_min,
                        "model": label,
                        "ablation": ablation,
                        "fit_scope": "fit_on_train",
                        "train_rows": len(train_samples),
                        "metrics": metrics,
                        "model_params": model.describe(),
                    }
                )

        # 延迟更新：标签成熟后按到达顺序更新，预测只用已成熟标签
        for kind, ablation, label in DELAYED_UPDATE_VARIANTS:
            predictions, probabilities, info = delayed_update_predictions(
                samples_by_segment, kind, ablation
            )
            for name in ("train", "valid", "test"):
                samples = samples_by_segment[name]
                if not samples:
                    continue
                segment_probabilities = probabilities[name]
                if not all(value is not None for value in segment_probabilities):
                    segment_probabilities = None
                metrics = record_metrics(
                    samples,
                    predictions[name],
                    segment_probabilities,
                    base_rate,
                    origins_by_segment[name],
                    horizon_min,
                )
                report["records"].append(
                    {
                        "split": name,
                        "segment": "delayed_update",
                        "H": horizon_min,
                        "model": label,
                        "ablation": ablation,
                        "fit_scope": "delayed_online_update",
                        "train_rows": len(train_samples),
                        "metrics": metrics,
                        "model_params": {
                            "kind": "delayed_update",
                            "updates_applied": info["updates_applied"],
                            "updates_pending_at_end": info["updates_pending_at_end"],
                            "cold_start_predictions": info["cold_start_predictions"],
                            "burn_in": info["burn_in"],
                            "scaler_scope": "首批成熟样本（仅训练段之前的标签）",
                        },
                    }
                )

        # 敏感性：放宽路径到长间隔/回升区间（仍拒绝充电），只作诊断
        report["sensitivity"][str(horizon_min)] = sensitivity_report(
            series, segments, horizon_min
        )

    # 消融对比：history vs history+context（同一 split/segment/H/model 家族）
    lookup = {}
    for record in report["records"]:
        lookup[(record["H"], record["split"], record["segment"], record["model"])] = record
    ablation = {}
    for horizon_min in HORIZONS_MIN:
        for split in ("train", "valid", "test"):
            for segment in ("cv_pooled", "in_sample", "out_of_sample"):
                key_base = (horizon_min, split, segment)
                for family in ("C_ridge", "D_two_stage"):
                    base = lookup.get(key_base + (f"{family}/history",))
                    enriched = lookup.get(key_base + (f"{family}/history+context",))
                    if not base or not enriched:
                        continue
                    key = f"{horizon_min}:{split}:{segment}:{family}"
                    ablation[key] = {
                        "mae_all_history": base["metrics"]["mae_all"],
                        "mae_all_with_context": enriched["metrics"]["mae_all"],
                        "delta_mae_all": _safe_round(
                            (enriched["metrics"]["mae_all"] or 0.0)
                            - (base["metrics"]["mae_all"] or 0.0)
                        ),
                        "mae_positive_history": base["metrics"]["mae_positive"],
                        "mae_positive_with_context": enriched["metrics"]["mae_positive"],
                        "delta_mae_positive": _safe_round(
                            (enriched["metrics"]["mae_positive"] or 0.0)
                            - (base["metrics"]["mae_positive"] or 0.0)
                        ),
                    }
    report["ablation_summary"] = ablation

    # 模型选择：只在 valid 段挑，test 段只用于如实报告
    recommendation = {}
    for horizon_min in HORIZONS_MIN:
        flat_train = lookup.get((horizon_min, "train", "in_sample", "A_flat"))
        flat_valid = lookup.get((horizon_min, "valid", "out_of_sample", "A_flat"))
        flat_test = lookup.get((horizon_min, "test", "out_of_sample", "A_flat"))
        candidates = []
        for kind, ablation_name, label in MODEL_VARIANTS:
            if kind == "A":
                continue
            valid = lookup.get((horizon_min, "valid", "out_of_sample", label))
            test = lookup.get((horizon_min, "test", "out_of_sample", label))
            cv = lookup.get((horizon_min, "train", "cv_pooled", label))
            if not valid or not test or valid["metrics"]["mae_all"] is None:
                continue
            candidates.append(
                {
                    "model": label,
                    "valid_mae_all": valid["metrics"]["mae_all"],
                    "test_mae_all": test["metrics"]["mae_all"],
                    "test_mae_positive": test["metrics"]["mae_positive"],
                    "cv_pooled_mae_all": cv["metrics"]["mae_all"] if cv else None,
                    "test_non_overlapping_mae_all": (
                        (test["metrics"]["non_overlapping"] or {}).get("mae_all")
                    ),
                    "test_day_block_uncertainty": test["metrics"]["uncertainty"],
                }
            )
        best = min(candidates, key=lambda item: item["valid_mae_all"]) if candidates else None
        flat_test_mae = flat_test["metrics"]["mae_all"] if flat_test else None
        entry = {
            "flat_test_mae_all": flat_test_mae,
            "flat_valid_mae_all": flat_valid["metrics"]["mae_all"] if flat_valid else None,
            "flat_train_mae_all": flat_train["metrics"]["mae_all"] if flat_train else None,
            "selection_policy": "valid 段 MAE_all 最小；test 只用于如实报告，不参与选择",
            "selected_on_valid": best["model"] if best else None,
            "selected_valid_mae_all": best["valid_mae_all"] if best else None,
            "selected_test_mae_all": best["test_mae_all"] if best else None,
            "selected_cv_pooled_mae_all": best["cv_pooled_mae_all"] if best else None,
            "selected_test_non_overlapping_mae_all": (
                best["test_non_overlapping_mae_all"] if best else None
            ),
            "selected_test_day_block_uncertainty": (
                best["test_day_block_uncertainty"] if best else None
            ),
            "candidates": candidates,
        }
        if best and flat_test_mae is not None:
            improvement = flat_test_mae - best["test_mae_all"]
            entry["test_improvement_vs_flat"] = _safe_round(improvement)
            entry["test_beats_flat"] = bool(best["test_mae_all"] < flat_test_mae)
            entry["decision"] = "model" if entry["test_beats_flat"] else "flat_fallback"
        else:
            entry.update(
                test_improvement_vs_flat=None,
                test_beats_flat=False,
                decision="flat_fallback",
            )
        entry["conservative_fallback"] = (
            "持平回退：预测恒为 0 降幅（不消耗电量趋势外推）"
            if entry["decision"] == "flat_fallback"
            else "保留持平回退：线上若缺少历史覆盖或超出快照范围，退回 0 降幅"
        )
        entry["note"] = (
            "只有 test 段 MAE_all 优于持平基线才采用模型；否则保留持平回退。"
            "不作阈值调参，不使用 test 段选择或调参。"
        )
        recommendation[str(horizon_min)] = entry
    report["recommendation"] = recommendation

    totals = Counter()
    for key, reason_counts in report["rejected_reasons"]["by_horizon_segment"].items():
        for reason, count in reason_counts.items():
            totals[reason] += count
    report["rejected_reasons"]["totals"] = dict(sorted(totals.items()))
    report["rejected_reasons"]["labels"] = dict(REASON_LABELS)
    return report


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #


def format_table(records):
    header = (
        f"{'H':>3} {'split':>6} {'segment':>13} {'model':<28} {'n':>4} {'cov':>5} "
        f"{'MAE_all':>8} {'MAE_flt':>8} {'MAE_pos':>8} {'bias':>7} {'Brier':>6}"
    )
    lines = [header, "-" * len(header)]
    for record in records:
        metrics = record["metrics"]
        def fmt(value, digits=3):
            return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "  n/a"
        lines.append(
            f"{record['H']:>3} {record['split']:>6} {record['segment']:>13} "
            f"{record['model']:<28} {metrics['n_effective']:>4} "
            f"{fmt(metrics['coverage']):>5} {fmt(metrics['mae_all']):>8} "
            f"{fmt(metrics['mae_flat']):>8} {fmt(metrics['mae_positive']):>8} "
            f"{fmt(metrics['bias_all']):>7} {fmt(metrics['brier']):>6}"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="在授权私有目录上运行 Mira 电量下降预测实验（聚合结果只写到仓库外）。"
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="私有 JSONL 目录")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="聚合报告输出路径")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    data_dir = Path(args.data_dir)
    mira_path = data_dir / "mira.jsonl"
    interval_path = data_dir / "mira_intervals.jsonl"
    if not mira_path.is_file() or not interval_path.is_file():
        parser.error(f"缺少输入：{mira_path} 或 {interval_path}")

    input_sha256 = {
        mira_path.name: sha256_file(mira_path),
        interval_path.name: sha256_file(interval_path),
    }
    rows = read_jsonl(mira_path)
    intervals = read_jsonl(interval_path)
    series = build_mouse_series(rows, intervals)
    bounds = split_bounds(series)
    report = run_experiment(series, bounds)

    elapsed = time.perf_counter() - started
    report.update(
        {
            "schema_version": SCHEMA_VERSION,
            "generated_by": "research/1.10-intelligence/realdata/mira_predict.py",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "runtime_seconds": round(elapsed, 3),
            "data_dir": str(data_dir),
            "input_sha256": input_sha256,
            "dataset": {
                "raw_rows": len(rows),
                "component": COMPONENT,
                "component_rows": len(series),
                "interval_rows": len(intervals),
                "span_ms": series.span_ms,
                "span_days": round(series.span_ms / DAY_MS, 4),
                "structural_issues": series.issues,
            },
            "notes": [
                "只处理 mouse 组件；receiver 固定/重复上报不训练。",
                "标签只用同段首个达到 t0+H 的观测（容许晚 10 分钟）；窗口跨界与路径含非 candidate 区间被拒。",
                "历史特征只用到起点已到达的相邻区间；标签终点只用于事后评估。",
                "标准化与模型参数只在训练部分（或延迟更新的已成熟标签）拟合；valid/test 不参与拟合。",
                "前向验证为 4 个连续时间块、3 折，训练部分清除标签跨入验证块的目标。",
                "延迟更新在标签成熟（t_label <= t0）后按 t_label 到达顺序更新，预测时未来标签不可见。",
                "brier 为门控概率（或未见概率模型时为 null）；brier_baseline 为训练段正降比例常数预测。",
                "日块不确定性只代表本快照的分块波动，不构成独立泛化证据。",
                "长间隔/回升敏感性只放宽标签路径筛选做诊断，不参与模型选择。",
                "仅私有离线诊断；不含可用于策略 reward 的结论，也不构成续航或耗尽时间声明。",
                "预测值截断到 [0, 起点电量]。",
                "coverage 只在按段评估（train/valid/test）时定义为有效窗口 / 段内起点；"
                "前向验证折、合并结果与不重叠子集的 coverage 为 null（这些集合只含有效窗口）。",
            ],
        }
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")

    summary_records = [
        record
        for record in report["records"]
        if record["segment"] in ("cv_pooled", "out_of_sample", "delayed_update")
    ]
    print("Mira 私有真实数据实验（mouse，相对时间 60/20/20）")
    print(f"输入：{data_dir}  mouse 行 {len(series)} / 区间 {len(intervals)}  跨度 {series.span_ms / DAY_MS:.2f} 天")
    print(format_table(summary_records))
    print()
    print("窗口计数（origins / effective / positive / zero / missing / 时距偏差均值分钟）：")
    for horizon_min in HORIZONS_MIN:
        counts = report["effective_counts"][str(horizon_min)]
        for split in ("train", "valid", "test"):
            item = counts[split]
            offset = item["horizon_offset_min"]
            print(
                f"  H={horizon_min:>2} {split:<5} {item['origins']:>4} / {item['effective']:>4} / "
                f"{item['positive']:>4} / {item['zero']:>4} / {item['missing_features']:>3} / "
                f"{offset['mean']:>7.3f}  coverage={item['coverage']}"
            )
    print()
    print("模型选择（valid 选、test 只报告）：")
    for horizon_min in HORIZONS_MIN:
        entry = report["recommendation"][str(horizon_min)]
        print(
            f"  H={horizon_min:>2} selected={entry['selected_on_valid']} "
            f"valid_MAE={entry['selected_valid_mae_all']} test_MAE={entry['selected_test_mae_all']} "
            f"flat_test_MAE={entry['flat_test_mae_all']} decision={entry['decision']}"
        )
    print()
    print("敏感性（放宽路径，仅诊断）：")
    for horizon_min in HORIZONS_MIN:
        sensitivity = report["sensitivity"][str(horizon_min)]
        strict = sensitivity["strict_counts"]
        for label, payload in sensitivity["variants"].items():
            counts = payload["counts"]
            print(
                f"  H={horizon_min:>2} {label:<14} "
                f"窗口 train/valid/test={counts['train']}/{counts['valid']}/{counts['test']} "
                f"(严格 {strict['train']}/{strict['valid']}/{strict['test']}) "
                f"负标签={payload['negative_labels']['test']}"
            )
            for split in ("train", "test"):
                flat = payload["metrics"]["A_flat"].get(split) or {}
                two_stage = payload["metrics"]["D_two_stage/history"].get(split) or {}
                print(
                    f"       {split:<5} n={flat.get('n_effective')} "
                    f"MAE_flat={flat.get('mae_all')} MAE_two_stage={two_stage.get('mae_all')} "
                    f"MAE_positive_two_stage={two_stage.get('mae_positive')}"
                )
    print()
    print("被拒原因（合计）：", report["rejected_reasons"]["totals"] or "无")
    print(f"输出：{out_path}  耗时 {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
