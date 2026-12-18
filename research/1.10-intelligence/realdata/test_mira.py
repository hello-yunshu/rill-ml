#!/usr/bin/env python3
"""mira_predict.py 的纯合成回归测试（不读取任何真实数据）。

覆盖：跨界窗口丢弃、未来扰动不影响当下预测、null/缺失上下文、零降合法、
窗口成熟边界、路径含非 candidate 区间、组件过滤。

运行::

    python3 -m unittest test_mira -v
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import mira_predict as mira

MINUTE_MS = mira.MINUTE_MS


def write_dataset(directory, mouse_specs, edge_flags=None, include_receiver=True):
    """把合成 mouse/receiver 观测写成 JSONL；返回 (mira 路径, 区间路径)。

    ``mouse_specs`` 为 dict 列表：``{"t_min": float, "pct": int, ...上下文}``。
    ``edge_flags`` 可按 mouse 边序号覆盖 flag（默认 candidate）。
    receiver 仅用于验证组件过滤与全局行引用。
    """
    rows = []
    for index, spec in enumerate(mouse_specs):
        rows.append(
            {
                "t_ms": int(round(spec["t_min"] * MINUTE_MS)),
                "device": "T1",
                "componentId": "mouse",
                "connection": "wireless",
                "percentage": spec["pct"],
                "charging": bool(spec.get("charging", False)),
                "lowPower": bool(spec.get("lowPower", False)),
                "eligibleForPrediction": True,
                "dpi": spec.get("dpi", 1100),
                "pollingRateHz": spec.get("pollingRateHz", 1000),
                "lightMode": spec.get("lightMode", "off"),
            }
        )
        if include_receiver:
            rows.append(
                {
                    "t_ms": int(round(spec["t_min"] * MINUTE_MS)),
                    "device": "T1",
                    "componentId": "receiver",
                    "connection": "wireless",
                    "percentage": 100,
                    "charging": False,
                    "lowPower": False,
                    "eligibleForPrediction": True,
                    "dpi": 1100,
                    "pollingRateHz": 1000,
                    "lightMode": "off",
                }
            )

    stride = 2 if include_receiver else 1
    intervals = []
    for index in range(len(mouse_specs) - 1):
        flag = "candidate"
        if edge_flags and index in edge_flags:
            flag = edge_flags[index]
        start = rows[index * stride]
        end = rows[(index + 1) * stride]
        intervals.append(
            {
                "start_row": index * stride + 1,
                "end_row": (index + 1) * stride + 1,
                "component": "mouse",
                "elapsed_ms": end["t_ms"] - start["t_ms"],
                "drop_pp": start["percentage"] - end["percentage"],
                "flag": flag,
            }
        )
        if include_receiver:
            start_receiver = rows[index * stride + 1]
            end_receiver = rows[(index + 1) * stride + 1]
            intervals.append(
                {
                    "start_row": index * stride + 2,
                    "end_row": (index + 1) * stride + 2,
                    "component": "receiver",
                    "elapsed_ms": end_receiver["t_ms"] - start_receiver["t_ms"],
                    "drop_pp": 0,
                    "flag": "candidate",
                }
            )

    mira_path = Path(directory) / "mira.jsonl"
    interval_path = Path(directory) / "mira_intervals.jsonl"
    with open(mira_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    with open(interval_path, "w", encoding="utf-8") as handle:
        for interval in intervals:
            handle.write(json.dumps(interval) + "\n")
    return mira_path, interval_path


def load_series(mira_path, interval_path):
    rows = mira.read_jsonl(mira_path)
    intervals = mira.read_jsonl(interval_path)
    return mira.build_mouse_series(rows, intervals)


def grid(count, spacing=10, start=0.0, start_pct=100, drop_every=4, step=1):
    """按固定间隔生成观测；每 drop_every 条降 step 个百分点。"""
    specs = []
    percentage = start_pct
    for index in range(count):
        if index and index % drop_every == 0:
            percentage -= step
        specs.append({"t_min": start + index * spacing, "pct": percentage})
    return specs


class MiraFixtureTest(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.directory = self._directory.name

    def tearDown(self):
        self._directory.cleanup()

    def build(self, specs, edge_flags=None):
        paths = write_dataset(self.directory, specs, edge_flags=edge_flags)
        return load_series(*paths)

    def test_component_filter_keeps_only_mouse(self):
        specs = grid(20)
        series = self.build(specs)
        self.assertEqual(len(series), len(specs))
        self.assertTrue(all(row["componentId"] == "mouse" for row in series.rows))
        self.assertEqual(series.issues, {})

    def test_cross_boundary_window_is_rejected(self):
        # 0..990 分钟，段界 0.6*990 = 594；起点 580 的 30 分钟标签落在 610（跨界）。
        specs = grid(100, spacing=10)
        series = self.build(specs)
        bounds = mira.split_bounds(series)
        for name in ("train", "valid"):
            self.assertAlmostEqual(
                bounds[name][1] - bounds["origin_ms"],
                series.span_ms * mira.SPLIT_FRACTIONS[0 if name == "train" else 1],
                places=3,
            )
        windows, rejected = mira.build_windows(
            series, 30, bounds["train"][0], bounds["train"][1]
        )
        origins = {window.origin for window in windows}
        self.assertIn(580, [row["t_ms"] // MINUTE_MS for row in series.rows])
        origin_index = [row["t_ms"] // MINUTE_MS for row in series.rows].index(580)
        self.assertNotIn(origin_index, origins)
        self.assertGreaterEqual(rejected["label_crosses_segment"], 1)
        # 段内正常窗口仍然存在
        self.assertTrue(windows)

    def test_future_perturbation_does_not_change_current_features(self):
        specs = grid(60, spacing=10)
        series = self.build(specs)
        origin = 20
        before = mira.raw_features(series, origin)

        perturbed = [dict(spec) for spec in specs]
        for index in range(origin + 2, len(perturbed)):
            perturbed[index]["pct"] = 55
        series_after = self.build(perturbed)
        after = mira.raw_features(series_after, origin)
        self.assertEqual(before, after)

        # 扰动确实改变了更晚起点的历史特征（证明夹具对变化敏感）
        self.assertNotEqual(
            mira.raw_features(series_after, origin + 20),
            mira.raw_features(series, origin + 20),
        )

        # 模型预测只依赖特征，因此同一模型对同一起点给出相同预测
        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        samples = mira.make_samples(series, windows)
        model = mira.RidgeModel(mira.HISTORY_FEATURES, "history").fit(samples)
        windows_after, _ = mira.build_windows(
            series_after, 30, series_after.rows[0]["t_ms"], series_after.rows[-1]["t_ms"] + 1
        )
        samples_after = mira.make_samples(series_after, windows_after)
        sample = next(item for item in samples if item["origin"] == origin)
        sample_after = next(item for item in samples_after if item["origin"] == origin)
        self.assertAlmostEqual(model.predict(sample), model.predict(sample_after), places=12)

        # 而扰动改变了同一起点的标签（说明夹具确实改写了未来观测）
        self.assertNotEqual(sample["drop"], sample_after["drop"])

    def test_null_context_is_masked_not_imputed_silently(self):
        specs = grid(30, spacing=5)
        for index in range(0, 30, 3):
            specs[index]["dpi"] = None
            specs[index]["pollingRateHz"] = None
            specs[index]["lightMode"] = None
        series = self.build(specs)
        features = mira.raw_features(series, 9)
        self.assertIsNone(features["dpi"])
        self.assertEqual(features["dpi_missing"], 1.0)
        self.assertEqual(features["poll_missing"], 1.0)
        self.assertEqual(features["light_missing"], 1.0)

        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        samples = mira.make_samples(series, windows)
        model = mira.RidgeModel(
            mira.HISTORY_FEATURES + mira.CONTEXT_FEATURES, "history+context"
        ).fit(samples)
        for sample in samples:
            prediction = model.predict(sample)
            self.assertTrue(math.isfinite(prediction))
        metrics = mira.evaluate(
            samples,
            [mira.clamp_prediction(model.predict(sample), sample) for sample in samples],
            None,
            0.5,
            len(samples),
        )
        self.assertGreater(metrics["missing_rate"], 0.0)

    def test_zero_drop_is_a_valid_label(self):
        specs = [{"t_min": index * 5, "pct": 80} for index in range(40)]
        series = self.build(specs)
        windows, rejected = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        self.assertTrue(windows)
        self.assertTrue(all(window.drop == 0 for window in windows))
        self.assertLessEqual(set(rejected), {"label_immature"})
        samples = mira.make_samples(series, windows)
        metrics = mira.evaluate(
            samples, [0.0] * len(samples), None, 0.0, len(series.rows)
        )
        self.assertEqual(metrics["positive_ratio"], 0.0)
        self.assertEqual(metrics["zero_ratio"], 1.0)
        self.assertEqual(metrics["mae_all"], 0.0)

    def test_window_maturity_boundaries(self):
        # 没有达到 t0+H 的观测：未成熟
        specs = [{"t_min": 0, "pct": 90}, {"t_min": 10, "pct": 90}, {"t_min": 20, "pct": 90}]
        series = self.build(specs)
        windows, rejected = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        self.assertEqual(windows, [])
        self.assertEqual(rejected["label_immature"], len(series))

        # 刚好 H：接受
        specs = [{"t_min": 0, "pct": 90}, {"t_min": 20, "pct": 91}, {"t_min": 30, "pct": 88}]
        series = self.build(specs)
        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        self.assertIn(2.0, [window.drop for window in windows])

        # H + 10 分钟：仍在容忍内
        specs = [{"t_min": 0, "pct": 90}, {"t_min": 20, "pct": 91}, {"t_min": 40, "pct": 88}]
        series = self.build(specs)
        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        self.assertIn(2.0, [window.drop for window in windows])

        # H + 10 分钟 + 1 秒：判为过晚
        specs = [
            {"t_min": 0, "pct": 90},
            {"t_min": 20, "pct": 91},
            {"t_min": 40 + 1.0 / 60.0, "pct": 88},
        ]
        series = self.build(specs)
        windows, rejected = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        self.assertEqual(windows, [])
        self.assertGreaterEqual(rejected["label_late"], 1)

    def test_path_with_non_candidate_interval_is_rejected(self):
        specs = grid(20, spacing=10)
        # 第 5 条边（起点 50 分钟到 60 分钟）标为充电
        series = self.build(specs, edge_flags={5: "charging"})
        windows, rejected = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        origins = {window.origin for window in windows}
        # 起点 30 分钟（索引 3）：路径经过索引 3/4/5，命中非 candidate
        self.assertNotIn(3, origins)
        self.assertGreaterEqual(rejected["path_non_candidate"], 1)
        self.assertTrue(windows)

    def test_split_bounds_are_60_20_20(self):
        specs = grid(101, spacing=10)
        series = self.build(specs)
        bounds = mira.split_bounds(series)
        span = series.span_ms
        origin = bounds["origin_ms"]
        self.assertAlmostEqual(
            (bounds["train"][1] - origin) / span, mira.SPLIT_FRACTIONS[0], places=9
        )
        self.assertAlmostEqual(
            (bounds["valid"][0] - origin) / span, mira.SPLIT_FRACTIONS[0], places=9
        )
        self.assertAlmostEqual(
            (bounds["valid"][1] - origin) / span, mira.SPLIT_FRACTIONS[1], places=9
        )
        self.assertGreater(bounds["test"][1], series.rows[-1]["t_ms"])


class HorizonOffsetAndSensitivityTest(unittest.TestCase):
    """时距偏差、长间隔/回升敏感性。"""

    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.directory = self._directory.name

    def tearDown(self):
        self._directory.cleanup()

    def build(self, specs, edge_flags=None):
        return load_series(*write_dataset(self.directory, specs, edge_flags=edge_flags))

    def test_horizon_offset_is_measured_against_target(self):
        specs = [
            {"t_min": 0, "pct": 90},
            {"t_min": 20, "pct": 91},
            {"t_min": 40, "pct": 88},
        ]
        series = self.build(specs)
        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        self.assertEqual(len(windows), 1)
        self.assertAlmostEqual(windows[0].offset_ms / MINUTE_MS, 10.0)
        stats = mira.horizon_offset_stats(windows)
        self.assertEqual(stats["count"], 1)
        self.assertAlmostEqual(stats["mean"], 10.0)
        self.assertAlmostEqual(stats["max"], 10.0)

    def test_rise_interval_rejected_strict_but_allowed_in_sensitivity(self):
        specs = [
            {"t_min": 0, "pct": 80},
            {"t_min": 20, "pct": 79},
            {"t_min": 40, "pct": 82},
            {"t_min": 60, "pct": 80},
        ]
        series = self.build(specs, edge_flags={1: "rise"})
        lo = series.rows[0]["t_ms"]
        hi = series.rows[-1]["t_ms"] + 1
        strict, rejected = mira.build_windows(series, 30, lo, hi)
        self.assertNotIn(0, [window.origin for window in strict])
        self.assertGreaterEqual(rejected["path_non_candidate"], 1)

        relaxed, _ = mira.build_windows(
            series, 30, lo, hi, allow_flags=frozenset({"candidate", "gap", "rise"})
        )
        origins = [window.origin for window in relaxed]
        self.assertIn(0, origins)
        window = next(item for item in relaxed if item.origin == 0)
        self.assertEqual(window.drop, -2.0)  # 回升是负标签，不被当作零降
        samples = mira.make_samples(series, relaxed)
        metrics = mira.evaluate(
            samples, [0.0] * len(samples), None, 0.0, len(samples)
        )
        self.assertEqual(metrics["n_negative"], len(samples))
        self.assertEqual(metrics["negative_ratio"], 1.0)
        self.assertEqual(metrics["zero_ratio"], 0.0)


class DelayedUpdateTest(unittest.TestCase):
    """延迟更新：冷启动、标签成熟顺序、未来扰动不影响当下预测。"""

    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.directory = self._directory.name

    def tearDown(self):
        self._directory.cleanup()

    def build(self, specs):
        return load_series(*write_dataset(self.directory, specs))

    def test_cold_start_and_update_accounting(self):
        specs = grid(60, spacing=5, drop_every=4)
        series = self.build(specs)
        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        samples = mira.make_samples(series, windows)
        predictions, probabilities, info = mira.delayed_update_predictions(
            {"train": samples, "valid": [], "test": []}, "D", "history"
        )
        self.assertEqual(predictions["train"][0], 0.0)  # 无成熟标签时冷启动
        self.assertGreater(info["cold_start_predictions"], 0)
        last_t0 = samples[-1]["t0"]
        expected_updates = sum(1 for sample in samples if sample["t_label"] <= last_t0)
        self.assertEqual(info["updates_applied"], expected_updates)
        self.assertEqual(info["updates_pending_at_end"], len(samples) - expected_updates)
        self.assertTrue(all(math.isfinite(value) for value in predictions["train"]))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities["train"]))

    def test_future_perturbation_does_not_change_current_prediction(self):
        specs = grid(120, spacing=5, drop_every=4)
        series = self.build(specs)
        perturbed = [dict(spec) for spec in specs]
        for index in range(80, len(perturbed)):
            perturbed[index]["pct"] = 40
        series_after = self.build(perturbed)

        def run(series_data):
            windows, _ = mira.build_windows(
                series_data, 30,
                series_data.rows[0]["t_ms"], series_data.rows[-1]["t_ms"] + 1,
            )
            samples = mira.make_samples(series_data, windows)
            predictions, _, _ = mira.delayed_update_predictions(
                {"train": samples, "valid": [], "test": []}, "C", "history"
            )
            return samples, predictions["train"]

        samples, before = run(series)
        samples_after, after = run(series_after)
        self.assertEqual(len(samples), len(samples_after))
        changed_t = int(round(specs[80]["t_min"] * MINUTE_MS))
        checked = 0
        for sample, prediction, sample_after, prediction_after in zip(
            samples, before, samples_after, after
        ):
            self.assertEqual(sample["origin"], sample_after["origin"])
            if sample["t0"] + 40 * MINUTE_MS <= changed_t:
                self.assertAlmostEqual(prediction, prediction_after, places=12)
                checked += 1
        self.assertGreater(checked, 10)
        # 扰动确实改变了更晚的预测（证明夹具对未来变化敏感）
        self.assertTrue(
            any(abs(a - b) > 1e-9 for a, b in zip(before[-20:], after[-20:]))
        )

    def test_update_uses_only_matured_labels(self):
        # 两个起点：t=0 的标签在 t=40 成熟，t=10 的标签在 t=50 成熟
        specs = [
            {"t_min": 0, "pct": 90},
            {"t_min": 10, "pct": 89},
            {"t_min": 40, "pct": 86},
            {"t_min": 50, "pct": 85},
        ]
        series = self.build(specs)
        windows, _ = mira.build_windows(
            series, 30, series.rows[0]["t_ms"], series.rows[-1]["t_ms"] + 1
        )
        samples = mira.make_samples(series, windows)
        predictions, _, info = mira.delayed_update_predictions(
            {"train": samples, "valid": [], "test": []}, "C", "history"
        )
        self.assertEqual(predictions["train"][0], 0.0)
        self.assertEqual(info["updates_applied"], 0)  # 第一个起点时无成熟标签
        self.assertEqual(
            info["updates_pending_at_end"],
            len(samples),
        )


if __name__ == "__main__":
    unittest.main()
