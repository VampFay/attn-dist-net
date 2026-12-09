from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest

from evaluate import summarize_metric_rows
from src.utils.metrics import calculate_clinical_instance_metrics, calculate_metrics


def _build_eval_row(
    index: int, truth: np.ndarray, prediction: np.ndarray
) -> dict[str, float | int | None]:
    semantic = calculate_metrics(truth > 0, prediction > 0)
    instance_metrics, _ = calculate_clinical_instance_metrics(truth, prediction)
    return {"index": index, **semantic, **asdict(instance_metrics)}


def test_summarize_metric_rows_skips_none_values_on_zero_nuclei_patches() -> None:
    empty = np.zeros((8, 8), dtype=np.uint16)
    truth = np.zeros((8, 8), dtype=np.uint16)
    truth[1:3, 1:3] = 1
    truth[4:6, 4:6] = 2
    prediction = truth.copy()
    prediction[6:8, 1:3] = 3

    rows = [
        _build_eval_row(0, empty, empty),
        _build_eval_row(1, truth, prediction),
    ]
    assert rows[0]["relative_count_error"] is None
    assert rows[1]["relative_count_error"] == pytest.approx(0.5)

    summary = summarize_metric_rows(rows, seed=42, samples=50)

    rel_summary = summary["relative_count_error"]
    assert rel_summary["mean"] == pytest.approx(0.5)
    assert rel_summary["std"] == pytest.approx(0.0)
    ci95 = rel_summary["ci95"]
    assert isinstance(ci95, tuple)
    assert ci95[0] == pytest.approx(0.5)
    assert ci95[1] == pytest.approx(0.5)
    assert summary["Dice"]["mean"] == pytest.approx((1.0 + float(rows[1]["Dice"])) / 2)


def test_summarize_metric_rows_handles_all_none_metric_column() -> None:
    empty = np.zeros((8, 8), dtype=np.uint16)
    rows = [_build_eval_row(0, empty, empty), _build_eval_row(1, empty, empty)]

    summary = summarize_metric_rows(rows, seed=42, samples=20)

    assert summary["relative_count_error"] == {"mean": None, "std": None, "ci95": None}
    serialized = json.dumps(summary, allow_nan=False)
    assert '"relative_count_error"' in serialized
