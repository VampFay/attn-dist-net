from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest

from evaluate import postprocess_prediction_maps, summarize_metric_rows
from src.inference import PostprocessConfig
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


def test_postprocess_prediction_maps_dispatches_hover_and_distance() -> None:
    h, w = 32, 32
    mask = np.zeros((h, w), dtype=np.float32)
    mask[8:24, 8:24] = 0.9
    hv_map = np.zeros((2, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    hv_map[0, 8:24, 8:24] = (xx[8:24, 8:24] - 15.5) / 8.0
    hv_map[1, 8:24, 8:24] = (yy[8:24, 8:24] - 15.5) / 8.0
    type_probs = np.zeros((6, h, w), dtype=np.float32)
    type_probs[0] = 1.0
    type_probs[0, 8:24, 8:24] = 0.0
    type_probs[3, 8:24, 8:24] = 1.0

    # Provide an all-zero dist_map to prove HoVer path ignores untrained distance_head.
    hover_maps = {
        "mask": mask,
        "dist_map": np.zeros((h, w), dtype=np.float32),
        "hv_map": hv_map,
        "type_probs": type_probs,
    }
    pred_inst, pred_types = postprocess_prediction_maps(
        hover_maps, PostprocessConfig(), is_hover=True
    )
    assert pred_inst.max() >= 1
    assert pred_types is not None
    assert set(np.unique(pred_types[pred_inst > 0])) == {3}

    dist_maps = {
        "mask": mask,
        "dist_map": (mask > 0.5).astype(np.float32),
    }
    dist_inst, dist_types = postprocess_prediction_maps(
        dist_maps, PostprocessConfig(), is_hover=False
    )
    assert dist_inst.max() == 1
    assert dist_types is None
