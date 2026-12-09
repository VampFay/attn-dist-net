from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.evaluate_clinical_predictions import REQUIRED_MANIFEST_FIELDS, execute
from src.clinical_evaluation import (
    clustered_confidence_intervals,
    estimate_statistics,
    evaluate_region,
    failed_region,
    summarize_evidence,
    validate_evidence_rows,
)
from src.utils.metrics import calculate_clinical_instance_metrics


def hierarchy(region: str, patient: str = "PAT-1", site: str = "SITE-1") -> dict[str, str]:
    return {
        "site_id": site,
        "patient_id": patient,
        "specimen_id": f"SPEC-{patient}",
        "slide_id": f"SLIDE-{patient}",
        "scan_id": f"SCAN-{patient}",
        "region_id": region,
    }


def test_clinical_metrics_record_object_detection_and_count_errors() -> None:
    truth = np.zeros((5, 5), dtype=np.int32)
    prediction = np.zeros_like(truth)
    truth[0:2, 0:2] = 11
    truth[3:5, 3:5] = 22
    prediction[0:2, 0:2] = 101
    prediction[0:2, 3:5] = 202

    metrics, matches = calculate_clinical_instance_metrics(truth, prediction)

    assert metrics.true_positive == 1
    assert metrics.false_positive == 1
    assert metrics.false_negative == 1
    assert metrics.detection_precision == 0.5
    assert metrics.detection_recall == 0.5
    assert metrics.detection_f1 == 0.5
    assert metrics.reference_count == metrics.predicted_count == 2
    assert metrics.signed_count_error == metrics.absolute_count_error == 0
    assert {match.status for match in matches} == {
        "true_positive",
        "false_positive",
        "false_negative",
    }


def test_clinical_matching_is_strictly_greater_than_threshold() -> None:
    truth = np.zeros((2, 2), dtype=np.int32)
    prediction = np.zeros_like(truth)
    truth[0, :2] = 1
    prediction[0, 0] = 2

    metrics, matches = calculate_clinical_instance_metrics(truth, prediction, match_iou=0.5)

    assert metrics.true_positive == 0
    assert metrics.false_positive == metrics.false_negative == 1
    assert {match.status for match in matches} == {"false_positive", "false_negative"}


def test_empty_clinical_maps_have_explicit_neutral_rates() -> None:
    empty = np.zeros((4, 4), dtype=np.int32)
    metrics, matches = calculate_clinical_instance_metrics(empty, empty)
    assert not matches
    assert metrics.pq == metrics.detection_precision == metrics.detection_recall == 1.0
    assert metrics.object_false_positive_rate == metrics.object_false_negative_rate == 0.0
    assert metrics.relative_count_error is None


def test_summary_clusters_by_patient_and_reports_subgroups() -> None:
    truth = np.zeros((4, 4), dtype=np.int32)
    truth[1:3, 1:3] = 1
    perfect, _ = evaluate_region(
        truth,
        truth,
        hierarchy("REG-1", "PAT-1", "SITE-1"),
        {"tissue_type": "lung"},
    )
    missed, _ = evaluate_region(
        truth,
        np.zeros_like(truth),
        hierarchy("REG-2", "PAT-2", "SITE-2"),
        {"tissue_type": "breast"},
    )
    failed = failed_region(
        hierarchy("REG-3", "PAT-2", "SITE-2"),
        "controlled timeout",
        {"tissue_type": "breast"},
    )
    rows = [perfect.to_row(), missed.to_row(), failed.to_row()]

    summary = summarize_evidence(
        rows, subgroup_fields=("tissue_type",), bootstrap_samples=100, seed=7
    )

    assert summary["denominators"] == {
        "sites": 2,
        "patients": 2,
        "slides": 2,
        "regions": 3,
        "evaluable_regions": 2,
        "reference_objects": 2,
        "predicted_objects": 1,
    }
    assert summary["statistics"]["failure_to_return_rate"]["estimate"] == pytest.approx(1 / 3)
    assert set(summary["subgroups"]["tissue_type"]) == {"breast", "lung"}


def test_duplicate_region_and_cross_site_patient_are_rejected() -> None:
    base = {**hierarchy("REG-1"), "failure_to_return": True}
    with pytest.raises(ValueError, match="Duplicate"):
        validate_evidence_rows([base, dict(base)])
    other_site = {**base, "region_id": "REG-2", "site_id": "SITE-2"}
    with pytest.raises(ValueError, match="multiple sites"):
        validate_evidence_rows([base, other_site])


def test_controlled_prediction_evaluator_writes_auditable_outputs(tmp_path: Path) -> None:
    data_root = tmp_path / "controlled"
    data_root.mkdir()
    truth = np.zeros((4, 4), dtype=np.int32)
    truth[1:3, 1:3] = 1
    np.save(data_root / "truth.npy", truth, allow_pickle=False)
    np.save(data_root / "prediction.npy", truth, allow_pickle=False)
    manifest = tmp_path / "manifest.csv"
    row = {field: "" for field in REQUIRED_MANIFEST_FIELDS}
    row.update(
        {
            **hierarchy("REG-1"),
            "tissue_type": "lung",
            "scanner_model": "SCANNER-A",
            "stain_protocol": "H&E-A",
            "result_status": "success",
            "truth_path": "truth.npy",
            "prediction_path": "prediction.npy",
        }
    )
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_MANIFEST_FIELDS))
        writer.writeheader()
        writer.writerow(row)
    output = tmp_path / "evidence"
    args = argparse.Namespace(
        manifest=manifest,
        data_root=data_root,
        output=output,
        study_id="PV-TEST-001",
        candidate_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
        match_iou=0.5,
        bootstrap_samples=20,
        seed=42,
    )

    result = execute(args)

    assert result["authorized_use"] == "research_only_unless_separately_approved"
    assert (output / "per_region.csv").is_file()
    assert (output / "per_object.csv").is_file()
    persisted = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert persisted["summary"]["denominators"]["patients"] == 1
    assert persisted["controlled_input_hashes"][0]["truth_sha256"]


def test_clustered_bootstrap_succeeds_with_multiple_patients_per_site() -> None:
    truth = np.zeros((4, 4), dtype=np.int32)
    truth[1:3, 1:3] = 1
    missed = np.zeros_like(truth)
    rows = [
        evaluate_region(
            truth, truth, hierarchy("REG-1A", "PAT-1", "SITE-1"), {"tissue_type": "lung"}
        )[0].to_row(),
        evaluate_region(
            truth, missed, hierarchy("REG-1B", "PAT-1", "SITE-1"), {"tissue_type": "lung"}
        )[0].to_row(),
        evaluate_region(
            truth, truth, hierarchy("REG-2A", "PAT-2", "SITE-1"), {"tissue_type": "lung"}
        )[0].to_row(),
        evaluate_region(
            truth, truth, hierarchy("REG-3A", "PAT-3", "SITE-1"), {"tissue_type": "breast"}
        )[0].to_row(),
        evaluate_region(
            truth, truth, hierarchy("REG-4A", "PAT-4", "SITE-2"), {"tissue_type": "breast"}
        )[0].to_row(),
        evaluate_region(
            truth, truth, hierarchy("REG-5A", "PAT-5", "SITE-2"), {"tissue_type": "breast"}
        )[0].to_row(),
    ]

    summary = summarize_evidence(
        rows, subgroup_fields=("tissue_type",), bootstrap_samples=40, seed=42
    )

    assert summary["denominators"] == {
        "sites": 2,
        "patients": 5,
        "slides": 5,
        "regions": 6,
        "evaluable_regions": 6,
        "reference_objects": 6,
        "predicted_objects": 5,
    }
    ci_low, ci_high = summary["statistics"]["patient_macro_aji"]["ci95"]
    assert np.isfinite(ci_low) and np.isfinite(ci_high)
    assert 0.0 <= ci_low <= ci_high <= 1.0


def test_clustered_bootstrap_preserves_duplicate_patient_draw_weights() -> None:
    truth = np.zeros((5, 5), dtype=np.int32)
    truth[0:2, 0:2] = 1
    overcounted = np.zeros_like(truth)
    overcounted[2:4, 0:2] = 1
    overcounted[2:4, 3:5] = 2

    rows = [
        evaluate_region(truth, overcounted, hierarchy("REG-1A", "PAT-1", "SITE-1"))[0].to_row(),
        evaluate_region(truth, overcounted, hierarchy("REG-1B", "PAT-1", "SITE-1"))[0].to_row(),
        evaluate_region(truth, truth, hierarchy("REG-2A", "PAT-2", "SITE-1"))[0].to_row(),
        evaluate_region(truth, truth, hierarchy("REG-3A", "PAT-3", "SITE-1"))[0].to_row(),
    ]
    observed_pat1_draws: list[int] = []

    def check_weighted_replicate(sampled_rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        stats = estimate_statistics(sampled_rows)
        pat1_rows = sum(1 for row in sampled_rows if row["specimen_id"] == "SPEC-PAT-1")
        assert pat1_rows % 2 == 0
        pat1_draws = pat1_rows // 2
        observed_pat1_draws.append(pat1_draws)
        assert len({str(row["patient_id"]) for row in sampled_rows}) == 3
        assert stats["patient_macro_aji"] == pytest.approx((3 - pat1_draws) / 3)
        assert stats["patient_mean_signed_count_error"] == pytest.approx((2 * pat1_draws) / 3)
        assert stats["patient_mean_relative_count_error"] == pytest.approx(pat1_draws / 3)
        return stats

    intervals = clustered_confidence_intervals(
        rows, samples=30, seed=42, statistic=check_weighted_replicate
    )

    assert any(draws >= 2 for draws in observed_pat1_draws)
    assert np.isfinite(intervals["patient_macro_aji"]["estimate"])
