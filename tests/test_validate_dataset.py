from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.validate_dataset import validate_dataset


def _write_dataset(directory: Path, distances: np.ndarray | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    images = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    instances = np.zeros((2, 8, 8), dtype=np.uint16)
    folds = np.asarray([1, 2], dtype=np.uint8)
    np.save(directory / "images.npy", images, allow_pickle=False)
    np.save(directory / "instances.npy", instances, allow_pickle=False)
    np.save(directory / "folds.npy", folds, allow_pickle=False)
    if distances is not None:
        np.save(directory / "distances.npy", distances, allow_pickle=False)
    return directory


def test_validate_dataset_writes_manifest_for_valid_arrays(tmp_path: Path) -> None:
    distances = np.full((2, 8, 8), 0.5, dtype=np.float16)
    data_dir = _write_dataset(tmp_path / "valid", distances)

    manifest = validate_dataset(data_dir)

    assert manifest["sample_count"] == 2
    assert manifest["fold_counts"] == {1: 1, 2: 1, 3: 0}
    assert (data_dir / "manifest.json").is_file()
    persisted = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(persisted["arrays"]) == 4


def test_validate_dataset_rejects_non_finite_distances(tmp_path: Path) -> None:
    nan_distances = np.zeros((2, 8, 8), dtype=np.float16)
    nan_distances[0, 0, 0] = np.nan
    nan_dir = _write_dataset(tmp_path / "nan", nan_distances)

    with pytest.raises(ValueError, match="finite"):
        validate_dataset(nan_dir)

    inf_distances = np.zeros((2, 8, 8), dtype=np.float16)
    inf_distances[1, 3, 3] = np.inf
    inf_dir = _write_dataset(tmp_path / "inf", inf_distances)

    with pytest.raises(ValueError, match="finite"):
        validate_dataset(inf_dir)


def test_validate_dataset_rejects_out_of_range_distances(tmp_path: Path) -> None:
    high_distances = np.zeros((2, 8, 8), dtype=np.float16)
    high_distances[0, 0, 0] = 1.5
    high_dir = _write_dataset(tmp_path / "high", high_distances)

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_dataset(high_dir)

    low_distances = np.zeros((2, 8, 8), dtype=np.float16)
    low_distances[0, 0, 0] = -0.25
    low_dir = _write_dataset(tmp_path / "low", low_distances)

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_dataset(low_dir)
