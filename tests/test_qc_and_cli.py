from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.cli import analyze_paths
from src.inference import AttnDistInference, PostprocessConfig
from src.models.attn_dist_unet import ModelOutput
from src.qc import assess_image_qc


class _StubModel(nn.Module):
    def forward(self, image: torch.Tensor) -> ModelOutput:
        mask = torch.full(
            (image.shape[0], 1, image.shape[2], image.shape[3]),
            -4.0,
            dtype=image.dtype,
            device=image.device,
        )
        mask[:, :, 6:18, 6:18] = 4.0
        dist = torch.zeros_like(mask)
        dist[:, :, 10:14, 10:14] = 0.9
        return ModelOutput(mask_logits=mask, distance=dist)


def test_assess_image_qc_detects_blank_blur_and_folds() -> None:
    blank = np.full((32, 32, 3), 245, dtype=np.uint8)
    assert "LOW_TISSUE" in assess_image_qc(blank)["flags"]

    blurry = np.full((32, 32, 3), 140, dtype=np.uint8)
    assert "BLUR_WARNING" in assess_image_qc(blurry)["flags"]

    dark_fold = np.full((32, 32, 3), 1, dtype=np.uint8)
    assert "TISSUE_FOLD" in assess_image_qc(dark_fold)["flags"]

    rng = np.random.default_rng(7)
    sharp = rng.integers(80, 190, size=(32, 32, 3), dtype=np.uint8)
    assert assess_image_qc(sharp)["flags"] == []


def test_cli_analyze_paths_writes_csv_geojson_and_summary(tmp_path: Path) -> None:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    image_path = input_dir / "patch_01.png"
    Image.fromarray(np.full((24, 24, 3), 160, dtype=np.uint8)).save(image_path)

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"stub-checkpoint")
    engine = AttnDistInference(
        _StubModel(),
        "cpu",
        postprocess=PostprocessConfig(
            mask_threshold=0.5,
            peak_threshold=0.3,
            min_size=5,
            gaussian_sigma=0.5,
            peak_window_size=3,
        ),
    )

    out_dir = tmp_path / "out"
    results = analyze_paths(
        [input_dir],
        checkpoint=checkpoint,
        output_dir=out_dir,
        formats=("csv", "geojson", "json", "overlay"),
        engine=engine,
    )

    assert len(results) == 1
    assert results[0]["nucleus_count"] == 1
    assert (out_dir / "patch_01_measurements.csv").is_file()
    assert (out_dir / "patch_01_overlay.png").is_file()
    geojson = json.loads((out_dir / "patch_01_nuclei.geojson").read_text(encoding="utf-8"))
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    summary = json.loads((out_dir / "patch_01_summary.json").read_text(encoding="utf-8"))
    assert summary["nucleus_count"] == 1
