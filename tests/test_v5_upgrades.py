from __future__ import annotations

import numpy as np
import torch

from src.inference.postprocessing import _merge_weak_splits
from src.models.attn_dist_unet import ModelOutput
from src.provenance import AnalysisProvenance
from src.reporting import analysis_pdf
from src.training.data import compute_type_class_weights
from src.utils.losses import HoVerLossV4


def test_compute_type_class_weights_boosts_rare_classes(tmp_path) -> None:
    arr = np.zeros((4, 32, 32), dtype=np.uint8)
    arr[:, 2:20, 2:20] = 1
    arr[:, 22:28, 2:10] = 2
    arr[:, 22:28, 12:18] = 3
    arr[0, 29:31, 29:31] = 4
    arr[:, 22:26, 20:24] = 5
    p = tmp_path / "instance_types.npy"
    np.save(p, arr)
    weights = compute_type_class_weights(p, np.arange(4, dtype=np.int64), num_classes=6)
    assert len(weights) == 6
    assert weights[0] == 0.5
    assert weights[4] > weights[1]
    assert weights[4] <= 6.0


def test_hover_loss_v4_with_class_weights_backpropagates() -> None:
    criterion = HoVerLossV4(class_weights=(0.5, 1.0, 1.5, 1.5, 5.0, 2.0))
    out = ModelOutput(
        mask_logits=torch.randn(2, 1, 16, 16, requires_grad=True),
        distance=torch.zeros(2, 1, 16, 16),
        hv_map=torch.randn(2, 2, 16, 16, requires_grad=True),
        type_logits=torch.randn(2, 6, 16, 16, requires_grad=True),
    )
    mask_t = (torch.rand(2, 1, 16, 16) > 0.5).float()
    hv_t = torch.randn(2, 2, 16, 16)
    type_t = torch.randint(0, 6, (2, 16, 16))
    loss = criterion(out, mask_t, hv_t, type_t)
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert out.type_logits.grad is not None


def test_merge_weak_splits_merges_weak_and_preserves_strong() -> None:
    inst = np.zeros((20, 40), dtype=np.int32)
    inst[4:16, 4:12] = 1
    inst[4:16, 12:20] = 2
    inst[4:16, 24:32] = 3
    inst[4:16, 32:38] = 4
    boundary = np.zeros((20, 40), dtype=np.float32)
    boundary[4:16, 11:13] = 0.05
    boundary[4:16, 31:33] = 0.85
    merged = _merge_weak_splits(inst, boundary, min_size=10, merge_boundary_threshold=0.2)
    assert merged[10, 8] == merged[10, 16]
    assert merged[10, 28] != merged[10, 35]


def test_analysis_pdf_renders_with_qc_metadata() -> None:
    img = np.full((32, 32, 3), 180, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.float32)
    prov = AnalysisProvenance.create(
        analysis_id="V5-TEST",
        release_id="v5",
        operating_mode="research",
        input_sha256="a" * 64,
        input_format="PNG",
        input_width=32,
        input_height=32,
        checkpoint_name="best_calibrated.pt",
        checkpoint_sha256="b" * 64,
        runtime_device="CPU",
        settings={
            "use_tta": False,
            "mask_threshold": 0.6,
            "peak_threshold": 0.45,
            "min_size": 30,
            "gaussian_sigma": 1.0,
            "peak_window_size": 7,
        },
    )
    pdf_bytes = analysis_pdf(
        img,
        img,
        mask,
        0,
        prov,
        qc={"flags": [], "laplacian_variance": 250.0, "blank_glass_fraction": 0.05},
    )
    assert pdf_bytes.startswith(b"%PDF")
