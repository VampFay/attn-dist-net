from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.config import Config
from src.hf_hub import AttnHoVerV4HubModel, export_hf_bundle, load_from_hf_dir
from src.inference.postprocessing import (
    PostprocessConfig,
    compute_instance_uncertainty,
    filter_instances_by_class_min_size,
    postprocess_hover_instances,
)
from src.inference.predictor import AttnDistInference, _invert_hv_view
from src.models.attn_dist_unet import AttnHoVerV4UNet, ModelOutput
from src.models.factory import build_model, is_hover_model_name
from src.preprocessing.instances import instance_hv_map
from src.qupath import PANNUKE_CLASSES, instances_to_qupath_geojson, write_qupath_geojson
from src.training.data import DataLoaders
from src.training.trainer import Trainer
from src.utils.losses import HoVerLossV4, compute_class_weights_from_counts


def test_v4_model_uses_groupnorm_no_distance_head_and_dual_ds() -> None:
    assert is_hover_model_name("hover-attn-v4")
    assert is_hover_model_name("hover-attn-dist")
    assert not is_hover_model_name("attn-dist")

    model = build_model("hover-attn-v4", "resnet18", None, num_classes=5)
    assert isinstance(model, AttnHoVerV4UNet)

    state_keys = list(model.state_dict().keys())
    assert not any(key.startswith("distance_head.") for key in state_keys)

    # Decoder, stem, and heads must contain zero BatchNorm2d layers.
    for module_name, sub in model.named_children():
        if module_name == "encoder":
            continue
        for child in sub.modules():
            assert not isinstance(child, nn.BatchNorm2d), f"Found BatchNorm2d in {module_name}"

    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out.mask_logits.shape == (2, 1, 64, 64)
    assert out.hv_map is not None and out.hv_map.shape == (2, 2, 64, 64)
    assert float(out.hv_map.detach().min()) >= -1.0 and float(out.hv_map.detach().max()) <= 1.0
    assert out.type_logits is not None and out.type_logits.shape == (2, 6, 64, 64)
    assert len(out.deep_supervision) == 3
    assert len(out.type_deep_supervision) == 2


def test_v4_model_convnextv2_tiny_forward() -> None:
    model = build_model(
        "hover-attn-v4",
        "tu-convnextv2_tiny.fcmae_ft_in22k_in1k",
        None,
        num_classes=5,
    )
    model.eval()
    with torch.inference_mode():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.mask_logits.shape == (1, 1, 64, 64)
    assert out.hv_map is not None and out.hv_map.shape == (1, 2, 64, 64)
    assert out.type_logits is not None and out.type_logits.shape == (1, 6, 64, 64)


def test_hover_loss_v4_float32_bfloat16_and_empty_mask() -> None:
    weights = compute_class_weights_from_counts([10000, 500, 200, 100, 20, 150])
    assert len(weights) == 6
    assert weights[0] == 0.5
    assert weights[4] > weights[1]

    model = build_model("hover-attn-v4", "resnet18", None, num_classes=5)
    criterion = HoVerLossV4(class_weights=weights)

    x = torch.randn(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:40, 16:40] = 1.0
    hv = torch.zeros(2, 2, 64, 64)
    hv[:, 0, 16:40, 16:40] = 0.5
    type_map = torch.zeros(2, 64, 64, dtype=torch.long)
    type_map[:, 16:40, 16:40] = 4

    out = model(x)
    loss_out = criterion(out, mask, hv, type_map)
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()

    # Empty mask safety + bfloat16 tensors
    empty_mask = torch.zeros(1, 1, 64, 64)
    empty_hv = torch.zeros(1, 2, 64, 64)
    empty_type = torch.zeros(1, 64, 64, dtype=torch.long)
    bf16_out = ModelOutput(
        mask_logits=out.mask_logits[:1].detach().to(torch.bfloat16),
        distance=out.distance[:1].detach().to(torch.bfloat16),
        hv_map=out.hv_map[:1].detach().to(torch.bfloat16) if out.hv_map is not None else None,
        type_logits=(
            out.type_logits[:1].detach().to(torch.bfloat16)
            if out.type_logits is not None
            else None
        ),
        deep_supervision=tuple(
            t[:1].detach().to(torch.bfloat16) for t in out.deep_supervision
        ),
        type_deep_supervision=tuple(
            t[:1].detach().to(torch.bfloat16) for t in out.type_deep_supervision
        ),
    )
    empty_loss = criterion(bf16_out, empty_mask, empty_hv, empty_type)
    assert torch.isfinite(empty_loss.total)


def test_postprocessing_hole_filling_sliver_removal_and_class_min_size() -> None:
    # Build a synthetic 64x64 donut nucleus (with a 2x2 hole) + a tiny 3px sliver
    mask = np.zeros((64, 64), dtype=np.float32)
    yy, xx = np.ogrid[:64, :64]
    circle = (yy - 24) ** 2 + (xx - 24) ** 2 <= 10**2
    hole = (yy - 27) ** 2 + (xx - 27) ** 2 <= 1**2
    mask[circle & ~hole] = 0.95
    mask[55:57, 55:57] = 0.95  # 4-pixel sliver

    gt_inst = np.zeros((64, 64), dtype=np.int32)
    gt_inst[circle] = 1
    hv = instance_hv_map(gt_inst)

    pred = postprocess_hover_instances(
        mask,
        hv,
        mask_threshold=0.5,
        peak_threshold=0.35,
        min_size=15,
        gaussian_sigma=0.5,
        peak_window_size=19,
        fill_holes=True,
        fixed_sobel_scale=True,
    )
    # Sliver removed and center hole filled
    assert int(pred.max()) == 1
    assert pred[27, 27] == 1
    assert pred[55, 55] == 0

    # Class-specific min-size filter: keep class 1 (>= 10 px), drop class 4 (< 500 px)
    inst = np.zeros((64, 64), dtype=np.int32)
    inst[5:15, 5:15] = 1  # 100 px
    inst[30:35, 30:35] = 2  # 25 px
    types = np.zeros((64, 64), dtype=np.int32)
    types[inst == 1] = 1
    types[inst == 2] = 4

    filt_inst, filt_types = filter_instances_by_class_min_size(
        inst, types, class_min_sizes=(50, 50, 50, 40, 50)
    )
    assert int(filt_inst.max()) == 1
    assert int(filt_types[10, 10]) == 1
    assert int(filt_types[32, 32]) == 0

    # Uncertainty calculation
    type_probs = np.zeros((6, 64, 64), dtype=np.float32)
    type_probs[0] = 0.05
    type_probs[1] = 0.90
    type_probs[2] = 0.05
    unc = compute_instance_uncertainty(
        filt_inst, type_probs, tta_disagreement=np.full((64, 64), 0.02, dtype=np.float32)
    )
    assert 1 in unc
    assert 0.85 <= unc[1]["confidence"] <= 1.0
    assert unc[1]["entropy"] >= 0.0
    assert abs(unc[1]["tta_disagreement"] - 0.02) < 1e-6


def test_d4_tta_exact_hv_equivariance() -> None:
    """Verify all 8 Dihedral D4 views invert (H, V) vector fields with zero error."""
    inst = np.zeros((64, 64), dtype=np.int32)
    yy, xx = np.ogrid[:64, :64]
    # Asymmetric off-center ellipse so H and V gradients are distinct and non-symmetric
    ellipse = ((yy - 26) / 14.0) ** 2 + ((xx - 35) / 8.0) ** 2 <= 1.0
    inst[ellipse] = 1
    hv_ref = instance_hv_map(inst)  # (2, 64, 64)

    # For each D4 transform, transform the instance map, recompute ground-truth HV
    # on the transformed geometry, then invert back with _invert_hv_view.
    inst_t = torch.from_numpy(inst).unsqueeze(0).unsqueeze(0)
    d4_views = AttnDistInference._tta_transforms(True, "d4")
    for forward_op, inverse_op, (swap_xy, sign_x, sign_y) in d4_views:
        transformed_inst = forward_op(inst_t).squeeze(0).squeeze(0).numpy()
        hv_transformed = torch.from_numpy(instance_hv_map(transformed_inst)).unsqueeze(0)
        hv_restored = _invert_hv_view(
            inverse_op(hv_transformed), swap_xy=swap_xy, sign_x=sign_x, sign_y=sign_y
        )
        max_err = float(np.max(np.abs(hv_restored.squeeze(0).numpy() - hv_ref)))
        assert max_err < 1e-5, (
            f"D4 HV mismatch (swap={swap_xy}, signs=({sign_x},{sign_y})): {max_err}"
        )


def test_qupath_geojson_export(tmp_path: Path) -> None:
    inst = np.zeros((64, 64), dtype=np.int32)
    inst[10:25, 12:28] = 1
    inst[35:50, 38:52] = 2
    types = np.zeros((64, 64), dtype=np.int32)
    types[inst == 1] = 1  # Neoplastic
    types[inst == 2] = 2  # Inflammatory
    uncertainty = {
        1: {"confidence": 0.92, "entropy": 0.14, "tta_disagreement": 0.01},
        2: {"confidence": 0.85, "entropy": 0.31, "tta_disagreement": 0.03},
    }

    fc = instances_to_qupath_geojson(
        inst,
        types,
        uncertainty=uncertainty,
        x_offset=100.0,
        y_offset=200.0,
        mpp=0.25,
    )
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 2
    first = fc["features"][0]
    assert first["properties"]["objectType"] == "detection"
    assert first["properties"]["classification"] == PANNUKE_CLASSES[1]
    ring = first["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]
    assert all(pt[0] >= 100.0 and pt[1] >= 200.0 for pt in ring)
    meas = first["properties"]["measurements"]
    assert abs(meas["Confidence"] - 0.92) < 1e-6
    assert abs(meas["Entropy"] - 0.14) < 1e-6
    assert abs(meas["TTA_Disagreement"] - 0.01) < 1e-6
    assert meas["Nucleus: Area um^2"] > 0.0

    out_path = write_qupath_geojson(tmp_path / "nuclei.geojson", inst, types, mpp=0.25)
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(parsed["features"]) == 2


class _SyntheticHoVerDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, count: int = 4) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        inst = np.zeros((64, 64), dtype=np.int32)
        inst[16:40, 16:40] = 1
        hv = instance_hv_map(inst)
        mask = (inst > 0).astype(np.float32)[None, ...]
        type_map = np.where(inst > 0, (index % 2) + 1, 0).astype(np.int64)
        image = np.full((3, 64, 64), 0.25 * (index + 1), dtype=np.float32)
        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "hv": torch.from_numpy(hv),
            "instances": torch.from_numpy(inst),
            "type_map": torch.from_numpy(type_map),
            "tissue": torch.tensor(index % 2, dtype=torch.long),
        }


def test_trainer_v4_encoder_freeze_and_combined_bpq_mpq(tmp_path: Path) -> None:
    cfg = Config(
        epochs=2,
        batch_size=2,
        learning_rate=1e-3,
        encoder="resnet18",
        model_name="hover-attn-v4",
        encoder_weights=None,
        output_dir=tmp_path / "out",
        selection_metric="combined",
        encoder_freeze_epochs=1,
        val_pq_start_epoch=0,
        log_every_n_steps=1,
        early_stopping_patience=0,
        device=torch.device("cpu"),
        prevent_sleep=False,
        thermal_guard=False,
    )
    cfg.setup_dirs()
    model = build_model(cfg.model_name, cfg.encoder, None, num_classes=cfg.num_classes)
    ds = _SyntheticHoVerDataset(count=4)
    loaders = DataLoaders(
        train=DataLoader(ds, batch_size=2, shuffle=False),
        validation=DataLoader(ds, batch_size=2, shuffle=False),
        test=DataLoader(ds, batch_size=2, shuffle=False),
    )
    trainer = Trainer(cfg, model, loaders)
    assert isinstance(trainer.criterion, HoVerLossV4)
    trainer.fit()

    # After epoch 1 (0-indexed), encoder must be unfrozen
    assert all(p.requires_grad for p in trainer.model.encoder.parameters())
    assert (cfg.checkpoint_dir / "last_model.pt").is_file()
    assert (cfg.checkpoint_dir / "best_pq.pt").is_file()
    assert (cfg.checkpoint_dir / "best_mpq.pt").is_file()

    with (cfg.log_dir / "metrics.csv").open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert "validation_bpq" in rows[0] and "validation_mpq" in rows[0]


def test_hf_hub_export_safetensors_onnx_and_reload(tmp_path: Path) -> None:
    model = build_model("hover-attn-v4", "resnet18", None, num_classes=5)
    model.eval()
    ckpt_path = tmp_path / "best_pq.pt"
    torch.save(
        {
            "format_version": 2,
            "artifact_type": "attn-dist-inference",
            "epoch": 10,
            "model_state_dict": model.state_dict(),
            "config": {
                "model_name": "hover-attn-v4",
                "encoder": "resnet18",
                "num_classes": 5,
            },
            "model_contract": {
                "model_name": "hover-attn-v4",
                "distance_activation": "sigmoid",
            },
            "postprocessing": PostprocessConfig().as_dict(),
            "validation": {"bpq": 0.68, "mpq": 0.51},
        },
        ckpt_path,
    )

    has_onnx = importlib.util.find_spec("onnx") is not None
    bundle_dir = tmp_path / "hf_bundle"
    artifacts = export_hf_bundle(
        ckpt_path,
        bundle_dir,
        repo_id="VampFay/attn-dist-net-v4-pannuke",
        export_onnx=has_onnx,
        metrics={"bPQ": 0.6812, "mPQ": 0.5145},
    )
    assert artifacts["weights"].is_file()
    assert artifacts["config"].is_file()
    assert artifacts["readme"].is_file()
    if has_onnx:
        assert artifacts["onnx"].is_file()

    readme = artifacts["readme"].read_text(encoding="utf-8")
    assert "license: cc-by-nc-sa-4.0" in readme
    assert "MedOtter/PanNuke" in readme
    assert "0.6812" in readme

    reloaded, cfg = load_from_hf_dir(bundle_dir)
    assert cfg["model_type"] == "hover-attn-v4"
    sample = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        orig_out = model(sample)
        new_out = reloaded(sample)
    assert torch.allclose(orig_out.mask_logits, new_out.mask_logits, atol=1e-6)
    assert orig_out.hv_map is not None and new_out.hv_map is not None
    assert torch.allclose(orig_out.hv_map, new_out.hv_map, atol=1e-6)

    # Verify HubMixin wrapper constructs cleanly
    hub_model = AttnHoVerV4HubModel(encoder_name="resnet18", num_classes=5, encoder_weights=None)
    with torch.inference_mode():
        hub_out: Any = hub_model(sample)
    assert hub_out.mask_logits.shape == (1, 1, 64, 64)
