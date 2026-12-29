from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from src.inference.postprocessing import PostprocessConfig
from src.models.attn_dist_unet import AttnHoVerV4UNet, ModelOutput
from src.models.factory import build_model
from src.qupath import PANNUKE_CLASSES

try:
    from huggingface_hub import PyTorchModelHubMixin as _HubMixinBase
except ImportError:  # pragma: no cover - optional hub dependency

    class _HubMixinBase:  # type: ignore[no-redef]
        pass


class AttnHoVerV4HubModel(nn.Module, _HubMixinBase):
    """Hugging Face Hub-compatible wrapper around AttnHoVerV4UNet.

    Exposes ``from_pretrained`` / ``save_pretrained`` / ``push_to_hub`` via
    ``PyTorchModelHubMixin`` while keeping safetensors state keys clean.
    """

    def __init__(
        self,
        encoder_name: str = "tu-convnextv2_tiny.fcmae_ft_in22k_in1k",
        num_classes: int = 5,
        in_channels: int = 3,
        encoder_weights: str | None = None,
        postprocessing: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.postprocessing = postprocessing or PostprocessConfig().as_dict()
        self.net = AttnHoVerV4UNet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> ModelOutput:
        return cast(ModelOutput, self.net(x))


class _OnnxExportWrapper(nn.Module):
    """Tuple-returning wrapper for ONNX export: (mask_logits, hv_map, type_logits)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out: ModelOutput = self.model(image)
        hv = out.hv_map if out.hv_map is not None else out.distance
        if out.type_logits is None:
            # Binary model fallback: emit single-channel zeros to preserve 3-output schema.
            type_logits = torch.zeros_like(out.mask_logits)
        else:
            type_logits = out.type_logits
        return out.mask_logits, hv, type_logits


def build_model_card(
    *,
    repo_id: str,
    model_name: str,
    encoder_name: str,
    num_classes: int,
    metrics: Mapping[str, float] | None = None,
    training_summary: Mapping[str, Any] | None = None,
) -> str:
    """Build a Hugging Face Hub README.md Model Card with validated YAML frontmatter."""
    metrics_dict = dict(metrics or {})
    metric_lines: list[str] = []
    for key, value in metrics_dict.items():
        metric_lines.append(
            f"          - name: {key}\n"
            f"            type: {key.lower()}\n"
            f"            value: {value:.4f}"
        )
    metrics_yaml = "\n".join(metric_lines) if metric_lines else (
        "          - name: bPQ\n            type: bpq\n            value: 0.0000"
    )
    pretty_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id
    class_table = "\n".join(
        f"| `{cid}` | {info['name']} | `{info['color']}` |"
        for cid, info in sorted(PANNUKE_CLASSES.items())
    )
    train_notes = (
        json.dumps(dict(training_summary), indent=2)
        if training_summary
        else json.dumps(
            {"dataset": "MedOtter/PanNuke", "protocol": "Fold 1/2/3"}
        )
    )
    return f"""---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - medical
  - histopathology
  - digital-pathology
  - nuclei-segmentation
  - hover-net
  - convnextv2
  - pannuke
  - qupath
datasets:
  - MedOtter/PanNuke
model-index:
  - name: {pretty_name}
    results:
      - task:
          type: image-segmentation
          name: Nuclei Instance Segmentation & Classification
        dataset:
          type: MedOtter/PanNuke
          name: PanNuke (Fold 3 Held-Out Test)
        metrics:
{metrics_yaml}
---

# {pretty_name}

**Attn-Dist-Net v4 (`{model_name}`)** is a GroupNorm + ConvNeXt-V2-Tiny HoVer-style
multi-task U-Net for H&E histopathology nuclei instance segmentation and 5-class typing,
designed for local Apple Silicon (MPS) and GPU deployment.

## Architecture Summary

- **Encoder:** `{encoder_name}`
- **Decoder:** Shared `GroupNorm(8, C)` + `GELU` attention-gated U-Net
  (batch-size invariant under micro-batching)
- **Heads:** NP binary foreground, HV distance gradients, and CBAM-enhanced
  NC 5-class typing (`num_classes={num_classes}`)
- **Inference:** Fixed-scale Sobel watershed + hole filling + 8-view D4 TTA
  with exact HV vector inversion + QuPath GeoJSON export

## PanNuke Class Mapping

| Class ID | Label | QuPath RGB |
|---:|---|---|
{class_table}

## Training & Evaluation Provenance

```json
{train_notes}
```

## Quickstart

```python
import torch
from src.hf_hub import load_from_hf_dir

model, config = load_from_hf_dir("{repo_id}")
model.eval()
with torch.inference_mode():
    output = model(torch.randn(1, 3, 256, 256))
```

## License & Research Notice

- **Weights:** `CC BY-NC-SA 4.0` (derived from `MedOtter/PanNuke` and
  ConvNeXt-V2 pretrained weights; **non-commercial research use only**).
- **Clinical Disclaimer:** Research-only model. Not cleared or validated as a
  clinical diagnostic device.
"""


def export_hf_bundle(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    repo_id: str = "VampFay/attn-dist-net-v4-pannuke",
    export_onnx: bool = True,
    onnx_opset: int = 18,
    metrics: Mapping[str, float] | None = None,
) -> dict[str, Path]:
    """Export a v2 inference checkpoint into a Hugging Face Hub directory.

    Writes ``model.safetensors``, ``config.json``, ``README.md``, and optionally
    ``model.onnx`` (validated via ``onnx.checker.check_model``).
    """
    from safetensors.torch import save_file

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    saved_config = payload.get("config", {})
    model_contract = payload.get("model_contract", {})
    default_name = saved_config.get("model_name", "hover-attn-v4")
    model_name = str(model_contract.get("model_name", default_name))
    encoder_name = str(saved_config.get("encoder", "tu-convnextv2_tiny.fcmae_ft_in22k_in1k"))
    num_classes = int(saved_config.get("num_classes", 5))
    postprocess = payload.get("postprocessing", PostprocessConfig().as_dict())
    state_dict = payload.get("model_state_dict", payload)

    model = build_model(model_name, encoder_name, None, num_classes=num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = output_dir / "model.safetensors"
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(safetensors_path))

    config_payload: dict[str, Any] = {
        "model_type": model_name,
        "encoder_name": encoder_name,
        "in_channels": 3,
        "num_classes": num_classes,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "classes": {str(k): v for k, v in PANNUKE_CLASSES.items()},
        "postprocessing": postprocess,
        "validation": payload.get("validation", {}),
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    val_metrics: dict[str, float] = {}
    if isinstance(payload.get("validation"), dict):
        for key, value in payload["validation"].items():
            if isinstance(value, (int, float)):
                val_metrics[str(key)] = float(value)
    if metrics:
        val_metrics.update({k: float(v) for k, v in metrics.items()})

    readme_path = output_dir / "README.md"
    readme_path.write_text(
        build_model_card(
            repo_id=repo_id,
            model_name=model_name,
            encoder_name=encoder_name,
            num_classes=num_classes,
            metrics=val_metrics,
            training_summary={
                "epoch": payload.get("epoch"),
                "dataset": payload.get("dataset", {}),
                "model_name": model_name,
                "encoder": encoder_name,
            },
        ),
        encoding="utf-8",
    )

    artifacts: dict[str, Path] = {
        "weights": safetensors_path,
        "config": config_path,
        "readme": readme_path,
    }

    if export_onnx:
        import onnx

        onnx_path = output_dir / "model.onnx"
        wrapper = _OnnxExportWrapper(model).eval()
        dummy = torch.randn(1, 3, 256, 256, dtype=torch.float32)
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(onnx_path),
            input_names=["image"],
            output_names=["mask_logits", "hv_map", "type_logits"],
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "mask_logits": {0: "batch", 2: "height", 3: "width"},
                "hv_map": {0: "batch", 2: "height", 3: "width"},
                "type_logits": {0: "batch", 2: "height", 3: "width"},
            },
            opset_version=onnx_opset,
            dynamo=False,
        )
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        artifacts["onnx"] = onnx_path

    return artifacts


def load_from_hf_dir(model_dir: Path | str) -> tuple[nn.Module, dict[str, Any]]:
    """Reload a model and its config.json from an exported Hugging Face directory."""
    from safetensors.torch import load_file

    root = Path(model_dir)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    model = build_model(
        str(config["model_type"]),
        str(config["encoder_name"]),
        None,
        num_classes=int(config.get("num_classes", 5)),
    )
    state_dict = load_file(str(root / "model.safetensors"))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, config
