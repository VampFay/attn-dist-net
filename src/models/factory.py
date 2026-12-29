from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn

from src.models.attn_dist_unet import (
    AttnDistUNet,
    AttnHoVerV4UNet,
    ModelOutput,
    SOTAAttnHoVerUNet,
)

HOVER_MODEL_NAMES = frozenset({"hover-attn-dist", "hover-attn-v4"})


def is_hover_model_name(model_name: str) -> bool:
    return model_name in HOVER_MODEL_NAMES


class SMPBaseline(nn.Module):
    """Two-output baseline using a standard SMP decoder and shared encoder."""

    def __init__(self, architecture: str, encoder_name: str, encoder_weights: str | None) -> None:
        super().__init__()
        constructors = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus}
        try:
            constructor = constructors[architecture]
        except KeyError as error:
            raise ValueError(f"Unknown baseline architecture: {architecture}") from error
        self.network = constructor(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=2,
        )

    def forward(self, image: torch.Tensor) -> ModelOutput:
        prediction = self.network(image)
        return ModelOutput(prediction[:, :1], prediction[:, 1:2])


def build_model(
    model_name: str,
    encoder_name: str,
    encoder_weights: str | None,
    num_classes: int = 5,
    stem_channels: int | None = None,
) -> nn.Module:
    if model_name == "attn-dist":
        return AttnDistUNet(encoder_name=encoder_name, encoder_weights=encoder_weights)
    if model_name == "hover-attn-dist":
        return SOTAAttnHoVerUNet(
            encoder_name=encoder_name,
            num_classes=num_classes,
            encoder_weights=encoder_weights,
            stem_channels=48 if stem_channels is None else stem_channels,
        )
    if model_name == "hover-attn-v4":
        return AttnHoVerV4UNet(
            encoder_name=encoder_name,
            num_classes=num_classes,
            encoder_weights=encoder_weights,
            stem_channels=64 if stem_channels is None else stem_channels,
        )
    return SMPBaseline(model_name, encoder_name, encoder_weights)
