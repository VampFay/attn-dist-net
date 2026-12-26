from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelOutput:
    mask_logits: torch.Tensor
    distance: torch.Tensor
    deep_supervision: tuple[torch.Tensor, ...] = ()
    hv_map: torch.Tensor | None = None
    type_logits: torch.Tensor | None = None


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.gate_projection = self._projection(gate_channels, hidden_channels)
        self.skip_projection = self._projection(skip_channels, hidden_channels)
        self.attention = nn.Sequential(
            nn.Conv2d(hidden_channels, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid()
        )
        self.activation = nn.ReLU(inplace=True)

    @staticmethod
    def _projection(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=True),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        score = self.activation(self.gate_projection(gate) + self.skip_projection(skip))
        return cast(torch.Tensor, skip * self.attention(score))


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, skip_channels, 2, stride=2)
        self.attention = AttentionGate(in_channels, skip_channels, max(skip_channels // 2, 1))
        self.fuse = ConvBlock(skip_channels * 2, skip_channels)

    def forward(self, decoder: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = self.upsample(decoder)
        attended = self.attention(decoder, skip)
        if upsampled.shape[-2:] != attended.shape[-2:]:
            upsampled = F.interpolate(
                upsampled, size=attended.shape[-2:], mode="bilinear", align_corners=False
            )
        return cast(torch.Tensor, self.fuse(torch.cat((attended, upsampled), dim=1)))


class AttnDistUNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "efficientnet-b0",
        classes: int = 1,
        encoder_weights: str | None = "imagenet",
    ) -> None:
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=3, depth=5, weights=encoder_weights
        )
        channels = self.encoder.out_channels
        self.decoder5 = DecoderStage(channels[5], channels[4])
        self.decoder4 = DecoderStage(channels[4], channels[3])
        self.decoder3 = DecoderStage(channels[3], channels[2])
        self.decoder2 = DecoderStage(channels[2], channels[1])
        self.mask_head = self._head(channels[1], classes)
        self.distance_head = self._head(channels[1], 1)
        self.auxiliary_heads = nn.ModuleList(
            [
                nn.Conv2d(channels[1], classes, 1),
                nn.Conv2d(channels[2], classes, 1),
                nn.Conv2d(channels[3], classes, 1),
            ]
        )

    @staticmethod
    def _head(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, image: torch.Tensor) -> ModelOutput:
        features = self.encoder(image)
        d5 = self.decoder5(features[5], features[4])
        d4 = self.decoder4(d5, features[3])
        d3 = self.decoder3(d4, features[2])
        d2 = self.decoder2(d3, features[1])
        decoded = F.interpolate(d2, size=image.shape[-2:], mode="bilinear", align_corners=False)
        auxiliary = (
            tuple(
                head(feature)
                for head, feature in zip(self.auxiliary_heads, (d2, d3, d4), strict=True)
            )
            if self.training
            else ()
        )
        return ModelOutput(
            mask_logits=self.mask_head(decoded),
            distance=self.distance_head(decoded),
            deep_supervision=auxiliary,
        )


class BilinearDecoderStage(nn.Module):
    """Attention-gated decoder stage using bilinear upsampling to avoid checkerboards."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.attention = AttentionGate(in_channels, skip_channels, max(out_channels // 2, 1))
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.fuse = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, decoder: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        attended = self.attention(decoder, skip)
        upsampled = F.interpolate(
            decoder, size=attended.shape[-2:], mode="bilinear", align_corners=False
        )
        projected = self.project(upsampled)
        return cast(torch.Tensor, self.fuse(torch.cat((attended, projected), dim=1)))


class SOTAAttnHoVerUNet(nn.Module):
    """Multi-branch HoVer + type attention U-Net with full-resolution 256x256 stem."""

    def __init__(
        self,
        encoder_name: str = "tu-convnext_tiny",
        num_classes: int = 5,
        encoder_weights: str | None = "imagenet",
        stem_channels: int = 48,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.num_classes = num_classes
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=3, depth=5, weights=encoder_weights
        )
        channels = self.encoder.out_channels
        self.stem_full = ConvBlock(3, stem_channels)
        self.stem_half = nn.Sequential(
            nn.MaxPool2d(2, stride=2),
            ConvBlock(stem_channels, stem_channels),
        )
        self._has_stride2_skip = channels[1] > 0
        skip1_channels = channels[1] + stem_channels if self._has_stride2_skip else stem_channels

        self.decoder5 = BilinearDecoderStage(channels[5], channels[4], 256)
        self.decoder4 = BilinearDecoderStage(256, channels[3], 128)
        self.decoder3 = BilinearDecoderStage(128, channels[2], 64)
        self.decoder2 = BilinearDecoderStage(64, skip1_channels, stem_channels)
        self.decoder1 = BilinearDecoderStage(stem_channels, stem_channels, stem_channels)

        self.mask_head = self._head(stem_channels, 1)
        self.hv_head = self._head(stem_channels, 2)
        self.type_head = self._head(stem_channels, num_classes + 1)
        self.distance_head = self._head(stem_channels, 1)
        self.auxiliary_heads = nn.ModuleList(
            [
                nn.Conv2d(stem_channels, 1, 1),
                nn.Conv2d(64, 1, 1),
                nn.Conv2d(128, 1, 1),
            ]
        )

    @staticmethod
    def _head(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, image: torch.Tensor) -> ModelOutput:
        features = self.encoder(image)
        stem_0 = self.stem_full(image)
        stem_1 = self.stem_half(stem_0)
        if stem_1.shape[-2:] != features[1].shape[-2:]:
            stem_1 = F.interpolate(
                stem_1, size=features[1].shape[-2:], mode="bilinear", align_corners=False
            )
        skip1 = torch.cat((features[1], stem_1), dim=1) if self._has_stride2_skip else stem_1

        d5 = self.decoder5(features[5], features[4])
        d4 = self.decoder4(d5, features[3])
        d3 = self.decoder3(d4, features[2])
        d2 = self.decoder2(d3, skip1)
        d1 = self.decoder1(d2, stem_0)

        auxiliary = (
            tuple(
                head(feature)
                for head, feature in zip(self.auxiliary_heads, (d2, d3, d4), strict=True)
            )
            if self.training
            else ()
        )
        mask_logits = self.mask_head(d1)
        return ModelOutput(
            mask_logits=mask_logits,
            distance=mask_logits.detach().new_zeros(mask_logits.shape),
            deep_supervision=auxiliary,
            hv_map=torch.tanh(self.hv_head(d1)),
            type_logits=self.type_head(d1),
        )
