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
    type_deep_supervision: tuple[torch.Tensor, ...] = ()


def _group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Return a batch-size-invariant GroupNorm with the largest divisor <= max_groups."""
    for groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return nn.GroupNorm(groups, num_channels)
    return nn.GroupNorm(1, num_channels)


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


class GroupNormAttentionGate(nn.Module):
    """Micro-batch-invariant attention gate using GroupNorm + GELU (M4 MPS safe)."""

    def __init__(self, gate_channels: int, skip_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.gate_projection = nn.Sequential(
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=False),
            _group_norm(hidden_channels),
        )
        self.skip_projection = nn.Sequential(
            nn.Conv2d(skip_channels, hidden_channels, 1, bias=False),
            _group_norm(hidden_channels),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(hidden_channels, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.activation = nn.GELU()

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        score = self.activation(self.gate_projection(gate) + self.skip_projection(skip))
        return cast(torch.Tensor, skip * self.attention(score))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial) for nuclei type head."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        channel_gate = torch.sigmoid(self.channel_mlp(avg_pool) + self.channel_mlp(max_pool))
        x = x * channel_gate
        spatial_avg = x.mean(dim=1, keepdim=True)
        spatial_max = x.amax(dim=1, keepdim=True)
        spatial_in = torch.cat((spatial_avg, spatial_max), dim=1)
        spatial_gate = torch.sigmoid(self.spatial_conv(spatial_in))
        return cast(torch.Tensor, x * spatial_gate)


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


class GroupNormConvBlock(nn.Sequential):
    """Micro-batch-invariant double 3x3 conv block with GroupNorm + GELU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.GELU(),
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


class GroupNormBilinearDecoderStage(nn.Module):
    """Batch-invariant bilinear attention decoder stage using GroupNorm + GELU."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.attention = GroupNormAttentionGate(
            in_channels, skip_channels, max(out_channels // 2, 1)
        )
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.GELU(),
        )
        self.fuse = GroupNormConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, decoder: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        attended = self.attention(decoder, skip)
        upsampled = F.interpolate(
            decoder, size=attended.shape[-2:], mode="bilinear", align_corners=False
        )
        projected = self.project(upsampled)
        return cast(torch.Tensor, self.fuse(torch.cat((attended, projected), dim=1)))


class SOTAAttnHoVerUNet(nn.Module):
    """Multi-branch HoVer + type attention U-Net with full-resolution 256x256 stem (v3)."""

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


class AttnHoVerV4UNet(nn.Module):
    """v4 Shared GroupNorm U-Net + CBAM-refined multi-scale type head for Apple Silicon & edge.

    Key upgrades over v3 (`SOTAAttnHoVerUNet`):
    - Zero BatchNorm2d in stem/decoder: uses GroupNorm + GELU for exact invariance under
      micro_batch=4 x grad_accum=4 on 16 GB M4 unified memory.
    - Default ConvNeXt-V2-Tiny FCMAE backbone (`tu-convnextv2_tiny.fcmae_ft_in22k_in1k`).
    - Wider 64-ch full-resolution stem for tiny inflammatory/dead nuclei.
    - Removes dead `distance_head` parameters from state_dict/optimizer/EMA.
    - Fuses upsampled mid-scale semantic context (`d3`) into a CBAM-refined `type_head`.
    - Dual deep supervision for both binary NP (`d2, d3, d4`) and 5+1 class NC (`d2, d3`).
    """

    def __init__(
        self,
        encoder_name: str = "tu-convnextv2_tiny.fcmae_ft_in22k_in1k",
        num_classes: int = 5,
        encoder_weights: str | None = "imagenet",
        stem_channels: int = 64,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.encoder_name = encoder_name
        self.num_classes = num_classes
        self.stem_channels = stem_channels
        self.encoder = smp.encoders.get_encoder(
            encoder_name, in_channels=3, depth=5, weights=encoder_weights
        )
        channels = self.encoder.out_channels
        self.stem_full = GroupNormConvBlock(3, stem_channels)
        self.stem_half = nn.Sequential(
            nn.MaxPool2d(2, stride=2),
            GroupNormConvBlock(stem_channels, stem_channels),
        )
        self._has_stride2_skip = channels[1] > 0
        skip1_channels = channels[1] + stem_channels if self._has_stride2_skip else stem_channels

        self.decoder5 = GroupNormBilinearDecoderStage(channels[5], channels[4], 256)
        self.decoder4 = GroupNormBilinearDecoderStage(256, channels[3], 128)
        self.decoder3 = GroupNormBilinearDecoderStage(128, channels[2], 64)
        self.decoder2 = GroupNormBilinearDecoderStage(64, skip1_channels, stem_channels)
        self.decoder1 = GroupNormBilinearDecoderStage(stem_channels, stem_channels, stem_channels)

        self.mask_head = self._gn_head(stem_channels, 32, 1)
        self.hv_head = self._gn_head(stem_channels, 32, 2)

        # Multi-scale semantic context fusion + CBAM specifically for nuclei typing (NC)
        self.type_context_proj = nn.Sequential(
            nn.Conv2d(64, 32, 1, bias=False),
            _group_norm(32),
            nn.GELU(),
        )
        self.type_cbam = CBAM(stem_channels + 32, reduction=8)
        self.type_head = self._gn_head(stem_channels + 32, 64, num_classes + 1)

        self.auxiliary_heads = nn.ModuleList(
            [
                nn.Conv2d(stem_channels, 1, 1),
                nn.Conv2d(64, 1, 1),
                nn.Conv2d(128, 1, 1),
            ]
        )
        self.type_auxiliary_heads = nn.ModuleList(
            [
                nn.Conv2d(stem_channels, num_classes + 1, 1),
                nn.Conv2d(64, num_classes + 1, 1),
            ]
        )

    @staticmethod
    def _gn_head(in_channels: int, mid_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            _group_norm(mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, 1),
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

        type_ctx = F.interpolate(
            self.type_context_proj(d3), size=d1.shape[-2:], mode="bilinear", align_corners=False
        )
        type_features = self.type_cbam(torch.cat((d1, type_ctx), dim=1))

        auxiliary = (
            tuple(
                head(feature)
                for head, feature in zip(self.auxiliary_heads, (d2, d3, d4), strict=True)
            )
            if self.training
            else ()
        )
        type_auxiliary = (
            tuple(
                head(feature)
                for head, feature in zip(self.type_auxiliary_heads, (d2, d3), strict=True)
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
            type_logits=self.type_head(type_features),
            type_deep_supervision=type_auxiliary,
        )
