from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.models.attn_dist_unet import ModelOutput


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probability = torch.sigmoid(logits.float())
        target_f = target.float()
        intersection = (probability * target_f).sum(dim=(2, 3))
        denominator = probability.sum(dim=(2, 3)) + target_f.sum(dim=(2, 3))
        return 1 - ((2 * intersection + self.smooth) / (denominator + self.smooth)).mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss (alpha=0.3, beta=0.7) emphasizing recall on small/faint nuclei."""

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 0.75,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        target_f = target.float()
        tp = (probs * target_f).sum(dim=(2, 3))
        fp = (probs * (1.0 - target_f)).sum(dim=(2, 3))
        fn = ((1.0 - probs) * target_f).sum(dim=(2, 3))
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1.0 - tversky).clamp_min(1e-7).pow(self.gamma).mean()


@dataclass(frozen=True)
class LossOutput:
    total: torch.Tensor
    mask: torch.Tensor
    distance: torch.Tensor
    distance_foreground: torch.Tensor
    distance_background: torch.Tensor
    deep_supervision: torch.Tensor


class ForegroundDistanceLoss(nn.Module):
    def __init__(
        self,
        activation: Literal["identity", "sigmoid"] = "sigmoid",
        background_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if activation not in {"identity", "sigmoid"}:
            raise ValueError(f"Unsupported distance activation: {activation}")
        if background_weight < 0:
            raise ValueError("Background weight must be non-negative")
        self.activation = activation
        self.background_weight = background_weight

    def activate(self, prediction: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(prediction) if self.activation == "sigmoid" else prediction

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        foreground_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bounded = self.activate(prediction).float()
        foreground = foreground_target >= 0.5
        background = ~foreground
        pixel_loss = F.smooth_l1_loss(bounded, target.float(), reduction="none")
        foreground_loss = (pixel_loss * foreground).sum() / foreground.sum().clamp_min(1)
        background_loss = (bounded.square() * background).sum() / background.sum().clamp_min(1)
        total = foreground_loss + self.background_weight * background_loss
        return total, foreground_loss, background_loss


class AttnDistComboLoss(nn.Module):
    def __init__(
        self,
        mask_weight: float = 1.0,
        distance_weight: float = 0.5,
        auxiliary_weight: float = 0.2,
        distance_activation: Literal["identity", "sigmoid"] = "sigmoid",
        distance_background_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.distance_criterion = ForegroundDistanceLoss(
            distance_activation, distance_background_weight
        )
        self.mask_weight = mask_weight
        self.distance_weight = distance_weight
        self.auxiliary_weight = auxiliary_weight

    def forward(
        self, output: ModelOutput, mask_target: torch.Tensor, distance_target: torch.Tensor
    ) -> LossOutput:
        mask_loss = self.dice(output.mask_logits, mask_target) + self.bce(
            output.mask_logits, mask_target
        )
        distance_loss, distance_foreground, distance_background = self.distance_criterion(
            output.distance, distance_target, mask_target
        )
        auxiliary_loss = output.mask_logits.new_zeros(())
        if output.deep_supervision:
            for prediction in output.deep_supervision:
                target = F.interpolate(
                    mask_target.float(), size=prediction.shape[-2:], mode="area"
                )
                auxiliary_loss = (
                    auxiliary_loss + self.dice(prediction, target) + self.bce(prediction, target)
                )
            auxiliary_loss = auxiliary_loss / len(output.deep_supervision)
        total = (
            self.mask_weight * mask_loss
            + self.distance_weight * distance_loss
            + self.auxiliary_weight * auxiliary_loss
        )
        return LossOutput(
            total,
            mask_loss,
            distance_loss,
            distance_foreground,
            distance_background,
            auxiliary_loss,
        )


class MSGELoss(nn.Module):
    """Mean Squared Gradient Error for sharp HoVer horizontal/vertical boundaries."""

    sobel_x: torch.Tensor
    sobel_y: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0
        ky = kx.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", kx)
        self.register_buffer("sobel_y", ky)

    def _gradients(self, hv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grad_x = F.conv2d(hv[:, 0:1].float(), self.sobel_x.to(hv.device), padding=1)
        grad_y = F.conv2d(hv[:, 1:2].float(), self.sobel_y.to(hv.device), padding=1)
        return grad_x, grad_y

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        foreground_target: torch.Tensor,
    ) -> torch.Tensor:
        pred_gx, pred_gy = self._gradients(prediction)
        true_gx, true_gy = self._gradients(target)
        focus = (foreground_target >= 0.5).float()
        denom = focus.sum().clamp_min(1.0)
        err_x = ((pred_gx - true_gx).square() * focus).sum() / denom
        err_y = ((pred_gy - true_gy).square() * focus).sum() / denom
        return err_x + err_y


class HoVerLoss(nn.Module):
    """Multi-branch loss for NP foreground, HV directional maps + MSGE, and TC typing (v3)."""

    def __init__(
        self,
        mask_weight: float = 1.0,
        hv_weight: float = 1.0,
        msge_weight: float = 1.0,
        type_weight: float = 1.0,
        auxiliary_weight: float = 0.2,
        background_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.msge = MSGELoss()
        self.ce = nn.CrossEntropyLoss()
        self.mask_weight = mask_weight
        self.hv_weight = hv_weight
        self.msge_weight = msge_weight
        self.type_weight = type_weight
        self.auxiliary_weight = auxiliary_weight
        self.background_weight = background_weight

    @staticmethod
    def _multiclass_dice(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=1)
        one_hot = F.one_hot(targets.long(), num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        intersection = (probs * one_hot).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
        present = one_hot.sum(dim=(0, 2, 3)) > 0
        if not present.any():
            return logits.new_zeros(())
        dice_per_class = (2.0 * intersection + 1e-6) / (union + 1e-6)
        return 1.0 - dice_per_class[present].mean()

    def forward(
        self,
        output: ModelOutput,
        mask_target: torch.Tensor,
        hv_target: torch.Tensor,
        type_target: torch.Tensor | None = None,
    ) -> LossOutput:
        mask_loss = self.dice(output.mask_logits, mask_target) + self.bce(
            output.mask_logits, mask_target
        )
        hv_pred = output.hv_map if output.hv_map is not None else output.distance
        hv_f = hv_pred.float()
        hv_t = hv_target.float()
        foreground = mask_target >= 0.5
        background = ~foreground
        pixel_mse = F.mse_loss(hv_f, hv_t, reduction="none")
        hv_fg = (pixel_mse * foreground).sum() / (foreground.sum().clamp_min(1) * hv_f.shape[1])
        hv_bg = (hv_f.square() * background).sum() / (background.sum().clamp_min(1) * hv_f.shape[1])
        msge_loss = self.msge(hv_f, hv_t, mask_target)
        hv_total = self.hv_weight * (hv_fg + self.background_weight * hv_bg) + (
            self.msge_weight * msge_loss
        )

        type_loss = output.mask_logits.new_zeros(())
        if output.type_logits is not None and type_target is not None:
            type_loss = self.ce(output.type_logits.float(), type_target.long()) + (
                self._multiclass_dice(output.type_logits, type_target)
            )

        auxiliary_loss = output.mask_logits.new_zeros(())
        if output.deep_supervision:
            for prediction in output.deep_supervision:
                target = F.interpolate(
                    mask_target.float(), size=prediction.shape[-2:], mode="area"
                )
                auxiliary_loss = (
                    auxiliary_loss + self.dice(prediction, target) + self.bce(prediction, target)
                )
            auxiliary_loss = auxiliary_loss / len(output.deep_supervision)

        total = (
            self.mask_weight * mask_loss
            + hv_total
            + self.type_weight * type_loss
            + self.auxiliary_weight * auxiliary_loss
        )
        return LossOutput(
            total=total,
            mask=mask_loss,
            distance=hv_total,
            distance_foreground=hv_fg,
            distance_background=hv_bg,
            deep_supervision=auxiliary_loss,
        )


def compute_class_weights_from_counts(
    class_pixel_counts: Sequence[int | float],
    *,
    background_weight: float = 0.5,
    max_ratio: float = 5.0,
) -> list[float]:
    """Compute capped inverse-sqrt class weights [bg, c1..cK] for Focal CE."""
    counts = np.asarray(class_pixel_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size < 2:
        raise ValueError("Expected at least [background, class_1] pixel counts")
    fg = np.maximum(counts[1:], 1.0)
    inv_sqrt = 1.0 / np.sqrt(fg)
    median = float(np.median(inv_sqrt))
    if median > 0:
        inv_sqrt = np.clip(inv_sqrt / median, 1.0 / max_ratio, max_ratio)
    return [float(background_weight), *[float(v) for v in inv_sqrt]]


class HoVerLossV4(nn.Module):
    """v4 PanNuke-calibrated multi-task HoVer loss.

    - NP: Focal Tversky (alpha=0.3, beta=0.7) + Dice (weight 2.0)
    - HV: Foreground MSE + 0.1 * Background MSE + 2.0 * MSGE (weight 2.0)
    - NC: Class-Weighted Focal CE (gamma=2.0) + Foreground-Only Multi-Class Dice (weight 2.0)
    - Dual Deep Supervision on both NP (`deep_supervision`) and NC (`type_deep_supervision`).
    """

    class_weights: torch.Tensor | None

    def __init__(
        self,
        mask_weight: float = 2.0,
        hv_weight: float = 2.0,
        msge_weight: float = 2.0,
        type_weight: float = 2.0,
        auxiliary_weight: float = 0.2,
        background_weight: float = 0.1,
        focal_gamma: float = 2.0,
        class_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.dice = DiceLoss()
        self.focal_tversky = FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=0.75)
        self.msge = MSGELoss()
        self.mask_weight = mask_weight
        self.hv_weight = hv_weight
        self.msge_weight = msge_weight
        self.type_weight = type_weight
        self.auxiliary_weight = auxiliary_weight
        self.background_weight = background_weight
        self.focal_gamma = focal_gamma
        if class_weights is not None:
            self.register_buffer(
                "class_weights", torch.tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

    def _focal_ce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_l = targets.long()
        weight = self.class_weights.to(logits_f.device) if self.class_weights is not None else None
        ce = F.cross_entropy(logits_f, targets_l, weight=weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits_f, targets_l, reduction="none"))
        focal = ((1.0 - pt).clamp_min(1e-7) ** self.focal_gamma) * ce
        return focal.mean()

    @staticmethod
    def _foreground_multiclass_dice(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute multi-class Dice over foreground classes 1..K (excluding background 0)."""
        num_classes = logits.shape[1]
        if num_classes <= 1:
            return logits.new_zeros((), dtype=torch.float32)
        probs = torch.softmax(logits.float(), dim=1)[:, 1:]
        one_hot = (
            F.one_hot(targets.long(), num_classes=num_classes)
            .permute(0, 3, 1, 2)
            .float()[:, 1:]
        )
        intersection = (probs * one_hot).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
        present = one_hot.sum(dim=(0, 2, 3)) > 0
        if not present.any():
            return logits.new_zeros((), dtype=torch.float32)
        dice_per_class = (2.0 * intersection + 1e-6) / (union + 1e-6)
        return 1.0 - dice_per_class[present].mean()

    def forward(
        self,
        output: ModelOutput,
        mask_target: torch.Tensor,
        hv_target: torch.Tensor,
        type_target: torch.Tensor | None = None,
    ) -> LossOutput:
        mask_loss = self.focal_tversky(output.mask_logits, mask_target) + self.dice(
            output.mask_logits, mask_target
        )
        hv_pred = output.hv_map if output.hv_map is not None else output.distance
        hv_f = hv_pred.float()
        hv_t = hv_target.float()
        foreground = mask_target >= 0.5
        background = ~foreground
        pixel_mse = F.mse_loss(hv_f, hv_t, reduction="none")
        hv_fg = (pixel_mse * foreground).sum() / (foreground.sum().clamp_min(1) * hv_f.shape[1])
        hv_bg = (hv_f.square() * background).sum() / (background.sum().clamp_min(1) * hv_f.shape[1])
        msge_loss = self.msge(hv_f, hv_t, mask_target)
        hv_total = self.hv_weight * (
            hv_fg + self.background_weight * hv_bg + self.msge_weight * msge_loss
        )

        type_loss = output.mask_logits.new_zeros((), dtype=torch.float32)
        if output.type_logits is not None and type_target is not None:
            type_loss = self._focal_ce(output.type_logits, type_target) + (
                self._foreground_multiclass_dice(output.type_logits, type_target)
            )

        auxiliary_loss = output.mask_logits.new_zeros((), dtype=torch.float32)
        if output.deep_supervision:
            np_aux = output.mask_logits.new_zeros((), dtype=torch.float32)
            for prediction in output.deep_supervision:
                target = F.interpolate(
                    mask_target.float(), size=prediction.shape[-2:], mode="area"
                )
                np_aux = np_aux + self.focal_tversky(prediction, target) + self.dice(
                    prediction, target
                )
            auxiliary_loss = auxiliary_loss + np_aux / len(output.deep_supervision)
        if output.type_deep_supervision and type_target is not None:
            nc_aux = output.mask_logits.new_zeros((), dtype=torch.float32)
            for prediction in output.type_deep_supervision:
                ds_target = F.interpolate(
                    type_target.unsqueeze(1).float(),
                    size=prediction.shape[-2:],
                    mode="nearest",
                ).squeeze(1).long()
                nc_aux = nc_aux + self._focal_ce(prediction, ds_target) + (
                    self._foreground_multiclass_dice(prediction, ds_target)
                )
            auxiliary_loss = auxiliary_loss + nc_aux / len(output.type_deep_supervision)

        total = (
            self.mask_weight * mask_loss
            + hv_total
            + self.type_weight * type_loss
            + self.auxiliary_weight * auxiliary_loss
        )
        return LossOutput(
            total=total,
            mask=mask_loss,
            distance=hv_total,
            distance_foreground=hv_fg,
            distance_background=hv_bg,
            deep_supervision=auxiliary_loss,
        )
