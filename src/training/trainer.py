from __future__ import annotations

import ast
import csv
import hashlib
import logging
import os
import random
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.apple_silicon import (
    configure_apple_silicon_runtime,
    empty_mps_cache,
    maybe_cooldown_for_thermals,
    prevent_idle_sleep,
    thermal_state_label,
)
from src.config import Config
from src.inference import (
    PostprocessConfig,
    assign_instance_types,
    postprocess_hover_instances,
    postprocess_instances,
)
from src.models.factory import is_hover_model_name
from src.training.data import DataLoaders, compute_type_class_weights, official_fold_split
from src.training.live_telemetry import LiveTelemetryWriter
from src.utils.losses import AttnDistComboLoss, HoVerLoss, HoVerLossV4, LossOutput
from src.utils.metrics import calculate_instance_metrics, multiclass_pq, pooled_tissue_pq

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochResult:
    loss: float
    mask_loss: float = 0.0
    distance_loss: float = 0.0
    distance_foreground_loss: float = 0.0
    distance_background_loss: float = 0.0
    deep_supervision_loss: float = 0.0
    dice: float = 0.0
    iou: float = 0.0
    pq: float | None = 0.0
    bpq: float | None = None
    mpq: float | None = None


class Trainer:
    def __init__(self, config: Config, model: nn.Module, loaders: DataLoaders) -> None:
        self.config = config
        configure_apple_silicon_runtime(config)
        self.model = model.to(config.device)
        if getattr(config, "channels_last", False):
            self.model = self.model.to(memory_format=torch.channels_last)
        self.loaders = loaders
        self.is_hover = is_hover_model_name(config.model_name)
        self.criterion: AttnDistComboLoss | HoVerLoss | HoVerLossV4
        if config.model_name == "hover-attn-v4":
            self.criterion = HoVerLossV4(
                mask_weight=config.mask_loss_weight,
                hv_weight=config.hv_loss_weight,
                msge_weight=config.msge_loss_weight,
                type_weight=config.type_loss_weight,
                auxiliary_weight=config.auxiliary_loss_weight,
                background_weight=config.distance_background_weight,
                class_weights=self._resolve_type_class_weights(config),
            )
        elif self.is_hover:
            self.criterion = HoVerLoss(
                mask_weight=config.mask_loss_weight,
                hv_weight=config.hv_loss_weight,
                msge_weight=config.msge_loss_weight,
                type_weight=config.type_loss_weight,
                auxiliary_weight=config.auxiliary_loss_weight,
                background_weight=config.distance_background_weight,
            )
        else:
            self.criterion = AttnDistComboLoss(
                mask_weight=config.mask_loss_weight,
                distance_weight=config.distance_loss_weight,
                auxiliary_weight=config.auxiliary_loss_weight,
                distance_activation=config.distance_activation,
                distance_background_weight=config.distance_background_weight,
            )
        self.optimizer = AdamW(
            self._parameter_groups(self.model, config), weight_decay=config.weight_decay
        )
        self.scheduler = self._build_scheduler(self.optimizer, config)
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.device.type == "cuda")
        self.writer = SummaryWriter(config.log_dir)
        self.telemetry = LiveTelemetryWriter(config)
        self.start_epoch = 0
        self.best_iou = -1.0
        self.best_pq = -1.0
        self.best_mpq = -1.0
        self.best_combined = -1.0
        self._last_pq: float | None = None
        self._last_bpq: float | None = None
        self._last_mpq: float | None = None
        self._encoder_frozen = False
        self.stale_epochs = 0
        self.ema_state: dict[str, torch.Tensor] | None = (
            {
                name: param.detach().clone()
                for name, param in self.model.named_parameters()
                if param.requires_grad
            }
            if config.ema_decay > 0.0
            else None
        )

    @staticmethod
    def _resolve_type_class_weights(config: Config) -> tuple[float, ...] | None:
        if not config.class_weighted_type_loss:
            return None
        type_path = config.data_dir / "instance_types.npy"
        folds_path = config.data_dir / "folds.npy"
        if not (type_path.is_file() and folds_path.is_file()):
            return None
        folds = np.load(folds_path, mmap_mode="r")
        train_ids, _, _ = official_fold_split(
            folds, config.train_fold, config.validation_fold, config.test_fold
        )
        weights = compute_type_class_weights(
            type_path, train_ids, num_classes=config.num_classes + 1
        )
        LOGGER.info("Using Fold-%d rare-class type weights: %s", config.train_fold, weights)
        return weights

    @staticmethod
    def _parameter_groups(model: nn.Module, config: Config) -> list[dict[str, Any]]:
        if config.decoder_lr_multiplier == 1.0 or not hasattr(model, "encoder"):
            params = [param for param in model.parameters() if param.requires_grad]
            return [{"params": params, "lr": config.learning_rate}]
        encoder_module = cast(nn.Module, model.encoder)
        encoder_ids = {id(param) for param in encoder_module.parameters()}
        encoder_params = [
            param
            for param in encoder_module.parameters()
            if param.requires_grad
        ]
        head_params = [
            param
            for param in model.parameters()
            if param.requires_grad and id(param) not in encoder_ids
        ]
        groups: list[dict[str, Any]] = []
        if encoder_params:
            groups.append({"params": encoder_params, "lr": config.learning_rate})
        if head_params:
            groups.append(
                {
                    "params": head_params,
                    "lr": config.learning_rate * config.decoder_lr_multiplier,
                }
            )
        return groups

    @staticmethod
    def _build_scheduler(optimizer: AdamW, config: Config) -> LRScheduler:
        if config.warmup_epochs > 0 and config.epochs > config.warmup_epochs:
            warmup = LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=config.warmup_epochs,
            )
            cosine = CosineAnnealingLR(
                optimizer, T_max=max(1, config.epochs - config.warmup_epochs)
            )
            return SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[config.warmup_epochs]
            )
        return CosineAnnealingLR(optimizer, T_max=config.epochs)

    def _set_encoder_frozen(self, frozen: bool) -> None:
        if not hasattr(self.model, "encoder"):
            return
        if self._encoder_frozen == frozen:
            return
        encoder_module = cast(nn.Module, self.model.encoder)
        for param in encoder_module.parameters():
            param.requires_grad_(not frozen)
        self._encoder_frozen = frozen
        LOGGER.info("Encoder weights %s", "frozen" if frozen else "unfrozen")

    def _update_ema(self) -> None:
        if self.ema_state is None:
            return
        decay = self.config.ema_decay
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.ema_state:
                    self.ema_state[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    @contextmanager
    def _using_ema_weights(self) -> Iterator[None]:
        ema = getattr(self, "ema_state", None)
        if not ema:
            yield
            return
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in ema:
                    backup[name] = param.detach().clone()
                    param.copy_(ema[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def _export_state_dict(self) -> dict[str, torch.Tensor]:
        state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        ema = getattr(self, "ema_state", None)
        if ema:
            for name, tensor in ema.items():
                if name in state:
                    state[name] = tensor.detach().clone()
        return state

    def _autocast(self) -> AbstractContextManager[Any]:
        if self.config.device.type == "cuda":
            return torch.amp.autocast("cuda")
        if self.config.device.type == "mps" and getattr(self.config, "amp", False):
            # M-series supports native bfloat16 with FP32 exponent range (no GradScaler needed).
            return torch.amp.autocast("mps", dtype=torch.bfloat16)
        return nullcontext()

    def _batch_targets(self, batch: dict[str, torch.Tensor]) -> tuple[Any, ...]:
        device = self.config.device
        images = batch["image"].to(device)
        if getattr(self.config, "channels_last", False) and images.ndim == 4:
            images = images.to(memory_format=torch.channels_last)
        if getattr(self, "is_hover", False):
            type_target = batch["type_map"].to(device) if "type_map" in batch else None
            return (
                images,
                batch["mask"].to(device),
                batch["hv"].to(device),
                type_target,
            )
        return (
            images,
            batch["mask"].to(device),
            batch["dist"].to(device),
        )

    @staticmethod
    def _accumulate_loss(totals: dict[str, list[float]], output: LossOutput) -> None:
        components = {
            "loss": output.total,
            "mask_loss": output.mask,
            "distance_loss": output.distance,
            "distance_foreground_loss": output.distance_foreground,
            "distance_background_loss": output.distance_background,
            "deep_supervision_loss": output.deep_supervision,
        }
        for name, value in components.items():
            totals[name].append(float(value.detach()))

    @staticmethod
    def _accumulate_loss_tensors(
        totals: dict[str, torch.Tensor] | None, output: LossOutput
    ) -> dict[str, torch.Tensor]:
        components = {
            "loss": output.total.detach().float(),
            "mask_loss": output.mask.detach().float(),
            "distance_loss": output.distance.detach().float(),
            "distance_foreground_loss": output.distance_foreground.detach().float(),
            "distance_background_loss": output.distance_background.detach().float(),
            "deep_supervision_loss": output.deep_supervision.detach().float(),
        }
        if totals is None:
            return dict(components)
        for name, value in components.items():
            totals[name] = totals[name] + value
        return totals

    @staticmethod
    def _finalize_tensor_epoch(
        totals: dict[str, torch.Tensor] | None,
        count: int,
        *,
        dice: float = 0.0,
        iou: float = 0.0,
        pq: float | None = 0.0,
        bpq: float | None = None,
        mpq: float | None = None,
    ) -> EpochResult:
        if totals is None or count < 1:
            return EpochResult(
                loss=float("nan"),
                dice=dice,
                iou=iou,
                pq=pq,
                bpq=bpq,
                mpq=mpq,
            )
        stacked = torch.stack(list(totals.values())).cpu() / float(count)
        means = {
            name: float(value)
            for name, value in zip(totals.keys(), stacked.tolist(), strict=True)
        }
        return EpochResult(
            loss=means["loss"],
            mask_loss=means["mask_loss"],
            distance_loss=means["distance_loss"],
            distance_foreground_loss=means["distance_foreground_loss"],
            distance_background_loss=means["distance_background_loss"],
            deep_supervision_loss=means["deep_supervision_loss"],
            dice=dice,
            iou=iou,
            pq=pq,
            bpq=bpq,
            mpq=mpq,
        )

    @staticmethod
    def _batch_binary_dice_iou(
        truth_masks: torch.Tensor, mask_logits: torch.Tensor, threshold: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        true_b = truth_masks[:, 0] >= 0.5
        pred_b = torch.sigmoid(mask_logits[:, 0].float()) >= threshold
        inter = (true_b & pred_b).sum(dim=(1, 2)).float()
        t_sum = true_b.sum(dim=(1, 2)).float()
        p_sum = pred_b.sum(dim=(1, 2)).float()
        union = t_sum + p_sum - inter
        both_empty = (t_sum == 0) & (p_sum == 0)
        dice = torch.where(
            both_empty, torch.ones_like(inter), (2.0 * inter) / (t_sum + p_sum).clamp_min(1.0)
        )
        iou = torch.where(both_empty, torch.ones_like(inter), inter / union.clamp_min(1.0))
        return dice, iou

    @staticmethod
    def _epoch_result(totals: dict[str, list[float]], **metrics: float) -> EpochResult:
        return EpochResult(
            loss=float(np.mean(totals["loss"])),
            mask_loss=float(np.mean(totals["mask_loss"])),
            distance_loss=float(np.mean(totals["distance_loss"])),
            distance_foreground_loss=float(np.mean(totals["distance_foreground_loss"])),
            distance_background_loss=float(np.mean(totals["distance_background_loss"])),
            deep_supervision_loss=float(np.mean(totals["deep_supervision_loss"])),
            dice=metrics.get("dice", 0.0),
            iou=metrics.get("iou", 0.0),
            pq=metrics.get("pq", 0.0),
        )

    @staticmethod
    def _loss_totals() -> dict[str, list[float]]:
        return {
            "loss": [],
            "mask_loss": [],
            "distance_loss": [],
            "distance_foreground_loss": [],
            "distance_background_loss": [],
            "deep_supervision_loss": [],
        }

    def train_epoch(self, epoch: int) -> EpochResult:
        freeze_epochs = max(0, int(getattr(self.config, "encoder_freeze_epochs", 0)))
        if freeze_epochs > 0:
            self._set_encoder_frozen(epoch < freeze_epochs)
        self.model.train()
        totals: dict[str, torch.Tensor] | None = None
        accum_steps = max(1, int(getattr(self.config, "grad_accum_steps", 1)))
        log_every = max(1, int(getattr(self.config, "log_every_n_steps", 20)))
        total_batches = len(self.loaders.train)
        window_start = 0
        opt_step = 0
        samples_seen = 0
        telemetry = getattr(self, "telemetry", None)
        if telemetry is not None:
            telemetry.start_epoch(
                epoch,
                total_batches,
                encoder_frozen=bool(getattr(self, "_encoder_frozen", False)),
            )
        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(self.loaders.train, desc=f"Epoch {epoch + 1}/{self.config.epochs} train")
        for step_idx, batch in enumerate(progress):
            targets = self._batch_targets(batch)
            images = targets[0]
            samples_seen += int(images.shape[0])
            window_size = max(1, min(accum_steps, total_batches - window_start))
            with self._autocast():
                if isinstance(self.criterion, (HoVerLoss, HoVerLossV4)):
                    loss_output = self.criterion(
                        self.model(images), targets[1], targets[2], targets[3]
                    )
                else:
                    loss_output = self.criterion(self.model(images), targets[1], targets[2])
                loss = loss_output.total
                scaled_loss = loss / float(window_size) if window_size > 1 else loss
            self.scaler.scale(scaled_loss).backward()
            totals = self._accumulate_loss_tensors(totals, loss_output)

            is_last_batch = (step_idx + 1) == total_batches
            is_step_boundary = ((step_idx + 1 - window_start) >= accum_steps) or is_last_batch
            if is_step_boundary:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self._update_ema()
                self.optimizer.zero_grad(set_to_none=True)
                window_start = step_idx + 1
                opt_step += 1
                # Avoid per-step Metal host-sync stalls by synchronizing every log_every steps.
                if (opt_step % log_every == 0) or is_last_batch:
                    step_loss = float(totals["loss"].detach())
                    if not np.isfinite(step_loss):
                        raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}")
                    batch_loss = float(loss.detach())
                    progress.set_postfix(loss=f"{batch_loss:.4f}")
                    if telemetry is not None:
                        telemetry.update_step(
                            epoch=epoch,
                            step=step_idx + 1,
                            total_steps=total_batches,
                            loss=batch_loss,
                            learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                            samples_seen=samples_seen,
                        )
        empty_mps_cache(self.config.device)
        return self._finalize_tensor_epoch(totals, total_batches)

    @torch.inference_mode()
    def validate(self, epoch: int | None = None) -> EpochResult:
        with self._using_ema_weights():
            return self._validate_active_weights(epoch=epoch)

    def _should_compute_pq(self, epoch: int | None) -> bool:
        metric = getattr(self.config, "selection_metric", "iou")
        if metric not in {"pq", "mpq", "combined"}:
            return False
        if epoch is None:
            return True
        is_final = (epoch + 1) >= self.config.epochs
        if is_final:
            return True
        start_epoch = max(0, int(getattr(self.config, "val_pq_start_epoch", 0)))
        if epoch < start_epoch:
            return False
        pq_every = max(1, int(getattr(self.config, "val_pq_every", 1)))
        return (epoch - start_epoch) % pq_every == 0

    def _validate_active_weights(self, epoch: int | None = None) -> EpochResult:
        self.model.eval()
        totals: dict[str, torch.Tensor] | None = None
        dice_sum: torch.Tensor | None = None
        iou_sum: torch.Tensor | None = None
        sample_count = 0
        batch_count = 0
        pq_scores: list[float] = []
        truth_maps: list[np.ndarray] = []
        pred_maps: list[np.ndarray] = []
        truth_type_maps: list[np.ndarray] = []
        pred_type_maps: list[np.ndarray] = []
        tissue_labels: list[int] = []
        compute_pq = self._should_compute_pq(epoch)
        telemetry = getattr(self, "telemetry", None)
        if telemetry is not None and epoch is not None:
            telemetry.start_validation(epoch)
        snapshot_saved = False
        for batch in tqdm(self.loaders.validation, desc="validation"):
            batch_count += 1
            targets = self._batch_targets(batch)
            images, masks = targets[0], targets[1]
            with self._autocast():
                output = self.model(images)
                if isinstance(self.criterion, (HoVerLoss, HoVerLossV4)):
                    loss_output = self.criterion(output, masks, targets[2], targets[3])
                else:
                    loss_output = self.criterion(output, masks, targets[2])
            totals = self._accumulate_loss_tensors(totals, loss_output)
            batch_dice, batch_iou = self._batch_binary_dice_iou(
                masks, output.mask_logits, self.config.threshold
            )
            dice_sum = batch_dice.sum() if dice_sum is None else dice_sum + batch_dice.sum()
            iou_sum = batch_iou.sum() if iou_sum is None else iou_sum + batch_iou.sum()
            sample_count += int(masks.shape[0])
            if telemetry is not None and epoch is not None and not snapshot_saved:
                snapshot_saved = True
                snap_img = batch["image"][0].detach().cpu().numpy()
                snap_prob = torch.sigmoid(output.mask_logits[0, 0].float()).cpu().numpy()
                snap_gt_inst = (
                    batch["instances"][0].detach().cpu().numpy()
                    if "instances" in batch
                    else (batch["mask"][0, 0].detach().cpu().numpy() >= 0.5).astype(np.int32)
                )
                snap_gt_type = (
                    batch["type_map"][0].detach().cpu().numpy()
                    if "type_map" in batch
                    else None
                )
                snap_hv = (
                    output.hv_map[0].float().cpu().numpy()
                    if output.hv_map is not None
                    else None
                )
                if snap_hv is not None:
                    snap_pred_inst = postprocess_hover_instances(
                        snap_prob,
                        snap_hv,
                        self.config.threshold,
                        self.config.peak_threshold,
                        self.config.min_instance_area,
                        self.config.distance_smoothing_sigma,
                        self.config.peak_window_size,
                    )
                else:
                    snap_dist = (
                        torch.sigmoid(output.distance[0, 0].float())
                        if self.config.distance_activation == "sigmoid"
                        else output.distance[0, 0].float()
                    ).cpu().numpy()
                    snap_pred_inst = postprocess_instances(
                        snap_prob,
                        np.clip(snap_dist, 0.0, 1.0),
                        self.config.threshold,
                        self.config.peak_threshold,
                        self.config.min_instance_area,
                        self.config.distance_smoothing_sigma,
                        self.config.peak_window_size,
                    )
                snap_pred_type = (
                    assign_instance_types(
                        snap_pred_inst,
                        torch.softmax(output.type_logits[0].float(), dim=0).cpu().numpy(),
                    )
                    if output.type_logits is not None
                    else None
                )
                telemetry.save_visual_snapshot(
                    epoch=epoch,
                    image_chw=snap_img,
                    gt_instances=snap_gt_inst,
                    gt_type_map=snap_gt_type,
                    pred_mask_prob=snap_prob,
                    pred_instances=snap_pred_inst,
                    pred_type_map=snap_pred_type,
                    pred_hv=snap_hv,
                )

            if compute_pq and "instances" in batch:
                mask_probs = torch.sigmoid(output.mask_logits.float()).cpu().numpy()
                truth_instances = batch["instances"].cpu().numpy()
                batch_tissues = (
                    batch["tissue"].cpu().numpy()
                    if "tissue" in batch
                    else np.zeros(len(truth_instances), dtype=np.int64)
                )
                if output.hv_map is not None:
                    hv_maps = output.hv_map.float().cpu().numpy()
                    type_probs_batch = (
                        torch.softmax(output.type_logits.float(), dim=1).cpu().numpy()
                        if output.type_logits is not None and "type_map" in batch
                        else None
                    )
                    truth_types_batch = (
                        batch["type_map"].cpu().numpy()
                        if type_probs_batch is not None
                        else None
                    )
                    for idx, truth_inst in enumerate(truth_instances):
                        pred_inst = postprocess_hover_instances(
                            mask_probs[idx, 0],
                            hv_maps[idx],
                            self.config.threshold,
                            self.config.peak_threshold,
                            self.config.min_instance_area,
                            self.config.distance_smoothing_sigma,
                            self.config.peak_window_size,
                        )
                        pq_scores.append(calculate_instance_metrics(truth_inst, pred_inst).pq)
                        truth_maps.append(truth_inst)
                        pred_maps.append(pred_inst)
                        tissue_labels.append(int(batch_tissues[idx]))
                        if type_probs_batch is not None and truth_types_batch is not None:
                            pred_type = assign_instance_types(pred_inst, type_probs_batch[idx])
                            truth_type_maps.append(truth_types_batch[idx])
                            pred_type_maps.append(pred_type)
                else:
                    dist_tensor = (
                        torch.sigmoid(output.distance.float())
                        if self.config.distance_activation == "sigmoid"
                        else output.distance.float()
                    )
                    dist_maps = dist_tensor.cpu().numpy()
                    for idx, truth_inst in enumerate(truth_instances):
                        pred_inst = postprocess_instances(
                            mask_probs[idx, 0],
                            np.clip(dist_maps[idx, 0], 0.0, 1.0),
                            self.config.threshold,
                            self.config.peak_threshold,
                            self.config.min_instance_area,
                            self.config.distance_smoothing_sigma,
                            self.config.peak_window_size,
                        )
                        pq_scores.append(calculate_instance_metrics(truth_inst, pred_inst).pq)
                        truth_maps.append(truth_inst)
                        pred_maps.append(pred_inst)
                        tissue_labels.append(int(batch_tissues[idx]))
        mean_dice = float(dice_sum.item()) / max(sample_count, 1) if dice_sum is not None else 0.0
        mean_iou = float(iou_sum.item()) / max(sample_count, 1) if iou_sum is not None else 0.0
        empty_mps_cache(self.config.device)
        pq_value: float | None = (
            (float(np.mean(pq_scores)) if pq_scores else 0.0) if compute_pq else None
        )
        bpq_value: float | None = None
        mpq_value: float | None = None
        if compute_pq and truth_maps:
            pooled = pooled_tissue_pq(truth_maps, pred_maps, tissue_labels)
            bpq_value = float(cast(float, pooled["bPQ"]))
            if truth_type_maps and pred_type_maps:
                class_ids = tuple(range(1, self.config.num_classes + 1))
                mc = multiclass_pq(
                    truth_maps,
                    truth_type_maps,
                    pred_maps,
                    pred_type_maps,
                    tissue_labels,
                    class_ids=class_ids,
                )
                mpq_value = float(cast(float, mc["mPQ"]))
        return self._finalize_tensor_epoch(
            totals,
            batch_count,
            dice=mean_dice,
            iou=mean_iou,
            pq=pq_value,
            bpq=bpq_value,
            mpq=mpq_value,
        )

    def checkpoint_state(self, epoch: int) -> dict[str, Any]:
        numpy_rng_state = cast(
            tuple[str, np.ndarray[Any, np.dtype[np.uint32]], int, int, float],
            np.random.get_state(legacy=True),
        )
        loaders = getattr(self, "loaders", None)
        generator = getattr(loaders, "generator", None) if loaders is not None else None
        state: dict[str, Any] = {
            "format_version": 3,
            "artifact_type": "attn-dist-training",
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_iou": self.best_iou,
            "best_pq": getattr(self, "best_pq", -1.0),
            "best_mpq": getattr(self, "best_mpq", -1.0),
            "best_combined": getattr(self, "best_combined", -1.0),
            "stale_epochs": self.stale_epochs,
            "config": self.config.as_serializable_dict(),
            "torch_rng_state": torch.get_rng_state(),
            # Keep the resume artifact compatible with torch.load(weights_only=True).
            # NumPy's native RNG tuple contains an ndarray that requires unsafe pickle
            # globals; a tensor plus primitives preserves the state without them.
            "numpy_rng_state": {
                "bit_generator": str(numpy_rng_state[0]),
                "state": torch.from_numpy(numpy_rng_state[1].copy()),
                "position": int(numpy_rng_state[2]),
                "has_gauss": int(numpy_rng_state[3]),
                "cached_gaussian": float(numpy_rng_state[4]),
            },
            "python_rng_state": repr(random.getstate()),
        }
        ema = getattr(self, "ema_state", None)
        if ema is not None:
            state["ema_state_dict"] = {k: v.detach().cpu() for k, v in ema.items()}
        if generator is not None:
            state["dataloader_generator_state"] = generator.get_state()
        return state

    @staticmethod
    def _save_state(path: Path, state: dict[str, Any]) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory_descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def save_training_checkpoint(self, path: Path, epoch: int) -> None:
        self._save_state(path, self.checkpoint_state(epoch))

    def save_inference_checkpoint(
        self, path: Path, epoch: int, validation: EpochResult
    ) -> None:
        manifest_path = self.config.data_dir / "manifest.json"
        manifest_sha256 = (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.is_file()
            else None
        )
        self._save_state(
            path,
            {
                "format_version": 2,
                "artifact_type": "attn-dist-inference",
                "epoch": epoch,
                "model_state_dict": self._export_state_dict(),
                "config": self.config.as_serializable_dict(),
                "model_contract": {
                    "distance_activation": self.config.distance_activation,
                    "model_name": self.config.model_name,
                },
                "validation": {
                    "loss": validation.loss,
                    "dice": validation.dice,
                    "iou": validation.iou,
                    "pq": validation.pq,
                    "bpq": validation.bpq,
                    "mpq": validation.mpq,
                },
                "postprocessing": PostprocessConfig(
                    mask_threshold=self.config.threshold,
                    peak_threshold=self.config.peak_threshold,
                    min_size=self.config.min_instance_area,
                    gaussian_sigma=self.config.distance_smoothing_sigma,
                    peak_window_size=self.config.peak_window_size,
                ).as_dict(),
                "dataset": {
                    "manifest_sha256": manifest_sha256,
                    "train_fold": self.config.train_fold,
                    "validation_fold": self.config.validation_fold,
                    "test_fold": self.config.test_fold,
                },
            },
        )

    def resume(self, path: Path) -> None:
        # RNG state is always a CPU ByteTensor. Loading the complete training
        # state onto MPS makes torch.set_rng_state reject that tensor.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 3:
            raise ValueError(f"Unsupported checkpoint format: {checkpoint.get('format_version')}")
        if checkpoint.get("artifact_type") != "attn-dist-training":
            raise ValueError("Resume requires a training checkpoint, not an inference artifact")
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_iou = float(checkpoint["best_iou"])
        self.best_pq = float(checkpoint.get("best_pq", -1.0))
        self.best_mpq = float(checkpoint.get("best_mpq", -1.0))
        self.best_combined = float(checkpoint.get("best_combined", -1.0))
        self.stale_epochs = int(checkpoint.get("stale_epochs", 0))
        ema_state = checkpoint.get("ema_state_dict")
        ema_target = getattr(self, "ema_state", None)
        if isinstance(ema_state, dict) and ema_target is not None:
            for name, tensor in ema_state.items():
                if name in ema_target:
                    ema_target[name] = tensor.to(self.config.device)
        loader_gen = getattr(getattr(self, "loaders", None), "generator", None)
        gen_state = checkpoint.get("dataloader_generator_state")
        if loader_gen is not None and isinstance(gen_state, torch.Tensor):
            loader_gen.set_state(gen_state)
        torch.set_rng_state(checkpoint["torch_rng_state"])
        numpy_rng_state = checkpoint.get("numpy_rng_state")
        if not isinstance(numpy_rng_state, dict):
            raise ValueError("Training checkpoint has an invalid NumPy RNG state")
        state_tensor = numpy_rng_state.get("state")
        if not isinstance(state_tensor, torch.Tensor):
            raise ValueError("Training checkpoint has an invalid NumPy RNG tensor")
        try:
            restored_numpy_state = (
                str(numpy_rng_state["bit_generator"]),
                state_tensor.detach().cpu().numpy().astype(np.uint32, copy=False),
                int(numpy_rng_state["position"]),
                int(numpy_rng_state["has_gauss"]),
                float(numpy_rng_state["cached_gaussian"]),
            )
            np.random.set_state(restored_numpy_state)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Training checkpoint has an invalid NumPy RNG state") from error
        python_rng_state = checkpoint.get("python_rng_state")
        if isinstance(python_rng_state, str):
            try:
                random.setstate(ast.literal_eval(python_rng_state))
            except (SyntaxError, ValueError, TypeError) as error:
                raise ValueError("Training checkpoint has an invalid Python RNG state") from error

    def _record(self, epoch: int, train: EpochResult, validation: EpochResult) -> None:
        epoch_num = epoch + 1
        if validation.pq is not None:
            self._last_pq = validation.pq
            csv_pq: float = validation.pq
        else:
            last_pq = getattr(self, "_last_pq", None)
            csv_pq = float(last_pq) if last_pq is not None else 0.0
        if validation.bpq is not None:
            self._last_bpq = validation.bpq
            csv_bpq: float = validation.bpq
        else:
            last_bpq = getattr(self, "_last_bpq", None)
            csv_bpq = float(last_bpq) if last_bpq is not None else 0.0
        if validation.mpq is not None:
            self._last_mpq = validation.mpq
            csv_mpq: float = validation.mpq
        else:
            last_mpq = getattr(self, "_last_mpq", None)
            csv_mpq = float(last_mpq) if last_mpq is not None else 0.0
        values: dict[str, int | float] = {
            "epoch": epoch_num,
            "train_loss": train.loss,
            "train_mask_loss": train.mask_loss,
            "train_distance_loss": train.distance_loss,
            "train_distance_foreground_loss": train.distance_foreground_loss,
            "train_distance_background_loss": train.distance_background_loss,
            "train_deep_supervision_loss": train.deep_supervision_loss,
            "validation_loss": validation.loss,
            "validation_mask_loss": validation.mask_loss,
            "validation_distance_loss": validation.distance_loss,
            "validation_distance_foreground_loss": validation.distance_foreground_loss,
            "validation_distance_background_loss": validation.distance_background_loss,
            "validation_deep_supervision_loss": validation.deep_supervision_loss,
            "validation_dice": validation.dice,
            "validation_iou": validation.iou,
            "validation_pq": csv_pq,
            "validation_bpq": csv_bpq,
            "validation_mpq": csv_mpq,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
        csv_path = self.config.log_dir / "metrics.csv"
        fieldnames = list(values.keys())
        if not csv_path.exists():
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(values)
        else:
            with csv_path.open("r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                existing_fields = list(reader.fieldnames or [])
                existing = list(reader)
            kept = [
                row for row in existing if row.get("epoch", "").strip() != str(epoch_num)
            ]
            if len(kept) != len(existing) or existing_fields != fieldnames:
                temporary = csv_path.with_suffix(".csv.tmp")
                with temporary.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fieldnames)
                    writer.writeheader()
                    for row in kept:
                        writer.writerow({key: row.get(key, "") for key in fieldnames})
                    writer.writerow(values)
                os.replace(temporary, csv_path)
            else:
                with csv_path.open("a", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fieldnames)
                    writer.writerow(values)
        for name, value in values.items():
            if name == "epoch":
                continue
            if name == "validation_pq" and validation.pq is None:
                continue
            if name == "validation_bpq" and validation.bpq is None:
                continue
            if name == "validation_mpq" and validation.mpq is None:
                continue
            self.writer.add_scalar(name, value, epoch)

    def fit(self) -> None:
        prevent_sleep = bool(getattr(self.config, "prevent_sleep", True))
        thermal_guard = bool(getattr(self.config, "thermal_guard", True))
        selection_metric = getattr(self.config, "selection_metric", "iou")
        try:
            with prevent_idle_sleep(prevent_sleep, self.config.device):
                for epoch in range(self.start_epoch, self.config.epochs):
                    train_result = self.train_epoch(epoch)
                    validation_result = self.validate(epoch=epoch)
                    self.scheduler.step()
                    pq_evaluated = (selection_metric == "iou") or self._should_compute_pq(epoch)
                    improved = False
                    mpq_improved = False
                    best_name = "best_iou.pt"

                    if selection_metric == "pq":
                        best_name = "best_pq.pt"
                        if (
                            pq_evaluated
                            and validation_result.pq is not None
                            and validation_result.pq > self.best_pq
                        ):
                            improved = True
                            self.best_pq = validation_result.pq
                            self.best_iou = max(self.best_iou, validation_result.iou)
                            self.stale_epochs = 0
                        elif self.best_pq >= 0.0:
                            self.stale_epochs += 1
                    elif selection_metric == "mpq":
                        best_name = "best_mpq.pt"
                        score = (
                            validation_result.mpq
                            if validation_result.mpq is not None
                            else validation_result.pq
                        )
                        if pq_evaluated and score is not None and score > self.best_mpq:
                            improved = True
                            self.best_mpq = score
                            self.best_iou = max(self.best_iou, validation_result.iou)
                            self.stale_epochs = 0
                        elif self.best_mpq >= 0.0:
                            self.stale_epochs += 1
                    elif selection_metric == "combined":
                        best_name = "best_pq.pt"
                        bpq_part = (
                            validation_result.bpq
                            if validation_result.bpq is not None
                            else validation_result.pq
                        )
                        mpq_part = (
                            validation_result.mpq
                            if validation_result.mpq is not None
                            else bpq_part
                        )
                        combined = (
                            0.5 * bpq_part + 0.5 * mpq_part
                            if bpq_part is not None and mpq_part is not None
                            else None
                        )
                        if pq_evaluated and combined is not None and combined > self.best_combined:
                            improved = True
                            self.best_combined = combined
                            if validation_result.pq is not None:
                                self.best_pq = max(self.best_pq, validation_result.pq)
                            self.best_iou = max(self.best_iou, validation_result.iou)
                            self.stale_epochs = 0
                        elif self.best_combined >= 0.0:
                            self.stale_epochs += 1
                    else:
                        best_name = "best_iou.pt"
                        improved = validation_result.iou > self.best_iou
                        if improved:
                            self.best_iou = validation_result.iou
                            self.stale_epochs = 0
                        else:
                            self.stale_epochs += 1

                    if (
                        selection_metric != "mpq"
                        and validation_result.mpq is not None
                        and validation_result.mpq > self.best_mpq
                    ):
                        self.best_mpq = validation_result.mpq
                        mpq_improved = True

                    self._record(epoch, train_result, validation_result)
                    self.save_training_checkpoint(
                        self.config.checkpoint_dir / "last_model.pt", epoch
                    )
                    if improved:
                        self.save_inference_checkpoint(
                            self.config.checkpoint_dir / best_name, epoch, validation_result
                        )
                    if mpq_improved:
                        self.save_inference_checkpoint(
                            self.config.checkpoint_dir / "best_mpq.pt", epoch, validation_result
                        )
                    thermal_state = maybe_cooldown_for_thermals(self.config.device, thermal_guard)
                    thermal_name = (
                        thermal_state_label(thermal_state) if thermal_state >= 0 else "nominal"
                    )
                    thermal_suffix = (
                        f" thermal={thermal_name}" if thermal_state >= 0 else ""
                    )
                    telemetry = getattr(self, "telemetry", None)
                    if telemetry is not None:
                        telemetry.update_epoch(
                            epoch=epoch,
                            train_loss=train_result.loss,
                            val_loss=validation_result.loss,
                            val_dice=validation_result.dice,
                            val_iou=validation_result.iou,
                            val_pq=validation_result.pq,
                            val_bpq=validation_result.bpq,
                            val_mpq=validation_result.mpq,
                            learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                            best_iou=self.best_iou,
                            best_pq=self.best_pq,
                            best_mpq=self.best_mpq,
                            best_combined=self.best_combined,
                            improved=improved,
                            thermal_label=thermal_name,
                        )
                    pq_text = (
                        f"{validation_result.pq:.4f}"
                        if validation_result.pq is not None
                        else "skipped"
                    )
                    mpq_suffix = (
                        f" val_bpq={validation_result.bpq:.4f} val_mpq={validation_result.mpq:.4f}"
                        if validation_result.mpq is not None and validation_result.bpq is not None
                        else ""
                    )
                    LOGGER.info(
                        "epoch=%d train_loss=%.4f val_loss=%.4f val_dice=%.4f val_iou=%.4f "
                        "val_pq=%s%s%s",
                        epoch + 1,
                        train_result.loss,
                        validation_result.loss,
                        validation_result.dice,
                        validation_result.iou,
                        pq_text,
                        mpq_suffix,
                        thermal_suffix,
                    )
                    if (
                        self.config.early_stopping_patience > 0
                        and pq_evaluated
                        and self.stale_epochs >= self.config.early_stopping_patience
                    ):
                        LOGGER.info("Early stopping after %d stale epochs", self.stale_epochs)
                        break
        finally:
            telemetry = getattr(self, "telemetry", None)
            if telemetry is not None:
                telemetry.mark_finished("completed")
            self.writer.close()
