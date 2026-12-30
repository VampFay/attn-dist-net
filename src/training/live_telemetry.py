from __future__ import annotations

import json
import os
import tempfile
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.config import IMAGENET_MEAN, IMAGENET_STD, Config
from src.qupath import PANNUKE_CLASSES


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
            stream.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        Image.fromarray(rgb.astype(np.uint8)).save(tmp_path, format="PNG", optimize=True)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _unnormalize_image(image_chw: np.ndarray) -> np.ndarray:
    """Convert normalized (3, H, W) float tensor back to uint8 (H, W, 3) RGB."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    rgb = np.clip((image_chw.astype(np.float32) * std + mean) * 255.0, 0.0, 255.0)
    return np.asarray(np.transpose(rgb, (1, 2, 0)), dtype=np.uint8)


def _overlay_classes_and_contours(
    base_rgb: np.ndarray,
    instances: np.ndarray | None,
    type_map: np.ndarray | None,
    binary_mask: np.ndarray | None = None,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend PanNuke 5-class colors + crisp watershed instance outlines onto H&E."""
    canvas = base_rgb.astype(np.float32).copy()
    color_layer = np.zeros_like(canvas)
    fg = np.zeros(base_rgb.shape[:2], dtype=bool)

    if type_map is not None and np.any(type_map > 0):
        for class_id, info in PANNUKE_CLASSES.items():
            region = type_map == class_id
            if np.any(region):
                color_layer[region] = np.asarray(info["color"], dtype=np.float32)
                fg |= region
    elif binary_mask is not None and np.any(binary_mask):
        fg = binary_mask.astype(bool)
        color_layer[fg] = np.asarray([99, 102, 241], dtype=np.float32)

    if np.any(fg):
        canvas[fg] = (1.0 - alpha) * canvas[fg] + alpha * color_layer[fg]

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if instances is not None and np.any(instances > 0):
        inst = instances.astype(np.int32)
        boundary = np.zeros(inst.shape, dtype=bool)
        boundary[1:, :] |= inst[1:, :] != inst[:-1, :]
        boundary[:, 1:] |= inst[:, 1:] != inst[:, :-1]
        boundary &= inst > 0
        out[boundary] = np.asarray([255, 255, 255], dtype=np.uint8)
    return out


def _render_hv_field(hv_map: np.ndarray | None, mask_prob: np.ndarray) -> np.ndarray:
    """Visualize 2-channel HoVer (H, V) directional vectors as an RGB orientation map."""
    h, w = mask_prob.shape
    if hv_map is None or hv_map.shape[0] < 2:
        heat = np.clip(mask_prob * 255.0, 0, 255).astype(np.uint8)
        return cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)[:, :, ::-1]
    hx = np.clip(hv_map[0], -1.0, 1.0)
    hy = np.clip(hv_map[1], -1.0, 1.0)
    angle = (np.arctan2(hy, hx) + np.pi) / (2.0 * np.pi)
    mag = np.clip(np.hypot(hx, hy), 0.0, 1.0)
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = np.clip(angle * 179.0, 0, 179).astype(np.uint8)
    hsv[..., 1] = np.clip(mag * 255.0, 0, 255).astype(np.uint8)
    hsv[..., 2] = np.clip(np.maximum(mask_prob, mag * 0.6) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _add_panel_banner(panel: np.ndarray, title: str) -> np.ndarray:
    out = panel.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (8, 10, 16), thickness=-1)
    cv2.putText(
        out,
        title,
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (244, 246, 250),
        1,
        cv2.LINE_AA,
    )
    return out


def redis_channel_for_output(output_dir: Path) -> str:
    """Return deterministic Redis Pub/Sub channel name for a training output directory."""
    safe = output_dir.resolve().name.replace(" ", "_")
    return f"attndist:telemetry:{safe}"


class _OptionalRedisPublisher:
    """Non-blocking Redis Pub/Sub publisher with silent fallback when Redis is absent."""

    def __init__(self, output_dir: Path, redis_url: str | None = None) -> None:
        self.channel = redis_channel_for_output(output_dir)
        self.latest_key = f"{self.channel}:latest"
        self._client: Any | None = None
        url = redis_url if redis_url is not None else os.getenv("ATTNDIST_REDIS_URL")
        if url == "":
            return
        target_url = url or "redis://127.0.0.1:6379/0"
        try:
            import redis

            client = redis.Redis.from_url(
                target_url,
                socket_connect_timeout=0.05,
                socket_timeout=0.05,
                decode_responses=True,
            )
            client.ping()
            self._client = client
        except Exception:
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def publish(self, payload: dict[str, Any]) -> None:
        if self._client is None:
            return
        try:
            raw = json.dumps(payload, separators=(",", ":"))
            pipe = self._client.pipeline(transaction=False)
            pipe.set(self.latest_key, raw, ex=3600)
            pipe.publish(self.channel, raw)
            pipe.execute()
        except Exception:
            # Never interrupt training if Redis restarts or disconnects.
            pass


class LiveTelemetryWriter:
    """Ultra-low-latency Redis Pub/Sub + atomic JSON telemetry and visual snapshot writer."""

    def __init__(
        self,
        config: Config,
        *,
        max_step_history: int = 240,
        redis_url: str | None = None,
    ) -> None:
        self.config = config
        self.log_dir = config.log_dir
        self.status_path = self.log_dir / "live_status.json"
        self.snapshot_dir = self.log_dir / "snapshots"
        self.redis = _OptionalRedisPublisher(config.output_dir, redis_url=redis_url)
        self.started_monotonic = time.monotonic()
        self.started_at = datetime.now(UTC).isoformat()
        self.epoch_started_monotonic = self.started_monotonic
        self.recent_steps: deque[dict[str, float | int]] = deque(maxlen=max_step_history)
        self.snapshots: list[int] = []
        self.global_step = 0
        self.state: dict[str, Any] = {
            "status": "initializing",
            "transport": "redis" if self.redis.enabled else "file",
            "redis_channel": self.redis.channel if self.redis.enabled else None,
            "model_name": config.model_name,
            "encoder": config.encoder,
            "device": str(config.device),
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "grad_accum_steps": config.grad_accum_steps,
            "selection_metric": config.selection_metric,
            "current_epoch": 0,
            "step": 0,
            "total_steps": 0,
            "step_loss": None,
            "learning_rate": config.learning_rate,
            "encoder_frozen": config.encoder_freeze_epochs > 0,
            "thermal_state": "nominal",
            "started_at": self.started_at,
            "updated_at": self.started_at,
            "published_at_ms": int(time.time() * 1000),
            "elapsed_seconds": 0.0,
            "eta_seconds": None,
            "samples_per_sec": None,
            "best": {
                "iou": -1.0,
                "pq": -1.0,
                "mpq": -1.0,
                "combined": -1.0,
                "best_epoch": None,
            },
            "latest_validation": None,
            "snapshots": [],
            "recent_steps": [],
        }

    def _flush(self) -> None:
        now = time.monotonic()
        self.state["updated_at"] = datetime.now(UTC).isoformat()
        self.state["published_at_ms"] = int(time.time() * 1000)
        self.state["elapsed_seconds"] = round(now - self.started_monotonic, 2)
        self.state["snapshots"] = list(self.snapshots)
        self.state["recent_steps"] = list(self.recent_steps)
        if self.redis.enabled:
            self.redis.publish(self.state)
        _atomic_write_json(self.status_path, self.state)

    def start_epoch(self, epoch: int, total_steps: int, *, encoder_frozen: bool) -> None:
        self.epoch_started_monotonic = time.monotonic()
        self.state["status"] = "training"
        self.state["current_epoch"] = epoch + 1
        self.state["step"] = 0
        self.state["total_steps"] = total_steps
        self.state["encoder_frozen"] = encoder_frozen
        self._flush()

    def update_step(
        self,
        *,
        epoch: int,
        step: int,
        total_steps: int,
        loss: float,
        learning_rate: float,
        samples_seen: int,
    ) -> None:
        self.global_step += 1
        elapsed_epoch = max(time.monotonic() - self.epoch_started_monotonic, 1e-3)
        sps = samples_seen / elapsed_epoch
        self.state["status"] = "training"
        self.state["current_epoch"] = epoch + 1
        self.state["step"] = step
        self.state["total_steps"] = total_steps
        self.state["step_loss"] = round(float(loss), 5)
        self.state["learning_rate"] = float(learning_rate)
        self.state["samples_per_sec"] = round(float(sps), 2)
        self.recent_steps.append(
            {
                "global_step": self.global_step,
                "epoch": epoch + 1,
                "step": step,
                "loss": round(float(loss), 5),
                "lr": float(learning_rate),
            }
        )
        self._flush()

    def start_validation(self, epoch: int) -> None:
        self.state["status"] = "validating"
        self.state["current_epoch"] = epoch + 1
        self._flush()

    def update_epoch(
        self,
        *,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_dice: float,
        val_iou: float,
        val_pq: float | None,
        val_bpq: float | None,
        val_mpq: float | None,
        learning_rate: float,
        best_iou: float,
        best_pq: float,
        best_mpq: float,
        best_combined: float,
        improved: bool,
        thermal_label: str,
    ) -> None:
        completed_epochs = epoch + 1
        elapsed = time.monotonic() - self.started_monotonic
        avg_epoch_sec = elapsed / max(completed_epochs, 1)
        remaining_epochs = max(self.config.epochs - completed_epochs, 0)
        self.state["eta_seconds"] = round(avg_epoch_sec * remaining_epochs, 1)
        self.state["learning_rate"] = float(learning_rate)
        self.state["thermal_state"] = thermal_label
        self.state["latest_validation"] = {
            "epoch": completed_epochs,
            "train_loss": round(float(train_loss), 5),
            "val_loss": round(float(val_loss), 5),
            "val_dice": round(float(val_dice), 5),
            "val_iou": round(float(val_iou), 5),
            "val_pq": round(float(val_pq), 5) if val_pq is not None else None,
            "val_bpq": round(float(val_bpq), 5) if val_bpq is not None else None,
            "val_mpq": round(float(val_mpq), 5) if val_mpq is not None else None,
        }
        best = self.state["best"]
        best["iou"] = round(float(best_iou), 5)
        best["pq"] = round(float(best_pq), 5)
        best["mpq"] = round(float(best_mpq), 5)
        best["combined"] = round(float(best_combined), 5)
        if improved:
            best["best_epoch"] = completed_epochs
        self._flush()

    def save_visual_snapshot(
        self,
        *,
        epoch: int,
        image_chw: np.ndarray,
        gt_instances: np.ndarray | None,
        gt_type_map: np.ndarray | None,
        pred_mask_prob: np.ndarray,
        pred_instances: np.ndarray | None,
        pred_type_map: np.ndarray | None,
        pred_hv: np.ndarray | None,
    ) -> Path:
        """Render a 4-panel PNG showing live learning progress on a fixed val patch."""
        epoch_num = epoch + 1
        rgb = _unnormalize_image(image_chw)
        gt_panel = _overlay_classes_and_contours(
            rgb,
            gt_instances,
            gt_type_map,
            binary_mask=(gt_instances > 0) if gt_instances is not None else None,
        )
        pred_panel = _overlay_classes_and_contours(
            rgb,
            pred_instances,
            pred_type_map,
            binary_mask=pred_mask_prob >= self.config.threshold,
        )
        hv_panel = _render_hv_field(pred_hv, pred_mask_prob)

        pred_count = int(pred_instances.max()) if pred_instances is not None else 0
        gt_count = int(gt_instances.max()) if gt_instances is not None else 0
        panels = [
            _add_panel_banner(rgb, f"H&E Input (Ep {epoch_num})"),
            _add_panel_banner(gt_panel, f"Ground Truth ({gt_count} nuclei)"),
            _add_panel_banner(pred_panel, f"Predicted ({pred_count} nuclei)"),
            _add_panel_banner(hv_panel, "HV Gradient Field"),
        ]
        strip = np.concatenate(panels, axis=1)
        out_path = self.snapshot_dir / f"epoch_{epoch_num:03d}.png"
        _atomic_write_png(out_path, strip)
        if epoch_num not in self.snapshots:
            self.snapshots.append(epoch_num)
            self.snapshots.sort()
        return out_path

    def mark_finished(self, status: str = "completed") -> None:
        self.state["status"] = status
        if status == "completed":
            self.state["eta_seconds"] = 0.0
        self._flush()
