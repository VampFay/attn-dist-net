from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch import nn

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.inference.postprocessing import (
    PostprocessConfig,
    assign_instance_types,
    postprocess_hover_instances,
    postprocess_instances,
)
from src.models.attn_dist_unet import SOTAAttnHoVerUNet
from src.models.factory import build_model


class AttnDistInference:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str,
        tile_size: int = 256,
        overlap: int = 64,
        postprocess: PostprocessConfig | None = None,
        distance_activation: Literal["identity", "sigmoid"] = "identity",
        tile_batch_size: int = 8,
    ) -> None:
        if overlap < 0 or overlap >= tile_size:
            raise ValueError("Overlap must be non-negative and smaller than tile size")
        if tile_batch_size < 1:
            raise ValueError("Tile batch size must be positive")
        if distance_activation not in {"identity", "sigmoid"}:
            raise ValueError(f"Unsupported distance activation: {distance_activation}")
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.tile_size = tile_size
        self.overlap = overlap
        self.tile_batch_size = tile_batch_size
        self.postprocess = postprocess or PostprocessConfig()
        self.distance_activation = distance_activation
        self.is_hover_model = isinstance(model, SOTAAttnHoVerUNet)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: torch.device | str = "cpu",
        encoder_name: str = "efficientnet-b0",
        **kwargs: int,
    ) -> AttnDistInference:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        return cls._from_checkpoint_payload(checkpoint, device, encoder_name, **kwargs)

    @classmethod
    def from_checkpoint_bytes(
        cls,
        content: bytes,
        device: torch.device | str = "cpu",
        encoder_name: str = "efficientnet-b0",
        **kwargs: int,
    ) -> AttnDistInference:
        checkpoint = torch.load(io.BytesIO(content), map_location=device, weights_only=True)
        return cls._from_checkpoint_payload(checkpoint, device, encoder_name, **kwargs)

    @classmethod
    def _from_checkpoint_payload(
        cls,
        checkpoint: dict[str, Any],
        device: torch.device | str,
        encoder_name: str,
        **kwargs: int,
    ) -> AttnDistInference:
        if checkpoint.get("format_version") != 2:
            raise ValueError("Checkpoint does not use the supported inference format version 2")
        if checkpoint.get("artifact_type") != "attn-dist-inference":
            raise ValueError("Checkpoint is not a deployable Attn-Dist-Net inference artifact")
        saved_config = checkpoint["config"]
        model_contract = checkpoint.get("model_contract", {})
        model_name = str(saved_config.get("model_name", "attn-dist"))
        encoder_name = str(saved_config.get("encoder", encoder_name))
        num_classes = int(saved_config.get("num_classes", 5))
        saved_postprocess = checkpoint.get("postprocessing", {})
        postprocess = PostprocessConfig(
            mask_threshold=float(
                saved_postprocess.get("mask_threshold", saved_config.get("threshold", 0.5))
            ),
            peak_threshold=float(
                saved_postprocess.get(
                    "peak_threshold", saved_config.get("peak_threshold", 0.35)
                )
            ),
            min_size=int(
                saved_postprocess.get(
                    "min_size", saved_config.get("min_instance_area", 10)
                )
            ),
            gaussian_sigma=float(
                saved_postprocess.get(
                    "gaussian_sigma", saved_config.get("distance_smoothing_sigma", 1.0)
                )
            ),
            peak_window_size=int(
                saved_postprocess.get(
                    "peak_window_size", saved_config.get("peak_window_size", 7)
                )
            ),
        )
        model = (
            build_model(model_name, encoder_name, encoder_weights=None, num_classes=num_classes)
            if model_name == "hover-attn-dist"
            else build_model(model_name, encoder_name, encoder_weights=None)
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        distance_activation = str(
            model_contract.get(
                "distance_activation",
                saved_config.get("distance_activation", "identity"),
            )
        )
        if distance_activation not in {"identity", "sigmoid"}:
            raise ValueError(f"Unsupported distance activation: {distance_activation}")
        return cls(
            model,
            device,
            postprocess=postprocess,
            distance_activation=cast(Literal["identity", "sigmoid"], distance_activation),
            **kwargs,
        )

    @staticmethod
    def _to_tensor(image: np.ndarray) -> torch.Tensor:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape [H, W, 3]")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        elif not image.flags.c_contiguous or not image.flags.writeable:
            image = np.array(image, copy=True, order="C")
        tensor = TF.to_tensor(image)
        return cast(
            torch.Tensor, TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0)
        )

    @staticmethod
    def _tta_transforms(
        use_tta: bool,
    ) -> list[
        tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]
    ]:
        transforms: list[
            tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]
        ] = [(lambda value: value, lambda value: value)]
        if use_tta:
            transforms.extend(
                [
                    (
                        lambda value: torch.flip(value, (-1,)),
                        lambda value: torch.flip(value, (-1,)),
                    ),
                    (
                        lambda value: torch.flip(value, (-2,)),
                        lambda value: torch.flip(value, (-2,)),
                    ),
                    (
                        lambda value: torch.flip(value, (-2, -1)),
                        lambda value: torch.flip(value, (-2, -1)),
                    ),
                ]
            )
        return transforms

    @torch.inference_mode()
    def _predict_patch_batch(
        self, patches: Sequence[np.ndarray], use_tta: bool
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not patches:
            return []
        shapes = [patch.shape[:2] for patch in patches]
        max_height = max(height for height, _ in shapes)
        max_width = max(width for _, width in shapes)
        padded_height = max_height + (-max_height) % 32
        padded_width = max_width + (-max_width) % 32
        tensors = []
        for patch in patches:
            tensor = self._to_tensor(patch)
            height, width = patch.shape[:2]
            tensor = torch.nn.functional.pad(
                tensor, (0, padded_width - width, 0, padded_height - height)
            )
            tensors.append(tensor)
        batch = torch.cat(tensors, dim=0).to(self.device)
        transforms = self._tta_transforms(use_tta)
        num_views = len(transforms)
        batch_size = len(patches)
        augmented = torch.cat([forward(batch) for forward, _ in transforms], dim=0)
        output = self.model(augmented)
        mask_probabilities = torch.sigmoid(output.mask_logits)
        distance_predictions = (
            torch.sigmoid(output.distance)
            if self.distance_activation == "sigmoid"
            else output.distance
        )
        restored_masks = []
        restored_distances = []
        for view_index, (_, inverse) in enumerate(transforms):
            start = view_index * batch_size
            end = start + batch_size
            restored_masks.append(inverse(mask_probabilities[start:end])[:, 0])
            restored_distances.append(
                torch.clamp(inverse(distance_predictions[start:end])[:, 0], 0.0, 1.0)
            )
        mask_stack = torch.stack(restored_masks, dim=0)
        dist_stack = torch.stack(restored_distances, dim=0)
        mask_mean = mask_stack.mean(dim=0).cpu().numpy()
        dist_mean = dist_stack.mean(dim=0).cpu().numpy()
        mask_std = (
            mask_stack.std(dim=0, unbiased=False).cpu().numpy()
            if num_views > 1
            else np.zeros_like(mask_mean)
        )
        results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for index, (height, width) in enumerate(shapes):
            results.append(
                (
                    mask_mean[index, :height, :width],
                    dist_mean[index, :height, :width],
                    mask_std[index, :height, :width],
                )
            )
        return results

    @torch.inference_mode()
    def _predict_hover_patch_batch(
        self, patches: Sequence[np.ndarray], use_tta: bool
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if not patches:
            return []
        shapes = [patch.shape[:2] for patch in patches]
        max_height = max(height for height, _ in shapes)
        max_width = max(width for _, width in shapes)
        padded_height = max_height + (-max_height) % 32
        padded_width = max_width + (-max_width) % 32
        tensors = []
        for patch in patches:
            tensor = self._to_tensor(patch)
            height, width = patch.shape[:2]
            tensor = torch.nn.functional.pad(
                tensor, (0, padded_width - width, 0, padded_height - height)
            )
            tensors.append(tensor)
        batch = torch.cat(tensors, dim=0).to(self.device)
        transforms = self._tta_transforms(use_tta)
        num_views = len(transforms)
        batch_size = len(patches)
        augmented = torch.cat([forward(batch) for forward, _ in transforms], dim=0)
        output = self.model(augmented)
        mask_probabilities = torch.sigmoid(output.mask_logits)
        distance_predictions = (
            torch.sigmoid(output.distance)
            if self.distance_activation == "sigmoid"
            else output.distance
        )
        hv_raw = (
            output.hv_map
            if output.hv_map is not None
            else torch.zeros(
                (augmented.shape[0], 2, padded_height, padded_width),
                dtype=mask_probabilities.dtype,
                device=self.device,
            )
        )
        type_probs_raw = (
            torch.softmax(output.type_logits, dim=1)
            if output.type_logits is not None
            else torch.zeros(
                (augmented.shape[0], 2, padded_height, padded_width),
                dtype=mask_probabilities.dtype,
                device=self.device,
            )
        )
        # Flipping horizontally reverses horizontal HV sign (view 1 & 3);
        # flipping vertically reverses vertical HV sign (view 2 & 3).
        hv_signs = ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
        restored_masks, restored_dists, restored_hv, restored_types = [], [], [], []
        for view_index, (_, inverse) in enumerate(transforms):
            start = view_index * batch_size
            end = start + batch_size
            restored_masks.append(inverse(mask_probabilities[start:end])[:, 0])
            restored_dists.append(
                torch.clamp(inverse(distance_predictions[start:end])[:, 0], 0.0, 1.0)
            )
            hv_view = inverse(hv_raw[start:end]).clone()
            sx, sy = hv_signs[view_index]
            hv_view[:, 0] *= sx
            hv_view[:, 1] *= sy
            restored_hv.append(hv_view)
            restored_types.append(inverse(type_probs_raw[start:end]))

        mask_stack = torch.stack(restored_masks, dim=0)
        mask_mean = mask_stack.mean(dim=0).cpu().numpy()
        dist_mean = torch.stack(restored_dists, dim=0).mean(dim=0).cpu().numpy()
        mask_std = (
            mask_stack.std(dim=0, unbiased=False).cpu().numpy()
            if num_views > 1
            else np.zeros_like(mask_mean)
        )
        hv_mean = torch.stack(restored_hv, dim=0).mean(dim=0).cpu().numpy()
        type_mean = torch.stack(restored_types, dim=0).mean(dim=0).cpu().numpy()
        return [
            (
                mask_mean[index, :height, :width],
                dist_mean[index, :height, :width],
                mask_std[index, :height, :width],
                hv_mean[index, :, :height, :width],
                type_mean[index, :, :height, :width],
            )
            for index, (height, width) in enumerate(shapes)
        ]

    @torch.inference_mode()
    def _predict_patch(self, image: np.ndarray, use_tta: bool) -> tuple[np.ndarray, ...]:
        return self._predict_patch_batch([image], use_tta)[0]

    @staticmethod
    def _starts(length: int, tile_size: int, step: int) -> list[int]:
        if length <= tile_size:
            return [0]
        starts = list(range(0, length - tile_size + 1, step))
        if starts[-1] != length - tile_size:
            starts.append(length - tile_size)
        return starts

    def _predict_tiled(self, image: np.ndarray, use_tta: bool) -> tuple[np.ndarray, ...]:
        height, width = image.shape[:2]
        if height <= self.tile_size and width <= self.tile_size:
            return self._predict_patch(image, use_tta)
        totals = [np.zeros((height, width), dtype=np.float32) for _ in range(3)]
        weights = np.zeros((height, width), dtype=np.float32)
        axis = np.hanning(self.tile_size).astype(np.float32)
        blending = np.maximum(np.outer(axis, axis), 0.05)
        step = self.tile_size - self.overlap
        coords = [
            (y, x)
            for y in self._starts(height, self.tile_size, step)
            for x in self._starts(width, self.tile_size, step)
        ]
        patch_overridden = (
            "_predict_patch" in self.__dict__
            or type(self)._predict_patch is not AttnDistInference._predict_patch
        )
        if patch_overridden or self.tile_batch_size <= 1:
            for y, x in coords:
                patch = image[y : y + self.tile_size, x : x + self.tile_size]
                predictions = self._predict_patch(patch, use_tta)
                patch_height, patch_width = patch.shape[:2]
                weight = blending[:patch_height, :patch_width]
                for total, prediction in zip(totals, predictions, strict=True):
                    total[y : y + patch_height, x : x + patch_width] += prediction * weight
                weights[y : y + patch_height, x : x + patch_width] += weight
        else:
            for offset in range(0, len(coords), self.tile_batch_size):
                chunk = coords[offset : offset + self.tile_batch_size]
                patches = [image[y : y + self.tile_size, x : x + self.tile_size] for y, x in chunk]
                batch_preds = self._predict_patch_batch(patches, use_tta)
                for (y, x), patch, predictions in zip(chunk, patches, batch_preds, strict=True):
                    patch_height, patch_width = patch.shape[:2]
                    weight = blending[:patch_height, :patch_width]
                    for total, prediction in zip(totals, predictions, strict=True):
                        total[y : y + patch_height, x : x + patch_width] += prediction * weight
                    weights[y : y + patch_height, x : x + patch_width] += weight
        return tuple(total / np.maximum(weights, 1e-6) for total in totals)

    def predict_full(
        self,
        image: np.ndarray,
        use_tta: bool = False,
        mask_threshold: float | None = None,
        peak_threshold: float | None = None,
        min_size: int | None = None,
        gaussian_sigma: float | None = None,
        peak_window_size: int | None = None,
    ) -> dict[str, np.ndarray]:
        maps = self.predict_maps(image, use_tta)
        mask = maps["mask"]
        distance = maps["dist_map"]
        settings = PostprocessConfig(
            mask_threshold=self.postprocess.mask_threshold
            if mask_threshold is None
            else mask_threshold,
            peak_threshold=self.postprocess.peak_threshold
            if peak_threshold is None
            else peak_threshold,
            min_size=self.postprocess.min_size if min_size is None else min_size,
            gaussian_sigma=self.postprocess.gaussian_sigma
            if gaussian_sigma is None
            else gaussian_sigma,
            peak_window_size=self.postprocess.peak_window_size
            if peak_window_size is None
            else peak_window_size,
        )
        if self.is_hover_model:
            hv_map = maps["hv_map"]
            instances = postprocess_hover_instances(
                mask,
                hv_map,
                settings.mask_threshold,
                settings.peak_threshold,
                settings.min_size,
                settings.gaussian_sigma,
                settings.peak_window_size,
            )
            output: dict[str, np.ndarray] = {
                "mask": mask,
                "dist_map": distance,
                "tta_disagreement": maps["tta_disagreement"],
                "hv_map": hv_map,
                "instances": instances,
            }
            if "type_probs" in maps:
                output["type_probs"] = maps["type_probs"]
                output["type_map"] = assign_instance_types(instances, maps["type_probs"])
            return output
        instances = postprocess_instances(
            mask,
            distance,
            settings.mask_threshold,
            settings.peak_threshold,
            settings.min_size,
            settings.gaussian_sigma,
            settings.peak_window_size,
        )
        return {
            "mask": mask,
            "dist_map": distance,
            "tta_disagreement": maps["tta_disagreement"],
            "instances": instances,
        }

    def _predict_tiled_hover(self, image: np.ndarray, use_tta: bool) -> dict[str, np.ndarray]:
        height, width = image.shape[:2]
        if height <= self.tile_size and width <= self.tile_size:
            mask, dist, tta, hv, types = self._predict_hover_patch_batch([image], use_tta)[0]
            return {
                "mask": mask,
                "dist_map": dist,
                "tta_disagreement": tta,
                "hv_map": hv,
                "type_probs": types,
            }
        axis = np.hanning(self.tile_size).astype(np.float32)
        blending = np.maximum(np.outer(axis, axis), 0.05)
        step = self.tile_size - self.overlap
        coords = [
            (y, x)
            for y in self._starts(height, self.tile_size, step)
            for x in self._starts(width, self.tile_size, step)
        ]
        mask_total = np.zeros((height, width), dtype=np.float32)
        dist_total = np.zeros((height, width), dtype=np.float32)
        tta_total = np.zeros((height, width), dtype=np.float32)
        hv_total: np.ndarray | None = None
        type_total: np.ndarray | None = None
        weights = np.zeros((height, width), dtype=np.float32)
        for offset in range(0, len(coords), self.tile_batch_size):
            chunk = coords[offset : offset + self.tile_batch_size]
            patches = [image[y : y + self.tile_size, x : x + self.tile_size] for y, x in chunk]
            preds = self._predict_hover_patch_batch(patches, use_tta)
            for (y, x), patch, (mask_p, dist_p, tta_p, hv_p, type_p) in zip(
                chunk, patches, preds, strict=True
            ):
                if hv_total is None:
                    hv_total = np.zeros((hv_p.shape[0], height, width), dtype=np.float32)
                if type_total is None:
                    type_total = np.zeros((type_p.shape[0], height, width), dtype=np.float32)
                ph, pw = patch.shape[:2]
                w = blending[:ph, :pw]
                mask_total[y : y + ph, x : x + pw] += mask_p * w
                dist_total[y : y + ph, x : x + pw] += dist_p * w
                tta_total[y : y + ph, x : x + pw] += tta_p * w
                hv_total[:, y : y + ph, x : x + pw] += hv_p * w[None]
                type_total[:, y : y + ph, x : x + pw] += type_p * w[None]
                weights[y : y + ph, x : x + pw] += w
        norm = np.maximum(weights, 1e-6)
        assert hv_total is not None and type_total is not None
        return {
            "mask": mask_total / norm,
            "dist_map": dist_total / norm,
            "tta_disagreement": tta_total / norm,
            "hv_map": hv_total / norm[None],
            "type_probs": type_total / norm[None],
        }

    def predict_maps(self, image: np.ndarray, use_tta: bool = False) -> dict[str, np.ndarray]:
        if self.is_hover_model:
            return self._predict_tiled_hover(image, use_tta)
        mask, distance, tta_disagreement = self._predict_tiled(image, use_tta)
        return {
            "mask": mask,
            "dist_map": distance,
            "tta_disagreement": tta_disagreement,
        }

    def predict_maps_batch(
        self,
        images: Sequence[np.ndarray],
        use_tta: bool = False,
        batch_size: int = 8,
    ) -> list[dict[str, np.ndarray]]:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if not images:
            return []
        if all(
            image.shape[0] <= self.tile_size and image.shape[1] <= self.tile_size
            for image in images
        ):
            results: list[dict[str, np.ndarray]] = []
            for offset in range(0, len(images), batch_size):
                chunk = images[offset : offset + batch_size]
                if self.is_hover_model:
                    for mask, distance, tta, hv, types in self._predict_hover_patch_batch(
                        chunk, use_tta
                    ):
                        results.append(
                            {
                                "mask": mask,
                                "dist_map": distance,
                                "tta_disagreement": tta,
                                "hv_map": hv,
                                "type_probs": types,
                            }
                        )
                else:
                    for mask, distance, tta in self._predict_patch_batch(chunk, use_tta):
                        results.append(
                            {
                                "mask": mask,
                                "dist_map": distance,
                                "tta_disagreement": tta,
                            }
                        )
            return results
        return [self.predict_maps(image, use_tta=use_tta) for image in images]
