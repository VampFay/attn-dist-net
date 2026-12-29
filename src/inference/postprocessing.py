from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    find_objects,
    gaussian_filter,
    label,
    maximum_filter,
    maximum_position,
    sobel,
)
from scipy.ndimage import maximum as ndimage_maximum
from skimage.segmentation import watershed


@dataclass(frozen=True)
class PostprocessConfig:
    mask_threshold: float = 0.5
    peak_threshold: float = 0.35
    min_size: int = 10
    gaussian_sigma: float = 1.0
    peak_window_size: int = 7
    boundary_weight: float = 0.5
    fill_holes: bool = True
    fixed_sobel_scale: bool = True
    class_min_sizes: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not 0 < self.mask_threshold < 1 or not 0 < self.peak_threshold < 1:
            raise ValueError("Mask and peak thresholds must be in the interval (0, 1)")
        if self.min_size < 1:
            raise ValueError("Minimum instance size must be positive")
        if self.gaussian_sigma < 0:
            raise ValueError("Gaussian sigma must be non-negative")
        if self.peak_window_size < 1 or self.peak_window_size % 2 == 0:
            raise ValueError("Peak window size must be a positive odd integer")
        if not 0.0 <= self.boundary_weight <= 2.0:
            raise ValueError("Boundary weight must be in the interval [0, 2]")
        if self.class_min_sizes is not None and any(size < 1 for size in self.class_min_sizes):
            raise ValueError("Class minimum sizes must all be positive")

    def as_dict(self) -> dict[str, float | int]:
        payload: dict[str, float | int] = {
            "mask_threshold": self.mask_threshold,
            "peak_threshold": self.peak_threshold,
            "min_size": self.min_size,
            "gaussian_sigma": self.gaussian_sigma,
            "peak_window_size": self.peak_window_size,
        }
        if self.boundary_weight != 0.5:
            payload["boundary_weight"] = self.boundary_weight
        if not self.fill_holes:
            payload["fill_holes"] = self.fill_holes
        if not self.fixed_sobel_scale:
            payload["fixed_sobel_scale"] = self.fixed_sobel_scale
        return payload


def _validate_maps(
    mask_probability: np.ndarray, distance_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(mask_probability)
    distance = np.asarray(distance_map)
    if mask.ndim != 2 or distance.ndim != 2 or mask.shape != distance.shape:
        raise ValueError("Mask probability and distance map must be same-shaped 2D arrays")
    if not np.isfinite(mask).all() or not np.isfinite(distance).all():
        raise ValueError("Postprocessing inputs must contain only finite values")
    return mask, distance


def _filter_components(
    foreground: np.ndarray, min_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    components, _ = label(foreground)
    component_sizes = np.bincount(components.ravel())
    keep = component_sizes >= min_size
    keep[0] = False
    filtered = np.asarray(keep[components], dtype=bool)
    kept_ids = np.flatnonzero(keep)
    return filtered, components, kept_ids


def _remove_small_components(foreground: np.ndarray, min_size: int) -> np.ndarray:
    filtered, _, _ = _filter_components(foreground, min_size)
    return filtered


def _remove_small_instances_and_relabel(instances: np.ndarray, min_size: int) -> np.ndarray:
    """Remove post-watershed sliver artifacts smaller than min_size and compact IDs 1..N."""
    if not np.any(instances):
        return instances
    counts = np.bincount(instances.ravel())
    keep = counts >= min_size
    keep[0] = False
    if bool(np.all(keep[1:])):
        return instances
    remap = np.zeros(len(counts), dtype=np.int32)
    kept_ids = np.flatnonzero(keep)
    if kept_ids.size:
        remap[kept_ids] = np.arange(1, kept_ids.size + 1, dtype=np.int32)
    return np.asarray(remap[instances], dtype=np.int32)


def _fill_instance_holes(instances: np.ndarray) -> np.ndarray:
    """Fill internal morphological holes per nucleus without merging neighboring IDs."""
    if not np.any(instances):
        return instances
    filled = instances.copy()
    slices = find_objects(filled)
    for inst_id, bbox in enumerate(slices, start=1):
        if bbox is None:
            continue
        region = filled[bbox]
        inst_mask = region == inst_id
        closed = binary_fill_holes(inst_mask)
        holes = closed & (region == 0)
        if np.any(holes):
            region[holes] = inst_id
    return filled


def _markers_for_every_component(
    foreground: np.ndarray,
    smooth_distance: np.ndarray,
    peak_threshold: float,
    peak_window_size: int,
    components: np.ndarray | None = None,
    component_ids: np.ndarray | None = None,
) -> np.ndarray:
    if components is None or component_ids is None:
        components, component_count = label(foreground)
        component_ids = np.arange(1, component_count + 1, dtype=np.int32)
    peaks = (
        (smooth_distance == maximum_filter(smooth_distance, size=peak_window_size))
        & (smooth_distance >= peak_threshold)
        & foreground
    )
    markers, marker_count = label(peaks)

    # A global fallback is unsafe: if one component has a qualifying peak, every
    # disconnected component without one would otherwise be omitted by watershed.
    if component_ids.size:
        has_marker = (
            np.asarray(ndimage_maximum(markers, labels=components, index=component_ids)) > 0
        )
        missing_ids = component_ids[~has_marker]
        if missing_ids.size:
            positions = maximum_position(
                smooth_distance, labels=components, index=missing_ids.tolist()
            )
            for offset, (row, col) in enumerate(positions, start=1):
                markers[int(row), int(col)] = marker_count + offset
    return np.asarray(markers, dtype=np.int32)


def postprocess_instances(
    mask_probability: np.ndarray,
    distance_map: np.ndarray,
    mask_threshold: float = 0.5,
    peak_threshold: float = 0.35,
    min_size: int = 10,
    gaussian_sigma: float = 1.0,
    peak_window_size: int = 7,
) -> np.ndarray:
    settings = PostprocessConfig(
        mask_threshold,
        peak_threshold,
        min_size,
        gaussian_sigma,
        peak_window_size,
    )
    mask, distance = _validate_maps(mask_probability, distance_map)
    foreground, components, component_ids = _filter_components(
        mask >= settings.mask_threshold, settings.min_size
    )
    if not foreground.any():
        return np.zeros(foreground.shape, dtype=np.int32)

    smooth_distance = gaussian_filter(
        distance.astype(np.float32), sigma=settings.gaussian_sigma
    )
    markers = _markers_for_every_component(
        foreground,
        smooth_distance,
        settings.peak_threshold,
        settings.peak_window_size,
        components=components,
        component_ids=component_ids,
    )
    rows, cols = np.nonzero(foreground)
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    instances = np.zeros(foreground.shape, dtype=np.int32)
    instances[y0:y1, x0:x1] = watershed(
        -smooth_distance[y0:y1, x0:x1],
        markers[y0:y1, x0:x1],
        mask=foreground[y0:y1, x0:x1],
    )
    return instances


def _merge_weak_splits(
    instances: np.ndarray,
    boundary: np.ndarray,
    min_size: int,
    merge_boundary_threshold: float,
) -> np.ndarray:
    inst = instances.copy()
    max_id = int(inst.max())
    if max_id <= 1:
        return inst
    parent = np.arange(max_id + 1, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    h_a, h_b = inst[:, :-1], inst[:, 1:]
    h_diff = (h_a > 0) & (h_b > 0) & (h_a != h_b)
    v_a, v_b = inst[:-1, :], inst[1:, :]
    v_diff = (v_a > 0) & (v_b > 0) & (v_a != v_b)

    pair_energy: dict[tuple[int, int], list[float]] = {}
    if np.any(h_diff):
        ys, xs = np.nonzero(h_diff)
        e_vals = np.maximum(boundary[ys, xs], boundary[ys, xs + 1])
        for a, b, e in zip(
            h_a[ys, xs].tolist(), h_b[ys, xs].tolist(), e_vals.tolist(), strict=True
        ):
            key = (a, b) if a < b else (b, a)
            pair_energy.setdefault(key, []).append(e)
    if np.any(v_diff):
        ys, xs = np.nonzero(v_diff)
        e_vals = np.maximum(boundary[ys, xs], boundary[ys + 1, xs])
        for a, b, e in zip(
            v_a[ys, xs].tolist(), v_b[ys, xs].tolist(), e_vals.tolist(), strict=True
        ):
            key = (a, b) if a < b else (b, a)
            pair_energy.setdefault(key, []).append(e)

    areas = np.bincount(inst.ravel(), minlength=max_id + 1)
    for (a, b), vals in pair_energy.items():
        weak = merge_boundary_threshold > 0.0 and float(np.mean(vals)) < merge_boundary_threshold
        if weak or areas[a] < min_size or areas[b] < min_size:
            union(a, b)

    lut = np.zeros(max_id + 1, dtype=np.int32)
    next_id = 1
    root_to_new: dict[int, int] = {}
    for old_id in range(1, max_id + 1):
        if areas[old_id] == 0:
            continue
        r = find(old_id)
        if r not in root_to_new:
            root_to_new[r] = next_id
            next_id += 1
        lut[old_id] = root_to_new[r]
    return np.asarray(lut[inst], dtype=np.int32)


def postprocess_hover_instances(
    mask_probability: np.ndarray,
    hv_map: np.ndarray,
    mask_threshold: float = 0.5,
    peak_threshold: float = 0.35,
    min_size: int = 10,
    gaussian_sigma: float = 1.0,
    peak_window_size: int = 7,
    *,
    boundary_weight: float = 0.5,
    fill_holes: bool = True,
    fixed_sobel_scale: bool = True,
    merge_boundary_threshold: float = 0.0,
) -> np.ndarray:
    """Separate touching nuclei using directional HoVer gradient energy + watershed.

    v4 upgrades:
    - Fixed-scale Sobel boundary energy (avoids per-image max normalization over-splitting
      isolated nuclei).
    - Post-watershed small-instance sliver removal (`min_size`).
    - Per-instance morphological hole filling (`binary_fill_holes`).
    """
    settings = PostprocessConfig(
        mask_threshold,
        peak_threshold,
        min_size,
        gaussian_sigma,
        peak_window_size,
        boundary_weight=boundary_weight,
        fill_holes=fill_holes,
        fixed_sobel_scale=fixed_sobel_scale,
    )
    mask = np.asarray(mask_probability)
    hv = np.asarray(hv_map, dtype=np.float32)
    if mask.ndim != 2 or hv.shape != (2, mask.shape[0], mask.shape[1]):
        raise ValueError("Expected 2D mask_probability and [2, H, W] hv_map")
    if not np.isfinite(mask).all() or not np.isfinite(hv).all():
        raise ValueError("Postprocessing inputs must contain only finite values")

    foreground, components, component_ids = _filter_components(
        mask >= settings.mask_threshold, settings.min_size
    )
    if not foreground.any():
        return np.zeros(foreground.shape, dtype=np.int32)

    # scipy.ndimage.sobel sums with kernel [-1,0,1; -2,0,2; -1,0,1] (range ~[-8, 8] for [-1, 1] HV).
    boundary_h = np.maximum(-sobel(hv[0], axis=1), 0.0)
    boundary_v = np.maximum(-sobel(hv[1], axis=0), 0.0)
    boundary = np.maximum(boundary_h, boundary_v)
    if settings.fixed_sobel_scale:
        boundary = np.clip(boundary / 4.0, 0.0, 1.0)
    else:
        max_boundary = float(boundary[foreground].max())
        if max_boundary > 0:
            boundary = boundary / max_boundary

    radial_interior = np.clip(1.0 - np.hypot(hv[0], hv[1]) / np.sqrt(2.0), 0.0, 1.0)
    attenuation = np.clip(1.0 - settings.boundary_weight * boundary, 0.0, 1.0)
    interior = np.where(foreground, radial_interior * attenuation, 0.0).astype(np.float32)
    if settings.gaussian_sigma > 0:
        interior = gaussian_filter(interior, sigma=settings.gaussian_sigma)

    markers = _markers_for_every_component(
        foreground,
        interior,
        settings.peak_threshold,
        settings.peak_window_size,
        components=components,
        component_ids=component_ids,
    )
    rows, cols = np.nonzero(foreground)
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    instances = np.zeros(foreground.shape, dtype=np.int32)
    instances[y0:y1, x0:x1] = watershed(
        -interior[y0:y1, x0:x1],
        markers[y0:y1, x0:x1],
        mask=foreground[y0:y1, x0:x1],
    )
    if merge_boundary_threshold > 0.0:
        instances = _merge_weak_splits(
            instances, boundary, settings.min_size, merge_boundary_threshold
        )
    instances = _remove_small_instances_and_relabel(instances, settings.min_size)
    if settings.fill_holes:
        instances = _fill_instance_holes(instances)
    return instances


def assign_instance_types(
    instances: np.ndarray, type_probabilities: np.ndarray
) -> np.ndarray:
    """Assign each segmented nucleus its majority-pooled foreground class (1..K)."""
    inst = np.asarray(instances)
    probs = np.asarray(type_probabilities, dtype=np.float32)
    if inst.ndim != 2 or probs.ndim != 3 or probs.shape[1:] != inst.shape or probs.shape[0] < 2:
        raise ValueError("Expected [H, W] instances and [C>=2, H, W] type_probabilities")
    type_map = np.zeros(inst.shape, dtype=np.uint8)
    fg = inst > 0
    if not np.any(fg):
        return type_map
    fg_ids = inst[fg].ravel()
    num_classes = probs.shape[0] - 1
    max_id = int(fg_ids.max())
    class_scores = np.zeros((max_id + 1, num_classes), dtype=np.float64)
    for class_idx in range(num_classes):
        class_scores[:, class_idx] = np.bincount(
            fg_ids, weights=probs[class_idx + 1][fg].ravel(), minlength=max_id + 1
        )
    best_class = (np.argmax(class_scores, axis=1) + 1).astype(np.uint8)
    best_class[0] = 0
    type_map[fg] = best_class[fg_ids]
    return type_map


def filter_instances_by_class_min_size(
    instances: np.ndarray,
    type_map: np.ndarray,
    class_min_sizes: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Filter segmented nuclei using per-class minimum pixel areas (classes 1..K)."""
    inst = np.asarray(instances)
    types = np.asarray(type_map)
    if not np.any(inst):
        return inst.copy(), types.copy()
    counts = np.bincount(inst.ravel())
    max_id = len(counts) - 1
    inst_classes = np.zeros(max_id + 1, dtype=np.int32)
    fg = inst > 0
    inst_classes[inst[fg]] = types[fg]

    keep = np.zeros(max_id + 1, dtype=bool)
    for inst_id in range(1, max_id + 1):
        area = int(counts[inst_id])
        if area == 0:
            continue
        cls_id = int(inst_classes[inst_id])
        min_area = (
            int(class_min_sizes[cls_id - 1])
            if 1 <= cls_id <= len(class_min_sizes)
            else 1
        )
        keep[inst_id] = area >= min_area
    remap = np.zeros(max_id + 1, dtype=np.int32)
    kept_ids = np.flatnonzero(keep)
    if kept_ids.size:
        remap[kept_ids] = np.arange(1, kept_ids.size + 1, dtype=np.int32)
    filtered_inst = remap[inst]
    filtered_types = np.where(filtered_inst > 0, types, 0).astype(np.uint8)
    return filtered_inst, filtered_types


def compute_instance_uncertainty(
    instances: np.ndarray,
    type_probabilities: np.ndarray | None = None,
    tta_disagreement: np.ndarray | None = None,
    *,
    temperature: float = 1.0,
) -> dict[int, dict[str, float]]:
    """Compute calibrated per-nucleus confidence, normalized entropy, and TTA disagreement."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    inst = np.asarray(instances)
    fg = inst > 0
    if not np.any(fg):
        return {}
    fg_ids = inst[fg].ravel()
    counts = np.bincount(fg_ids)
    kept_ids = np.flatnonzero(counts)
    kept_ids = kept_ids[kept_ids > 0]

    tta_means: np.ndarray | None = None
    if tta_disagreement is not None:
        tta = np.asarray(tta_disagreement, dtype=np.float64)
        tta_sums = np.bincount(fg_ids, weights=tta[fg].ravel(), minlength=len(counts))
        tta_means = tta_sums / np.maximum(counts, 1)

    probs_pooled: np.ndarray | None = None
    if type_probabilities is not None:
        probs = np.asarray(type_probabilities, dtype=np.float64)
        num_classes = probs.shape[0] - 1
        scores = np.zeros((len(counts), num_classes), dtype=np.float64)
        for cls_idx in range(num_classes):
            scores[:, cls_idx] = np.bincount(
                fg_ids, weights=probs[cls_idx + 1][fg].ravel(), minlength=len(counts)
            )
        row_sums = np.maximum(scores.sum(axis=1, keepdims=True), 1e-12)
        probs_pooled = scores / row_sums
        if temperature != 1.0:
            log_p = np.log(np.clip(probs_pooled, 1e-12, 1.0)) / float(temperature)
            log_p -= log_p.max(axis=1, keepdims=True)
            exp_p = np.exp(log_p)
            probs_pooled = exp_p / np.maximum(exp_p.sum(axis=1, keepdims=True), 1e-12)

    results: dict[int, dict[str, float]] = {}
    for inst_id_np in kept_ids:
        inst_id = int(inst_id_np)
        entry: dict[str, float] = {"area_px": float(counts[inst_id])}
        if probs_pooled is not None:
            p = probs_pooled[inst_id]
            confidence = float(np.max(p))
            norm_entropy = float(
                -np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / max(np.log(len(p)), 1e-12)
            )
            entry["confidence"] = confidence
            entry["entropy"] = float(np.clip(norm_entropy, 0.0, 1.0))
        if tta_means is not None:
            entry["tta_disagreement"] = float(tta_means[inst_id])
        results[inst_id] = entry
    return results
