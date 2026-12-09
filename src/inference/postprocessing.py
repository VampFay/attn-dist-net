from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter, maximum_position
from scipy.ndimage import maximum as ndimage_maximum
from skimage.segmentation import watershed


@dataclass(frozen=True)
class PostprocessConfig:
    mask_threshold: float = 0.5
    peak_threshold: float = 0.35
    min_size: int = 10
    gaussian_sigma: float = 1.0
    peak_window_size: int = 7

    def __post_init__(self) -> None:
        if not 0 < self.mask_threshold < 1 or not 0 < self.peak_threshold < 1:
            raise ValueError("Mask and peak thresholds must be in the interval (0, 1)")
        if self.min_size < 1:
            raise ValueError("Minimum instance size must be positive")
        if self.gaussian_sigma < 0:
            raise ValueError("Gaussian sigma must be non-negative")
        if self.peak_window_size < 1 or self.peak_window_size % 2 == 0:
            raise ValueError("Peak window size must be a positive odd integer")

    def as_dict(self) -> dict[str, float | int]:
        return {
            "mask_threshold": self.mask_threshold,
            "peak_threshold": self.peak_threshold,
            "min_size": self.min_size,
            "gaussian_sigma": self.gaussian_sigma,
            "peak_window_size": self.peak_window_size,
        }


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
