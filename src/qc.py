from __future__ import annotations

import cv2
import numpy as np

MIN_TISSUE_FOR_BLUR_CHECK = 0.05
BLUR_VARIANCE_THRESHOLD = 50.0
BLANK_GLASS_THRESHOLD = 0.90
TISSUE_FOLD_OD_THRESHOLD = 1.80
TISSUE_FOLD_FRACTION_THRESHOLD = 0.08


def assess_image_qc(image: np.ndarray) -> dict[str, object]:
    """Compute deterministic pre-analytic H&E image quality indicators."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("QC requires an RGB image with shape [H, W, 3]")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    blank_glass_fraction = float(np.mean(rgb.min(axis=2) >= 220))
    tissue_fraction = 1.0 - blank_glass_fraction

    luminance = np.clip(gray.astype(np.float32) / 255.0, 1.0 / 255.0, 1.0)
    optical_density = -np.log10(luminance)
    tissue_fold_fraction = float(np.mean(optical_density > TISSUE_FOLD_OD_THRESHOLD))

    low_tissue_warning = blank_glass_fraction > BLANK_GLASS_THRESHOLD
    blur_warning = (
        tissue_fraction >= MIN_TISSUE_FOR_BLUR_CHECK
        and laplacian_variance < BLUR_VARIANCE_THRESHOLD
    )
    tissue_fold_warning = tissue_fold_fraction > TISSUE_FOLD_FRACTION_THRESHOLD

    flags: list[str] = []
    if low_tissue_warning:
        flags.append("LOW_TISSUE")
    if blur_warning:
        flags.append("BLUR_WARNING")
    if tissue_fold_warning:
        flags.append("TISSUE_FOLD")

    return {
        "laplacian_variance": round(laplacian_variance, 2),
        "blank_glass_fraction": round(blank_glass_fraction, 4),
        "tissue_fold_fraction": round(tissue_fold_fraction, 4),
        "blur_warning": blur_warning,
        "low_tissue_warning": low_tissue_warning,
        "tissue_fold_warning": tissue_fold_warning,
        "flags": flags,
    }
