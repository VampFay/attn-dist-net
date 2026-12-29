from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
from skimage.color import label2rgb
from skimage.measure import regionprops_table

from src.provenance import AnalysisProvenance


@dataclass(frozen=True)
class AnalysisArtifacts:
    overlay: np.ndarray
    measurements: list[dict[str, float | int]]


MEASUREMENT_COLUMNS: tuple[str, ...] = (
    "instance_id",
    "area_px",
    "perimeter_px",
    "eccentricity",
    "centroid_y",
    "centroid_x",
)


def build_artifacts(image: np.ndarray, instances: np.ndarray) -> AnalysisArtifacts:
    overlay = np.clip(
        label2rgb(instances, image=image, alpha=0.45, bg_label=0) * 255,
        0,
        255,
    ).astype(np.uint8)
    table = regionprops_table(
        instances,
        properties=("label", "area", "perimeter", "eccentricity", "centroid"),
    )
    measurements = [
        {
            "instance_id": int(table["label"][index]),
            "area_px": int(table["area"][index]),
            "perimeter_px": float(table["perimeter"][index]),
            "eccentricity": float(table["eccentricity"][index]),
            "centroid_y": float(table["centroid-0"][index]),
            "centroid_x": float(table["centroid-1"][index]),
        }
        for index in range(len(table["label"]))
    ]
    return AnalysisArtifacts(overlay, measurements)


def measurements_csv(rows: list[dict[str, float | int]]) -> bytes:
    stream = io.StringIO()
    fieldnames = list(rows[0]) if rows else list(MEASUREMENT_COLUMNS)
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def spatial_morphology(
    image: np.ndarray, instances: np.ndarray
) -> dict[int, dict[str, float]]:
    """Compute shape, optical-density, and nearest-neighbor features per nucleus."""
    if not np.any(instances):
        return {}
    rgb = np.asarray(image)
    gray = cv2.cvtColor(
        np.clip(rgb, 0, 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb,
        cv2.COLOR_RGB2GRAY,
    )
    od = -np.log10(np.clip(gray.astype(np.float32) / 255.0, 1.0 / 255.0, 1.0))
    table = regionprops_table(
        instances,
        intensity_image=od,
        properties=(
            "label",
            "solidity",
            "axis_major_length",
            "axis_minor_length",
            "centroid",
            "intensity_mean",
        ),
    )
    labels = [int(value) for value in table["label"]]
    if not labels:
        return {}
    centroids = np.column_stack((table["centroid-0"], table["centroid-1"]))
    count = len(labels)
    if count >= 2:
        tree = cKDTree(centroids)
        distances, _ = tree.query(centroids, k=2)
        nnd_values = distances[:, 1]
        neighbor_counts = [
            len(neighbors) - 1 for neighbors in tree.query_ball_point(centroids, 50.0)
        ]
    else:
        nnd_values = np.zeros(count, dtype=np.float64)
        neighbor_counts = [0]

    features: dict[int, dict[str, float]] = {}
    for index, label_id in enumerate(labels):
        major = float(table["axis_major_length"][index])
        minor = float(table["axis_minor_length"][index])
        features[label_id] = {
            "solidity": float(table["solidity"][index]),
            "aspect_ratio": float(major / minor) if minor > 1e-6 else 1.0,
            "mean_optical_density": float(table["intensity_mean"][index]),
            "nnd_px": float(nnd_values[index]),
            "neighbors_within_50px": float(neighbor_counts[index]),
        }
    return features


def _instance_polygon(submask: np.ndarray, x_offset: int, y_offset: int) -> list[list[int]]:
    contours, _ = cv2.findContours(submask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    points = [
        [int(point[0][0]) + x_offset, int(point[0][1]) + y_offset]
        for point in largest
    ]
    if len(points) < 3:
        ys, xs = np.nonzero(submask)
        x0, x1 = int(xs.min()) + x_offset, int(xs.max()) + x_offset + 1
        y0, y1 = int(ys.min()) + y_offset, int(ys.max()) + y_offset + 1
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    if points[0] != points[-1]:
        points.append(points[0])
    return points


def measurements_geojson(
    instances: np.ndarray,
    measurements: Sequence[Mapping[str, float | int]],
    provenance: AnalysisProvenance,
    *,
    qc: Mapping[str, object] | None = None,
    spatial: Mapping[int, Mapping[str, float]] | None = None,
) -> bytes:
    """Export detected nuclei as a QuPath-compatible GeoJSON FeatureCollection."""
    slices = find_objects(instances)
    features: list[dict[str, object]] = []
    for row in measurements:
        instance_id = int(row["instance_id"])
        if instance_id < 1 or instance_id > len(slices):
            continue
        bbox = slices[instance_id - 1]
        if bbox is None:
            continue
        y_slice, x_slice = bbox
        submask = (instances[y_slice, x_slice] == instance_id).astype(np.uint8)
        ring = _instance_polygon(submask, int(x_slice.start), int(y_slice.start))
        if not ring:
            continue
        extra = spatial.get(instance_id, {}) if spatial is not None else {}
        properties: dict[str, object] = {
            "objectType": "detection",
            "classification": {"name": "Nucleus", "color": [59, 130, 246]},
            "isLocked": True,
            "measurements": {
                **{key: row[key] for key in MEASUREMENT_COLUMNS},
                **extra,
            },
        }
        features.append(
            {
                "type": "Feature",
                "id": str(instance_id),
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": properties,
            }
        )
    payload: dict[str, object] = {
        "type": "FeatureCollection",
        "metadata": {
            "schema": "attn-dist-qupath-geojson-v1",
            "disclaimer": "Research use only. Not cleared for diagnostic use.",
            "provenance": provenance.as_dict(),
            "qc": dict(qc) if qc is not None else None,
        },
        "features": features,
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def analysis_pdf(
    image: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    nucleus_count: int,
    provenance: AnalysisProvenance,
    *,
    qc: Mapping[str, object] | None = None,
) -> bytes:
    stream = io.BytesIO()
    with PdfPages(stream) as pdf:
        figure = Figure(figsize=(12, 4))
        axes = figure.subplots(1, 3)
        for axis, content, title in zip(
            axes,
            (image, overlay, mask),
            ("Source", "Detected instances", "Foreground score"),
            strict=True,
        ):
            axis.imshow(content, cmap="gray" if content.ndim == 2 else None)
            axis.set_title(title)
            axis.axis("off")
        figure.suptitle(
            "Attn-Dist-Net analysis | "
            f"{provenance.analysis_id} | nuclei: {nucleus_count}"
        )
        figure.text(
            0.5,
            0.01,
            "Not cleared for diagnosis or patient-management decisions.",
            ha="center",
            fontsize=8,
        )
        figure.tight_layout(rect=(0, 0.04, 1, 0.95))
        pdf.savefig(figure)
        details = Figure(figsize=(8.5, 11))
        details.text(0.08, 0.94, "Analysis provenance", fontsize=18, weight="bold")
        lines = (
            ("Analysis UUID", provenance.analysis_uuid),
            ("Analysis ID", provenance.analysis_id),
            ("Created (UTC)", provenance.created_at_utc),
            ("Operating mode", provenance.operating_mode),
            ("Release ID", provenance.release_id),
            ("Software version", provenance.software_version),
            ("Input format", provenance.input_format),
            ("Input dimensions", f"{provenance.input_width} x {provenance.input_height}"),
            ("Input SHA-256", provenance.input_sha256),
            ("Checkpoint", provenance.checkpoint_name),
            ("Checkpoint SHA-256", provenance.checkpoint_sha256),
            ("Runtime device", provenance.runtime_device),
        )
        y = 0.89
        for label, value in lines:
            details.text(0.08, y, f"{label}:", fontsize=9, weight="bold")
            details.text(0.28, y, value, fontsize=9, family="monospace")
            y -= 0.036
        details.text(0.08, y - 0.015, "Locked analysis settings", fontsize=11, weight="bold")
        y -= 0.048
        for key, setting_value in provenance.settings.items():
            details.text(0.1, y, f"{key}: {setting_value}", fontsize=9, family="monospace")
            y -= 0.030
        if qc is not None:
            raw_flags = qc.get("flags") or []
            flag_text = (
                ", ".join(str(flag) for flag in raw_flags)
                if isinstance(raw_flags, list) and raw_flags
                else "none"
            )
            details.text(0.08, y - 0.015, "Pre-analytic QC", fontsize=11, weight="bold")
            y -= 0.042
            details.text(
                0.1,
                y,
                f"flags: {flag_text} | blur_var: {qc.get('laplacian_variance')} | "
                f"blank: {qc.get('blank_glass_fraction')}",
                fontsize=9,
                family="monospace",
            )
        details.text(
            0.08,
            0.08,
            "Verify the full SHA-256 values against the provenance JSON and controlled audit log.",
            fontsize=8,
        )
        details.text(
            0.08,
            0.05,
            "Not cleared for diagnosis or patient-management decisions.",
            fontsize=8,
            weight="bold",
        )
        pdf.savefig(details)
    return stream.getvalue()
