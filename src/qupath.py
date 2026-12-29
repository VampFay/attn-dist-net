from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import find_objects

PANNUKE_CLASSES: dict[int, dict[str, Any]] = {
    1: {"name": "Neoplastic", "color": [200, 0, 0]},
    2: {"name": "Inflammatory", "color": [0, 180, 0]},
    3: {"name": "Connective", "color": [0, 100, 220]},
    4: {"name": "Dead", "color": [160, 160, 0]},
    5: {"name": "Epithelial", "color": [180, 0, 180]},
}


def _instance_polygon_coords(
    mask: np.ndarray,
    x_offset: float,
    y_offset: float,
    simplify_epsilon: float = 0.5,
) -> list[list[float]] | None:
    """Extract a closed exterior polygon ring [[x, y], ...] from a binary mask."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if simplify_epsilon > 0.0 and len(largest) > 4:
        approx = cv2.approxPolyDP(largest, simplify_epsilon, True)
        if len(approx) >= 3:
            largest = approx
    points = largest.reshape(-1, 2)
    if len(points) < 3:
        # Degenerate 1-2 px sliver: fall back to pixel bounding box
        ys, xs = np.nonzero(mask)
        x0, x1 = float(xs.min()) + x_offset, float(xs.max() + 1) + x_offset
        y0, y1 = float(ys.min()) + y_offset, float(ys.max() + 1) + y_offset
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    ring = [[float(px) + x_offset, float(py) + y_offset] for px, py in points]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring


def instances_to_qupath_geojson(
    instances: np.ndarray,
    instance_types: np.ndarray | None = None,
    *,
    uncertainty: Mapping[int, Mapping[str, float]] | None = None,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    mpp: float | None = None,
    class_map: Mapping[int, Mapping[str, Any]] = PANNUKE_CLASSES,
    simplify_epsilon: float = 0.5,
) -> dict[str, Any]:
    """Convert an integer instance map (and optional class map) to QuPath GeoJSON.

    Coordinates are exported in level-0 pixel space (with optional tile offsets)
    following QuPath's ``detection`` GeoJSON schema.
    """
    inst = np.asarray(instances)
    if inst.ndim != 2:
        raise ValueError("instances must be a 2D array")
    types = np.asarray(instance_types) if instance_types is not None else None
    if types is not None and types.shape != inst.shape:
        raise ValueError("instance_types must match instances shape")

    features: list[dict[str, Any]] = []
    slices = find_objects(inst)
    for inst_id, bbox in enumerate(slices, start=1):
        if bbox is None:
            continue
        y_slice, x_slice = bbox
        local_mask = inst[bbox] == inst_id
        area_px = int(local_mask.sum())
        if area_px <= 0:
            continue
        ring = _instance_polygon_coords(
            local_mask,
            x_offset=x_offset + float(x_slice.start),
            y_offset=y_offset + float(y_slice.start),
            simplify_epsilon=simplify_epsilon,
        )
        if ring is None:
            continue

        measurements: dict[str, float] = {"Nucleus: Area px": float(area_px)}
        if mpp is not None and mpp > 0.0:
            measurements["Nucleus: Area um^2"] = float(area_px) * (mpp * mpp)
        if uncertainty is not None and inst_id in uncertainty:
            u = uncertainty[inst_id]
            if "confidence" in u:
                measurements["Confidence"] = float(u["confidence"])
            if "entropy" in u:
                measurements["Entropy"] = float(u["entropy"])
            if "tta_disagreement" in u:
                measurements["TTA_Disagreement"] = float(u["tta_disagreement"])

        properties: dict[str, Any] = {
            "objectType": "detection",
            "measurements": measurements,
        }
        if types is not None:
            local_types = types[bbox][local_mask]
            fg_types = local_types[local_types > 0]
            if fg_types.size > 0:
                class_id = int(np.bincount(fg_types.astype(np.int64)).argmax())
                cls_info = class_map.get(
                    class_id, {"name": f"Class_{class_id}", "color": [128, 128, 128]}
                )
                properties["classification"] = {
                    "name": str(cls_info["name"]),
                    "color": [int(c) for c in cls_info["color"]],
                }

        features.append(
            {
                "type": "Feature",
                "id": f"nucleus-{inst_id}",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
                "properties": properties,
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def write_qupath_geojson(
    destination: Path,
    instances: np.ndarray,
    instance_types: np.ndarray | None = None,
    **kwargs: Any,
) -> Path:
    """Serialize QuPath-compatible GeoJSON to disk and return the output path."""
    payload = instances_to_qupath_geojson(instances, instance_types, **kwargs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination
