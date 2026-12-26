from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image

from src.inference import AttnDistInference, PostprocessConfig
from src.input_validation import DecodedImage
from src.provenance import AnalysisProvenance, AuditStore
from src.qc import assess_image_qc
from src.reporting import (
    analysis_pdf,
    build_artifacts,
    measurements_csv,
    measurements_geojson,
    spatial_morphology,
)
from src.runtime import RuntimeConfig, sha256_bytes

INFERENCE_LOCK = Lock()


@dataclass(frozen=True)
class AnalysisOptions:
    use_tta: bool | None = None
    mask_threshold: float | None = None
    peak_threshold: float | None = None
    min_size: int | None = None

    def resolve(self, engine: AttnDistInference) -> tuple[bool, PostprocessConfig]:
        settings = engine.postprocess
        return (
            False if self.use_tta is None else self.use_tta,
            PostprocessConfig(
                mask_threshold=settings.mask_threshold
                if self.mask_threshold is None
                else self.mask_threshold,
                peak_threshold=settings.peak_threshold
                if self.peak_threshold is None
                else self.peak_threshold,
                min_size=settings.min_size if self.min_size is None else self.min_size,
                gaussian_sigma=settings.gaussian_sigma,
                peak_window_size=settings.peak_window_size,
            ),
        )


def encode_png(image: np.ndarray) -> str:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def color_map(values: np.ndarray, palette: int) -> np.ndarray:
    finite = np.nan_to_num(values.astype(np.float32), copy=False)
    minimum = float(finite.min())
    span = float(finite.max()) - minimum
    normalized = ((finite - minimum) * (255.0 / span)).astype(np.uint8) if span else np.zeros(
        finite.shape, dtype=np.uint8
    )
    colored = cv2.applyColorMap(normalized, palette)
    return np.asarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


def audit_analysis(
    config: RuntimeConfig,
    actor: str | None,
    provenance: AnalysisProvenance,
    instances: np.ndarray,
    nucleus_count: int,
    csv_content: bytes,
    pdf_content: bytes,
) -> dict[str, int | str | None] | None:
    if config.audit_dir is None:
        return None
    receipt = AuditStore(config.audit_dir).append(
        {
            "event_type": "analysis_completed",
            "actor_id": actor,
            "provenance": provenance.as_dict(),
            "outputs": {
                "csv_sha256": sha256_bytes(csv_content),
                "pdf_sha256": sha256_bytes(pdf_content),
                "instances_sha256": sha256_bytes(instances.tobytes()),
                "nucleus_count": nucleus_count,
            },
        }
    )
    return {
        "sequence": receipt.sequence,
        "record_sha256": receipt.record_sha256,
        "previous_record_sha256": receipt.previous_record_sha256,
    }


def perform_analysis(
    *,
    decoded: DecodedImage,
    engine: AttnDistInference,
    checkpoint: Path,
    checkpoint_digest: str,
    config: RuntimeConfig,
    analysis_id: str,
    actor: str | None,
    options: AnalysisOptions,
) -> dict[str, object]:
    use_tta, postprocessing = options.resolve(engine)
    with INFERENCE_LOCK:
        result = engine.predict_full(
            decoded.pixels,
            use_tta=use_tta,
            mask_threshold=postprocessing.mask_threshold,
            peak_threshold=postprocessing.peak_threshold,
            min_size=postprocessing.min_size,
            gaussian_sigma=postprocessing.gaussian_sigma,
            peak_window_size=postprocessing.peak_window_size,
        )
    artifacts = build_artifacts(decoded.pixels, result["instances"])
    qc_report = assess_image_qc(decoded.pixels)
    spatial = spatial_morphology(decoded.pixels, result["instances"])
    count = len(artifacts.measurements)
    mean_area = (
        float(np.mean([row["area_px"] for row in artifacts.measurements])) if count else 0.0
    )
    settings: dict[str, bool | float | int] = {
        "use_tta": use_tta,
        **postprocessing.as_dict(),
    }
    provenance = AnalysisProvenance.create(
        analysis_id=analysis_id,
        release_id=config.release_id,
        operating_mode=config.operating_mode,
        input_sha256=decoded.sha256,
        input_format=decoded.format,
        input_width=decoded.width,
        input_height=decoded.height,
        checkpoint_name=checkpoint.name,
        checkpoint_sha256=checkpoint_digest,
        runtime_device=engine.device.type.upper(),
        settings=settings,
    )
    csv_content = measurements_csv(artifacts.measurements)
    geojson_content = measurements_geojson(
        result["instances"],
        artifacts.measurements,
        provenance,
        qc=qc_report,
        spatial=spatial,
    )
    pdf_content = analysis_pdf(
        decoded.pixels,
        artifacts.overlay,
        result["mask"],
        count,
        provenance,
        qc=qc_report,
    )
    audit_receipt = audit_analysis(
        config,
        actor,
        provenance,
        result["instances"],
        count,
        csv_content,
        pdf_content,
    )
    foreground_score = (np.clip(result["mask"], 0, 1) * 255).astype(np.uint8)
    images_payload: dict[str, str | None] = {
        "overlay": encode_png(artifacts.overlay),
        "foreground_score": encode_png(foreground_score),
        "instances": encode_png(color_map(result["instances"], cv2.COLORMAP_TURBO)),
        "distance": encode_png(color_map(result["dist_map"], cv2.COLORMAP_TURBO)),
        "tta_disagreement": (
            encode_png(color_map(result["tta_disagreement"], cv2.COLORMAP_MAGMA))
            if use_tta
            else None
        ),
    }
    hover_payload: dict[str, object] = {}
    if "hv_map" in result:
        hv_map = np.asarray(result["hv_map"], dtype=np.float32)
        if hv_map.ndim == 3 and hv_map.shape[0] == 2:
            hv_rgb = np.zeros((hv_map.shape[1], hv_map.shape[2], 3), dtype=np.uint8)
            hv_rgb[..., 0] = np.clip((hv_map[0] + 1.0) * 127.5, 0, 255).astype(np.uint8)
            hv_rgb[..., 1] = np.clip((hv_map[1] + 1.0) * 127.5, 0, 255).astype(np.uint8)
            hv_mag = np.clip(np.hypot(hv_map[0], hv_map[1]) / np.sqrt(2.0), 0.0, 1.0)
            hv_rgb[..., 2] = (hv_mag * 255.0).astype(np.uint8)
            images_payload["hv_map"] = encode_png(hv_rgb)
            hover_payload["hv_range"] = {
                "horizontal": [float(hv_map[0].min()), float(hv_map[0].max())],
                "vertical": [float(hv_map[1].min()), float(hv_map[1].max())],
            }
    if "type_map" in result:
        type_map = np.asarray(result["type_map"], dtype=np.int32)
        colored_types = color_map(type_map, cv2.COLORMAP_TURBO)
        colored_types[type_map == 0] = 0
        images_payload["type_map"] = encode_png(colored_types)
        instances_arr = np.asarray(result["instances"])
        type_counts: dict[str, int] = {}
        fg = instances_arr > 0
        if np.any(fg):
            inst_ids, first_idx = np.unique(instances_arr[fg], return_index=True)
            del inst_ids
            fg_types = type_map[fg][first_idx]
            classes, counts = np.unique(fg_types[fg_types > 0], return_counts=True)
            type_counts = {str(int(c)): int(n) for c, n in zip(classes, counts, strict=True)}
        hover_payload["type_counts"] = type_counts
    if "type_probs" in result:
        type_probs = np.asarray(result["type_probs"], dtype=np.float32)
        if type_probs.ndim == 3 and type_probs.shape[0] >= 2:
            images_payload["type_confidence"] = encode_png(
                (np.clip(type_probs[1:].max(axis=0), 0.0, 1.0) * 255.0).astype(np.uint8)
            )
            hover_payload["mean_type_probs"] = [
                float(channel.mean()) for channel in type_probs
            ]

    response: dict[str, object] = {
        "analysis_id": analysis_id,
        "provenance": provenance.as_dict(),
        "audit_receipt": audit_receipt,
        "settings": settings,
        "qc": qc_report,
        "metrics": {
            "nucleus_count": count,
            "mean_area_px": mean_area,
            "mean_tta_disagreement": (
                float(result["tta_disagreement"].mean()) if use_tta else None
            ),
        },
        "images": images_payload,
        "measurements": artifacts.measurements,
        "downloads": {
            "csv": base64.b64encode(csv_content).decode("ascii"),
            "geojson": base64.b64encode(geojson_content).decode("ascii"),
            "pdf": base64.b64encode(pdf_content).decode("ascii"),
            "provenance_json": base64.b64encode(provenance.to_json()).decode("ascii"),
        },
    }
    if hover_payload:
        response["hover"] = hover_payload
    return response
