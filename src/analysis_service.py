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

CELL_CLASS_NAMES: dict[int, str] = {
    1: "Neoplastic",
    2: "Inflammatory",
    3: "Connective",
    4: "Dead",
    5: "Epithelial",
}

OKABE_ITO_PALETTE: dict[int, np.ndarray] = {
    1: np.array([213, 94, 0], dtype=np.float32),
    2: np.array([86, 180, 233], dtype=np.float32),
    3: np.array([0, 158, 115], dtype=np.float32),
    4: np.array([230, 159, 0], dtype=np.float32),
    5: np.array([0, 114, 178], dtype=np.float32),
}

PANNUKE_FOLD3_BENCHMARK: dict[str, object] = {
    "dataset": "PanNuke Fold-3 Held-Out (8-view D4 TTA)",
    "n_patches": 2722,
    "bpq": 0.6628,
    "mpq": 0.4578,
    "neoplastic_pq": 0.5719,
    "dice": 0.8417,
    "aji_plus": 0.6850,
    "detection_f1": 0.7732,
    "disclaimer": (
        "Historical held-out validation benchmark only; not per-slide diagnostic accuracy."
    ),
}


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
    normalized = (
        ((finite - minimum) * (255.0 / span)).astype(np.uint8)
        if span
        else np.zeros(finite.shape, dtype=np.uint8)
    )
    colored = cv2.applyColorMap(normalized, palette)
    return np.asarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


def blend_heatmap_on_he(
    pixels: np.ndarray,
    values: np.ndarray,
    palette: int,
    alpha_floor: float = 0.08,
    max_alpha: float = 0.72,
) -> np.ndarray:
    vals = np.clip(np.nan_to_num(values.astype(np.float32), copy=False), 0.0, 1.0)
    u8 = (vals * 255.0).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(u8, palette), cv2.COLOR_BGR2RGB).astype(np.float32)
    alpha = np.where(vals >= alpha_floor, vals * max_alpha, 0.0)[..., None]
    base = pixels.astype(np.float32)
    blended = base * (1.0 - alpha) + heat * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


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
            if float(np.ptp(result["dist_map"])) < 1e-6:
                radial_dist = np.where(
                    result["mask"] >= postprocessing.mask_threshold,
                    1.0 - hv_mag,
                    0.0,
                )
                images_payload["distance"] = encode_png(
                    color_map(radial_dist, cv2.COLORMAP_TURBO)
                )
            hover_payload["hv_range"] = {
                "horizontal": [float(hv_map[0].min()), float(hv_map[0].max())],
                "vertical": [float(hv_map[1].min()), float(hv_map[1].max())],
            }

    enriched_measurements: list[dict[str, object]] = [
        {
            **row,
            "circularity": round(
                min(
                    1.0,
                    float(
                        4.0 * np.pi * row["area_px"] / max(float(row["perimeter_px"]) ** 2, 1e-6)
                    ),
                ),
                4,
            ),
        }
        for row in artifacts.measurements
    ]

    xai_payload: dict[str, object] | None = None
    instances_arr = np.asarray(result["instances"], dtype=np.int32)

    if "type_map" in result:
        type_map = np.asarray(result["type_map"], dtype=np.int32)
        blended = decoded.pixels.astype(np.float32) * 0.50
        for cid, col in OKABE_ITO_PALETTE.items():
            mask_c = type_map == cid
            if np.any(mask_c):
                blended[mask_c] = 0.38 * decoded.pixels[mask_c].astype(np.float32) + 0.62 * col
        images_payload["type_map"] = encode_png(np.clip(blended, 0, 255).astype(np.uint8))

    if "type_probs" in result:
        type_probs = np.asarray(result["type_probs"], dtype=np.float32)
        if type_probs.ndim == 3 and type_probs.shape[0] >= 6:
            fg_probs = np.clip(type_probs[1:6], 0.0, 1.0)
            fg_sum = np.maximum(fg_probs.sum(axis=0, keepdims=True), 1e-7)
            fg_norm = fg_probs / fg_sum
            fg_mask = instances_arr > 0

            neo_prob_map = np.where(fg_mask, fg_norm[0], 0.0)
            entropy_map = (
                -np.sum(fg_norm * np.log(np.clip(fg_norm, 1e-7, 1.0)), axis=0) / np.log(5.0)
            )
            entropy_map = np.where(fg_mask, np.clip(entropy_map, 0.0, 1.0), 0.0)

            images_payload["type_confidence"] = encode_png(
                (np.clip(fg_probs.max(axis=0), 0.0, 1.0) * 255.0).astype(np.uint8)
            )
            images_payload["xai_neoplastic"] = encode_png(
                blend_heatmap_on_he(decoded.pixels, neo_prob_map, cv2.COLORMAP_INFERNO)
            )
            images_payload["xai_uncertainty"] = encode_png(
                blend_heatmap_on_he(decoded.pixels, entropy_map, cv2.COLORMAP_MAGMA)
            )
            hover_payload["mean_type_probs"] = [float(channel.mean()) for channel in type_probs]

            type_counts: dict[str, int] = {str(c): 0 for c in range(1, 6)}
            type_areas: dict[str, int] = {str(c): 0 for c in range(1, 6)}
            neo_areas: list[float] = []
            neo_confs: list[float] = []
            all_confs: list[float] = []
            all_entropies: list[float] = []
            triage_candidates: list[tuple[float, int]] = []
            flagged_uncertain = 0
            flagged_borderline_neo = 0

            for row in enriched_measurements:
                iid = int(float(str(row["instance_id"])))
                mask_i = instances_arr == iid
                if not np.any(mask_i):
                    continue
                mean_fg = fg_norm[:, mask_i].mean(axis=1)
                mean_fg = mean_fg / max(float(mean_fg.sum()), 1e-7)
                pred_idx = int(np.argmax(mean_fg))
                pred_cid = pred_idx + 1
                conf = float(mean_fg[pred_idx])
                ent = float(-np.sum(mean_fg * np.log(np.clip(mean_fg, 1e-7, 1.0))) / np.log(5.0))
                neo_p = float(mean_fg[0])

                is_uncertain = conf < 0.65 or ent > 0.50
                is_borderline_neo = (not is_uncertain) and (0.30 <= neo_p < 0.65)
                if is_uncertain:
                    xai_flag = "uncertain"
                    flagged_uncertain += 1
                    triage_candidates.append((conf - 0.25 * ent, iid))
                elif is_borderline_neo:
                    xai_flag = "borderline_neoplastic"
                    flagged_borderline_neo += 1
                    triage_candidates.append((conf, iid))
                else:
                    xai_flag = "clear"

                row["cell_type_id"] = pred_cid
                row["cell_type"] = CELL_CLASS_NAMES[pred_cid]
                row["confidence"] = round(conf, 4)
                row["entropy_norm"] = round(ent, 4)
                row["neoplastic_prob"] = round(neo_p, 4)
                row["class_probs"] = [round(float(p), 4) for p in mean_fg]
                row["xai_flag"] = xai_flag

                type_counts[str(pred_cid)] += 1
                area_px = int(float(str(row["area_px"])))
                type_areas[str(pred_cid)] += area_px
                all_confs.append(conf)
                all_entropies.append(ent)
                if pred_cid == 1:
                    neo_areas.append(float(area_px))
                    neo_confs.append(conf)

            hover_payload["type_counts"] = {k: v for k, v in type_counts.items() if v > 0}
            total_area = sum(type_areas.values())
            neo_count = type_counts["1"]
            inf_count = type_counts["2"]
            triage_candidates.sort(key=lambda item: item[0])

            xai_payload = {
                "regulatory_notice": (
                    "For Research Use Only. Not for use in primary clinical diagnosis."
                ),
                "neoplastic_count": neo_count,
                "neoplastic_count_pct": round((neo_count / count) * 100.0, 2) if count else 0.0,
                "neoplastic_area_pct": round((type_areas["1"] / total_area) * 100.0, 2)
                if total_area > 0
                else 0.0,
                "neoplastic_to_inflammatory_ratio": round(neo_count / inf_count, 2)
                if inf_count > 0
                else (float(neo_count) if neo_count > 0 else 0.0),
                "pleomorphism_area_cv": round(
                    float(np.std(neo_areas) / max(float(np.mean(neo_areas)), 1e-6)), 3
                )
                if len(neo_areas) >= 2
                else 0.0,
                "mean_confidence": round(float(np.mean(all_confs)), 4) if all_confs else 0.0,
                "neoplastic_mean_confidence": round(float(np.mean(neo_confs)), 4)
                if neo_confs
                else None,
                "mean_entropy_norm": round(float(np.mean(all_entropies)), 4)
                if all_entropies
                else 0.0,
                "flagged_uncertain_count": flagged_uncertain,
                "flagged_borderline_neoplastic_count": flagged_borderline_neo,
                "triage_ids": [iid for _, iid in triage_candidates[:50]],
                "benchmark_reference": PANNUKE_FOLD3_BENCHMARK,
            }
    elif "type_map" in result:
        type_map = np.asarray(result["type_map"], dtype=np.int32)
        type_counts_fallback: dict[str, int] = {}
        fg = instances_arr > 0
        if np.any(fg):
            inst_ids, first_idx = np.unique(instances_arr[fg], return_index=True)
            del inst_ids
            fg_types = type_map[fg][first_idx]
            classes, counts = np.unique(fg_types[fg_types > 0], return_counts=True)
            type_counts_fallback = {
                str(int(c)): int(n) for c, n in zip(classes, counts, strict=True)
            }
        hover_payload["type_counts"] = type_counts_fallback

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
        "measurements": enriched_measurements,
        "downloads": {
            "csv": base64.b64encode(csv_content).decode("ascii"),
            "geojson": base64.b64encode(geojson_content).decode("ascii"),
            "pdf": base64.b64encode(pdf_content).decode("ascii"),
            "provenance_json": base64.b64encode(provenance.to_json()).decode("ascii"),
        },
    }
    if hover_payload:
        response["hover"] = hover_payload
    if xai_payload is not None:
        response["xai"] = xai_payload
    return response
