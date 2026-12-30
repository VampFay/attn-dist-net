from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np

from src.utils.metrics import (
    calculate_clinical_instance_metrics,
    calculate_metrics,
    multiclass_pq,
    pooled_tissue_pq,
)


def sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def bootstrap_interval(values: list[float], seed: int, samples: int = 2000) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    array = np.asarray(values)
    generator = np.random.default_rng(seed)
    means = generator.choice(array, size=(samples, len(array)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_metric_rows(
    rows: Sequence[Mapping[str, float | int | None]],
    seed: int,
    samples: int = 2000,
) -> dict[str, dict[str, float | tuple[float, float] | None]]:
    if not rows:
        return {}
    metric_names = [name for name in rows[0] if name != "index"]
    summary: dict[str, dict[str, float | tuple[float, float] | None]] = {}
    for name in metric_names:
        values = [float(value) for row in rows if (value := row[name]) is not None]
        if not values:
            summary[name] = {"mean": None, "std": None, "ci95": None}
            continue
        summary[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "ci95": bootstrap_interval(values, seed, samples=samples),
        }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on the untouched test split"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs_v2/evaluation"))
    parser.add_argument("--tta", action="store_true")
    parser.add_argument(
        "--tta-mode",
        choices=["none", "flip4", "d4"],
        default=None,
        help="Explicit TTA mode ('none', 'flip4', or 8-view 'd4'); overrides --tta when set",
    )
    parser.add_argument("--limit", type=int, help="Optional smoke-test limit")
    parser.add_argument("--mask-threshold", type=float)
    parser.add_argument("--peak-threshold", type=float)
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--gaussian-sigma", type=float)
    parser.add_argument("--peak-window-size", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def postprocess_prediction_maps(
    maps: Mapping[str, np.ndarray],
    postprocessing: object,
    *,
    is_hover: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode predicted model maps into instance labels (and optional HoVer class map)."""
    from src.inference import (
        PostprocessConfig,
        assign_instance_types,
        filter_instances_by_class_min_size,
        postprocess_hover_instances,
        postprocess_instances,
    )

    assert isinstance(postprocessing, PostprocessConfig)
    if is_hover:
        pred_instances = postprocess_hover_instances(
            maps["mask"],
            maps["hv_map"],
            postprocessing.mask_threshold,
            postprocessing.peak_threshold,
            postprocessing.min_size,
            postprocessing.gaussian_sigma,
            postprocessing.peak_window_size,
            boundary_weight=postprocessing.boundary_weight,
            fill_holes=postprocessing.fill_holes,
            fixed_sobel_scale=postprocessing.fixed_sobel_scale,
        )
        pred_types = (
            assign_instance_types(pred_instances, maps["type_probs"])
            if "type_probs" in maps
            else None
        )
        if pred_types is not None and postprocessing.class_min_sizes is not None:
            pred_instances, pred_types = filter_instances_by_class_min_size(
                pred_instances, pred_types, postprocessing.class_min_sizes
            )
        return pred_instances, pred_types
    pred_instances = postprocess_instances(
        maps["mask"],
        maps["dist_map"],
        postprocessing.mask_threshold,
        postprocessing.peak_threshold,
        postprocessing.min_size,
        postprocessing.gaussian_sigma,
        postprocessing.peak_window_size,
    )
    return pred_instances, None


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be a positive integer")

    import torch
    from tqdm import tqdm

    from src.config import Config, select_device
    from src.inference import AttnDistInference, PostprocessConfig
    from src.training.data import official_fold_split

    config = Config()
    images = np.load(config.data_dir / "images.npy", mmap_mode="r")
    instances = np.load(config.data_dir / "instances.npy", mmap_mode="r")
    folds = np.load(config.data_dir / "folds.npy", mmap_mode="r")
    tissues_path = config.data_dir / "tissues.npy"
    tissues = np.load(tissues_path, mmap_mode="r") if tissues_path.is_file() else None
    types_path = config.data_dir / "instance_types.npy"
    instance_types = np.load(types_path, mmap_mode="r") if types_path.is_file() else None
    _, _, test_ids = official_fold_split(
        folds, config.train_fold, config.validation_fold, config.test_fold
    )
    if args.limit:
        test_ids = test_ids[: args.limit]
    engine = AttnDistInference.from_checkpoint(args.checkpoint, select_device())
    postprocessing = PostprocessConfig(
        mask_threshold=engine.postprocess.mask_threshold
        if args.mask_threshold is None
        else args.mask_threshold,
        peak_threshold=engine.postprocess.peak_threshold
        if args.peak_threshold is None
        else args.peak_threshold,
        min_size=engine.postprocess.min_size if args.min_size is None else args.min_size,
        gaussian_sigma=engine.postprocess.gaussian_sigma
        if args.gaussian_sigma is None
        else args.gaussian_sigma,
        peak_window_size=engine.postprocess.peak_window_size
        if args.peak_window_size is None
        else args.peak_window_size,
        boundary_weight=engine.postprocess.boundary_weight,
        fill_holes=engine.postprocess.fill_holes,
        fixed_sobel_scale=engine.postprocess.fixed_sobel_scale,
        class_min_sizes=engine.postprocess.class_min_sizes,
    )
    tta_mode = cast(
        Literal["none", "flip4", "d4"] | None,
        args.tta_mode,
    )
    effective_tta = tta_mode if tta_mode is not None else ("flip4" if args.tta else "none")
    rows: list[dict[str, float | int | None]] = []
    truth_maps: list[np.ndarray] = []
    pred_maps: list[np.ndarray] = []
    truth_type_maps: list[np.ndarray] = []
    pred_type_maps: list[np.ndarray] = []
    tissue_labels: list[int] = []
    for offset in tqdm(range(0, len(test_ids), args.batch_size), desc="test evaluation"):
        chunk_ids = test_ids[offset : offset + args.batch_size]
        maps_batch = engine.predict_maps_batch(
            [images[int(index)] for index in chunk_ids],
            use_tta=args.tta,
            tta_mode=tta_mode,
            batch_size=args.batch_size,
        )
        for index, maps in zip(chunk_ids, maps_batch, strict=True):
            pred_instances, pred_types = postprocess_prediction_maps(
                maps, postprocessing, is_hover=engine.is_hover_model
            )
            truth = instances[int(index)]
            binary = (truth > 0).astype(np.uint8)
            semantic = calculate_metrics(binary, maps["mask"] >= postprocessing.mask_threshold)
            instance_metrics, _ = calculate_clinical_instance_metrics(truth, pred_instances)
            rows.append({"index": int(index), **semantic, **asdict(instance_metrics)})
            if tissues is not None:
                truth_maps.append(truth)
                pred_maps.append(pred_instances)
                tissue_labels.append(int(tissues[int(index)]))
                if instance_types is not None and pred_types is not None:
                    truth_type_maps.append(instance_types[int(index)])
                    pred_type_maps.append(pred_types)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "evaluation_scope": "official_test_fold" if args.limit is None else "smoke_test_subset",
        "created_at": datetime.now(UTC).isoformat(),
        "checkpoint": {
            "file": args.checkpoint.name,
            "sha256": sha256(args.checkpoint),
        },
        "test_samples": len(rows),
        "inference_unit": "image_patch",
        "confidence_interval_unit": "image_patch_research_only",
        "medical_evidence_warning": (
            "Patch-level intervals are not patient/slide-level clinical evidence."
        ),
        "fold_protocol": {
            "train": config.train_fold,
            "validation": config.validation_fold,
            "test": config.test_fold,
        },
        "settings": {
            "model_type": "hover" if engine.is_hover_model else "distance",
            "tta": effective_tta != "none",
            "tta_mode": effective_tta,
            **postprocessing.as_dict(),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(engine.device),
        },
        "metrics": summarize_metric_rows(rows, config.seed),
    }
    if tissues is not None and truth_maps:
        summary["pooled_tissue_metrics"] = pooled_tissue_pq(truth_maps, pred_maps, tissue_labels)
        if truth_type_maps and pred_type_maps:
            summary["multiclass_tissue_metrics"] = multiclass_pq(
                truth_maps, truth_type_maps, pred_maps, pred_type_maps, tissue_labels
            )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
