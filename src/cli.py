from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from src.config import select_device
from src.inference import AttnDistInference, postprocess_instances
from src.input_validation import decode_image
from src.provenance import AnalysisProvenance
from src.qc import assess_image_qc
from src.reporting import (
    build_artifacts,
    measurements_csv,
    measurements_geojson,
    spatial_morphology,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def collect_inputs(paths: Sequence[Path]) -> list[Path]:
    discovered: list[Path] = []
    for path in paths:
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    discovered.append(child)
        elif path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported image extension: {path}")
            discovered.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    return discovered


def analyze_paths(
    inputs: Sequence[Path],
    *,
    checkpoint: Path,
    output_dir: Path,
    use_tta: bool = False,
    batch_size: int = 8,
    max_pixels: int = 16_777_216,
    formats: Sequence[str] = ("csv", "geojson", "json"),
    engine: AttnDistInference | None = None,
) -> list[dict[str, object]]:
    files = collect_inputs(inputs)
    if not files:
        raise ValueError("No supported PNG/JPEG/TIFF images found in inputs")
    checkpoint_bytes = checkpoint.read_bytes()
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    inference = engine or AttnDistInference.from_checkpoint_bytes(
        checkpoint_bytes, select_device()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    decoded_items = [
        decode_image(path.read_bytes(), CONTENT_TYPES[path.suffix.lower()], max_pixels)
        for path in files
    ]
    maps_list = inference.predict_maps_batch(
        [item.pixels for item in decoded_items],
        use_tta=use_tta,
        batch_size=batch_size,
    )

    summaries: list[dict[str, object]] = []
    requested = {item.strip().lower() for item in formats}
    settings = {"use_tta": use_tta, **inference.postprocess.as_dict()}

    for path, decoded, maps in zip(files, decoded_items, maps_list, strict=True):
        instances = postprocess_instances(
            maps["mask"],
            maps["dist_map"],
            inference.postprocess.mask_threshold,
            inference.postprocess.peak_threshold,
            inference.postprocess.min_size,
            inference.postprocess.gaussian_sigma,
            inference.postprocess.peak_window_size,
        )
        artifacts = build_artifacts(decoded.pixels, instances)
        qc_report = assess_image_qc(decoded.pixels)
        spatial = spatial_morphology(decoded.pixels, instances)
        provenance = AnalysisProvenance.create(
            analysis_id=path.stem[:64] or "CLI-BATCH",
            release_id="cli-research",
            operating_mode="research",
            input_sha256=decoded.sha256,
            input_format=decoded.format,
            input_width=decoded.width,
            input_height=decoded.height,
            checkpoint_name=checkpoint.name,
            checkpoint_sha256=checkpoint_sha256,
            runtime_device=inference.device.type.upper(),
            settings=settings,
        )
        stem = path.stem
        if "csv" in requested:
            (output_dir / f"{stem}_measurements.csv").write_bytes(
                measurements_csv(artifacts.measurements)
            )
        if "geojson" in requested:
            (output_dir / f"{stem}_nuclei.geojson").write_bytes(
                measurements_geojson(
                    instances,
                    artifacts.measurements,
                    provenance,
                    qc=qc_report,
                    spatial=spatial,
                )
            )
        if "overlay" in requested:
            Image.fromarray(artifacts.overlay).save(output_dir / f"{stem}_overlay.png")
        record: dict[str, object] = {
            "file": str(path),
            "nucleus_count": len(artifacts.measurements),
            "qc": qc_report,
            "provenance": provenance.as_dict(),
        }
        if "json" in requested:
            (output_dir / f"{stem}_summary.json").write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
        summaries.append(record)
    return summaries


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Batch nuclei segmentation CLI with QuPath GeoJSON and QC exports",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="Run batch patch analysis")
    analyze.add_argument("inputs", nargs="+", type=Path, help="Image files or directories")
    analyze.add_argument("--checkpoint", required=True, type=Path)
    analyze.add_argument("--output", required=True, type=Path)
    analyze.add_argument("--tta", action="store_true")
    analyze.add_argument("--batch-size", type=int, default=8)
    analyze.add_argument("--max-pixels", type=int, default=16_777_216)
    analyze.add_argument(
        "--formats",
        default="csv,geojson,json",
        help="Comma-separated outputs: csv,geojson,json,overlay",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "analyze":
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        results = analyze_paths(
            args.inputs,
            checkpoint=args.checkpoint,
            output_dir=args.output,
            use_tta=args.tta,
            batch_size=args.batch_size,
            max_pixels=args.max_pixels,
            formats=[item for item in args.formats.split(",") if item.strip()],
        )
        print(json.dumps({"processed": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
