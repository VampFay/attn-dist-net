from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.hf_hub import export_hf_bundle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained Attn-Dist-Net checkpoint to a Hugging Face Hub bundle"
    )
    parser.add_argument("checkpoint", type=Path, help="Path to best_pq.pt / best_mpq.pt checkpoint")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs_v4/hf_bundle"),
        help="Destination folder for model.safetensors, config.json, model.onnx, and README.md",
    )
    parser.add_argument(
        "--repo-id",
        default="VampFay/attn-dist-net-v4-pannuke",
        help="Target Hugging Face Hub repository ID",
    )
    parser.add_argument(
        "--skip-onnx",
        action="store_true",
        help="Skip exporting and validating model.onnx",
    )
    parser.add_argument(
        "--eval-summary",
        type=Path,
        help="Optional evaluate.py summary.json to embed official Fold-3 bPQ/mPQ in the Model Card",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the exported bundle folder to Hugging Face Hub via HfApi.upload_folder",
    )
    return parser.parse_args(argv)


def _extract_eval_metrics(summary_path: Path | None) -> dict[str, float]:
    if summary_path is None or not summary_path.is_file():
        return {}
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    extracted: dict[str, float] = {}
    pooled = payload.get("pooled_tissue_metrics", {})
    if isinstance(pooled, dict) and "bPQ" in pooled:
        extracted["bPQ"] = float(pooled["bPQ"])
    multiclass = payload.get("multiclass_tissue_metrics", {})
    if isinstance(multiclass, dict) and "mPQ" in multiclass:
        extracted["mPQ"] = float(multiclass["mPQ"])
    metrics = payload.get("metrics", {})
    if isinstance(metrics, dict):
        for src_key, dst_key in (("Dice", "Dice"), ("pq", "PQ"), ("aji_plus", "AJI+")):
            entry = metrics.get(src_key)
            if isinstance(entry, dict) and entry.get("mean") is not None:
                extracted[dst_key] = float(entry["mean"])
    return extracted


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metrics = _extract_eval_metrics(args.eval_summary)
    artifacts = export_hf_bundle(
        args.checkpoint,
        args.output_dir,
        repo_id=args.repo_id,
        export_onnx=not args.skip_onnx,
        metrics=metrics or None,
    )
    print(json.dumps({name: str(path) for name, path in artifacts.items()}, indent=2))
    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload Attn-Dist-Net v4 safetensors, ONNX, and Model Card",
        )
        print(f"Uploaded bundle to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
