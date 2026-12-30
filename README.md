# Attn-Dist-Net

[[https://github.com/VampFay/attn-dist-net/actions/workflows/quality.yml/badge.svg]](https://github.com/VampFay/attn-dist-net/actions/workflows/quality.yml)
[[https://img.shields.io/badge/Hugging%20Face-v5%20Weights-FFD21E.svg]](https://huggingface.co/faywho/attn-dist-net-v5-pannuke)
[[https://img.shields.io/badge/License-MIT-blue.svg]](LICENSE)
[[https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg]](pyproject.toml)
[[https://img.shields.io/badge/Tests-192%20passed-brightgreen.svg]](tests/)
[[https://img.shields.io/badge/Container-Distroless%2065532%3A65532-2496ED.svg]](Dockerfile)
[[https://img.shields.io/badge/Security-CodeQL%20%7C%20Trivy%20%7C%20CycloneDX%20SBOM-0A7BBB.svg]](SECURITY.md)

Multi-task nuclei instance segmentation, 5-class nuclear typing (`Neoplastic`, `Inflammatory`,
`Connective`, `Dead`, `Epithelial`), and interactive Explainable AI (XAI) workstation for H&E
histopathology patches.

> Research use only. This software is not a medical device and must not be used for primary
> clinical diagnosis, treatment, or patient-management decisions.

## Pretrained Weights

Verified v5 weights (`model.safetensors`, `model.onnx` with `5.13e-10` CPU parity against PyTorch,
and `config.json`) are published on Hugging Face Hub:
**[faywho/attn-dist-net-v5-pannuke](https://huggingface.co/faywho/attn-dist-net-v5-pannuke)**
(checkpoint SHA-256: `a0804db6ccf2be57ebd4f4659698309632b9de92397004b149e76711e40c5b79`).

## PanNuke Fold-3 Benchmarks (`n = 2,722` Held-Out Patches)

Trained on PanNuke Fold 1, postprocessing calibrated strictly on Fold 2 (`mask_threshold=0.6`,
`peak_threshold=0.45`, `min_size=30`, `gaussian_sigma=1.0`, `peak_window_size=7`), and evaluated
once on untouched Fold 3 with 8-view D4 test-time augmentation.

| Metric | v5 (`ConvNeXtV2-Tiny` HoVer-Attn) | v4 (`ConvNeXtV2-Tiny` HoVer-Attn) | v2 Baseline (`EfficientNet-B0`, uncal.) |
| :--- | :---: | :---: | :---: |
| **Pooled tissue `bPQ`** | **0.6628** | 0.6553 | — |
| **5-class `mPQ`** | **0.4578** | 0.4404 | — |
| **Patch `Dice`** | **0.8417** `[0.8374, 0.8461]` | 0.8417 | 0.8248 |
| **Patch `IoU`** | **0.7401** `[0.7354, 0.7452]` | 0.7400 | 0.7181 |
| **Patch `AJI+`** | **0.6850** `[0.6797, 0.6905]` | 0.6816 | 0.4811 |
| **Patch `PQ`** | **0.6434** `[0.6378, 0.6494]` | 0.6370 | 0.3971 |
| **Detection F1 (`RQ`)** | **0.7732** | 0.7681 | 0.5178 |
| **Segmentation Quality (`SQ`)** | **0.8174** | 0.8140 | 0.7365 |
| **Count MAE** | **4.29** | 4.64 | — |

Per-class Fold-3 `PQ` (v5): **Neoplastic `0.5719`**, **Inflammatory `0.5030`**, **Epithelial
`0.4989`**, **Connective `0.4701`**, **Dead `0.0887`**. For context, published 3-fold CV averages
on PanNuke are `bPQ 0.659 / mPQ 0.463` (HoVer-Net) and `bPQ 0.651 / mPQ 0.473-0.477` (HoVer-NeXt
Tiny); note that 3-fold CV and Fold 1->2->3 single-split protocols are not strictly identical.

Historical v2 baseline hashes and Fold-2 calibration evidence remain documented in
`docs/BASELINE.md` and `docs/POSTPROCESSING.md`.

## Architecture & Workstation

`HoVer-Attn-v4` pairs a `tu-convnextv2_tiny.fcmae_ft_in22k_in1k` encoder with an attention-gated
decoder and three task heads: nuclear foreground (`NP`), horizontal/vertical center-of-mass
gradients (`HV`), and 5-class nuclear typing (`NT`) trained with class-weighted focal supervision.

```mermaid
flowchart LR
    A[H&E RGB patch] --> B[ConvNeXtV2-Tiny encoder]
    B --> C[Attention-gated decoder]
    C --> D[Foreground score]
    C --> E[HV gradient field]
    C --> F[5-class type logits]
    D --> G[Boundary-aware watershed]
    E --> G
    G --> H[Instances, XAI & morphometry]
    F --> H
```

The FastAPI + React workstation provides:

- **Colorblind-safe Okabe-Ito 5-class overlays** with adjustable opacity, **Space** raw-H&E peek,
  and a draggable **Split-Curtain** H&E comparison mode (`S`).
- **XAI & uncertainty triage**: pixel-level Neoplastic probability and normalized Shannon entropy
  heatmaps, click-on-nucleus 5-class probability inspection, and a low-confidence review queue
  (`[`, `]`) separating count fraction from area fraction.
- **Pre-analytic QC & exports**: Laplacian focus variance, blank-glass and fold artifact flags,
  plus CSV, QuPath-compatible GeoJSON, provenance JSON, and two-page PDF reports.

## Local Setup

Python 3.10-3.13 and Node.js 20 or newer are supported. Python 3.11 and 3.12, plus Node.js 22,
are exercised in CI; the minimal production runtime uses Python 3.12.

```bash
chmod +x setup.sh
./setup.sh
```

Other commands:

```bash
./setup.sh doctor
./setup.sh check
./setup.sh prepare-data
./setup.sh evaluate outputs_v5_hover/checkpoints/best_calibrated.pt --tta --tta-mode d4 --batch-size 2
./setup.sh sbom outputs_v5_hover/release/sbom.cdx.json
```

## Data

`./setup.sh prepare-data` streams the pinned `MedOtter/PanNuke` mirror revision and writes
memory-mapped arrays under `data/pannuke/` (~4 GiB free, or ~2.7 GiB with `--no-distances`).
PanNuke is licensed CC BY-NC-SA 4.0; its data and derived weights are non-commercial artifacts.

## Controlled Validation & Deployment

The production container serves the compiled React workstation and FastAPI under one origin and
refuses readiness (`/api/ready`) until a compatible checkpoint is validated.

```bash
docker build -t attn-dist-net .
docker run --rm -p 8000:8000 \
  --read-only --tmpfs /tmp:size=256m \
  -v "$PWD/outputs_v5_hover/checkpoints/best_calibrated.pt:/models/best_calibrated.pt:ro" \
  -e ATTNDIST_CHECKPOINT=/models/best_calibrated.pt \
  attn-dist-net
```

Controlled-operation safeguards, audit logging, and validation protocols are documented in
`docs/medical-device/DEPLOYMENT_AND_OPERATIONS.md` and
`docs/medical-device/model-data/PERFORMANCE_VALIDATION_PROTOCOL.md`.

## Repository

```text
api.py          inference and reporting API
web/            React + TypeScript XAI workstation
src/            models, training, inference, XAI, metrics, reporting, HF/ONNX export
scripts/        dataset prep, Fold-2 tuning, live training console, HF export
tests/          unit, API, Apple Silicon, and v4/v5 regression tests
```

## Contributors

fay (VampFay), Aurora Sabu Rangan, and Alan Joseph.

## License

Project code is released under the MIT License. Dataset, pretrained encoder, and derived model
weights retain their own licenses and citation requirements.
