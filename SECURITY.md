# Security Policy

> Research use only. This repository is not an approved or cleared medical device. Controlled clinical deployment remains blocked by [`./setup.sh release-gate`](setup.sh) and [`docs/medical-device/RELEASE_READINESS.json`](docs/medical-device/RELEASE_READINESS.json).

## Supported Scope

Security updates target the `main` branch of `VampFay/attn-dist-net`, covering the Python inference/training codebase, FastAPI service (`api.py`), React/Vite web interface (`web/`), dependency locks (`uv.lock`, `requirements.lock`, `web/package-lock.json`), and container build (`Dockerfile`).

## Reporting a Vulnerability

Please report suspected vulnerabilities privately through **GitHub Security Advisories**:

- Submit a private report at <https://github.com/VampFay/attn-dist-net/security/advisories/new>.
- Do **not** open public GitHub issues, pull requests, or discussions for undisclosed security vulnerabilities.
- Do **not** include patient data, protected health information (PHI), or real credentials in any report or reproduction artifact.

Please include:

- Affected component, file path, endpoint, or dependency.
- Step-by-step reproduction instructions or a minimal proof of concept.
- Potential security impact (for example, unauthenticated access, path traversal, resource exhaustion, or container escape) and any suggested mitigation.

Maintainers will acknowledge private reports, assess severity and scope confidentially, and coordinate remediation and advisory publication once a fix is verified.

## Automated Security Controls

The repository enforces automated security checks in [`.github/workflows/quality.yml`](.github/workflows/quality.yml) and runtime code:

- **Static Analysis (SAST):** SHA-pinned GitHub CodeQL (`security-extended` queries) runs on both `python` and `javascript-typescript` on every push and pull request.
- **Dependency Auditing:**
  - `pip-audit --local` and strict hash-locked OSV audits (`scripts/generate_sbom.py` against `requirements.lock` via `./setup.sh sbom`) check Python dependencies.
  - `npm audit --prefix web --audit-level=high` checks frontend dependencies.
  - Hash-locked dependencies (`uv.lock`, `requirements.lock`, `web/package-lock.json`) are verified on every push and pull request via `pip-audit`, OSV SBOM checks, Trivy, and `npm audit`.
- **Container and Repository Scanning:** SHA-pinned Trivy (`aquasecurity/trivy-action`, v0.36.0) gates CI on `CRITICAL` and `HIGH` container OS/library vulnerabilities (`ignore-unfixed: false`) and scans the repository filesystem for misconfigurations and secrets.
- **CycloneDX SBOM Generation:** Both the locked Python runtime (`./setup.sh sbom`, producing a CycloneDX JSON document and SHA-256 `.receipt.json` bound to `requirements.lock`) and the built container image (`container-sbom.cdx.json` retained in CI) produce CycloneDX SBOMs.
- **Distroless `65532:65532` Container:** [`Dockerfile`](Dockerfile) builds on a digest-pinned Wolfi base with exact Python 3.12 package pins, installs CPU-only Python packages via `--require-hashes`, removes `wolfi-base`, `apk-tools`, `/bin/sh`, and `/bin/busybox`, runs as numeric non-root `USER 65532:65532`, and is tested under `--read-only`.
- **Tamper-Evident Audit Trail and Runtime Safeguards:**
  - [`AuditStore`](src/provenance.py) writes append-only, hash-chained JSON records (`0o600`, thread + `fcntl.flock` locking, atomic replace + `fsync`) linking each record SHA-256 and `.chain-head`.
  - Controlled mode (`ATTNDIST_OPERATING_MODE=controlled` in [`src/runtime.py`](src/runtime.py)) enforces a non-development release ID, approved checkpoint SHA-256 verification, HTTPS origins, and constant-time bearer token validation (`>= 32` characters).
  - [`RequestBodyLimitMiddleware`](src/http_limits.py) bounds total upload sizes before multipart parsing, [`decode_image`](src/input_validation.py) verifies declared vs decoded formats and pixel/single-frame limits, and checkpoint loading uses `weights_only=True`.

## Additional Security Documentation

- Controlled cybersecurity architecture and threat requirements: [`docs/medical-device/CYBERSECURITY.md`](docs/medical-device/CYBERSECURITY.md)
- Privacy and cybersecurity operations plan: [`docs/medical-device/privacy-security/PRIVACY_CYBERSECURITY_OPERATIONS.md`](docs/medical-device/privacy-security/PRIVACY_CYBERSECURITY_OPERATIONS.md)
- Deployment topology and qualification controls: [`docs/medical-device/DEPLOYMENT_AND_OPERATIONS.md`](docs/medical-device/DEPLOYMENT_AND_OPERATIONS.md)
