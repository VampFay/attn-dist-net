from __future__ import annotations

import logging
import os
import re
import secrets
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.analysis_service import AnalysisOptions, perform_analysis
from src.config import select_device
from src.http_limits import AuthRejection, RequestAuthMiddleware, RequestBodyLimitMiddleware
from src.inference import AttnDistInference
from src.input_validation import ImageInputError, decode_image
from src.provenance import AuditStore
from src.runtime import (
    RuntimeConfig,
    RuntimeConfigurationError,
    parse_allowed_origins,
    read_verified_checkpoint,
)

LOGGER = logging.getLogger("attn_dist.api")
ROOT = Path(__file__).resolve().parent
WEB_DIST = ROOT / "web" / "dist"


def read_integer_setting(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeConfigurationError(f"{name} must be an integer.") from error
    if value < minimum:
        raise RuntimeConfigurationError(f"{name} must be at least {minimum}.")
    return value


MAX_UPLOAD_BYTES = read_integer_setting(
    "ATTNDIST_MAX_UPLOAD_BYTES", 25 * 1024 * 1024, 1
)
MAX_IMAGE_PIXELS = read_integer_setting("ATTNDIST_MAX_IMAGE_PIXELS", 2048 * 2048, 1)
MAX_MULTIPART_OVERHEAD_BYTES = read_integer_setting(
    "ATTNDIST_MAX_MULTIPART_OVERHEAD_BYTES", 256 * 1024, 0
)
CHECKPOINT_CANDIDATES = (
    Path("outputs_v5_hover/checkpoints/best_calibrated.pt"),
    Path("outputs_v5_hover/checkpoints/best_pq.pt"),
    Path("outputs_v4_hover/checkpoints/best_calibrated.pt"),
    Path("outputs_v4_hover/checkpoints/best_pq.pt"),
    Path("outputs_v3_hover/checkpoints/best_pq.pt"),
    Path("outputs_v2/checkpoints/best_iou_calibrated.pt"),
    Path("outputs_v2/checkpoints/best_iou.pt"),
    Path("outputs_v2/checkpoints/best_model.pth"),
)
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ACTOR_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@:-]{0,127}$")

_MAX_CHECKPOINT_CACHE_ENTRIES = 4
_CHECKPOINT_CACHE_LOCK = Lock()
_CHECKPOINT_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}
_CHECKPOINT_ENGINE_CACHE: dict[tuple[str, str, str], AttnDistInference] = {}
_CHECKPOINT_ERROR_CACHE: dict[tuple[str, int, int, str], Exception] = {}

_AUDIT_CACHE_LOCK = Lock()
_VERIFIED_AUDIT_DIRS: set[str] = set()


def clear_runtime_caches() -> None:
    """Clear in-process checkpoint and audit verification caches (primarily for tests)."""
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_DIGEST_CACHE.clear()
        _CHECKPOINT_ENGINE_CACHE.clear()
        _CHECKPOINT_ERROR_CACHE.clear()
    with _AUDIT_CACHE_LOCK:
        _VERIFIED_AUDIT_DIRS.clear()


def maximum_request_bytes() -> int:
    return MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES


class SecurityHeadersMiddleware:
    """Attach security headers, request IDs, and timing logs at the ASGI boundary."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied_request_id = Headers(scope=scope).get("X-Request-ID", "")
        request_id = (
            supplied_request_id
            if REQUEST_ID_PATTERN.fullmatch(supplied_request_id)
            else str(uuid4())
        )
        method = str(scope.get("method", ""))
        path = str(scope.get("path", ""))
        started = time.perf_counter()
        status_code = 500

        async def send_with_headers(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                if path.startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
                    headers["Content-Security-Policy"] = (
                        "default-src 'none'; frame-ancestors 'none'"
                    )
                elif path != "/docs":
                    headers["Content-Security-Policy"] = (
                        "default-src 'self'; script-src 'self'; "
                        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                        "img-src 'self' data:; font-src 'self' https://fonts.gstatic.com; "
                        "connect-src 'self'; object-src 'none'; "
                        "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
                    )
                if scope.get("scheme") == "https":
                    headers["Strict-Transport-Security"] = (
                        "max-age=31536000; includeSubDomains"
                    )
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            LOGGER.info(
                "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
                request_id,
                method,
                path,
                status_code,
                (time.perf_counter() - started) * 1000,
            )


def checkpoint_path() -> Path | None:
    configured = os.getenv("ATTNDIST_CHECKPOINT")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    return next((path for path in CHECKPOINT_CANDIDATES if path.is_file()), None)


def load_engine(path: str, digest: str) -> AttnDistInference:
    content, verified_digest = read_verified_checkpoint(Path(path), digest)
    if verified_digest != digest:
        raise RuntimeConfigurationError("Checkpoint changed while it was being loaded.")
    return AttnDistInference.from_checkpoint_bytes(content, select_device())


def active_engine(config: RuntimeConfig | None = None) -> tuple[Path, str, AttnDistInference]:
    config = config or RuntimeConfig.from_environment()
    checkpoint = checkpoint_path()
    if checkpoint is None:
        raise FileNotFoundError("No inference checkpoint is installed")
    resolved = checkpoint.resolve()
    try:
        stat_result = resolved.stat()
    except OSError as error:
        raise FileNotFoundError("No inference checkpoint is installed") from error

    file_key = (str(resolved), stat_result.st_mtime_ns, stat_result.st_size)
    device = select_device()
    error_key = (*file_key, device.type)

    with _CHECKPOINT_CACHE_LOCK:
        digest = _CHECKPOINT_DIGEST_CACHE.get(file_key)
        content: bytes | None = None
        if digest is None:
            try:
                content, digest = read_verified_checkpoint(resolved, None)
            except OSError as error:
                raise FileNotFoundError("No inference checkpoint is installed") from error
            if len(_CHECKPOINT_DIGEST_CACHE) >= _MAX_CHECKPOINT_CACHE_ENTRIES:
                _CHECKPOINT_DIGEST_CACHE.pop(next(iter(_CHECKPOINT_DIGEST_CACHE)))
            _CHECKPOINT_DIGEST_CACHE[file_key] = digest

        if (
            config.approved_checkpoint_sha256 is not None
            and digest != config.approved_checkpoint_sha256
        ):
            raise RuntimeConfigurationError(
                "Installed checkpoint does not match the approved digest."
            )

        cached_error = _CHECKPOINT_ERROR_CACHE.get(error_key)
        if cached_error is not None:
            raise cached_error

        engine_key = (str(resolved), digest, device.type)
        engine = _CHECKPOINT_ENGINE_CACHE.get(engine_key)
        if engine is None:
            try:
                if content is None:
                    engine = load_engine(str(resolved), digest)
                else:
                    engine = AttnDistInference.from_checkpoint_bytes(content, device)
            except Exception as error:
                if len(_CHECKPOINT_ERROR_CACHE) >= _MAX_CHECKPOINT_CACHE_ENTRIES:
                    _CHECKPOINT_ERROR_CACHE.pop(next(iter(_CHECKPOINT_ERROR_CACHE)))
                _CHECKPOINT_ERROR_CACHE[error_key] = error
                raise
            if len(_CHECKPOINT_ENGINE_CACHE) >= _MAX_CHECKPOINT_CACHE_ENTRIES:
                _CHECKPOINT_ENGINE_CACHE.pop(next(iter(_CHECKPOINT_ENGINE_CACHE)))
            _CHECKPOINT_ENGINE_CACHE[engine_key] = engine

    return resolved, digest, engine


def _verify_audit_store_once(audit_dir: Path) -> None:
    resolved = str(audit_dir.resolve())
    with _AUDIT_CACHE_LOCK:
        already_verified = resolved in _VERIFIED_AUDIT_DIRS
    if not already_verified:
        AuditStore(audit_dir).ensure_ready()
        with _AUDIT_CACHE_LOCK:
            _VERIFIED_AUDIT_DIRS.add(resolved)
        return
    AuditStore(audit_dir).check_accessible()


def _health_payload(
    *,
    status: str,
    ready: bool,
    operating_mode: str,
    device: str,
    release_id: str | None = None,
    checkpoint: str | None = None,
    postprocessing: dict[str, float | int] | None = None,
    detail: str | None = None,
) -> dict[str, object]:
    is_controlled = operating_mode == "controlled"
    return {
        "status": status,
        "ready": ready,
        "operating_mode": operating_mode,
        "release_id": None if is_controlled else release_id,
        "device": device,
        "checkpoint": None if is_controlled else checkpoint,
        "checkpoint_sha256": None,
        "postprocessing": None if is_controlled else postprocessing,
        "detail": detail,
    }


def runtime_status() -> dict[str, object]:
    device = select_device().type.upper()
    try:
        config = RuntimeConfig.from_environment()
    except RuntimeConfigurationError:
        LOGGER.exception("Runtime configuration validation failed")
        return _health_payload(
            status="configuration_error",
            ready=False,
            operating_mode="invalid",
            device=device,
            detail="Runtime safeguards are incomplete or invalid.",
        )
    if config.is_controlled and config.audit_dir is not None:
        try:
            _verify_audit_store_once(config.audit_dir)
        except (OSError, RuntimeError):
            LOGGER.exception("Controlled audit storage validation failed")
            return _health_payload(
                status="configuration_error",
                ready=False,
                operating_mode=config.operating_mode,
                device=device,
                detail="Controlled audit storage is unavailable or invalid.",
            )
    checkpoint = checkpoint_path()
    if checkpoint is None:
        return _health_payload(
            status="setup_required",
            ready=False,
            operating_mode=config.operating_mode,
            device=device,
            release_id=config.release_id,
            detail="No version-2 inference checkpoint is installed.",
        )
    try:
        resolved, _, engine = active_engine(config)
        return _health_payload(
            status="ready",
            ready=True,
            operating_mode=config.operating_mode,
            device=device,
            release_id=config.release_id,
            checkpoint=resolved.name,
            postprocessing=engine.postprocess.as_dict(),
        )
    except FileNotFoundError:
        return _health_payload(
            status="setup_required",
            ready=False,
            operating_mode=config.operating_mode,
            device=device,
            release_id=config.release_id,
            detail="No version-2 inference checkpoint is installed.",
        )
    except Exception:
        LOGGER.exception("Checkpoint validation failed")
        return _health_payload(
            status="invalid_checkpoint",
            ready=False,
            operating_mode=config.operating_mode,
            device=device,
            release_id=config.release_id,
            checkpoint=checkpoint.name,
            detail="Checkpoint failed schema or model compatibility validation.",
        )


def live() -> dict[str, str]:
    return {"status": "alive"}


def health() -> dict[str, object]:
    return runtime_status()


def ready() -> Response:
    status = runtime_status()
    return JSONResponse(
        status_code=200 if status["ready"] else 503,
        content={"status": status["status"], "ready": status["ready"]},
    )


def _resolve_controlled_actor(
    auth_values: Sequence[str],
    actor_values: Sequence[str],
    config: RuntimeConfig,
) -> str | None:
    if not config.is_controlled:
        return None
    authorization = auth_values[0] if len(auth_values) == 1 else ""
    expected = f"Bearer {config.api_token}"
    if not secrets.compare_digest(authorization, expected):
        raise HTTPException(
            status_code=401,
            detail="Authentication is required for controlled operation.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if len(actor_values) != 1:
        raise HTTPException(
            status_code=400,
            detail="A valid X-Actor-ID is required for the audit record.",
        )
    actor = actor_values[0].strip()
    if not ACTOR_ID_PATTERN.fullmatch(actor):
        raise HTTPException(
            status_code=400,
            detail="A valid X-Actor-ID is required for the audit record.",
        )
    return actor


def controlled_actor(request: Request, config: RuntimeConfig) -> str | None:
    return _resolve_controlled_actor(
        request.headers.getlist("Authorization"),
        request.headers.getlist("X-Actor-ID"),
        config,
    )


def _scope_header_values(scope: Scope, target_name: bytes) -> list[str]:
    target = target_name.lower()
    return [
        value.decode("latin-1")
        for name, value in scope.get("headers", [])
        if name.lower() == target
    ]


def authorize_controlled_request(scope: Scope) -> AuthRejection | None:
    if str(scope.get("method", "")).upper() != "POST":
        return None
    try:
        config = RuntimeConfig.from_environment()
    except RuntimeConfigurationError:
        return AuthRejection(503, "Runtime safeguards are not ready.")
    try:
        _resolve_controlled_actor(
            _scope_header_values(scope, b"authorization"),
            _scope_header_values(scope, b"x-actor-id"),
            config,
        )
    except HTTPException as error:
        headers = dict(error.headers) if error.headers else None
        return AuthRejection(error.status_code, str(error.detail), headers)
    return None


def analyze(
    request: Request,
    file: Annotated[UploadFile, File()],
    analysis_id: Annotated[
        str,
        Form(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"),
    ],
    use_tta: Annotated[bool | None, Form()] = None,
    mask_threshold: Annotated[float | None, Form(ge=0.1, le=0.9)] = None,
    peak_threshold: Annotated[float | None, Form(ge=0.1, le=0.9)] = None,
    min_size: Annotated[int | None, Form(ge=1, le=1000)] = None,
) -> dict[str, object]:
    try:
        config = RuntimeConfig.from_environment()
    except RuntimeConfigurationError as error:
        raise HTTPException(status_code=503, detail="Runtime safeguards are not ready.") from error
    actor = controlled_actor(request, config)
    if config.audit_dir is not None:
        try:
            _verify_audit_store_once(config.audit_dir)
        except (OSError, RuntimeError) as error:
            raise HTTPException(
                status_code=503, detail="Controlled audit storage is unavailable or invalid."
            ) from error
    try:
        checkpoint, checkpoint_digest, engine = active_engine(config)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except RuntimeConfigurationError as error:
        raise HTTPException(status_code=503, detail="Runtime safeguards are not ready.") from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="Installed checkpoint is invalid.") from error
    if config.is_controlled and any(
        value is not None for value in (use_tta, mask_threshold, peak_threshold, min_size)
    ):
        raise HTTPException(
            status_code=422,
            detail="Controlled mode uses locked, approved inference settings.",
        )
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded image is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the upload limit.")
    try:
        decoded = decode_image(content, file.content_type, MAX_IMAGE_PIXELS)
    except ImageInputError as error:
        status_code = 415 if error.kind in {"unsupported_media_type", "format_mismatch"} else 422
        if error.kind == "pixel_limit":
            status_code = 413
        raise HTTPException(status_code=status_code, detail=str(error)) from error
    return perform_analysis(
        decoded=decoded,
        engine=engine,
        checkpoint=checkpoint,
        checkpoint_digest=checkpoint_digest,
        config=config,
        analysis_id=analysis_id,
        actor=actor,
        options=AnalysisOptions(
            use_tta=use_tta,
            mask_threshold=mask_threshold,
            peak_threshold=peak_threshold,
            min_size=min_size,
        ),
    )


def web_app(path: str) -> FileResponse:
    if path == "api" or path.startswith("api/") or path in {"docs", "openapi.json"}:
        raise HTTPException(status_code=404, detail="API route not found.")
    index = WEB_DIST / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Web build is not installed.")
    return FileResponse(index)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        config = RuntimeConfig.from_environment()
    except RuntimeConfigurationError:
        LOGGER.exception("Startup runtime configuration validation failed")
        yield
        return

    if config.is_controlled and config.audit_dir is not None:
        try:
            _verify_audit_store_once(config.audit_dir)
        except (OSError, RuntimeError):
            LOGGER.exception("Startup controlled audit storage validation failed")

    if checkpoint_path() is not None:
        try:
            active_engine(config)
        except Exception:
            LOGGER.exception("Startup checkpoint validation failed")
    yield


def create_app() -> FastAPI:
    docs_enabled = os.getenv("ATTNDIST_ENABLE_DOCS", "1") == "1"
    application = FastAPI(
        title="Attn-Dist-Net API",
        version="1.0.0",
        docs_url="/docs" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    application.add_middleware(
        RequestBodyLimitMiddleware,
        limit_getter=maximum_request_bytes,
        paths=frozenset({"/api/analyze"}),
    )
    application.add_middleware(
        RequestAuthMiddleware,
        validator=authorize_controlled_request,
        paths=frozenset({"/api/analyze"}),
    )
    allowed_origins = list(parse_allowed_origins(os.getenv("ATTNDIST_ALLOWED_ORIGINS", "")))
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=None
        if allowed_origins
        else r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Actor-ID", "X-Request-ID"],
    )
    application.add_middleware(SecurityHeadersMiddleware)

    application.get("/api/live")(live)
    application.get("/api/health")(health)
    application.get("/api/ready")(ready)
    application.post("/api/analyze")(analyze)
    if (WEB_DIST / "assets").is_dir():
        application.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")
    application.get("/{path:path}", include_in_schema=False)(web_app)
    return application


app = create_app()
