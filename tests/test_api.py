import hashlib
import io
import os
from pathlib import Path

import anyio
import httpx
import numpy as np
import pytest
import torch
from PIL import Image

import api
from api import app
from src.inference import PostprocessConfig


def _request_for_app(target_app, method: str, path: str, **kwargs) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=target_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, **kwargs)

    return anyio.run(send)


def request(method: str, path: str, **kwargs) -> httpx.Response:
    return _request_for_app(app, method, path, **kwargs)


def test_health_exposes_runtime_without_private_paths() -> None:
    response = request("GET", "/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {
        "ready",
        "setup_required",
        "invalid_checkpoint",
        "configuration_error",
    }
    assert isinstance(payload["ready"], bool)
    assert payload["device"] in {"CPU", "CUDA", "MPS"}
    assert not payload.get("checkpoint") or "/" not in payload["checkpoint"]
    assert payload["checkpoint_sha256"] is None
    assert payload["postprocessing"] is None or set(payload["postprocessing"]) == {
        "mask_threshold",
        "peak_threshold",
        "min_size",
        "gaussian_sigma",
        "peak_window_size",
    }
    assert response.headers["cache-control"] == "no-store"


class FakeEngine:
    postprocess = PostprocessConfig()
    device = torch.device("cpu")

    def predict_full(self, image: np.ndarray, **kwargs: object) -> dict[str, np.ndarray]:
        del kwargs
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.float32)
        mask[2:6, 2:6] = 0.9
        instances = np.zeros((height, width), dtype=np.int32)
        instances[2:6, 2:6] = 1
        return {
            "mask": mask,
            "dist_map": mask,
            "tta_disagreement": np.zeros_like(mask),
            "instances": instances,
        }


def png_image() -> bytes:
    stream = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


def test_readiness_fails_without_checkpoint(monkeypatch) -> None:
    monkeypatch.setattr(api, "checkpoint_path", lambda: None)
    response = request("GET", "/api/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "setup_required"


def test_analyze_reports_missing_checkpoint(monkeypatch) -> None:
    monkeypatch.setattr(api, "checkpoint_path", lambda: None)
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "ANALYSIS-TEST"},
        files={"file": ("sample.png", b"not-read-without-model", "image/png")},
    )
    assert response.status_code == 503
    assert "checkpoint" in response.json()["detail"].lower()


def test_analysis_returns_verifiable_provenance(monkeypatch) -> None:
    content = png_image()
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (Path("model.pt"), "b" * 64, FakeEngine()),
    )
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "ANALYSIS-TEST"},
        files={"file": ("sample.png", content, "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["provenance"]["input_sha256"] == hashlib.sha256(content).hexdigest()
    assert payload["provenance"]["checkpoint_sha256"] == "b" * 64
    assert payload["metrics"]["mean_tta_disagreement"] is None
    assert payload["images"]["tta_disagreement"] is None
    assert payload["downloads"]["geojson"]
    assert payload["downloads"]["provenance_json"]
    assert "flags" in payload["qc"]


def test_controlled_mode_requires_authentication(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ATTNDIST_OPERATING_MODE", "controlled")
    monkeypatch.setenv("ATTNDIST_RELEASE_ID", "release-1")
    monkeypatch.setenv("ATTNDIST_APPROVED_CHECKPOINT_SHA256", "b" * 64)
    monkeypatch.setenv("ATTNDIST_AUDIT_DIR", str(tmp_path))
    monkeypatch.setenv("ATTNDIST_API_TOKEN", "s" * 32)
    monkeypatch.setenv("ATTNDIST_ALLOWED_ORIGINS", "https://lab.example")
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "ANALYSIS-TEST"},
        files={"file": ("sample.png", png_image(), "image/png")},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_controlled_mode_rejects_setting_overrides(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ATTNDIST_OPERATING_MODE", "controlled")
    monkeypatch.setenv("ATTNDIST_RELEASE_ID", "release-1")
    monkeypatch.setenv("ATTNDIST_APPROVED_CHECKPOINT_SHA256", "b" * 64)
    monkeypatch.setenv("ATTNDIST_AUDIT_DIR", str(tmp_path))
    monkeypatch.setenv("ATTNDIST_API_TOKEN", "s" * 32)
    monkeypatch.setenv("ATTNDIST_ALLOWED_ORIGINS", "https://lab.example")
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (Path("model.pt"), "b" * 64, FakeEngine()),
    )
    response = request(
        "POST",
        "/api/analyze",
        headers={"Authorization": f"Bearer {'s' * 32}", "X-Actor-ID": "laboratory-user"},
        data={"analysis_id": "ANALYSIS-TEST", "use_tta": "true"},
        files={"file": ("sample.png", png_image(), "image/png")},
    )
    assert response.status_code == 422
    assert "locked" in response.json()["detail"].lower()


def test_controlled_analysis_writes_auditable_record(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ATTNDIST_OPERATING_MODE", "controlled")
    monkeypatch.setenv("ATTNDIST_RELEASE_ID", "release-1")
    monkeypatch.setenv("ATTNDIST_APPROVED_CHECKPOINT_SHA256", "b" * 64)
    monkeypatch.setenv("ATTNDIST_AUDIT_DIR", str(tmp_path))
    monkeypatch.setenv("ATTNDIST_API_TOKEN", "s" * 32)
    monkeypatch.setenv("ATTNDIST_ALLOWED_ORIGINS", "https://lab.example")
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (Path("model.pt"), "b" * 64, FakeEngine()),
    )
    response = request(
        "POST",
        "/api/analyze",
        headers={"Authorization": f"Bearer {'s' * 32}", "X-Actor-ID": "laboratory-user"},
        data={"analysis_id": "ANALYSIS-TEST"},
        files={"file": ("sample.png", png_image(), "image/png")},
    )
    assert response.status_code == 200
    receipt = response.json()["audit_receipt"]
    assert receipt["sequence"] == 1
    assert receipt["record_sha256"]
    assert receipt["previous_record_sha256"] is None
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_api_rejects_declared_format_mismatch(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (Path("model.pt"), "b" * 64, FakeEngine()),
    )
    stream = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(stream, format="BMP")
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "ANALYSIS-TEST"},
        files={"file": ("sample.png", stream.getvalue(), "image/png")},
    )
    assert response.status_code == 415


def test_api_rejects_oversized_upload_before_decode(monkeypatch) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 8)
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (Path("model.pt"), "b" * 64, FakeEngine()),
    )
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "ANALYSIS-TEST"},
        files={"file": ("sample.png", b"x" * 9, "image/png")},
    )
    assert response.status_code == 413


def test_api_rejects_oversized_content_length_before_multipart_parse(monkeypatch) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 8)
    monkeypatch.setattr(api, "MAX_MULTIPART_OVERHEAD_BYTES", 0)
    response = request(
        "POST",
        "/api/analyze",
        content=b"x" * 9,
        headers={"Content-Type": "application/octet-stream"},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "Request exceeds the upload limit."}
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_api_counts_streamed_body_without_content_length(monkeypatch) -> None:
    boundary = "attndist-boundary"
    multipart = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="analysis_id"\r\n\r\n'
        "ANALYSIS-TEST\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="sample.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode() + b"x" * 16 + f"\r\n--{boundary}--\r\n".encode()

    async def chunks():
        for offset in range(0, len(multipart), 5):
            yield multipart[offset : offset + 5]

    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 8)
    monkeypatch.setattr(api, "MAX_MULTIPART_OVERHEAD_BYTES", 0)
    response = request(
        "POST",
        "/api/analyze",
        content=chunks(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "Request exceeds the upload limit."}


def test_api_rejects_unsafe_analysis_identifier(monkeypatch) -> None:
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "patient name"},
        files={"file": ("sample.png", png_image(), "image/png")},
    )
    assert response.status_code == 422


def test_api_size_settings_fail_closed(monkeypatch) -> None:
    monkeypatch.setenv("ATTNDIST_TEST_LIMIT", "not-an-integer")
    with pytest.raises(api.RuntimeConfigurationError, match="must be an integer"):
        api.read_integer_setting("ATTNDIST_TEST_LIMIT", 10, 1)

    monkeypatch.setenv("ATTNDIST_TEST_LIMIT", "0")
    with pytest.raises(api.RuntimeConfigurationError, match="at least 1"):
        api.read_integer_setting("ATTNDIST_TEST_LIMIT", 10, 1)


def _set_controlled_env(monkeypatch: pytest.MonkeyPatch, audit_dir: Path) -> str:
    token = "s" * 32
    monkeypatch.setenv("ATTNDIST_OPERATING_MODE", "controlled")
    monkeypatch.setenv("ATTNDIST_RELEASE_ID", "release-1")
    monkeypatch.setenv("ATTNDIST_APPROVED_CHECKPOINT_SHA256", "b" * 64)
    monkeypatch.setenv("ATTNDIST_AUDIT_DIR", str(audit_dir))
    monkeypatch.setenv("ATTNDIST_API_TOKEN", token)
    monkeypatch.setenv("ATTNDIST_ALLOWED_ORIGINS", "https://lab.example")
    return token


def test_openapi_disabled_when_docs_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATTNDIST_ENABLE_DOCS", "0")
    disabled_app = api.create_app()
    assert disabled_app.openapi_url is None
    assert disabled_app.docs_url is None
    assert _request_for_app(disabled_app, "GET", "/openapi.json").status_code == 404
    assert _request_for_app(disabled_app, "GET", "/docs").status_code == 404

    monkeypatch.setenv("ATTNDIST_ENABLE_DOCS", "1")
    enabled_app = api.create_app()
    assert enabled_app.openapi_url == "/openapi.json"
    schema_response = _request_for_app(enabled_app, "GET", "/openapi.json")
    assert schema_response.status_code == 200
    assert "openapi" in schema_response.json()


def test_health_and_ready_redact_sensitive_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api.clear_runtime_caches()
    checkpoint = tmp_path / "secret-model.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(api, "checkpoint_path", lambda: checkpoint)
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (checkpoint, "b" * 64, FakeEngine()),
    )

    research_health = request("GET", "/api/health")
    assert research_health.status_code == 200
    research_payload = research_health.json()
    assert research_payload["operating_mode"] == "research"
    assert research_payload["checkpoint"] == "secret-model.pt"
    assert research_payload["checkpoint_sha256"] is None
    assert research_payload["postprocessing"] == FakeEngine.postprocess.as_dict()

    _set_controlled_env(monkeypatch, tmp_path)
    controlled_ready = request("GET", "/api/ready")
    assert controlled_ready.status_code == 200
    assert controlled_ready.json() == {"status": "ready", "ready": True}

    controlled_health = request("GET", "/api/health")
    assert controlled_health.status_code == 200
    controlled_payload = controlled_health.json()
    assert controlled_payload["status"] == "ready"
    assert controlled_payload["ready"] is True
    assert controlled_payload["operating_mode"] == "controlled"
    assert controlled_payload["release_id"] is None
    assert controlled_payload["checkpoint"] is None
    assert controlled_payload["checkpoint_sha256"] is None
    assert controlled_payload["postprocessing"] is None
    api.clear_runtime_caches()


def test_checkpoint_digest_and_engine_cached_by_stat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api.clear_runtime_caches()
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"v1-checkpoint")
    monkeypatch.setattr(api, "checkpoint_path", lambda: checkpoint)

    read_calls = 0
    load_calls = 0
    real_read = api.read_verified_checkpoint

    def counting_read(path: Path, expected_sha256: str | None) -> tuple[bytes, str]:
        nonlocal read_calls
        read_calls += 1
        return real_read(path, expected_sha256)

    def fake_from_bytes(cls, content: bytes, device: object) -> FakeEngine:
        del cls, content, device
        nonlocal load_calls
        load_calls += 1
        return FakeEngine()

    monkeypatch.setattr(api, "read_verified_checkpoint", counting_read)
    monkeypatch.setattr(
        api.AttnDistInference,
        "from_checkpoint_bytes",
        classmethod(fake_from_bytes),
    )

    assert request("GET", "/api/health").status_code == 200
    assert request("GET", "/api/health").status_code == 200
    assert request("GET", "/api/ready").status_code == 200
    assert request("GET", "/api/ready").status_code == 200
    assert read_calls == 1
    assert load_calls == 1

    checkpoint.write_bytes(b"v2-checkpoint-updated")
    stat_after = checkpoint.stat()
    os.utime(checkpoint, ns=(stat_after.st_atime_ns, stat_after.st_mtime_ns + 1_000_000))
    assert request("GET", "/api/health").status_code == 200
    assert request("GET", "/api/ready").status_code == 200
    assert read_calls == 2
    assert load_calls == 2
    api.clear_runtime_caches()


def test_ready_and_health_avoid_repeated_audit_rehash_and_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api.clear_runtime_caches()
    _set_controlled_env(monkeypatch, tmp_path)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(api, "checkpoint_path", lambda: checkpoint)
    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (checkpoint, "b" * 64, FakeEngine()),
    )

    ensure_calls = 0
    accessible_calls = 0
    real_ensure = api.AuditStore.ensure_ready
    real_accessible = api.AuditStore.check_accessible

    def counting_ensure(self: api.AuditStore) -> str | None:
        nonlocal ensure_calls
        ensure_calls += 1
        return real_ensure(self)

    def counting_accessible(self: api.AuditStore) -> str | None:
        nonlocal accessible_calls
        accessible_calls += 1
        return real_accessible(self)

    monkeypatch.setattr(api.AuditStore, "ensure_ready", counting_ensure)
    monkeypatch.setattr(api.AuditStore, "check_accessible", counting_accessible)

    first = request("GET", "/api/ready")
    assert first.status_code == 200
    assert first.json() == {"status": "ready", "ready": True}
    assert ensure_calls == 1
    assert accessible_calls == 0

    second = request("GET", "/api/ready")
    third = request("GET", "/api/health")
    assert second.status_code == 200
    assert third.status_code == 200
    assert ensure_calls == 1
    assert accessible_calls == 2
    api.clear_runtime_caches()


def test_controlled_mode_rejects_pre_auth_without_reading_body(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = _set_controlled_env(monkeypatch, tmp_path)
    headers_base = {"Content-Type": "multipart/form-data; boundary=attndist-boundary"}

    async def send_stream(extra_headers: dict[str, str]) -> tuple[httpx.Response, int]:
        chunks_read = 0

        async def chunks():
            nonlocal chunks_read
            chunks_read += 1
            yield b"--attndist-boundary--\r\n"

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/analyze",
                content=chunks(),
                headers={**headers_base, **extra_headers},
            )
        return response, chunks_read

    missing_auth, read_count = anyio.run(send_stream, {})
    assert missing_auth.status_code == 401
    assert missing_auth.headers["www-authenticate"] == "Bearer"
    assert missing_auth.headers["cache-control"] == "no-store"
    assert read_count == 0

    wrong_auth, read_count = anyio.run(
        send_stream, {"Authorization": "Bearer wrong-token", "X-Actor-ID": "lab-user"}
    )
    assert wrong_auth.status_code == 401
    assert wrong_auth.headers["www-authenticate"] == "Bearer"
    assert read_count == 0

    missing_actor, read_count = anyio.run(
        send_stream, {"Authorization": f"Bearer {token}"}
    )
    assert missing_actor.status_code == 400
    assert "X-Actor-ID" in missing_actor.json()["detail"]
    assert read_count == 0

    invalid_actor, read_count = anyio.run(
        send_stream, {"Authorization": f"Bearer {token}", "X-Actor-ID": "invalid actor"}
    )
    assert invalid_actor.status_code == 400
    assert read_count == 0


def test_security_headers_csp_hsts_and_exact_api_route_blocked() -> None:
    http_response = request("GET", "/api/live")
    assert http_response.headers["content-security-policy"] == (
        "default-src 'none'; frame-ancestors 'none'"
    )
    assert "strict-transport-security" not in http_response.headers

    async def send_https() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="https://test") as client:
            return await client.get("/api/live")

    https_response = anyio.run(send_https)
    assert https_response.headers["strict-transport-security"] == (
        "max-age=31536000; includeSubDomains"
    )

    api_root = request("GET", "/api")
    assert api_root.status_code == 404
    assert Path("outputs_v3_hover/checkpoints/best_pq.pt") in api.CHECKPOINT_CANDIDATES


def test_analysis_preserves_hover_outputs_when_present(monkeypatch) -> None:
    class HoverFakeEngine(FakeEngine):
        def predict_full(self, image: np.ndarray, **kwargs: object) -> dict[str, np.ndarray]:
            base = super().predict_full(image, **kwargs)
            height, width = image.shape[:2]
            hv_map = np.zeros((2, height, width), dtype=np.float32)
            hv_map[0, 2:6, 2:6] = 0.5
            type_map = np.zeros((height, width), dtype=np.uint8)
            type_map[2:6, 2:6] = 2
            type_probs = np.zeros((6, height, width), dtype=np.float32)
            type_probs[0] = 1.0
            type_probs[0, 2:6, 2:6] = 0.0
            type_probs[2, 2:6, 2:6] = 1.0
            return {**base, "hv_map": hv_map, "type_map": type_map, "type_probs": type_probs}

    monkeypatch.setattr(
        api,
        "active_engine",
        lambda config=None: (Path("hover.pt"), "c" * 64, HoverFakeEngine()),
    )
    response = request(
        "POST",
        "/api/analyze",
        data={"analysis_id": "HOVER-TEST"},
        files={"file": ("sample.png", png_image(), "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["images"]["hv_map"]
    assert payload["images"]["type_map"]
    assert payload["images"]["type_confidence"]
    assert payload["hover"]["type_counts"] == {"2": 1}
    assert len(payload["hover"]["mean_type_probs"]) == 6
    assert payload["hover"]["hv_range"]["horizontal"] == [0.0, 0.5]
