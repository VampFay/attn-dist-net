from __future__ import annotations

import anyio
import pytest
from starlette.responses import PlainTextResponse

from src.http_limits import AuthRejection, RequestAuthMiddleware, RequestBodyLimitMiddleware


async def echo_body(scope, receive, send) -> None:
    total = 0
    while True:
        message = await receive()
        total += len(message.get("body", b""))
        if not message.get("more_body", False):
            break
    await PlainTextResponse(str(total))(scope, receive, send)


def invoke(headers: list[tuple[bytes, bytes]], chunks: list[bytes]) -> tuple[int, bytes]:
    async def run() -> tuple[int, bytes]:
        messages = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
            for index, chunk in enumerate(chunks)
        ]
        sent: list[dict] = []

        async def receive() -> dict:
            return messages.pop(0)

        async def send(message: dict) -> None:
            sent.append(message)

        app = RequestBodyLimitMiddleware(
            echo_body,
            limit_getter=lambda: 8,
            paths=frozenset({"/api/analyze"}),
        )
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/analyze",
            "headers": headers,
        }
        await app(scope, receive, send)
        status = next(
            message["status"]
            for message in sent
            if message["type"] == "http.response.start"
        )
        body = b"".join(
            message.get("body", b"") for message in sent if message["type"] == "http.response.body"
        )
        return status, body

    return anyio.run(run)


@pytest.mark.parametrize(
    "headers",
    [
        [(b"content-length", b"not-a-number")],
        [(b"content-length", b"-1")],
        [(b"content-length", b"+1")],
        [(b"content-length", b"1_0")],
        [(b"content-length", b"1"), (b"content-length", b"1")],
    ],
)
def test_request_limit_rejects_ambiguous_content_length(headers) -> None:
    status, _ = invoke(headers, [b""])
    assert status == 400


def test_request_limit_rejects_stream_that_exceeds_declared_or_absent_length() -> None:
    status, body = invoke([], [b"12345", b"6789"])
    assert status == 413
    assert b"Request exceeds" in body


def test_request_limit_allows_bounded_stream() -> None:
    status, body = invoke([(b"content-length", b"8")], [b"1234", b"5678"])
    assert status == 200
    assert body == b"8"


def _invoke_auth(
    *,
    method: str,
    path: str,
    validator,
    chunks: list[bytes],
    fail_on_receive: bool = False,
) -> tuple[int, dict[bytes, bytes], bytes]:
    async def run() -> tuple[int, dict[bytes, bytes], bytes]:
        messages = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
            for index, chunk in enumerate(chunks)
        ]
        sent: list[dict] = []

        async def receive() -> dict:
            if fail_on_receive:
                raise AssertionError("Request body must not be read when pre-auth fails")
            return messages.pop(0)

        async def send(message: dict) -> None:
            sent.append(message)

        app = RequestAuthMiddleware(
            echo_body,
            validator=validator,
            paths=frozenset({"/api/analyze"}),
        )
        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [],
        }
        await app(scope, receive, send)
        start = next(
            message for message in sent if message["type"] == "http.response.start"
        )
        response_headers = {
            name.lower(): value for name, value in start.get("headers", [])
        }
        body = b"".join(
            message.get("body", b"") for message in sent if message["type"] == "http.response.body"
        )
        return start["status"], response_headers, body

    return anyio.run(run)


def test_request_auth_rejects_without_reading_body() -> None:
    status, headers, body = _invoke_auth(
        method="POST",
        path="/api/analyze",
        validator=lambda _scope: AuthRejection(
            401,
            "Authentication is required for controlled operation.",
            {"WWW-Authenticate": "Bearer"},
        ),
        chunks=[b"multipart-payload"],
        fail_on_receive=True,
    )
    assert status == 401
    assert headers[b"www-authenticate"] == b"Bearer"
    assert headers[b"cache-control"] == b"no-store"
    assert b"Authentication is required" in body

    status, headers, body = _invoke_auth(
        method="POST",
        path="/api/analyze",
        validator=lambda _scope: AuthRejection(
            400,
            "A valid X-Actor-ID is required for the audit record.",
        ),
        chunks=[b"multipart-payload"],
        fail_on_receive=True,
    )
    assert status == 400
    assert headers[b"cache-control"] == b"no-store"
    assert b"X-Actor-ID" in body


def test_request_auth_allows_valid_post_and_skips_other_methods_or_paths() -> None:
    status, _, body = _invoke_auth(
        method="POST",
        path="/api/analyze",
        validator=lambda _scope: None,
        chunks=[b"1234", b"5678"],
    )
    assert status == 200
    assert body == b"8"

    def fail_if_called(_scope) -> None:
        raise AssertionError("Validator should only run for configured paths and methods")

    status, _, body = _invoke_auth(
        method="GET",
        path="/api/analyze",
        validator=fail_if_called,
        chunks=[b""],
    )
    assert status == 200
    assert body == b"0"

    status, _, body = _invoke_auth(
        method="POST",
        path="/api/health",
        validator=fail_if_called,
        chunks=[b"123"],
    )
    assert status == 200
    assert body == b"3"
