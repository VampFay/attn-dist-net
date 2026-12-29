from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import webbrowser
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from src.training.live_telemetry import redis_channel_for_output

DASHBOARD_HTML_PATH = Path(__file__).with_suffix(".html")


def _parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _read_history_and_snapshots(
    output_dir: Path,
) -> tuple[list[dict[str, float | int | None]], list[int]]:
    log_dir = output_dir / "logs"
    csv_path = log_dir / "metrics.csv"
    snapshot_dir = log_dir / "snapshots"

    history: list[dict[str, float | int | None]] = []
    if csv_path.is_file():
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    epoch_raw = row.get("epoch", "").strip()
                    if not epoch_raw:
                        continue
                    parsed: dict[str, float | int | None] = {"epoch": int(float(epoch_raw))}
                    for key, val in row.items():
                        if key != "epoch":
                            parsed[key] = _parse_float(val)
                    history.append(parsed)
        except (OSError, ValueError):
            history = []

    snapshots: list[int] = []
    if snapshot_dir.is_dir():
        for png in sorted(snapshot_dir.glob("epoch_*.png")):
            stem = png.stem.replace("epoch_", "")
            if stem.isdigit():
                snapshots.append(int(stem))
    return history, snapshots


def read_training_state(
    output_dir: Path,
    *,
    live_override: dict[str, Any] | None = None,
    transport: str = "ws-file",
) -> dict[str, Any]:
    """Read live_status.json (or Redis override), metrics.csv, and snapshot epochs."""
    log_dir = output_dir / "logs"
    status_path = log_dir / "live_status.json"

    live: dict[str, Any] = {}
    if live_override is not None:
        live = live_override
    elif status_path.is_file():
        try:
            live = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            live = {}

    history, snapshots = _read_history_and_snapshots(output_dir)
    return {
        "output_dir": str(output_dir),
        "transport": transport,
        "live": live,
        "history": history,
        "snapshots": snapshots,
    }


def _file_signature(output_dir: Path) -> tuple[int, int, int]:
    log_dir = output_dir / "logs"
    status_path = log_dir / "live_status.json"
    csv_path = log_dir / "metrics.csv"
    snap_dir = log_dir / "snapshots"
    s_mtime = status_path.stat().st_mtime_ns if status_path.is_file() else 0
    c_mtime = csv_path.stat().st_mtime_ns if csv_path.is_file() else 0
    snap_count = len(list(snap_dir.glob("epoch_*.png"))) if snap_dir.is_dir() else 0
    return s_mtime, c_mtime, snap_count


async def _try_redis_pubsub(
    output_dir: Path, redis_url: str | None
) -> tuple[Any | None, Any | None]:
    url = redis_url if redis_url is not None else os.getenv("ATTNDIST_REDIS_URL")
    if url == "":
        return None, None
    target_url = url or "redis://127.0.0.1:6379/0"
    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(
            target_url,
            socket_connect_timeout=0.05,
            socket_timeout=1.0,
            decode_responses=True,
        )
        await client.ping()
        pubsub = client.pubsub()
        await pubsub.subscribe(redis_channel_for_output(output_dir))
        return client, pubsub
    except Exception:
        return None, None


def create_dashboard_app(output_dir: Path, *, redis_url: str | None = None) -> FastAPI:
    app = FastAPI(title="Attn-Dist-Net v4 Live Training Intelligence")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        return JSONResponse(read_training_state(output_dir))

    @app.get("/api/snapshots/{epoch}")
    def api_snapshot(epoch: int) -> FileResponse:
        if epoch < 1:
            raise HTTPException(status_code=400, detail="Epoch must be positive")
        png_path = output_dir / "logs" / "snapshots" / f"epoch_{epoch:03d}.png"
        if not png_path.is_file():
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(png_path, media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.websocket("/ws")
    async def websocket_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        redis_client, pubsub = await _try_redis_pubsub(output_dir, redis_url)
        transport = "redis-ws" if pubsub is not None else "ws-file"
        try:
            initial = read_training_state(output_dir, transport=transport)
            await websocket.send_text(json.dumps(initial, separators=(",", ":")))

            if pubsub is not None:
                while True:
                    message = await pubsub.get_message(
                        ignore_subscribe_messages=True, timeout=0.25
                    )
                    if message and message.get("type") == "message":
                        try:
                            live_data = json.loads(str(message["data"]))
                        except json.JSONDecodeError:
                            live_data = None
                        payload = read_training_state(
                            output_dir, live_override=live_data, transport="redis-ws"
                        )
                        await websocket.send_text(json.dumps(payload, separators=(",", ":")))
                    else:
                        await asyncio.sleep(0.02)
            else:
                last_sig = _file_signature(output_dir)
                while True:
                    await asyncio.sleep(0.1)
                    sig = _file_signature(output_dir)
                    if sig != last_sig:
                        last_sig = sig
                        payload = read_training_state(output_dir, transport="ws-file")
                        await websocket.send_text(json.dumps(payload, separators=(",", ":")))
        except WebSocketDisconnect:
            return
        finally:
            if pubsub is not None:
                await pubsub.close()
            if redis_client is not None:
                await redis_client.aclose()

    @app.get("/api/stream")
    async def api_stream() -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            last_serialized = ""
            while True:
                payload = read_training_state(output_dir, transport="sse")
                serialized = json.dumps(payload, separators=(",", ":"))
                if serialized != last_serialized:
                    last_serialized = serialized
                    yield f"data: {serialized}\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch ultra-low-latency WebSocket + Redis training dashboard"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs_v4_hover"),
        help="Training output directory containing logs/live_status.json and logs/metrics.csv",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--redis-url",
        default=None,
        help="Optional Redis URL (auto-probes redis://127.0.0.1:6379/0; '' disables)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the dashboard URL in your default browser",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = parse_args(argv)
    url = f"http://{args.host}:{args.port}"
    print(f"Obsidian Optical Console -> {url} (watching {args.output_dir})")
    if args.open:
        webbrowser.open(url)
    uvicorn.run(
        create_dashboard_app(args.output_dir, redis_url=args.redis_url),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
