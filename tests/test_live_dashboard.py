from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scripts.live_dashboard import create_dashboard_app, read_training_state
from src.config import Config
from src.models.factory import build_model
from src.preprocessing.instances import instance_hv_map
from src.training.data import DataLoaders
from src.training.trainer import Trainer


class _TinyHoVerDataset(Dataset[dict[str, torch.Tensor]]):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        inst = np.zeros((64, 64), dtype=np.int32)
        inst[16:36, 16:36] = 1
        hv = instance_hv_map(inst)
        mask = (inst > 0).astype(np.float32)[None, ...]
        type_map = np.where(inst > 0, (index % 2) + 1, 0).astype(np.int64)
        image = np.full((3, 64, 64), 0.2, dtype=np.float32)
        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "hv": torch.from_numpy(hv),
            "instances": torch.from_numpy(inst),
            "type_map": torch.from_numpy(type_map),
            "tissue": torch.tensor(index % 2, dtype=torch.long),
        }


def test_trainer_emits_live_telemetry_and_dashboard_serves_ws(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_v4"
    cfg = Config(
        epochs=2,
        batch_size=2,
        learning_rate=1e-3,
        encoder="resnet18",
        model_name="hover-attn-v4",
        encoder_weights=None,
        output_dir=out_dir,
        selection_metric="combined",
        encoder_freeze_epochs=1,
        val_pq_start_epoch=0,
        log_every_n_steps=1,
        early_stopping_patience=0,
        device=torch.device("cpu"),
        prevent_sleep=False,
        thermal_guard=False,
    )
    cfg.setup_dirs()
    model = build_model(cfg.model_name, cfg.encoder, None, num_classes=cfg.num_classes)
    ds = _TinyHoVerDataset()
    loaders = DataLoaders(
        train=DataLoader(ds, batch_size=2, shuffle=False),
        validation=DataLoader(ds, batch_size=2, shuffle=False),
        test=DataLoader(ds, batch_size=2, shuffle=False),
    )
    trainer = Trainer(cfg, model, loaders)
    trainer.fit()

    status_path = cfg.log_dir / "live_status.json"
    assert status_path.is_file()
    live = json.loads(status_path.read_text(encoding="utf-8"))
    assert live["status"] == "completed"
    assert live["current_epoch"] == 2
    assert live["snapshots"] == [1, 2]
    assert isinstance(live["published_at_ms"], int)
    assert len(live["recent_steps"]) >= 2

    snap1 = cfg.log_dir / "snapshots" / "epoch_001.png"
    assert snap1.is_file()
    with Image.open(snap1) as img:
        assert img.size == (256, 64)

    state = read_training_state(out_dir)
    assert len(state["history"]) == 2
    assert state["snapshots"] == [1, 2]

    app = create_dashboard_app(out_dir, redis_url="")
    client = TestClient(app)
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "Optical Evolution Stage" in html_res.text

    api_res = client.get("/api/state")
    assert api_res.status_code == 200
    assert api_res.json()["live"]["status"] == "completed"

    with client.websocket_connect("/ws") as ws:
        ws_payload = json.loads(ws.receive_text())
        assert ws_payload["transport"] == "ws-file"
        assert ws_payload["live"]["status"] == "completed"
        assert ws_payload["snapshots"] == [1, 2]

    img_res = client.get("/api/snapshots/1")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/png"
    assert client.get("/api/snapshots/999").status_code == 404
