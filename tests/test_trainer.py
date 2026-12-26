from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.config import Config
from src.inference import AttnDistInference
from src.models.factory import build_model
from src.training.data import build_dataloaders
from src.training.trainer import Trainer


def test_resume_loads_checkpoint_on_cpu(monkeypatch) -> None:
    numpy_rng_state = np.random.get_state()
    checkpoint = {
        "format_version": 3,
        "artifact_type": "attn-dist-training",
        "epoch": 3,
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        "scaler_state_dict": {},
        "best_iou": 0.75,
        "stale_epochs": 2,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": {
            "bit_generator": numpy_rng_state[0],
            "state": torch.from_numpy(numpy_rng_state[1].copy()),
            "position": numpy_rng_state[2],
            "has_gauss": numpy_rng_state[3],
            "cached_gaussian": numpy_rng_state[4],
        },
    }
    load = Mock(return_value=checkpoint)
    monkeypatch.setattr(torch, "load", load)

    trainer = Trainer.__new__(Trainer)
    trainer.config = SimpleNamespace(device=torch.device("mps"))
    trainer.model = Mock()
    trainer.optimizer = Mock()
    trainer.scheduler = Mock()
    trainer.scaler = Mock()

    trainer.resume(Path("last_model.pt"))

    load.assert_called_once_with(Path("last_model.pt"), map_location="cpu", weights_only=True)
    assert trainer.start_epoch == 4
    assert trainer.best_iou == 0.75
    assert trainer.stale_epochs == 2


def test_training_checkpoint_is_atomic_and_uses_weights_only_safe_rng_schema(
    tmp_path,
) -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.model = Mock()
    trainer.model.state_dict.return_value = {}
    trainer.optimizer = Mock()
    trainer.optimizer.state_dict.return_value = {}
    trainer.scheduler = Mock()
    trainer.scheduler.state_dict.return_value = {}
    trainer.scaler = Mock()
    trainer.scaler.state_dict.return_value = {}
    trainer.config = Mock()
    trainer.config.as_serializable_dict.return_value = {}
    trainer.best_iou = 0.5
    trainer.stale_epochs = 1

    path = tmp_path / "training.pt"
    trainer.save_training_checkpoint(path, epoch=2)
    restored = torch.load(path, map_location="cpu", weights_only=True)

    assert restored["format_version"] == 3
    assert isinstance(restored["numpy_rng_state"]["state"], torch.Tensor)
    assert not list(tmp_path.glob("*.tmp"))


def test_resume_rejects_legacy_unsafe_checkpoint(monkeypatch) -> None:
    monkeypatch.setattr(
        torch,
        "load",
        Mock(return_value={"format_version": 2, "artifact_type": "attn-dist-training"}),
    )
    trainer = Trainer.__new__(Trainer)

    with pytest.raises(ValueError, match="Unsupported checkpoint format: 2"):
        trainer.resume(Path("legacy.pt"))


def test_real_hover_trainer_fit_ema_pq_and_resume(tmp_path: Path) -> None:
    data_dir = tmp_path / "pannuke"
    data_dir.mkdir()
    samples = 6
    images = np.full((samples, 64, 64, 3), 180, dtype=np.uint8)
    instances = np.zeros((samples, 64, 64), dtype=np.uint16)
    instances[:, 16:40, 16:40] = 1
    types = np.zeros((samples, 64, 64), dtype=np.uint8)
    types[:, 16:40, 16:40] = 2
    distances = np.zeros((samples, 64, 64), dtype=np.float16)
    distances[:, 16:40, 16:40] = 0.7
    folds = np.array([1, 1, 2, 2, 3, 3], dtype=np.uint8)
    tissues = np.array([0, 1, 0, 1, 0, 1], dtype=np.uint8)
    np.save(data_dir / "images.npy", images)
    np.save(data_dir / "instances.npy", instances)
    np.save(data_dir / "instance_types.npy", types)
    np.save(data_dir / "distances.npy", distances)
    np.save(data_dir / "folds.npy", folds)
    np.save(data_dir / "tissues.npy", tissues)

    out_dir = tmp_path / "outputs"
    config = Config(
        encoder="resnet18",
        model_name="hover-attn-dist",
        encoder_weights=None,
        batch_size=2,
        epochs=2,
        learning_rate=1e-3,
        warmup_epochs=1,
        decoder_lr_multiplier=3.0,
        ema_decay=0.9,
        selection_metric="pq",
        weighted_sampling=True,
        pathology_aug=True,
        data_dir=data_dir,
        output_dir=out_dir,
        device=torch.device("cpu"),
    )
    config.setup_dirs()
    loaders = build_dataloaders(config)
    model = build_model(config.model_name, config.encoder, None, num_classes=config.num_classes)
    trainer = Trainer(config, model, loaders)
    assert len(trainer.optimizer.param_groups) == 2
    assert trainer.optimizer.param_groups[1]["lr"] == pytest.approx(
        trainer.optimizer.param_groups[0]["lr"] * 3.0
    )

    trainer.fit()
    assert (config.checkpoint_dir / "last_model.pt").is_file()
    assert (config.checkpoint_dir / "best_pq.pt").is_file()
    assert (config.log_dir / "metrics.csv").is_file()

    resumed = Trainer(
        config,
        build_model(config.model_name, config.encoder, None, num_classes=config.num_classes),
        loaders,
    )
    resumed.resume(config.checkpoint_dir / "last_model.pt")
    assert resumed.start_epoch == 2

    engine = AttnDistInference.from_checkpoint(config.checkpoint_dir / "best_pq.pt", "cpu")
    assert engine.is_hover_model is True
    out = engine.predict_full(images[4])
    assert out["hv_map"].shape == (2, 64, 64)
    assert out["type_map"].shape == (64, 64)


def test_trainer_ema_validation_restores_raw_weights_and_dedupes_csv(tmp_path: Path) -> None:
    import csv
    import random

    from src.models.attn_dist_unet import ModelOutput
    from src.training.trainer import EpochResult

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, image: torch.Tensor) -> ModelOutput:
            logits = torch.full(
                (image.shape[0], 1, image.shape[2], image.shape[3]),
                float(self.bias.detach().item()),
                device=image.device,
            )
            return ModelOutput(mask_logits=logits, distance=torch.zeros_like(logits))

    trainer = Trainer.__new__(Trainer)
    trainer.model = _DummyModel()
    trainer.ema_state = {"bias": torch.tensor(5.0)}
    with trainer._using_ema_weights():
        assert trainer.model.bias.item() == pytest.approx(5.0)
    assert trainer.model.bias.item() == pytest.approx(0.0)

    # Verify _record deduplicates repeated epoch rows
    trainer.config = SimpleNamespace(log_dir=tmp_path)
    trainer.optimizer = SimpleNamespace(param_groups=[{"lr": 1e-4}])
    trainer.writer = Mock()
    trainer._last_pq = None
    first = EpochResult(loss=1.0, pq=0.5)
    second = EpochResult(loss=0.8, pq=0.6)
    trainer._record(0, first, first)
    trainer._record(0, second, second)
    trainer._record(1, second, EpochResult(loss=0.7, pq=None))
    with (tmp_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert float(rows[0]["validation_pq"]) == pytest.approx(0.6)
    assert float(rows[1]["validation_pq"]) == pytest.approx(0.6)

    # Verify python_rng_state is restored in resume()
    random.seed(12345)
    saved_py_state = repr(random.getstate())
    expected_next = random.random()
    random.seed(99999)
    numpy_rng_state = np.random.get_state()
    ckpt_path = tmp_path / "resume_rng.pt"
    torch.save(
        {
            "format_version": 3,
            "artifact_type": "attn-dist-training",
            "epoch": 0,
            "model_state_dict": {},
            "optimizer_state_dict": {},
            "scheduler_state_dict": {},
            "scaler_state_dict": {},
            "best_iou": 0.1,
            "stale_epochs": 0,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": {
                "bit_generator": numpy_rng_state[0],
                "state": torch.from_numpy(numpy_rng_state[1].copy()),
                "position": numpy_rng_state[2],
                "has_gauss": numpy_rng_state[3],
                "cached_gaussian": numpy_rng_state[4],
            },
            "python_rng_state": saved_py_state,
        },
        ckpt_path,
    )
    resumer = Trainer.__new__(Trainer)
    resumer.config = SimpleNamespace(device=torch.device("cpu"))
    resumer.model = Mock()
    resumer.optimizer = Mock()
    resumer.scheduler = Mock()
    resumer.scaler = Mock()
    resumer.resume(ckpt_path)
    assert random.random() == pytest.approx(expected_next)
