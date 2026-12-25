from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import train as train_cli
from src import apple_silicon
from src.apple_silicon import (
    AppleSiliconProfile,
    configure_apple_silicon_runtime,
    fold_batch_for_unified_memory,
    maybe_cooldown_for_thermals,
    optimize_mps_training_args,
    prevent_idle_sleep,
    thermal_cooldown_seconds,
    thermal_state_label,
)
from src.config import Config
from src.models.factory import build_model
from src.training.data import build_dataloaders
from src.training.trainer import Trainer
from src.utils.metrics import calculate_metrics


def test_fold_batch_and_optimize_mps_args() -> None:
    assert fold_batch_for_unified_memory(16, 1, 4) == (4, 4)
    assert fold_batch_for_unified_memory(8, 1, 4) == (4, 2)
    assert fold_batch_for_unified_memory(6, 1, 4) == (3, 2)
    assert fold_batch_for_unified_memory(5, 1, 4) == (5, 1)
    assert fold_batch_for_unified_memory(7, 2, 4) == (7, 2)
    assert fold_batch_for_unified_memory(4, 1, 4) == (4, 1)

    profile = AppleSiliconProfile(
        is_darwin=True,
        is_mps=True,
        memory_bytes=16 * (1024**3),
        performance_cores=4,
        total_cores=10,
    )
    assert profile.memory_gb == pytest.approx(16.0)
    assert profile.recommended_micro_batch == 4
    assert profile.default_memory_fraction == pytest.approx(0.55)

    bs, accum, workers, amp, frac = optimize_mps_training_args(
        batch_size=16,
        grad_accum_steps=1,
        num_workers=4,
        amp=False,
        mps_memory_fraction=0.0,
        profile=profile,
    )
    assert (bs, accum, workers, amp) == (4, 4, 0, True)
    assert frac == pytest.approx(0.55)


def test_thermal_helpers_and_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    assert thermal_state_label(0) == "nominal"
    assert thermal_state_label(1) == "fair"
    assert thermal_state_label(2) == "serious"
    assert thermal_state_label(3) == "critical"
    assert thermal_state_label(-1) == "unknown"

    assert thermal_cooldown_seconds(0) == 0.0
    assert thermal_cooldown_seconds(2) == 15.0
    assert thermal_cooldown_seconds(3) == 45.0

    slept: list[float] = []
    monkeypatch.setattr(apple_silicon, "read_thermal_state", lambda: 2)
    monkeypatch.setattr(apple_silicon.time, "sleep", slept.append)
    assert maybe_cooldown_for_thermals(torch.device("mps"), enabled=True) == 2
    assert slept == [15.0]
    assert maybe_cooldown_for_thermals(torch.device("cpu"), enabled=True) == -1


def test_prevent_idle_sleep_manages_caffeinate_process(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_proc = Mock()
    fake_proc.poll.return_value = None
    popen = Mock(return_value=fake_proc)
    monkeypatch.setattr(apple_silicon.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(apple_silicon.shutil, "which", lambda _cmd: "/usr/bin/caffeinate")
    monkeypatch.setattr(apple_silicon.subprocess, "Popen", popen)

    with prevent_idle_sleep(True, torch.device("mps")):
        pass

    popen.assert_called_once()
    fake_proc.terminate.assert_called_once()
    fake_proc.wait.assert_called_once()


def test_configure_apple_silicon_runtime_sets_threads_and_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    threads_set: list[int] = []
    fractions_set: list[float] = []
    monkeypatch.setattr(torch, "set_num_threads", threads_set.append)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.mps, "set_per_process_memory_fraction", fractions_set.append, raising=False
    )

    cfg = Config(device=torch.device("mps"), mps_memory_fraction=0.55)
    profile = AppleSiliconProfile(
        is_darwin=True,
        is_mps=True,
        memory_bytes=16 * (1024**3),
        performance_cores=4,
        total_cores=10,
    )
    configure_apple_silicon_runtime(cfg, profile=profile)
    assert threads_set == [4]
    assert fractions_set == [pytest.approx(0.55)]


def test_build_training_config_auto_tunes_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_cli, "select_device", lambda: torch.device("mps"))
    monkeypatch.setattr(
        train_cli,
        "detect_apple_silicon",
        lambda _dev: AppleSiliconProfile(
            is_darwin=True,
            is_mps=True,
            memory_bytes=16 * (1024**3),
            performance_cores=4,
            total_cores=10,
        ),
    )
    args = train_cli.parse_args(
        ["--batch-size", "16", "--num-workers", "4", "--val-pq-every", "2"]
    )
    cfg = train_cli.build_training_config(args)
    assert cfg.batch_size == 4
    assert cfg.grad_accum_steps == 4
    assert cfg.num_workers == 0
    assert cfg.amp is True
    assert cfg.val_pq_every == 2
    assert cfg.mps_memory_fraction == pytest.approx(0.55)

    raw_args = train_cli.parse_args(
        ["--batch-size", "16", "--num-workers", "4", "--no-m4-auto"]
    )
    raw_cfg = train_cli.build_training_config(raw_args)
    assert raw_cfg.batch_size == 16
    assert raw_cfg.grad_accum_steps == 1
    assert raw_cfg.num_workers == 4
    assert raw_cfg.amp is False


def test_batch_binary_dice_iou_matches_numpy_reference() -> None:
    rng = np.random.default_rng(123)
    truth_np = rng.integers(0, 2, size=(4, 1, 32, 32), dtype=np.uint8).astype(np.float32)
    truth_np[0] = 0.0  # test both-empty edge case
    logits_np = rng.normal(0.0, 1.5, size=(4, 1, 32, 32)).astype(np.float32)
    logits_np[0] = -10.0  # empty prediction matching empty truth

    dice_t, iou_t = Trainer._batch_binary_dice_iou(
        torch.from_numpy(truth_np), torch.from_numpy(logits_np), threshold=0.5
    )
    probs = torch.sigmoid(torch.from_numpy(logits_np)).numpy()
    for idx in range(4):
        expected = calculate_metrics(truth_np[idx, 0], probs[idx, 0] >= 0.5)
        assert float(dice_t[idx]) == pytest.approx(expected["Dice"], abs=1e-6)
        assert float(iou_t[idx]) == pytest.approx(expected["IoU"], abs=1e-6)


def test_detect_and_empty_mps_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(apple_silicon.platform, "system", lambda: "Darwin")
    fake_run = Mock(return_value=Mock(stdout="17179869184\n"))
    monkeypatch.setattr(apple_silicon.subprocess, "run", fake_run)
    profile = apple_silicon.detect_apple_silicon(torch.device("mps"))
    assert profile.is_darwin is True
    assert profile.is_mps is True
    assert profile.memory_bytes == 17179869184
    assert profile.performance_cores == 17179869184

    cleared: list[bool] = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.mps, "empty_cache", lambda: cleared.append(True), raising=False
    )
    apple_silicon.empty_mps_cache(torch.device("mps"))
    assert cleared == [True]


def test_trainer_grad_accum_and_val_pq_interval(tmp_path: Path) -> None:
    data_dir = tmp_path / "pannuke"
    data_dir.mkdir()
    samples = 9
    images = np.full((samples, 64, 64, 3), 180, dtype=np.uint8)
    instances = np.zeros((samples, 64, 64), dtype=np.uint16)
    instances[:, 16:40, 16:40] = 1
    distances = np.zeros((samples, 64, 64), dtype=np.float16)
    distances[:, 16:40, 16:40] = 0.7
    folds = np.array([1, 1, 1, 1, 1, 2, 2, 3, 3], dtype=np.uint8)
    np.save(data_dir / "images.npy", images)
    np.save(data_dir / "instances.npy", instances)
    np.save(data_dir / "distances.npy", distances)
    np.save(data_dir / "folds.npy", folds)

    cfg = Config(
        encoder="resnet18",
        model_name="attn-dist",
        encoder_weights=None,
        batch_size=2,
        grad_accum_steps=2,
        epochs=2,
        val_pq_every=2,
        selection_metric="pq",
        early_stopping_patience=1,
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
    )
    cfg.setup_dirs()
    loaders = build_dataloaders(cfg)
    model = build_model(cfg.model_name, cfg.encoder, None, num_classes=cfg.num_classes)
    trainer = Trainer(cfg, model, loaders)

    orig_step = trainer.optimizer.step
    step_calls = 0

    def counting_step(*args, **kwargs):
        nonlocal step_calls
        step_calls += 1
        return orig_step(*args, **kwargs)

    trainer.optimizer.step = counting_step  # type: ignore[method-assign]
    trainer.fit()

    # 5 train samples with bs=2 -> 3 batches ([2,2,1]); grad_accum=2 => 2 steps/epoch => 4 total
    assert step_calls == 4
    assert (cfg.checkpoint_dir / "best_pq.pt").is_file()
    metrics_lines = (cfg.log_dir / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) == 3  # header + 2 epochs
    # Epoch 1 skipped PQ (val_pq_every=2), epoch 2 ran PQ as final epoch
    epoch1_pq = float(metrics_lines[1].split(",")[-2])
    assert epoch1_pq == 0.0
