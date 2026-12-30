from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from src.config import Config

LOGGER = logging.getLogger(__name__)

_THERMAL_LABELS = {
    0: "nominal",
    1: "fair",
    2: "serious",
    3: "critical",
}


@dataclass(frozen=True)
class AppleSiliconProfile:
    """Hardware capabilities and safe memory limits for Apple Silicon hosts."""

    is_darwin: bool
    is_mps: bool
    memory_bytes: int | None
    performance_cores: int | None
    total_cores: int | None

    @property
    def memory_gb(self) -> float | None:
        if self.memory_bytes is None:
            return None
        return self.memory_bytes / float(1024**3)

    @property
    def recommended_micro_batch(self) -> int:
        # 16 GB unified memory hosts saturate free RAM above micro-batch 4 and fall into swap.
        if self.memory_bytes is not None and self.memory_bytes <= 18 * (1024**3):
            return 4
        return 8

    @property
    def default_memory_fraction(self) -> float | None:
        if not self.is_mps:
            return None
        if self.memory_bytes is not None and self.memory_bytes <= 18 * (1024**3):
            return 0.55
        return 0.70


def _sysctl_int(key: str) -> int | None:
    if platform.system() != "Darwin":
        return None
    try:
        completed = subprocess.run(
            ["sysctl", "-n", key],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        value = int(completed.stdout.strip())
        return value if value > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def detect_apple_silicon(device: torch.device) -> AppleSiliconProfile:
    is_darwin = platform.system() == "Darwin"
    is_mps = device.type == "mps"
    return AppleSiliconProfile(
        is_darwin=is_darwin,
        is_mps=is_mps,
        memory_bytes=_sysctl_int("hw.memsize"),
        performance_cores=_sysctl_int("hw.perflevel0.physicalcpu"),
        total_cores=os.cpu_count(),
    )


@lru_cache(maxsize=1)
def _thermal_bindings() -> tuple[Any, Any, Any, Any, Any] | None:
    if platform.system() != "Darwin":
        return None
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        process_info_cls = objc.objc_getClass(b"NSProcessInfo")
        if not process_info_cls:
            return None
        sel_process_info = objc.sel_registerName(b"processInfo")
        sel_thermal_state = objc.sel_registerName(b"thermalState")
        return msg_ptr, msg_long, process_info_cls, sel_process_info, sel_thermal_state
    except (OSError, AttributeError, ValueError):
        return None


def read_thermal_state() -> int:
    """Read NSProcessInfo.processInfo().thermalState on macOS (0..3), or -1 if unavailable."""
    if platform.system() != "Darwin":
        return -1
    bindings = _thermal_bindings()
    if bindings is None:
        return -1
    msg_ptr, msg_long, process_info_cls, sel_process_info, sel_thermal_state = bindings
    try:
        process_info = msg_ptr(process_info_cls, sel_process_info)
        if not process_info:
            return -1
        return int(msg_long(process_info, sel_thermal_state))
    except (OSError, AttributeError, ValueError):
        return -1


def thermal_state_label(state: int) -> str:
    return _THERMAL_LABELS.get(state, "unknown")


def thermal_cooldown_seconds(state: int) -> float:
    """Return a brief fanless chassis cooldown only under serious/critical thermal pressure."""
    if state == 2:
        return 15.0
    if state >= 3:
        return 45.0
    return 0.0


def maybe_cooldown_for_thermals(device: torch.device, enabled: bool) -> int:
    """Inspect thermal pressure at epoch boundaries and cool briefly if throttling looms."""
    if not enabled or device.type != "mps":
        return -1
    state = read_thermal_state()
    pause = thermal_cooldown_seconds(state)
    if pause > 0.0:
        LOGGER.warning(
            "Apple Silicon thermal state=%s; pausing %.0fs to avoid thermal throttling",
            thermal_state_label(state),
            pause,
        )
        time.sleep(pause)
    return state


def empty_mps_cache(device: torch.device) -> None:
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


@contextmanager
def prevent_idle_sleep(enabled: bool, device: torch.device) -> Iterator[None]:
    """Prevent macOS idle/display sleep and App Nap downclocking during MPS training."""
    if not enabled or device.type != "mps" or platform.system() != "Darwin":
        yield
        return
    caffeinate = shutil.which("caffeinate")
    if not caffeinate:
        yield
        return
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [caffeinate, "-dimsu", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        LOGGER.warning("Could not launch caffeinate sleep guard: %s", error)
    try:
        yield
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def _largest_divisor_at_most(value: int, limit: int) -> int:
    for candidate in range(min(value, limit), 0, -1):
        if value % candidate == 0:
            return candidate
    return min(value, limit)


def fold_batch_for_unified_memory(
    batch_size: int, grad_accum_steps: int, micro_limit: int
) -> tuple[int, int]:
    """Split oversized GPU batches into unified-memory-safe micro-batches + grad accumulation."""
    if batch_size <= micro_limit or micro_limit < 1:
        return batch_size, grad_accum_steps
    divisor = _largest_divisor_at_most(batch_size, micro_limit)
    if divisor >= 2:
        return divisor, grad_accum_steps * (batch_size // divisor)
    return batch_size, grad_accum_steps


def configure_apple_silicon_runtime(
    config: Config, profile: AppleSiliconProfile | None = None
) -> AppleSiliconProfile:
    """Pin CPU threads to M-series performance cores and cap runaway MPS allocations."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    active = profile or detect_apple_silicon(config.device)
    if active.is_darwin and active.performance_cores:
        torch.set_num_threads(active.performance_cores)
    fraction = getattr(config, "mps_memory_fraction", 0.0)
    if (
        active.is_mps
        and fraction > 0.0
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "set_per_process_memory_fraction")
    ):
        torch.mps.set_per_process_memory_fraction(fraction)
    return active


def optimize_mps_training_args(
    *,
    batch_size: int,
    grad_accum_steps: int,
    num_workers: int,
    amp: bool,
    mps_memory_fraction: float,
    profile: AppleSiliconProfile,
) -> tuple[int, int, int, bool, float]:
    """Tune batch/worker/AMP settings for fanless M-series Macs without changing batch math."""
    if not profile.is_mps:
        return batch_size, grad_accum_steps, num_workers, amp, mps_memory_fraction
    tuned_batch, tuned_accum = fold_batch_for_unified_memory(
        batch_size, grad_accum_steps, profile.recommended_micro_batch
    )
    tuned_workers = 0 if (profile.is_darwin and num_workers > 0) else num_workers
    tuned_amp = True
    tuned_fraction = (
        mps_memory_fraction
        if mps_memory_fraction > 0.0
        else (profile.default_memory_fraction or 0.0)
    )
    if tuned_batch != batch_size or tuned_accum != grad_accum_steps:
        LOGGER.info(
            "Apple Silicon unified-memory guard: batch_size=%d -> micro_batch=%d x grad_accum=%d",
            batch_size,
            tuned_batch,
            tuned_accum,
        )
    if tuned_workers != num_workers:
        LOGGER.info(
            "Apple Silicon mmap guard: num_workers=%d -> 0 (avoids macOS spawn overhead)",
            num_workers,
        )
    return tuned_batch, tuned_accum, tuned_workers, tuned_amp, tuned_fraction
