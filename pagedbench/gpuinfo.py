"""GPU and stack detection.

Every results file records the hardware and software it was produced on. A
number without that context is not defensible, so detection failures are
loud and nothing here is ever guessed: unknown values are None.
"""

from __future__ import annotations

import re
import shutil
import threading
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List, Optional


VRAM_SAMPLE_INTERVAL_S = 0.5  # documented in METHODOLOGY.md


class GpuDetectionError(RuntimeError):
    """nvidia-smi is missing or unusable."""


@dataclass
class Gpu:
    index: int
    name: str
    vram_mib: int
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return slugify(self.name)

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "vram_mib": self.vram_mib,
            "driver_version": self.driver_version,
            "cuda_version": self.cuda_version,
            "slug": self.slug,
        }


def slugify(name: str) -> str:
    """'NVIDIA GeForce RTX 5070 Ti Laptop GPU' -> '5070ti-laptop'."""
    s = name.lower()
    for noise in ("nvidia", "geforce", "rtx", "gtx", "gpu", "sxm", "pcie"):
        s = s.replace(noise, " ")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "unknown-gpu"


def _smi(*args: str) -> str:
    if shutil.which("nvidia-smi") is None:
        raise GpuDetectionError(
            "nvidia-smi was not found on PATH. pagedbench needs it to read GPU "
            "name and VRAM. Install the NVIDIA driver, or pass --gpu-name/--vram-mib "
            "to record the hardware by hand."
        )
    try:
        out = subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - driver hang
        raise GpuDetectionError("nvidia-smi timed out after 20s") from exc
    except subprocess.CalledProcessError as exc:  # pragma: no cover - driver error
        raise GpuDetectionError(
            f"nvidia-smi failed (exit {exc.returncode}): {(exc.stderr or '').strip()}"
        ) from exc
    return out.stdout


def detect() -> List[Gpu]:
    """Return every visible NVIDIA GPU, in device-index order."""
    raw = _smi(
        "--query-gpu=index,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    )
    cuda = cuda_version()
    gpus: List[Gpu] = []
    for line in raw.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpus.append(
            Gpu(
                index=int(parts[0]),
                name=parts[1],
                vram_mib=int(float(parts[2])),
                driver_version=parts[3],
                cuda_version=cuda,
            )
        )
    if not gpus:
        raise GpuDetectionError("nvidia-smi reported no GPUs")
    return gpus


def primary(device: int = 0) -> Gpu:
    """The GPU pagedbench will measure on."""
    for gpu in detect():
        if gpu.index == device:
            return gpu
    raise GpuDetectionError(f"no GPU with index {device}")


def used_mib(device: int = 0) -> Optional[int]:
    """Current VRAM in use on one device, or None if it cannot be read."""
    try:
        raw = _smi(
            f"--id={device}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        )
    except GpuDetectionError:
        return None
    try:
        return int(float(raw.strip().splitlines()[0]))
    except (IndexError, ValueError):
        return None


def cuda_version() -> Optional[str]:
    """CUDA version as the driver reports it. None when not discoverable."""
    try:
        raw = _smi()
    except GpuDetectionError:
        return None
    match = re.search(r"CUDA Version:\s*([0-9.]+)", raw)
    return match.group(1) if match else None


class VramSampler:
    """Samples VRAM use during the measured load, not after it."""

    def __init__(self, device: int, interval_s: float = VRAM_SAMPLE_INTERVAL_S):
        self.device = device
        self.interval_s = interval_s
        self.peak: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            used = used_mib(self.device)
            if used is not None:
                self.peak = used if self.peak is None else max(self.peak, used)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "VramSampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def stack_versions() -> dict:
    """Versions of the software the numbers were produced with."""
    return {
        "python": sys.version.split()[0],
        "sglang": _module_version("sglang"),
        "torch": _module_version("torch"),
    }


def _module_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - py<3.8
        return None
    try:
        return version(name)
    except PackageNotFoundError:
        return None
