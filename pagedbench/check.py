"""pagedbench.lock: guard a chosen K in CI.

Answering "what K?" once is a blog post. Noticing six weeks later that an
SGLang upgrade cost 18% of your throughput is why the tool stays installed.

Everything here is a pure function over two dicts - a lock and a freshly
measured point - so the regression rules can be read and argued with.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

LOCK_SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_ENVIRONMENT_MISMATCH = 6
EXIT_NOT_MEASURED = 7

# Direction each guarded metric is allowed to move in.
LOWER_IS_BETTER = ("p95_ms", "p50_ms")
HIGHER_IS_BETTER = ("throughput_tok_s", "achieved_concurrency")


class LockError(ValueError):
    """The lock file is not something this pagedbench can compare against."""


def build_lock(
    *,
    doc: Dict[str, Any],
    point: Dict[str, Any],
    sla: Optional[str] = None,
    tolerance_pct: float = 10.0,
    tool_version: Optional[str] = None,
) -> Dict[str, Any]:
    """A small, readable lock a human can review in a diff."""
    from . import __version__

    hardware = doc.get("hardware") or {}
    workload = doc.get("workload") or {}
    latency = point.get("latency_ms") or {}
    return {
        "lock_schema_version": LOCK_SCHEMA_VERSION,
        "written_by": f"pagedbench {tool_version or __version__}",
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": (doc.get("model") or {}).get("path"),
        "k": point.get("k"),
        "sla": sla,
        "tolerance_pct": tolerance_pct,
        "environment": {
            "gpu": hardware.get("name"),
            "vram_mib": hardware.get("vram_mib"),
            "sglang": (doc.get("stack") or {}).get("sglang"),
            "driver_version": hardware.get("driver_version"),
        },
        "workload": {
            "prompt_tokens": workload.get("prompt_tokens"),
            "output_tokens": workload.get("output_tokens"),
            "concurrency": workload.get("requested_concurrency"),
        },
        "metrics": {
            "p50_ms": latency.get("p50"),
            "p95_ms": latency.get("p95"),
            "throughput_tok_s": point.get("throughput_tok_s"),
            "achieved_concurrency": point.get("achieved_concurrency"),
        },
    }


def validate_lock(lock: Any) -> Dict[str, Any]:
    if not isinstance(lock, dict):
        raise LockError("lock file must be a JSON object")
    version = lock.get("lock_schema_version")
    if version != LOCK_SCHEMA_VERSION:
        raise LockError(
            f"lock file has lock_schema_version {version!r}, this pagedbench reads "
            f"{LOCK_SCHEMA_VERSION}. Re-write it with `pagedbench check --write-lock`."
        )
    for key in ("model", "k", "metrics", "environment", "workload"):
        if key not in lock:
            raise LockError(f"lock file is missing required key {key!r}")
    return lock


@dataclass
class Movement:
    metric: str
    old: Optional[float]
    new: Optional[float]
    tolerance_pct: float

    @property
    def pct(self) -> Optional[float]:
        if not self.old or self.new is None:
            return None
        return (self.new - self.old) / self.old * 100.0

    @property
    def regressed(self) -> bool:
        if self.pct is None:
            return self.old is not None and self.new is None  # it used to measure, now it does not
        if self.metric in LOWER_IS_BETTER:
            return self.pct > self.tolerance_pct
        if self.metric in HIGHER_IS_BETTER:
            return self.pct < -self.tolerance_pct
        return False

    @property
    def improved(self) -> bool:
        if self.pct is None:
            return False
        if self.metric in LOWER_IS_BETTER:
            return self.pct < -self.tolerance_pct
        return self.pct > self.tolerance_pct

    def line(self) -> str:
        if self.old is None and self.new is None:
            return f"{self.metric}: not measured in either run"
        if self.new is None:
            return f"{self.metric}: {_fmt(self.old)} -> not measured"
        if self.old is None:
            return f"{self.metric}: not in lock -> {_fmt(self.new)}"
        arrow = "worse" if self.regressed else ("better" if self.improved else "within tolerance")
        return f"{self.metric}: {_fmt(self.old)} -> {_fmt(self.new)} ({self.pct:+.1f}%, {arrow})"


@dataclass
class CheckReport:
    lock: Dict[str, Any]
    movements: List[Movement]
    environment_problems: List[str]
    tolerance_pct: float
    measured: bool = True
    notes: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.notes is None:
            self.notes = []

    @property
    def regressions(self) -> List[Movement]:
        return [m for m in self.movements if m.regressed]

    @property
    def exit_code(self) -> int:
        if not self.measured:
            return EXIT_NOT_MEASURED
        if self.environment_problems:
            return EXIT_ENVIRONMENT_MISMATCH
        return EXIT_REGRESSION if self.regressions else EXIT_OK

    def render(self) -> str:
        lines = [
            "",
            f"pagedbench check: {self.lock.get('model')} at K={self.lock.get('k')} "
            f"(tolerance {self.tolerance_pct:.0f}%)",
            "",
        ]
        for problem in self.environment_problems:
            lines.append(f"  environment: {problem}")
        if self.environment_problems:
            lines.append("")
        for movement in self.movements:
            marker = "FAIL" if movement.regressed else ("  up" if movement.improved else "  ok")
            lines.append(f"  {marker}  {movement.line()}")
        lines.append("")
        for note in self.notes:
            lines.append(f"  note: {note}")
        if self.notes:
            lines.append("")
        if not self.measured:
            lines.append("  Could not measure at this K on this machine. Nothing was compared.")
        elif self.environment_problems:
            lines.append(
                "  Refusing to call this a pass or a failure: the lock was written somewhere else. "
                "Re-write it here with `pagedbench check --write-lock`."
            )
        elif self.regressions:
            moved = ", ".join(m.metric for m in self.regressions)
            lines.append(f"  REGRESSION: {moved} moved beyond {self.tolerance_pct:.0f}%.")
        else:
            lines.append("  OK: everything is within tolerance.")
        lines.append("")
        return "\n".join(lines)


def environment_problems(lock: Dict[str, Any], doc: Dict[str, Any]) -> List[str]:
    """Differences that make a comparison meaningless. Tolerance cannot cover these."""
    problems: List[str] = []
    hardware = doc.get("hardware") or {}
    workload = doc.get("workload") or {}
    locked_env = lock.get("environment") or {}
    locked_workload = lock.get("workload") or {}

    model_now = (doc.get("model") or {}).get("path")
    if lock.get("model") and model_now and lock["model"] != model_now:
        problems.append(f"model differs: lock {lock['model']}, this run {model_now}")
    if locked_env.get("gpu") and hardware.get("name") and locked_env["gpu"] != hardware["name"]:
        problems.append(f"GPU differs: lock {locked_env['gpu']}, this run {hardware['name']}")
    if locked_env.get("vram_mib") and hardware.get("vram_mib") and locked_env["vram_mib"] != hardware["vram_mib"]:
        problems.append(
            f"VRAM differs: lock {locked_env['vram_mib']} MiB, this run {hardware['vram_mib']} MiB"
        )
    for key, label in (("prompt_tokens", "prompt tokens"), ("output_tokens", "output tokens"), ("concurrency", "concurrency")):
        locked = locked_workload.get(key)
        current = workload.get("requested_concurrency") if key == "concurrency" else workload.get(key)
        if locked is not None and current is not None and locked != current:
            problems.append(f"workload {label} differs: lock {locked}, this run {current}")
    return problems


def compare(
    lock: Dict[str, Any],
    doc: Dict[str, Any],
    point: Optional[Dict[str, Any]],
    tolerance_pct: Optional[float] = None,
) -> CheckReport:
    """Lock plus a fresh measurement -> what moved, and whether that is a regression."""
    validate_lock(lock)
    tolerance = tolerance_pct if tolerance_pct is not None else float(lock.get("tolerance_pct") or 10.0)
    locked_metrics = lock.get("metrics") or {}

    if point is None or (point.get("status") and point["status"] != "ok"):
        return CheckReport(
            lock=lock,
            movements=[
                Movement(metric=name, old=locked_metrics.get(name), new=None, tolerance_pct=tolerance)
                for name in ("p50_ms", "p95_ms", "throughput_tok_s", "achieved_concurrency")
            ],
            environment_problems=environment_problems(lock, doc),
            tolerance_pct=tolerance,
            measured=False,
            notes=[f"point status: {(point or {}).get('status', 'no measurement')}"],
        )

    latency = point.get("latency_ms") or {}
    fresh = {
        "p50_ms": latency.get("p50"),
        "p95_ms": latency.get("p95"),
        "throughput_tok_s": point.get("throughput_tok_s"),
        "achieved_concurrency": point.get("achieved_concurrency"),
    }
    movements = [
        Movement(metric=name, old=locked_metrics.get(name), new=fresh.get(name), tolerance_pct=tolerance)
        for name in ("p50_ms", "p95_ms", "throughput_tok_s", "achieved_concurrency")
    ]
    notes: List[str] = []
    sglang_lock = (lock.get("environment") or {}).get("sglang")
    sglang_now = (doc.get("stack") or {}).get("sglang")
    if sglang_lock != sglang_now:
        # Not a mismatch that invalidates the comparison: usually it is the
        # thing that moved, so it is surfaced rather than hidden.
        notes.append(f"sglang changed: lock {sglang_lock}, this run {sglang_now}")
    return CheckReport(
        lock=lock,
        movements=movements,
        environment_problems=environment_problems(lock, doc),
        tolerance_pct=tolerance,
        measured=True,
        notes=notes,
    )


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "-"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:g}"
