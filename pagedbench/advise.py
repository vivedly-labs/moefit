"""Turn a results file into one recommendation and one launch command.

Pure functions only: no subprocesses, no GPU, no network. That is what makes
the recommendation testable, and it is the part of pagedbench a stranger has
to be able to audit in ten minutes.

Selection rule, in order:
  1. Drop every K that did not produce a usable measurement (OOM, server
     failure, skipped).
  2. Drop every K that could not actually serve the requested concurrency.
  3. Drop every K that misses the latency SLA.
  4. Of what is left, take the highest throughput; tie-break on lower p95,
     then on lower K (lower K leaves more VRAM for everything else).

Rejection reasons are derived from measured fields only. The heuristics are
spelled out in METHODOLOGY.md so you can disagree with them on the numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .results import OK, OOM, SERVER_FAILED, SKIPPED

# A K that misses the SLA while leaving at least this much VRAM unused is
# starved of expert residency, not of memory: the time is going into copying
# experts over PCIe. Documented in METHODOLOGY.md.
PCIE_HEADROOM_MIB = 1024

EXIT_OK = 0
EXIT_SLA_UNMET = 3
EXIT_NO_USABLE_K = 4


class AdviseError(ValueError):
    """The request cannot be answered from this results file."""


@dataclass
class Sla:
    metric: str  # "p50" | "p95" | "p99"
    ms: float

    def __str__(self) -> str:
        return f"{self.metric}={_fmt_ms(self.ms)}"


_SLA_RE = re.compile(r"^\s*(p50|p95|p99)\s*[=<]\s*([0-9]*\.?[0-9]+)\s*(ms|s)?\s*$", re.I)


def parse_sla(text: str) -> Sla:
    """'p95=200ms' -> Sla('p95', 200.0). Also accepts 'p99=1.5s' and 'p95=200'."""
    match = _SLA_RE.match(text or "")
    if not match:
        raise AdviseError(
            f"could not read --sla {text!r}. Use a form like p95=200ms, p99=1.5s or p50=80ms."
        )
    metric, value, unit = match.group(1).lower(), float(match.group(2)), (match.group(3) or "ms").lower()
    return Sla(metric=metric, ms=value * (1000.0 if unit == "s" else 1.0))


@dataclass
class Candidate:
    k: int
    status: str
    ok: bool
    reason: str
    p95_ms: Optional[float] = None
    throughput_tok_s: Optional[float] = None
    achieved_concurrency: Optional[int] = None
    max_graph_concurrency: Optional[int] = None
    vram_headroom_mib: Optional[int] = None
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "status": self.status,
            "ok": self.ok,
            "reason": self.reason,
            "detail": self.detail,
            "p95_ms": self.p95_ms,
            "throughput_tok_s": self.throughput_tok_s,
            "achieved_concurrency": self.achieved_concurrency,
            "max_graph_concurrency": self.max_graph_concurrency,
            "vram_headroom_mib": self.vram_headroom_mib,
        }


@dataclass
class Recommendation:
    model: str
    sla: Sla
    concurrency: int
    candidates: List[Candidate]
    recommended: Optional[Candidate] = None
    synthetic: bool = False
    notes: List[str] = field(default_factory=list)
    doc: Dict[str, Any] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        if self.recommended is not None:
            return EXIT_OK
        if any(c.status == OK for c in self.candidates):
            return EXIT_SLA_UNMET
        return EXIT_NO_USABLE_K

    @property
    def closest(self) -> Optional[Candidate]:
        """Best-effort K when nothing meets the SLA: the fastest one measured."""
        usable = [c for c in self.candidates if c.status == OK and c.p95_ms is not None]
        if not usable:
            return None
        return sorted(usable, key=lambda c: c.p95_ms)[0]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "sla": {"metric": self.sla.metric, "ms": self.sla.ms},
            "concurrency": self.concurrency,
            "synthetic": self.synthetic,
            "recommended_k": self.recommended.k if self.recommended else None,
            "sla_met": self.recommended is not None,
            "closest_k": self.closest.k if (self.recommended is None and self.closest) else None,
            "candidates": [c.as_dict() for c in self.candidates],
            "launch_command": self.launch_command(),
            "notes": self.notes,
        }

    def launch_command(self, extra_args: Optional[List[str]] = None) -> Optional[str]:
        chosen = self.recommended or self.closest
        if chosen is None:
            return None
        return launch_command(
            self.model,
            chosen.k,
            self.concurrency,
            extra_args=extra_args or (self.doc.get("workload", {}) or {}).get("sglang_args") or [],
        )


def launch_command(model: str, k: int, concurrency: int, extra_args: Optional[List[str]] = None) -> str:
    """The copy-pasteable line. This is the thing people came for."""
    lines = [
        f"python -m sglang.launch_server --model-path {model} \\",
        f"  --enable-paged-experts --paged-experts-num-resident {k} \\",
        f"  --max-running-requests {concurrency}",
    ]
    if extra_args:
        lines[-1] += " \\"
        lines.append("  " + " ".join(extra_args))
    return "\n".join(lines)


def _latency(point: Dict[str, Any], metric: str) -> Optional[float]:
    value = (point.get("latency_ms") or {}).get(metric)
    return float(value) if isinstance(value, (int, float)) else None


def classify(point: Dict[str, Any], sla: Sla, concurrency: int) -> Candidate:
    """One measured K -> verdict plus the one-line reason printed next to it."""
    k = int(point["k"])
    status = point.get("status", OK)
    headroom = (point.get("vram") or {}).get("headroom_mib")
    achieved = point.get("achieved_concurrency")
    graph_ceiling = point.get("max_graph_concurrency")
    base = dict(
        k=k,
        status=status,
        p95_ms=_latency(point, "p95"),
        throughput_tok_s=point.get("throughput_tok_s"),
        achieved_concurrency=achieved,
        max_graph_concurrency=graph_ceiling,
        vram_headroom_mib=headroom,
    )

    if status == OOM:
        return Candidate(ok=False, reason="OOM", detail=point.get("error") or "server ran out of VRAM at this K", **base)
    if status == SERVER_FAILED:
        return Candidate(ok=False, reason="server failed to start", detail=point.get("error") or "", **base)
    if status == SKIPPED:
        return Candidate(ok=False, reason="not measured", detail=point.get("error") or "skipped by the sweep", **base)

    if isinstance(graph_ceiling, int) and graph_ceiling < concurrency:
        return Candidate(
            ok=False,
            reason="KV-cache starved",
            detail=(
                f"the server captures decode CUDA graphs up to {graph_ceiling} concurrent "
                f"requests at K={k}, below the {concurrency} you asked for"
            ),
            **base,
        )
    if isinstance(achieved, int) and achieved < concurrency:
        return Candidate(
            ok=False,
            reason="KV-cache starved",
            detail=f"only {achieved} of {concurrency} requests could run concurrently at this K",
            **base,
        )

    measured = _latency(point, sla.metric)
    if measured is None:
        return Candidate(ok=False, reason="not measured", detail=f"no {sla.metric} recorded", **base)
    if measured > sla.ms:
        if isinstance(headroom, int) and headroom >= PCIE_HEADROOM_MIB:
            return Candidate(
                ok=False,
                reason="PCIe bound",
                detail=(
                    f"{sla.metric} {_fmt_ms(measured)} over {_fmt_ms(sla.ms)} with "
                    f"{headroom} MiB of VRAM still free: experts are being copied in, raise K"
                ),
                **base,
            )
        return Candidate(
            ok=False,
            reason=f"misses {sla.metric}",
            detail=f"{sla.metric} {_fmt_ms(measured)} over {_fmt_ms(sla.ms)}",
            **base,
        )

    return Candidate(ok=True, reason="ok", detail="", **base)


def recommend(doc: Dict[str, Any], sla: Sla, concurrency: int) -> Recommendation:
    points = list(doc.get("points") or [])
    if not points:
        raise AdviseError("results file has no measured points; run `pagedbench sweep` first")

    candidates = [classify(p, sla, concurrency) for p in points]
    passing = [c for c in candidates if c.ok]
    chosen: Optional[Candidate] = None
    if passing:
        chosen = sorted(
            passing,
            key=lambda c: (
                -(c.throughput_tok_s if c.throughput_tok_s is not None else -1.0),
                c.p95_ms if c.p95_ms is not None else float("inf"),
                c.k,
            ),
        )[0]

    ordered = sorted(
        candidates,
        key=lambda c: (
            0 if (chosen is not None and c.k == chosen.k) else 1,
            -(c.throughput_tok_s if c.throughput_tok_s is not None else -1.0),
            c.k,
        ),
    )

    notes: List[str] = []
    workload = doc.get("workload") or {}
    if doc.get("synthetic"):
        notes.append(
            "This results file is marked synthetic: the numbers are illustrative, not measured."
        )
    if chosen is None:
        closest = min(
            (c for c in candidates if c.status == OK and c.p95_ms is not None),
            key=lambda c: c.p95_ms,
            default=None,
        )
        if closest is None:
            notes.append("No K produced a usable measurement on this hardware.")
        else:
            notes.append(
                f"No measured K meets {sla} at concurrency {concurrency}. "
                f"Closest is K={closest.k}. Lower the concurrency, loosen the SLA, or use a bigger card."
            )
    if workload.get("requested_concurrency") and workload["requested_concurrency"] < concurrency:
        notes.append(
            f"The sweep ran at concurrency {workload['requested_concurrency']}, below the "
            f"{concurrency} you are asking about; re-run the sweep with --concurrency {concurrency}."
        )

    return Recommendation(
        model=(doc.get("model") or {}).get("path", "unknown-model"),
        sla=sla,
        concurrency=concurrency,
        candidates=ordered,
        recommended=chosen,
        synthetic=bool(doc.get("synthetic")),
        notes=notes,
        doc=doc,
    )


def _fmt_ms(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.3g}s"
    return f"{value:.0f}ms"
