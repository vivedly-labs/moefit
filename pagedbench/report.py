"""Terminal output. One screen, plain ASCII, no color dependence.

The report is the product surface: if it does not fit on one screen and read
in ten seconds, the measurement was wasted.
"""

from __future__ import annotations

import re
import textwrap
from typing import Any, Dict, List, Optional

from .advise import Candidate, Recommendation, _fmt_ms

METHODOLOGY_URL = "https://github.com/vivedly-labs/moefit/blob/main/METHODOLOGY.md"


def short_model(path: str) -> str:
    return path.rstrip("/").split("/")[-1]


def short_gpu(name: Optional[str]) -> str:
    if not name:
        return "unknown GPU"
    cleaned = re.sub(r"\b(NVIDIA|GeForce)\b", "", name).replace("GPU", "")
    return " ".join(cleaned.split())


def header(doc: Dict[str, Any]) -> str:
    hardware = doc.get("hardware") or {}
    model = short_model((doc.get("model") or {}).get("path", "unknown-model"))
    gpu = short_gpu(hardware.get("name"))
    vram = hardware.get("vram_mib")
    if isinstance(vram, (int, float)):
        return f"{model} on {gpu} ({round(vram / 1024)}GB)"
    return f"{model} on {gpu}"


def _row(c: Candidate) -> List[str]:
    p95 = f"p95 {_fmt_ms(c.p95_ms)}" if c.p95_ms is not None else "p95 -"
    tput = f"{c.throughput_tok_s:,.0f} tok/s" if c.throughput_tok_s is not None else "- tok/s"
    conc = c.achieved_concurrency
    if conc is None:
        conc = c.max_graph_concurrency
    conc_text = f"concurrency {conc}" if conc is not None else "concurrency -"
    return [f"K={c.k}", p95, tput, conc_text, c.reason]


def render(rec: Recommendation, *, show_details: bool = True) -> str:
    doc = rec.doc
    lines: List[str] = ["", header(doc), ""]

    rows = [_row(c) for c in rec.candidates]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))] if rows else []
    for candidate, row in zip(rec.candidates, rows):
        padded = "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        lines.append(f"  {padded}")
        if show_details and candidate.detail:
            for chunk in _wrap_detail(candidate.detail):
                lines.append(f"      {chunk}")

    lines.append("")
    if rec.recommended is not None:
        lines.append(f"  Recommended: K={rec.recommended.k}")
    elif rec.closest is not None:
        lines.append(f"  No K meets {rec.sla} at concurrency {rec.concurrency}. Closest: K={rec.closest.k}")
    else:
        lines.append("  No usable K on this hardware.")

    command = rec.launch_command()
    if command:
        lines.append("")
        for line in command.splitlines():
            lines.append(f"  {line}")

    lines.append("")
    lines.append("  " + provenance(doc, rec))
    for note in rec.notes:
        lines.append(f"  ! {note}")
    lines.append("")
    return "\n".join(lines)


def provenance(doc: Dict[str, Any], rec: Recommendation) -> str:
    workload = doc.get("workload") or {}
    stack = doc.get("stack") or {}
    hardware = doc.get("hardware") or {}
    bits: List[str] = []
    iterations = max((p.get("iterations") or 0) for p in doc.get("points") or [{}]) or None
    if iterations:
        bits.append(f"{iterations} iterations/K")
    spread = _worst_spread(doc)
    if spread is not None:
        bits.append(f"worst p95 spread {spread:.0f}ms")
    if workload.get("prompt_tokens") and workload.get("output_tokens"):
        bits.append(f"{workload['prompt_tokens']}->{workload['output_tokens']} tokens")
    if workload.get("requested_concurrency"):
        bits.append(f"load concurrency {workload['requested_concurrency']}")
    if stack.get("sglang"):
        bits.append(f"sglang {stack['sglang']}")
    if hardware.get("driver_version"):
        bits.append(f"driver {hardware['driver_version']}")
    measured = "SYNTHETIC DATA" if rec.synthetic else "measured"
    return f"{measured}: " + ", ".join(bits) + f" - {METHODOLOGY_URL}"


def _worst_spread(doc: Dict[str, Any]) -> Optional[float]:
    worst = None
    for point in doc.get("points") or []:
        spread = point.get("p95_spread_ms")
        if isinstance(spread, (list, tuple)) and len(spread) == 2:
            try:
                width = float(spread[1]) - float(spread[0])
            except (TypeError, ValueError):
                continue
            worst = width if worst is None else max(worst, width)
    return worst


def _wrap_detail(text: str, width: int = 94) -> List[str]:
    return textwrap.wrap(text, width=width) or [text]
