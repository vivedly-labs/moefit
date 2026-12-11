"""Read and write the results file.

A results file is the whole database. One JSON file per model+GPU pair,
committed to the repo, with enough environment recorded that someone else can
argue with the numbers. Nothing here touches a GPU.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 1

OK = "ok"
OOM = "oom"
SERVER_FAILED = "server_failed"
SKIPPED = "skipped"
STATUSES = (OK, OOM, SERVER_FAILED, SKIPPED)


class ResultsError(ValueError):
    """The results file is not something pagedbench can read."""


def new_results(
    *,
    model: str,
    top_k: int,
    hardware: Dict[str, Any],
    stack: Dict[str, Any],
    workload: Dict[str, Any],
    synthetic: bool = False,
    description: Optional[str] = None,
    tool_version: Optional[str] = None,
) -> Dict[str, Any]:
    from . import __version__

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": "pagedbench", "version": tool_version or __version__},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synthetic": synthetic,
        "description": description,
        "model": {"path": model, "top_k": top_k},
        "hardware": hardware,
        "stack": stack,
        "workload": workload,
        "points": [],
    }


def new_point(
    *,
    k: int,
    status: str = OK,
    requested_concurrency: int,
    achieved_concurrency: Optional[int] = None,
    max_graph_concurrency: Optional[int] = None,
    latency_ms: Optional[Dict[str, float]] = None,
    p95_spread_ms: Optional[List[float]] = None,
    ttft_ms: Optional[Dict[str, float]] = None,
    throughput_tok_s: Optional[float] = None,
    vram: Optional[Dict[str, Optional[int]]] = None,
    iterations: int = 0,
    error: Optional[str] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if status not in STATUSES:
        raise ResultsError(f"unknown point status {status!r}; expected one of {STATUSES}")
    return {
        "k": k,
        "status": status,
        "requested_concurrency": requested_concurrency,
        "achieved_concurrency": achieved_concurrency,
        "max_graph_concurrency": max_graph_concurrency,
        "latency_ms": latency_ms or {},
        "p95_spread_ms": p95_spread_ms,
        "ttft_ms": ttft_ms or {},
        "throughput_tok_s": throughput_tok_s,
        "vram": vram or {},
        "iterations": iterations,
        "error": error,
        "notes": notes or [],
    }


def validate(doc: Any) -> Dict[str, Any]:
    """Raise ResultsError unless doc is a results file this build understands."""
    if not isinstance(doc, dict):
        raise ResultsError("results file must be a JSON object")
    version = doc.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ResultsError(
            f"results file has schema_version {version!r}, this pagedbench reads "
            f"{SCHEMA_VERSION}. Re-run `pagedbench sweep` to regenerate it."
        )
    for key in ("model", "hardware", "stack", "workload", "points"):
        if key not in doc:
            raise ResultsError(f"results file is missing required key {key!r}")
    if not isinstance(doc["points"], list):
        raise ResultsError("'points' must be a list")
    for i, point in enumerate(doc["points"]):
        if not isinstance(point, dict) or "k" not in point:
            raise ResultsError(f"point {i} has no 'k'")
        status = point.get("status", OK)
        if status not in STATUSES:
            raise ResultsError(f"point k={point['k']} has unknown status {status!r}")
    return doc


def load(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
    except FileNotFoundError:
        raise ResultsError(
            f"no results file at {path}. Run `pagedbench sweep` first, or pass "
            f"--results with a path that exists."
        ) from None
    except json.JSONDecodeError as exc:
        raise ResultsError(f"{path} is not valid JSON: {exc}") from None
    return validate(doc)


def save(doc: Dict[str, Any], path: str) -> str:
    validate(doc)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(tmp, path)
    return path


def upsert_point(doc: Dict[str, Any], point: Dict[str, Any]) -> Dict[str, Any]:
    """Add a measured point, replacing any earlier point for the same K."""
    doc["points"] = [p for p in doc["points"] if p.get("k") != point["k"]]
    doc["points"].append(point)
    doc["points"].sort(key=lambda p: p["k"])
    return doc


def default_path(model: str, gpu_slug: str, directory: str = "results") -> str:
    model_slug = model.rstrip("/").split("/")[-1].lower().replace(".", "-")
    return os.path.join(directory, f"{model_slug}_{gpu_slug}.json")


def find_existing(model: str, gpu_slug: str, directory: str = "results") -> Optional[str]:
    """The results file for this model and GPU, if one is already committed."""
    path = default_path(model, gpu_slug, directory)
    return path if os.path.exists(path) else None
