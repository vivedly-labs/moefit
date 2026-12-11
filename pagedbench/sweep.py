"""Sweep a few values of K and write the results file.

Three rules shape this file:

1. Five honest points beat twenty flaky ones, so the default sweep is coarse
   and finishes inside a ten-minute budget.
2. The results file is written after every point. A sweep that loses an hour
   of measurement because point four crashed is a sweep nobody runs twice.
3. Nothing is silently missing. A K that was not measured is recorded as
   skipped, with the reason.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

from . import gpuinfo, launch, measure, results
from .load import WorkloadSpec

DEFAULT_NUM_EXPERTS = 128  # Qwen3-30B-A3B; only used when the config is unreadable
SWEEP_FRACTIONS = (0.25, 0.5, 0.72, 0.875, 1.0)


def detect_num_experts(model: str) -> tuple:
    """(num_experts, source). From the model config when it is on disk."""
    config_path = os.path.join(model, "config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            return DEFAULT_NUM_EXPERTS, "default"
        for key in ("num_experts", "n_routed_experts", "num_local_experts"):
            if isinstance(config.get(key), int):
                return config[key], f"config.json:{key}"
    return DEFAULT_NUM_EXPERTS, "default"


def default_k_list(num_experts: int = DEFAULT_NUM_EXPERTS) -> List[int]:
    """A coarse spread across the expert count: 4-5 points, ascending."""
    values = {max(1, int(round(num_experts * fraction))) for fraction in SWEEP_FRACTIONS}
    return sorted(values)


def parse_k_list(text: Optional[str], num_experts: int = DEFAULT_NUM_EXPERTS) -> List[int]:
    if not text:
        return default_k_list(num_experts)
    values = []
    for chunk in str(text).replace(" ", "").split(","):
        if not chunk:
            continue
        try:
            value = int(chunk)
        except ValueError:
            raise ValueError(f"--k expects integers, got {chunk!r}") from None
        if value < 1:
            raise ValueError(f"--k values must be positive, got {value}")
        values.append(value)
    if not values:
        raise ValueError("--k was empty")
    return sorted(set(values))


def missing_k(k_list: Sequence[int], doc: Dict) -> List[int]:
    """The K values not already measured successfully in this results file."""
    done = {
        point["k"]
        for point in doc.get("points") or []
        if point.get("status") in (results.OK, results.OOM)
    }
    return [k for k in k_list if k not in done]


def run(
    *,
    model: str,
    spec: WorkloadSpec,
    k_list: Optional[Sequence[int]] = None,
    out_path: Optional[str] = None,
    device: int = 0,
    port: int = 30000,
    iterations: int = 3,
    extra_args: Optional[List[str]] = None,
    budget_seconds: Optional[float] = 600.0,
    resume: bool = False,
    log_dir: str = launch.LOG_DIR,
) -> tuple:
    """Measure each K, writing after every point. Returns (doc, path)."""
    gpu = gpuinfo.primary(device)
    num_experts, experts_source = detect_num_experts(model)
    top_k, top_k_source = measure.detect_top_k(model)
    planned = list(k_list or default_k_list(num_experts))
    path = out_path or results.default_path(model, gpu.slug)

    doc = _prepare_doc(
        model=model,
        gpu=gpu,
        top_k=top_k,
        spec=spec,
        extra_args=extra_args or [],
        notes={
            "num_experts": num_experts,
            "num_experts_source": experts_source,
            "top_k_source": top_k_source,
            "iterations": iterations,
            "budget_seconds": budget_seconds,
        },
        path=path,
        resume=resume,
    )

    todo = missing_k(planned, doc) if resume else planned
    print(f"pagedbench: sweeping K = {', '.join(str(k) for k in todo) or '(nothing to do)'}")
    print(f"pagedbench: results -> {path}")
    if len(todo) < len(planned):
        print(f"pagedbench: resuming; {len(planned) - len(todo)} point(s) already measured")

    started = time.time()
    oom_floor: Optional[int] = None

    for index, k in enumerate(todo):
        remaining = None if budget_seconds is None else budget_seconds - (time.time() - started)
        if oom_floor is not None and k >= oom_floor:
            point = results.new_point(
                k=k,
                status=results.SKIPPED,
                requested_concurrency=spec.concurrency,
                error=f"skipped: K={oom_floor} already ran out of VRAM, so K={k} cannot fit",
            )
            print(f"pagedbench: skipping K={k} (K={oom_floor} already OOMed)")
        elif remaining is not None and remaining <= 0:
            point = results.new_point(
                k=k,
                status=results.SKIPPED,
                requested_concurrency=spec.concurrency,
                error=(
                    f"skipped: {budget_seconds:.0f}s sweep budget spent before this point. "
                    f"Re-run with --thorough or --k {k} to measure it."
                ),
            )
            print(f"pagedbench: budget spent; skipping K={k} (and {len(todo) - index - 1} more)")
        else:
            if remaining is not None:
                print(f"pagedbench: {remaining:.0f}s of budget left")
            point = measure.measure_k(
                model=model,
                k=k,
                spec=spec,
                top_k=top_k,
                device=device,
                port=port,
                iterations=iterations,
                extra_args=extra_args,
                vram_total_mib=gpu.vram_mib,
                log_dir=log_dir,
            )
            if point["status"] == results.OOM:
                oom_floor = k

        results.upsert_point(doc, point)
        results.save(doc, path)  # after every point: a crash costs one point, not the sweep

    doc["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc["sweep_seconds"] = round(time.time() - started, 1)
    results.save(doc, path)
    print(f"pagedbench: sweep finished in {doc['sweep_seconds']:.0f}s -> {path}")
    return doc, path


def _prepare_doc(
    *,
    model: str,
    gpu: gpuinfo.Gpu,
    top_k: int,
    spec: WorkloadSpec,
    extra_args: List[str],
    notes: Dict,
    path: str,
    resume: bool,
) -> Dict:
    """A fresh results doc, or an existing one with its metadata refreshed.

    Metadata is always rewritten from this run, so a resumed file can never
    quietly claim numbers from two different environments.
    """
    workload = dict(spec.as_dict())
    workload["sglang_args"] = list(extra_args)
    fresh = results.new_results(
        model=model,
        top_k=top_k,
        hardware=gpu.as_dict(),
        stack=gpuinfo.stack_versions(),
        workload=workload,
    )
    fresh["sweep"] = notes

    if not resume or not os.path.exists(path):
        return fresh
    try:
        existing = results.load(path)
    except results.ResultsError as exc:
        print(f"pagedbench: ignoring unusable results file at {path} ({exc})")
        return fresh

    old_env = (existing.get("hardware") or {}).get("name"), (existing.get("stack") or {}).get("sglang")
    new_env = gpu.name, fresh["stack"].get("sglang")
    if old_env != new_env:
        print(
            "pagedbench: the existing results file was produced on a different "
            f"environment ({old_env} vs {new_env}); starting a fresh file"
        )
        return fresh

    fresh["points"] = existing.get("points") or []
    return fresh
