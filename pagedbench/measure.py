"""The measurement loop: one K, start to finish.

Read this file top to bottom and you know exactly how every number pagedbench
prints was produced. That is the point; it is kept short on purpose.

    launch -> warm (discarded) -> load x iterations -> record -> tear down

OOM and startup failures are recorded as points with a status, not raised as
crashes, because "this K does not fit" is an answer.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

from . import gpuinfo, launch, load, results
from .load import LoadResult, WorkloadSpec, median

DEFAULT_TOP_K = 8  # Qwen3-30B-A3B; only used when the model config is unreadable


def detect_top_k(model: str) -> tuple:
    """(top_k, source). Read from the model config when it is on disk."""
    config_path = os.path.join(model, "config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            return DEFAULT_TOP_K, "default"
        for key in ("num_experts_per_tok", "moe_topk", "num_selected_experts"):
            if isinstance(config.get(key), int):
                return config[key], f"config.json:{key}"
    return DEFAULT_TOP_K, "default"


def server_info(base_url: str) -> Dict:
    info = launch._get_json(f"{base_url}/get_server_info") or {}
    return info if isinstance(info, dict) else {}


def concurrency_ceiling(info: Dict, k: int, top_k: int) -> tuple:
    """(ceiling, source). Prefer what the server reports over what we infer."""
    for key in ("cuda_graph_max_bs", "max_running_requests", "max_num_reqs"):
        value = info.get(key)
        if isinstance(value, int) and value > 0:
            return value, f"server:{key}"
    if top_k > 0:
        return max(1, k // top_k), "derived:K//top_k"
    return None, "unknown"


def kv_cache_mib(info: Dict) -> Optional[int]:
    """Only what the server reports. Never inferred."""
    value = info.get("kv_cache_mib", info.get("kv_cache_memory_mb"))
    return int(value) if isinstance(value, (int, float)) else None


def _aggregate(runs: Sequence[LoadResult]) -> Dict:
    """Per-iteration percentiles, then the median across iterations.

    The headline p95 is the median of the per-iteration p95 values and the
    published spread is [min, max] of them. One iteration is not a
    measurement, so the spread is always printed alongside.
    """
    p50s = [r.latency_percentiles()["p50"] for r in runs]
    p95s = [r.latency_percentiles()["p95"] for r in runs]
    p99s = [r.latency_percentiles()["p99"] for r in runs]
    p95s_clean = [v for v in p95s if v is not None]
    throughputs = [r.throughput_tok_s for r in runs if r.throughput_tok_s is not None]
    ttft50 = [r.ttft_percentiles()["p50"] for r in runs if r.ttft_percentiles()["p50"] is not None]
    ttft95 = [r.ttft_percentiles()["p95"] for r in runs if r.ttft_percentiles()["p95"] is not None]
    return {
        "latency_ms": {
            "p50": median([v for v in p50s if v is not None]),
            "p95": median(p95s_clean),
            "p99": median([v for v in p99s if v is not None]),
        },
        "p95_spread_ms": [min(p95s_clean), max(p95s_clean)] if p95s_clean else None,
        "throughput_tok_s": round(median(throughputs), 1) if throughputs else None,
        "ttft_ms": {"p50": median(ttft50), "p95": median(ttft95)},
        "achieved_concurrency": max((load.successful_overlap(r) for r in runs), default=None),
        "failed_requests": sum(r.failed for r in runs),
        "errors": sorted({e for r in runs for e in r.errors})[:3],
    }


def measure_k(
    *,
    model: str,
    k: int,
    spec: WorkloadSpec,
    top_k: int = DEFAULT_TOP_K,
    device: int = 0,
    port: int = 30000,
    iterations: int = 3,
    extra_args: Optional[List[str]] = None,
    vram_total_mib: Optional[int] = None,
    startup_timeout_s: float = launch.DEFAULT_STARTUP_TIMEOUT_S,
    log_dir: str = launch.LOG_DIR,
) -> Dict:
    """Measure one K and return a schema v1 point. Never raises for a bad K."""
    cfg = launch.ServerConfig(
        model=model,
        k=k,
        max_running_requests=spec.concurrency,
        port=port,
        device=device,
        extra_args=list(extra_args or []),
    )
    started = time.time()

    def point(**fields) -> Dict:
        return results.new_point(k=k, requested_concurrency=spec.concurrency, **fields)

    try:
        with launch.server(cfg, startup_timeout_s=startup_timeout_s, log_dir=log_dir) as handle:
            info = server_info(handle.base_url)
            ceiling, ceiling_source = concurrency_ceiling(info, k, top_k)

            print(f"pagedbench: warming up K={k} ({spec.warmup_requests} requests, discarded)")
            load.warmup(handle.base_url, model, spec)

            runs: List[LoadResult] = []
            with gpuinfo.VramSampler(device) as sampler:
                for iteration in range(1, max(1, iterations) + 1):
                    print(f"pagedbench: measuring K={k}, iteration {iteration}/{iterations}")
                    runs.append(load.run_phase(handle.base_url, model, spec, spec.requests))

            if handle.process.poll() is not None:
                status = results.OOM if launch.log_contains_oom(handle.log_path) else results.SERVER_FAILED
                return point(status=status, error=f"server died during the load; log: {handle.log_path}")

            agg = _aggregate(runs)
            peak = sampler.peak
            total = vram_total_mib
            notes = [
                f"concurrency ceiling from {ceiling_source}",
                f"top_k={top_k}",
                f"server startup {handle.startup_seconds}s",
                f"measured in {round(time.time() - started)}s",
            ]
            if agg["failed_requests"]:
                notes.append(f"{agg['failed_requests']} requests failed: {'; '.join(agg['errors'])}")

            if not agg["latency_ms"]["p95"]:
                return point(status=results.SERVER_FAILED, error="no request completed at this K", notes=notes)

            return point(
                status=results.OK,
                achieved_concurrency=agg["achieved_concurrency"],
                max_graph_concurrency=ceiling,
                latency_ms=agg["latency_ms"],
                p95_spread_ms=agg["p95_spread_ms"],
                ttft_ms=agg["ttft_ms"],
                throughput_tok_s=agg["throughput_tok_s"],
                vram={
                    "peak_mib": peak,
                    "kv_cache_mib": kv_cache_mib(info),
                    "headroom_mib": (total - peak) if (total and peak) else None,
                },
                iterations=len(runs),
                notes=notes,
            )
    except launch.ServerOom as exc:
        print(f"pagedbench: K={k} does not fit on this card (OOM)")
        return point(status=results.OOM, error=str(exc))
    except launch.ServerError as exc:
        print(f"pagedbench: K={k} could not be measured: {exc}")
        return point(status=results.SERVER_FAILED, error=str(exc))
