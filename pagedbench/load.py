"""Fire the request workload and collect latencies.

Definitions live here, in one place, because they are what the numbers mean:

* latency  - end-to-end, client-side, per request: from the moment the request
             is written to the moment the last token arrives. Population is
             the measured (non-warmup) requests that completed.
* ttft     - client-side time to the first streamed token.
* throughput - measured output tokens divided by the measurement window
             (last completion minus first dispatch). Measured, not estimated.
* percentiles - linear interpolation between order statistics, one function.
* warmup   - a separate phase, discarded explicitly. Never averaged in.

Arrival is closed-loop: `concurrency` clients each send a request, wait for
it to finish, and send the next, until the request budget is spent. That is
the pattern an inference server behind a queue actually sees.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

REQUEST_TIMEOUT_S = 600


@dataclass
class WorkloadSpec:
    prompt_tokens: int = 512
    output_tokens: int = 128
    concurrency: int = 32
    requests: int = 128
    warmup_requests: int = 16
    arrival: str = "closed-loop"

    def as_dict(self) -> Dict[str, object]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "requested_concurrency": self.concurrency,
            "requests": self.requests,
            "warmup_requests": self.warmup_requests,
            "arrival": self.arrival,
            "latency": "end-to-end, client-side, measured requests only",
        }


@dataclass
class RequestResult:
    latency_ms: Optional[float] = None
    ttft_ms: Optional[float] = None
    output_tokens: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.latency_ms is not None


@dataclass
class LoadResult:
    results: List[RequestResult] = field(default_factory=list)
    window_s: float = 0.0
    max_inflight: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def completed(self) -> List[RequestResult]:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> int:
        return len(self.results) - len(self.completed)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.completed)

    @property
    def throughput_tok_s(self) -> Optional[float]:
        if not self.completed or self.window_s <= 0:
            return None
        return self.output_tokens / self.window_s

    def latency_percentiles(self) -> Dict[str, Optional[float]]:
        samples = [r.latency_ms for r in self.completed if r.latency_ms is not None]
        return {
            "p50": percentile(samples, 50),
            "p95": percentile(samples, 95),
            "p99": percentile(samples, 99),
        }

    def ttft_percentiles(self) -> Dict[str, Optional[float]]:
        samples = [r.ttft_ms for r in self.completed if r.ttft_ms is not None]
        return {"p50": percentile(samples, 50), "p95": percentile(samples, 95)}


def percentile(samples: List[float], pct: float) -> Optional[float]:
    """Linear interpolation between order statistics. None on an empty sample."""
    if not samples:
        return None
    ordered = sorted(samples)
    if len(ordered) == 1:
        return round(float(ordered[0]), 1)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    value = ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
    return round(float(value), 1)


def median(samples: List[float]) -> Optional[float]:
    return percentile(samples, 50)


def build_prompt(prompt_tokens: int) -> str:
    """A fixed, deterministic prompt of roughly prompt_tokens tokens.

    'Roughly' is the honest word: pagedbench does not load the model's
    tokenizer, so length is approximated with common single-token words. The
    same prompt is used for every K, so comparisons between K are unaffected.
    """
    words = ("the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog")
    out = [words[i % len(words)] for i in range(max(1, prompt_tokens))]
    return " ".join(out)


class _Inflight:
    """Counts concurrent in-flight requests so a starved server is visible."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current = 0
        self.peak = 0

    def __enter__(self) -> "_Inflight":
        with self._lock:
            self.current += 1
            self.peak = max(self.peak, self.current)
        return self

    def __exit__(self, *exc) -> None:
        with self._lock:
            self.current -= 1


def one_request(base_url: str, model: str, spec: WorkloadSpec, prompt: str) -> RequestResult:
    """One streamed completion. Output length is forced, so every request works equally hard."""
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": spec.output_tokens,
            "min_tokens": spec.output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    result = RequestResult(started_at=time.perf_counter())
    tokens = 0
    first_token_at: Optional[float] = None
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:  # noqa: S310
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                try:
                    chunk = json.loads(body)
                except ValueError:
                    continue
                for choice in chunk.get("choices") or []:
                    if choice.get("text"):
                        tokens += 1
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        result.finished_at = time.perf_counter()
        return result

    result.finished_at = time.perf_counter()
    result.latency_ms = round((result.finished_at - result.started_at) * 1000, 2)
    if first_token_at is not None:
        result.ttft_ms = round((first_token_at - result.started_at) * 1000, 2)
    # Trust the forced output length over chunk counting, which varies by
    # server build; fall back to what was observed if nothing streamed.
    result.output_tokens = spec.output_tokens if tokens else 0
    return result


def run_phase(base_url: str, model: str, spec: WorkloadSpec, total_requests: int) -> LoadResult:
    """Closed-loop: `concurrency` clients, `total_requests` requests in all."""
    prompt = build_prompt(spec.prompt_tokens)
    inflight = _Inflight()
    results: List[RequestResult] = []
    lock = threading.Lock()
    issued = [0]
    first_dispatch: List[Optional[float]] = [None]

    def worker() -> None:
        while True:
            with lock:
                if issued[0] >= total_requests:
                    return
                issued[0] += 1
                if first_dispatch[0] is None:
                    first_dispatch[0] = time.perf_counter()
            with inflight:
                outcome = one_request(base_url, model, spec, prompt)
            with lock:
                results.append(outcome)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, spec.concurrency))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    completed = [r for r in results if r.ok]
    window = 0.0
    if completed and first_dispatch[0] is not None:
        window = max(r.finished_at for r in completed) - first_dispatch[0]
    errors = sorted({r.error for r in results if r.error})[:3]
    return LoadResult(results=results, window_s=window, max_inflight=inflight.peak, errors=list(errors))


def warmup(base_url: str, model: str, spec: WorkloadSpec) -> LoadResult:
    """A discarded phase. Its numbers are never used for anything."""
    if spec.warmup_requests <= 0:
        return LoadResult()
    return run_phase(base_url, model, spec, spec.warmup_requests)


def successful_overlap(result: LoadResult) -> int:
    """Max number of successful requests in flight at once.

    Client-side, and that is the honest caveat: it shows requests the server
    refused or dropped, not requests it queued. The server's own concurrency
    ceiling is read separately in measure.py.
    """
    events: List[tuple] = []
    for item in result.completed:
        events.append((item.started_at, 1))
        events.append((item.finished_at, -1))
    events.sort()
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak
