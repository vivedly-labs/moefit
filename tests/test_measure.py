"""Measurement-loop tests against a stub server. No GPU, no SGLang.

The stub streams a fixed number of tokens with a known per-token delay, so
the assertions below are about pagedbench's arithmetic and bookkeeping, not
about any model's speed.
"""

from __future__ import annotations

import socket
import sys

import pytest

from pagedbench import gpuinfo, launch, load, measure, results

STUB_SERVER = '''
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PER_TOKEN_S = float(sys.argv[2])

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/get_server_info"):
            self._json({"cuda_graph_max_bs": 16, "kv_cache_mib": 2048})
        else:
            self._json({"model_path": "stub"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        count = int(request.get("max_tokens", 4))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _ in range(count):
            time.sleep(PER_TOKEN_S)
            chunk = {"choices": [{"text": "x"}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\\n\\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, *a):
        pass

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def stub(tmp_path, monkeypatch):
    script = tmp_path / "stub_server.py"
    script.write_text(STUB_SERVER, encoding="utf-8")
    port = free_port()

    def argv(cfg):
        return [cfg.python, str(script), str(cfg.port), "0.002"]

    monkeypatch.setattr(launch, "build_argv", argv)
    monkeypatch.setattr(launch.ServerConfig, "terminate_grace_s", 2)
    monkeypatch.setattr(gpuinfo, "used_mib", lambda device=0: 9000)
    return {"port": port, "log_dir": str(tmp_path / "logs"), "python": sys.executable}


SPEC = load.WorkloadSpec(
    prompt_tokens=16, output_tokens=8, concurrency=4, requests=8, warmup_requests=4
)


def test_percentiles_are_interpolated_and_honest_about_empty_samples():
    assert load.percentile([], 95) is None
    assert load.percentile([7.0], 95) == 7.0
    assert load.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 9.5
    assert load.percentile([1, 2, 3, 4], 50) == 2.5


def test_prompt_is_deterministic_for_a_given_length():
    assert load.build_prompt(10) == load.build_prompt(10)
    assert len(load.build_prompt(64).split()) == 64


def test_concurrency_ceiling_prefers_the_server_over_the_derived_bound():
    assert measure.concurrency_ceiling({"cuda_graph_max_bs": 16}, 92, 8) == (16, "server:cuda_graph_max_bs")
    assert measure.concurrency_ceiling({}, 92, 8) == (11, "derived:K//top_k")


def test_kv_cache_is_never_inferred():
    assert measure.kv_cache_mib({}) is None
    assert measure.kv_cache_mib({"kv_cache_mib": 2048}) == 2048


def test_load_phase_records_latency_ttft_and_throughput(stub):
    cfg = launch.ServerConfig(
        model="stub", k=8, max_running_requests=SPEC.concurrency, port=stub["port"], terminate_grace_s=2
    )
    with launch.server(cfg, startup_timeout_s=60, log_dir=stub["log_dir"]) as handle:
        result = load.run_phase(handle.base_url, "stub", SPEC, SPEC.requests)
    assert len(result.completed) == SPEC.requests
    assert result.failed == 0
    assert result.output_tokens == SPEC.requests * SPEC.output_tokens
    assert result.throughput_tok_s and result.throughput_tok_s > 0
    percentiles = result.latency_percentiles()
    assert percentiles["p50"] and percentiles["p95"] >= percentiles["p50"]
    assert result.ttft_percentiles()["p50"] is not None
    assert 0 < load.successful_overlap(result) <= SPEC.concurrency


def test_measure_k_produces_a_schema_v1_point(stub):
    point = measure.measure_k(
        model="stub",
        k=64,
        spec=SPEC,
        top_k=8,
        iterations=2,
        port=stub["port"],
        vram_total_mib=16303,
        log_dir=stub["log_dir"],
        startup_timeout_s=60,
    )
    results.validate({**results.new_results(
        model="stub", top_k=8, hardware={}, stack={}, workload=SPEC.as_dict(), synthetic=True
    ), "points": [point]})
    assert point["status"] == results.OK
    assert point["k"] == 64
    assert point["iterations"] == 2
    assert point["max_graph_concurrency"] == 16  # from the stub's /get_server_info
    assert point["latency_ms"]["p95"] >= point["latency_ms"]["p50"]
    assert len(point["p95_spread_ms"]) == 2
    assert point["vram"]["peak_mib"] == 9000
    assert point["vram"]["headroom_mib"] == 16303 - 9000
    assert point["vram"]["kv_cache_mib"] == 2048
    assert point["throughput_tok_s"] > 0
    assert any("top_k=8" in note for note in point["notes"])


def test_measure_k_records_oom_as_a_point_instead_of_crashing(stub, monkeypatch):
    monkeypatch.setattr(
        launch,
        "build_argv",
        lambda cfg: [sys.executable, "-c", "print('CUDA out of memory'); raise SystemExit(1)"],
    )
    point = measure.measure_k(
        model="stub", k=4096, spec=SPEC, port=stub["port"], log_dir=stub["log_dir"], startup_timeout_s=30
    )
    assert point["status"] == results.OOM
    assert point["latency_ms"] == {}
    assert "memory" in (point["error"] or "").lower() or "VRAM" in (point["error"] or "")


def test_measure_k_records_a_startup_failure_as_a_point(stub, monkeypatch):
    monkeypatch.setattr(
        launch, "build_argv", lambda cfg: [sys.executable, "-c", "raise SystemExit(9)"]
    )
    point = measure.measure_k(
        model="stub", k=64, spec=SPEC, port=stub["port"], log_dir=stub["log_dir"], startup_timeout_s=30
    )
    assert point["status"] == results.SERVER_FAILED
