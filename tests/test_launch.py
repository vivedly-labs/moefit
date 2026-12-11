"""Lifecycle tests. No GPU and no SGLang: a stub HTTP server stands in.

These exist because the thing being tested is a promise about cleanup, and a
promise about cleanup that nobody checks is a leaked 16GB of VRAM.
"""

from __future__ import annotations

import os
import socket
import sys

import pytest

from pagedbench import launch

FAKE_SERVER = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"model_path": "stub"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def cfg():
    return launch.ServerConfig(
        model="stub/model",
        k=7,
        max_running_requests=4,
        port=free_port(),
        python=sys.executable,
        terminate_grace_s=2,  # a stub does not need 20s to die; keep CI quick
    )


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """Replace the sglang command line with a stub, given as a factory."""
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")

    def use(argv_builder):
        monkeypatch.setattr(launch, "build_argv", argv_builder)

    use.script = str(script)
    use.log_dir = str(tmp_path / "logs")
    return use


def test_build_argv_spells_the_paged_experts_flags():
    cfg = launch.ServerConfig(
        model="Qwen/Qwen3-30B-A3B",
        k=92,
        max_running_requests=32,
        port=31000,
        extra_args=["--mem-fraction-static", "0.9"],
    )
    argv = launch.build_argv(cfg)
    assert argv[1:3] == ["-m", "sglang.launch_server"]
    assert "--enable-paged-experts" in argv
    assert argv[argv.index("--paged-experts-num-resident") + 1] == "92"
    assert argv[argv.index("--max-running-requests") + 1] == "32"
    assert argv[argv.index("--model-path") + 1] == "Qwen/Qwen3-30B-A3B"
    assert argv[-2:] == ["--mem-fraction-static", "0.9"]  # passed through verbatim


def test_log_contains_oom(tmp_path):
    good = tmp_path / "good.log"
    good.write_text("all fine here\n", encoding="utf-8")
    bad = tmp_path / "bad.log"
    bad.write_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB\n", encoding="utf-8")
    assert not launch.log_contains_oom(str(good))
    assert launch.log_contains_oom(str(bad))
    assert not launch.log_contains_oom(str(tmp_path / "missing.log"))


def test_server_comes_up_and_is_always_torn_down(cfg, stub):
    stub(lambda c: [c.python, stub.script, str(c.port)])
    with launch.server(cfg, startup_timeout_s=60, log_dir=stub.log_dir) as handle:
        assert handle.startup_seconds is not None
        assert handle.model_info == {"model_path": "stub"}
        assert launch.port_in_use(cfg.host, cfg.port)
    assert handle.process.poll() is not None
    assert not launch.port_in_use(cfg.host, cfg.port)
    assert launch._LIVE == []
    handle.stop()  # idempotent


def test_keyboard_interrupt_still_tears_down(cfg, stub):
    stub(lambda c: [c.python, stub.script, str(c.port)])
    handle = None
    with pytest.raises(KeyboardInterrupt):
        with launch.server(cfg, startup_timeout_s=60, log_dir=stub.log_dir) as h:
            handle = h
            raise KeyboardInterrupt
    assert handle is not None and handle.process.poll() is not None
    assert launch._LIVE == []


def test_process_dying_during_startup_is_not_a_timeout(cfg, stub):
    stub(lambda c: [c.python, "-c", "raise SystemExit(3)"])
    with pytest.raises(launch.ServerExited) as exc:
        with launch.server(cfg, startup_timeout_s=30, log_dir=stub.log_dir):
            pass
    assert "exited with code 3" in str(exc.value)
    assert os.path.exists(exc.value.log_path)


def test_oom_is_its_own_error_so_the_sweep_can_continue(cfg, stub):
    stub(lambda c: [c.python, "-c", "print('torch.OutOfMemoryError: CUDA out of memory'); raise SystemExit(1)"])
    with pytest.raises(launch.ServerOom):
        with launch.server(cfg, startup_timeout_s=30, log_dir=stub.log_dir):
            pass
    assert launch._LIVE == []


def test_hung_server_times_out_and_is_killed(cfg, stub):
    stub(lambda c: [c.python, "-c", "import time; time.sleep(300)"])
    with pytest.raises(launch.ServerStartTimeout):
        with launch.server(cfg, startup_timeout_s=3, log_dir=stub.log_dir):
            pass
    assert launch._LIVE == []


def test_occupied_port_is_refused_before_launching(cfg, stub):
    stub(lambda c: [c.python, stub.script, str(c.port)])
    with launch.server(cfg, startup_timeout_s=60, log_dir=stub.log_dir):
        with pytest.raises(launch.ServerError, match="already listening"):
            launch.start(cfg, log_dir=stub.log_dir)
