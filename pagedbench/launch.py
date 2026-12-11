"""Start and stop an SGLang server for one value of K.

The contract of this module is narrow and absolute: when the context manager
exits, there is no server process left behind. A leaked server holding the
whole card is the failure mode that makes a benchmarking tool un-installable,
so teardown runs on success, on exception and on Ctrl-C.
"""

from __future__ import annotations

import atexit
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

DEFAULT_STARTUP_TIMEOUT_S = 900  # cold model loads are slow; fail loudly, not early
TERMINATE_GRACE_S = 20
PORT_FREE_TIMEOUT_S = 60
LOG_DIR = ".pagedbench-run"

OOM_MARKERS = (
    "torch.OutOfMemoryError",
    "CUDA out of memory",
    "out of memory",
    "HIP out of memory",
)


class ServerError(RuntimeError):
    """The server could not be brought up."""

    def __init__(self, message: str, log_path: Optional[str] = None, tail: str = ""):
        super().__init__(message)
        self.log_path = log_path
        self.tail = tail


class ServerOom(ServerError):
    """The server ran out of VRAM at this K. Expected; the sweep records it."""


class ServerStartTimeout(ServerError):
    """The server never became ready within the timeout."""


class ServerExited(ServerError):
    """The server process died during startup."""


@dataclass
class ServerConfig:
    model: str
    k: int
    max_running_requests: int
    port: int = 30000
    host: str = "127.0.0.1"
    device: int = 0
    extra_args: List[str] = field(default_factory=list)
    python: str = field(default_factory=lambda: sys.executable)
    # How long a server gets to exit politely before it is killed outright.
    terminate_grace_s: float = TERMINATE_GRACE_S

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def build_argv(cfg: ServerConfig) -> List[str]:
    """The one place that knows how to spell the paged-experts flags."""
    argv = [
        cfg.python,
        "-m",
        "sglang.launch_server",
        "--model-path",
        cfg.model,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--enable-paged-experts",
        "--paged-experts-num-resident",
        str(cfg.k),
        "--max-running-requests",
        str(cfg.max_running_requests),
    ]
    argv.extend(str(a) for a in cfg.extra_args)
    return argv


def quote_argv(argv: List[str]) -> str:
    return " ".join(a if " " not in a else f'"{a}"' for a in argv)


@dataclass
class ServerHandle:
    cfg: ServerConfig
    process: subprocess.Popen
    log_path: str
    startup_seconds: Optional[float] = None
    model_info: Optional[dict] = None
    _stopped: bool = False

    @property
    def base_url(self) -> str:
        return self.cfg.base_url

    def log_tail(self, lines: int = 40) -> str:
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as handle:
                return "".join(handle.readlines()[-lines:])
        except OSError:
            return ""

    def stop(self, grace_s: Optional[float] = None) -> None:
        """Idempotent: terminate the whole process tree, then make sure."""
        if grace_s is None:
            grace_s = self.cfg.terminate_grace_s
        if self._stopped:
            return
        self._stopped = True
        _unregister(self)
        proc = self.process
        if proc.poll() is None:
            _signal_tree(proc, hard=False)
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                _signal_tree(proc, hard=True)
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:  # pragma: no cover - unkillable
                    print(
                        f"pagedbench: WARNING server pid {proc.pid} would not die; "
                        f"check nvidia-smi before the next run",
                        file=sys.stderr,
                    )
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        wait_port_free(self.cfg.host, self.cfg.port, timeout_s=PORT_FREE_TIMEOUT_S)


_LIVE: List[ServerHandle] = []


def _register(handle: ServerHandle) -> None:
    _LIVE.append(handle)


def _unregister(handle: ServerHandle) -> None:
    if handle in _LIVE:
        _LIVE.remove(handle)


@atexit.register
def _kill_leftovers() -> None:  # pragma: no cover - interpreter shutdown
    for handle in list(_LIVE):
        print(f"pagedbench: cleaning up server pid {handle.process.pid}", file=sys.stderr)
        handle.stop(grace_s=5)


def _signal_tree(proc: subprocess.Popen, hard: bool) -> None:
    """Kill the server and the workers it forked, not just the parent."""
    if os.name == "nt":  # pragma: no cover - windows path
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T"] + (["/F"] if hard else []),
            capture_output=True,
        )
        return
    sig = signal.SIGKILL if hard else signal.SIGTERM
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill() if hard else proc.terminate()
        except ProcessLookupError:
            pass


def _popen_kwargs() -> dict:
    if os.name == "nt":  # pragma: no cover - windows path
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_port_free(host: str, port: int, timeout_s: float = PORT_FREE_TIMEOUT_S) -> bool:
    """So the next K does not race a dying server for the port."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if not port_in_use(host, port):
            return True
        time.sleep(0.5)
    return False


def _get_json(url: str, timeout: float = 5.0) -> Optional[dict]:
    import json

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - localhost only
            body = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, TimeoutError):
        return None
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def log_contains_oom(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return False
    return any(marker.lower() in text.lower() for marker in OOM_MARKERS)


def wait_ready(handle: ServerHandle, timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S) -> ServerHandle:
    """Poll until the server answers, the process dies, or the timeout hits."""
    started = time.time()
    deadline = started + timeout_s
    base = handle.base_url
    while time.time() < deadline:
        code = handle.process.poll()
        if code is not None:
            tail = handle.log_tail()
            if log_contains_oom(handle.log_path):
                raise ServerOom(
                    f"server ran out of VRAM at K={handle.cfg.k} (exit {code}); log: {handle.log_path}",
                    handle.log_path,
                    tail,
                )
            raise ServerExited(
                f"sglang server exited with code {code} during startup; log: {handle.log_path}",
                handle.log_path,
                tail,
            )
        info = _get_json(f"{base}/get_model_info")
        if info is None:
            info = _get_json(f"{base}/health")
        if info is not None:
            handle.startup_seconds = round(time.time() - started, 1)
            handle.model_info = info or None
            print(
                f"pagedbench: server ready at {base} after {handle.startup_seconds}s "
                f"(K={handle.cfg.k})"
            )
            return handle
        time.sleep(1.0)

    tail = handle.log_tail()
    if log_contains_oom(handle.log_path):
        raise ServerOom(
            f"server ran out of VRAM at K={handle.cfg.k}; log: {handle.log_path}",
            handle.log_path,
            tail,
        )
    raise ServerStartTimeout(
        f"server was not ready after {timeout_s:.0f}s at K={handle.cfg.k}; log: {handle.log_path}",
        handle.log_path,
        tail,
    )


def start(cfg: ServerConfig, log_dir: str = LOG_DIR) -> ServerHandle:
    """Spawn the server. Caller is responsible for stop(); prefer server()."""
    if port_in_use(cfg.host, cfg.port):
        raise ServerError(
            f"something is already listening on {cfg.host}:{cfg.port}. "
            f"Stop it, or pass --port."
        )
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"sglang-k{cfg.k}-{int(time.time())}.log")
    argv = build_argv(cfg)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.device)

    # Print it in full, every time. Reproducing a number starts here.
    print(f"pagedbench: launching K={cfg.k}")
    print(f"pagedbench: $ CUDA_VISIBLE_DEVICES={cfg.device} {quote_argv(argv)}")
    print(f"pagedbench: server log -> {log_path}")

    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    try:
        process = subprocess.Popen(
            argv,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            **_popen_kwargs(),
        )
    except FileNotFoundError as exc:
        log_file.close()
        raise ServerError(
            f"could not run {cfg.python} -m sglang.launch_server: {exc}. "
            f"Is SGLang installed in this environment?",
            log_path,
        ) from None
    finally:
        try:
            log_file.close()
        except OSError:
            pass

    handle = ServerHandle(cfg=cfg, process=process, log_path=log_path)
    _register(handle)
    return handle


@contextmanager
def server(
    cfg: ServerConfig,
    startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
    log_dir: str = LOG_DIR,
) -> Iterator[ServerHandle]:
    """A ready server, guaranteed torn down on every exit path."""
    handle = start(cfg, log_dir=log_dir)
    try:
        wait_ready(handle, timeout_s=startup_timeout_s)
        yield handle
    finally:
        handle.stop()
