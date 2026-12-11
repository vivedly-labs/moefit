"""Sweep orchestration: budget, OOM ladder, resume, write-after-every-point.

measure_k is replaced with a stub here on purpose: this file is about what
the sweep does with results, not about producing them. The real measurement
path is covered in test_measure.py.
"""

from __future__ import annotations

import json

import pytest

from pagedbench import gpuinfo, measure, results, sweep
from pagedbench.load import WorkloadSpec

SPEC = WorkloadSpec(prompt_tokens=16, output_tokens=8, concurrency=4, requests=8, warmup_requests=4)

FAKE_GPU = gpuinfo.Gpu(
    index=0, name="Stub GPU 16GB", vram_mib=16303, driver_version="000.00", cuda_version="12.8"
)


@pytest.fixture
def fake_hardware(monkeypatch):
    monkeypatch.setattr(gpuinfo, "primary", lambda device=0: FAKE_GPU)
    monkeypatch.setattr(gpuinfo, "stack_versions", lambda: {"python": "3.11.0", "sglang": "0.0.0-stub", "torch": None})


def ok_point(k, spec, **_kw):
    return results.new_point(
        k=k,
        status=results.OK,
        requested_concurrency=spec.concurrency,
        achieved_concurrency=spec.concurrency,
        max_graph_concurrency=spec.concurrency,
        latency_ms={"p50": 100.0 + k, "p95": 120.0 + k, "p99": 140.0 + k},
        p95_spread_ms=[118.0 + k, 123.0 + k],
        throughput_tok_s=1000.0 + k,
        vram={"peak_mib": 10000 + k, "kv_cache_mib": 2048, "headroom_mib": 6000 - k},
        iterations=2,
    )


def test_default_k_list_is_coarse_and_ascending():
    assert sweep.default_k_list(128) == [32, 64, 92, 112, 128]
    assert sweep.default_k_list(64) == [16, 32, 46, 56, 64]
    assert len(sweep.default_k_list(128)) <= 5


def test_parse_k_list_overrides_exactly():
    assert sweep.parse_k_list("128, 64,92") == [64, 92, 128]
    with pytest.raises(ValueError):
        sweep.parse_k_list("abc")
    with pytest.raises(ValueError):
        sweep.parse_k_list("0")


def test_sweep_writes_a_valid_file_after_every_point(tmp_path, monkeypatch, fake_hardware):
    seen = []
    snapshots = []

    def fake_measure_k(*, model, k, spec, **kwargs):
        seen.append(k)
        snapshots.append(json.loads((tmp_path / "out.json").read_text()) if (tmp_path / "out.json").exists() else None)
        return ok_point(k, spec)

    monkeypatch.setattr(measure, "measure_k", fake_measure_k)
    doc, path = sweep.run(
        model="stub/model", spec=SPEC, k_list=[32, 64, 92], out_path=str(tmp_path / "out.json"), iterations=2
    )
    assert seen == [32, 64, 92]  # ascending, so the OOM boundary is found
    # By the time K=92 was measured, the file already held the first two points.
    assert snapshots[-1] is not None and len(snapshots[-1]["points"]) == 2
    results.validate(doc)
    assert [p["k"] for p in doc["points"]] == [32, 64, 92]
    assert doc["hardware"]["name"] == "Stub GPU 16GB"
    assert doc["stack"]["sglang"] == "0.0.0-stub"
    assert doc["synthetic"] is False
    assert doc["sweep_seconds"] >= 0


def test_oom_at_one_k_skips_every_larger_k(tmp_path, monkeypatch, fake_hardware):
    def fake_measure_k(*, model, k, spec, **kwargs):
        if k >= 92:
            return results.new_point(
                k=k, status=results.OOM, requested_concurrency=spec.concurrency, error="CUDA out of memory"
            )
        return ok_point(k, spec)

    monkeypatch.setattr(measure, "measure_k", fake_measure_k)
    doc, _ = sweep.run(
        model="stub/model", spec=SPEC, k_list=[32, 64, 92, 112, 128], out_path=str(tmp_path / "out.json")
    )
    by_k = {p["k"]: p for p in doc["points"]}
    assert by_k[92]["status"] == results.OOM
    assert by_k[112]["status"] == results.SKIPPED
    assert "already ran out of VRAM" in by_k[112]["error"]
    assert by_k[128]["status"] == results.SKIPPED


def test_budget_skips_unreached_points_rather_than_dropping_them(tmp_path, monkeypatch, fake_hardware):
    clock = {"t": 0.0}
    monkeypatch.setattr(sweep.time, "time", lambda: clock["t"])

    def fake_measure_k(*, model, k, spec, **kwargs):
        clock["t"] += 400.0  # each point eats most of the budget
        return ok_point(k, spec)

    monkeypatch.setattr(measure, "measure_k", fake_measure_k)
    doc, _ = sweep.run(
        model="stub/model",
        spec=SPEC,
        k_list=[32, 64, 92, 112],
        out_path=str(tmp_path / "out.json"),
        budget_seconds=600.0,
    )
    by_k = {p["k"]: p["status"] for p in doc["points"]}
    assert by_k[32] == results.OK and by_k[64] == results.OK  # second point started inside the budget
    assert by_k[92] == results.SKIPPED and by_k[112] == results.SKIPPED
    skipped = next(p for p in doc["points"] if p["k"] == 92)
    assert "budget" in skipped["error"] and "--thorough" in skipped["error"]


def test_thorough_has_no_budget(tmp_path, monkeypatch, fake_hardware):
    clock = {"t": 0.0}
    monkeypatch.setattr(sweep.time, "time", lambda: clock["t"])

    def fake_measure_k(*, model, k, spec, **kwargs):
        clock["t"] += 4000.0
        return ok_point(k, spec)

    monkeypatch.setattr(measure, "measure_k", fake_measure_k)
    doc, _ = sweep.run(
        model="stub/model", spec=SPEC, k_list=[32, 64, 92], out_path=str(tmp_path / "out.json"), budget_seconds=None
    )
    assert all(p["status"] == results.OK for p in doc["points"])


def test_resume_measures_only_what_is_missing(tmp_path, monkeypatch, fake_hardware):
    out = str(tmp_path / "out.json")
    monkeypatch.setattr(measure, "measure_k", lambda *, model, k, spec, **kw: ok_point(k, spec))
    sweep.run(model="stub/model", spec=SPEC, k_list=[32, 64], out_path=out)

    seen = []

    def fake_measure_k(*, model, k, spec, **kwargs):
        seen.append(k)
        return ok_point(k, spec)

    monkeypatch.setattr(measure, "measure_k", fake_measure_k)
    doc, _ = sweep.run(model="stub/model", spec=SPEC, k_list=[32, 64, 92], out_path=out, resume=True)
    assert seen == [92]
    assert [p["k"] for p in doc["points"]] == [32, 64, 92]


def test_resume_refuses_to_mix_environments(tmp_path, monkeypatch, fake_hardware):
    out = str(tmp_path / "out.json")
    monkeypatch.setattr(measure, "measure_k", lambda *, model, k, spec, **kw: ok_point(k, spec))
    sweep.run(model="stub/model", spec=SPEC, k_list=[32, 64], out_path=out)

    other = gpuinfo.Gpu(index=0, name="Different GPU", vram_mib=81920, driver_version="999.99")
    monkeypatch.setattr(gpuinfo, "primary", lambda device=0: other)
    doc, _ = sweep.run(model="stub/model", spec=SPEC, k_list=[92], out_path=out, resume=True)
    assert [p["k"] for p in doc["points"]] == [92]  # the old points are not carried over
    assert doc["hardware"]["name"] == "Different GPU"


def test_a_measured_k_is_replaced_not_duplicated(tmp_path, monkeypatch, fake_hardware):
    out = str(tmp_path / "out.json")
    monkeypatch.setattr(measure, "measure_k", lambda *, model, k, spec, **kw: ok_point(k, spec))
    sweep.run(model="stub/model", spec=SPEC, k_list=[64], out_path=out)
    doc, _ = sweep.run(model="stub/model", spec=SPEC, k_list=[64], out_path=out)
    assert [p["k"] for p in doc["points"]] == [64]
