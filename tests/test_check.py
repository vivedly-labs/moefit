"""Regression rules. Pure functions over two dicts, so they can be argued with."""

from __future__ import annotations

import pytest

from pagedbench import check, results


def doc(gpu="Stub GPU 16GB", vram=16303, sglang="0.1.0", model="stub/model", concurrency=32):
    return results.new_results(
        model=model,
        top_k=8,
        hardware={"name": gpu, "vram_mib": vram, "driver_version": "000.00"},
        stack={"python": "3.11.0", "sglang": sglang, "torch": None},
        workload={
            "prompt_tokens": 512,
            "output_tokens": 128,
            "requested_concurrency": concurrency,
        },
    )


def point(p50=120.0, p95=150.0, tput=1800.0, concurrency=32, status=results.OK, k=92):
    return results.new_point(
        k=k,
        status=status,
        requested_concurrency=32,
        achieved_concurrency=concurrency,
        latency_ms={"p50": p50, "p95": p95, "p99": p95 + 20},
        throughput_tok_s=tput,
        iterations=1,
    )


def lock_for(**kwargs):
    return check.build_lock(doc=doc(), point=point(**kwargs), sla="p95=200ms", tolerance_pct=10.0)


def test_lock_is_small_readable_and_versioned():
    lock = lock_for()
    assert lock["lock_schema_version"] == check.LOCK_SCHEMA_VERSION
    assert lock["k"] == 92
    assert lock["model"] == "stub/model"
    assert lock["sla"] == "p95=200ms"
    assert lock["environment"] == {
        "gpu": "Stub GPU 16GB",
        "vram_mib": 16303,
        "sglang": "0.1.0",
        "driver_version": "000.00",
    }
    assert lock["metrics"] == {
        "p50_ms": 120.0,
        "p95_ms": 150.0,
        "throughput_tok_s": 1800.0,
        "achieved_concurrency": 32,
    }
    assert lock["written_by"].startswith("pagedbench ")


def test_unknown_lock_schema_is_refused():
    with pytest.raises(check.LockError, match="lock_schema_version"):
        check.validate_lock({"lock_schema_version": 99, "model": "x", "k": 1, "metrics": {}, "environment": {}, "workload": {}})


def test_identical_measurement_passes():
    report = check.compare(lock_for(), doc(), point())
    assert report.exit_code == check.EXIT_OK
    assert report.regressions == []
    assert "within tolerance" in report.render()


def test_small_movement_inside_tolerance_passes():
    report = check.compare(lock_for(), doc(), point(p95=160.0, tput=1700.0))
    assert report.exit_code == check.EXIT_OK
    assert "+6.7%" in report.render()


def test_p95_regression_fails_and_says_what_moved():
    report = check.compare(lock_for(), doc(), point(p95=195.0))
    assert report.exit_code == check.EXIT_REGRESSION
    text = report.render()
    assert "FAIL" in text and "p95_ms: 150 -> 195 (+30.0%, worse)" in text
    assert "REGRESSION: p95_ms" in text


def test_throughput_regression_fails():
    report = check.compare(lock_for(), doc(), point(tput=1400.0))
    assert report.exit_code == check.EXIT_REGRESSION
    assert [m.metric for m in report.regressions] == ["throughput_tok_s"]


def test_losing_concurrency_is_a_regression():
    report = check.compare(lock_for(), doc(), point(concurrency=20))
    assert report.exit_code == check.EXIT_REGRESSION
    assert "achieved_concurrency" in [m.metric for m in report.regressions]


def test_improvements_are_printed_but_pass():
    report = check.compare(lock_for(), doc(), point(p95=100.0, tput=2400.0))
    assert report.exit_code == check.EXIT_OK
    text = report.render()
    assert "better" in text and "up" in text


def test_tolerance_flag_is_applied_uniformly_and_printed():
    strict = check.compare(lock_for(), doc(), point(p95=160.0), tolerance_pct=5.0)
    assert strict.exit_code == check.EXIT_REGRESSION
    assert "tolerance 5%" in strict.render()
    loose = check.compare(lock_for(), doc(), point(p95=195.0), tolerance_pct=50.0)
    assert loose.exit_code == check.EXIT_OK


def test_changed_gpu_is_a_mismatch_not_a_pass():
    report = check.compare(lock_for(), doc(gpu="Different GPU", vram=81920), point())
    assert report.exit_code == check.EXIT_ENVIRONMENT_MISMATCH
    text = report.render()
    assert "GPU differs" in text and "--write-lock" in text


def test_tolerance_cannot_paper_over_an_environment_mismatch():
    report = check.compare(lock_for(), doc(concurrency=8), point(), tolerance_pct=1000.0)
    assert report.exit_code == check.EXIT_ENVIRONMENT_MISMATCH
    assert "workload concurrency differs" in report.render()


def test_sglang_change_is_surfaced_not_hidden():
    report = check.compare(lock_for(), doc(sglang="0.2.0"), point())
    assert report.exit_code == check.EXIT_OK
    assert "sglang changed: lock 0.1.0, this run 0.2.0" in report.render()


def test_unmeasurable_k_is_its_own_outcome():
    report = check.compare(lock_for(), doc(), point(status=results.OOM))
    assert report.exit_code == check.EXIT_NOT_MEASURED
    text = report.render()
    assert "Nothing was compared" in text
    assert "p95_ms: 150 -> not measured" in text
