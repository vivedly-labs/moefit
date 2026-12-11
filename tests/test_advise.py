"""The recommendation, on fixture data. No GPU, no network, no subprocess.

This is the file a stranger should read to decide whether pagedbench's advice
is defensible, so every rule in advise.py gets a test that states it.
"""

from __future__ import annotations

import json
import os

import pytest

from pagedbench import advise, report, results

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "fixture.json")


def point(**overrides):
    base = dict(
        k=92,
        status=results.OK,
        requested_concurrency=32,
        achieved_concurrency=32,
        max_graph_concurrency=32,
        latency_ms={"p50": 120.0, "p95": 150.0, "p99": 170.0},
        throughput_tok_s=1800.0,
        vram={"peak_mib": 14000, "kv_cache_mib": 2048, "headroom_mib": 2000},
        iterations=3,
    )
    base.update(overrides)
    return results.new_point(**base)


def doc(*points, synthetic=False, model="Qwen/Qwen3-30B-A3B"):
    document = results.new_results(
        model=model,
        top_k=8,
        hardware={"name": "NVIDIA GeForce RTX 5070 Ti", "vram_mib": 16303, "driver_version": "000.00"},
        stack={"python": "3.11.0", "sglang": "0.4.0", "torch": "2.5.0"},
        workload={"prompt_tokens": 512, "output_tokens": 128, "requested_concurrency": 32},
        synthetic=synthetic,
    )
    document["points"] = list(points)
    return document


# --- SLA parsing ------------------------------------------------------------


@pytest.mark.parametrize(
    "text,metric,ms",
    [
        ("p95=200ms", "p95", 200.0),
        ("p95=200", "p95", 200.0),
        ("p99=1.5s", "p99", 1500.0),
        ("p50=80ms", "p50", 80.0),
        ("  P95 = 250 ms ", "p95", 250.0),
        ("p95<200ms", "p95", 200.0),
    ],
)
def test_parse_sla_accepts_the_documented_forms(text, metric, ms):
    sla = advise.parse_sla(text)
    assert (sla.metric, sla.ms) == (metric, ms)


@pytest.mark.parametrize("text", ["", "soon", "p42=200ms", "200ms", "p95=fast", None])
def test_parse_sla_rejects_everything_else(text):
    with pytest.raises(advise.AdviseError):
        advise.parse_sla(text)


# --- the selection rule -----------------------------------------------------


def test_highest_throughput_wins():
    recommendation = advise.recommend(
        doc(point(k=64, throughput_tok_s=1100.0), point(k=92, throughput_tok_s=1840.0)),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert recommendation.recommended.k == 92
    assert recommendation.exit_code == advise.EXIT_OK


def test_p95_breaks_a_throughput_tie():
    recommendation = advise.recommend(
        doc(
            point(k=64, throughput_tok_s=1800.0, latency_ms={"p50": 120.0, "p95": 180.0, "p99": 190.0}),
            point(k=92, throughput_tok_s=1800.0, latency_ms={"p50": 110.0, "p95": 150.0, "p99": 170.0}),
        ),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert recommendation.recommended.k == 92


def test_lower_k_breaks_the_rest_because_it_leaves_vram_free():
    recommendation = advise.recommend(
        doc(point(k=64), point(k=92)),  # identical metrics
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert recommendation.recommended.k == 64


def test_the_recommended_k_is_printed_first():
    recommendation = advise.recommend(
        doc(point(k=64, throughput_tok_s=1100.0), point(k=92, throughput_tok_s=1840.0)),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert recommendation.candidates[0].k == 92


# --- one reason per rejected K ---------------------------------------------


def test_oom_is_rejected_with_its_error():
    candidate = advise.classify(
        point(k=144, status=results.OOM, error="torch.OutOfMemoryError", latency_ms={}),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert (candidate.ok, candidate.reason) == (False, "OOM")
    assert "OutOfMemory" in candidate.detail


def test_server_failure_is_not_reported_as_slow():
    candidate = advise.classify(
        point(k=92, status=results.SERVER_FAILED, error="exited with code 1", latency_ms={}),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert candidate.reason == "server failed to start"


def test_skipped_k_says_it_was_not_measured():
    candidate = advise.classify(
        point(k=128, status=results.SKIPPED, error="budget spent", latency_ms={}),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert candidate.reason == "not measured"


def test_concurrency_ceiling_below_the_request_is_kv_cache_starved():
    candidate = advise.classify(point(k=128, max_graph_concurrency=16), advise.parse_sla("p95=200ms"), 32)
    assert (candidate.ok, candidate.reason) == (False, "KV-cache starved")
    assert "16 concurrent" in candidate.detail and "32" in candidate.detail


def test_achieved_concurrency_below_the_request_is_kv_cache_starved():
    candidate = advise.classify(point(k=112, achieved_concurrency=20), advise.parse_sla("p95=200ms"), 32)
    assert (candidate.ok, candidate.reason) == (False, "KV-cache starved")
    assert "only 20 of 32" in candidate.detail


def test_missing_the_sla_with_vram_to_spare_is_pcie_bound():
    candidate = advise.classify(
        point(k=64, latency_ms={"p50": 268.0, "p95": 310.0, "p99": 352.0}, vram={"headroom_mib": 3400}),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert (candidate.ok, candidate.reason) == (False, "PCIe bound")
    assert "raise K" in candidate.detail


def test_missing_the_sla_with_no_vram_free_is_just_a_miss():
    candidate = advise.classify(
        point(k=120, latency_ms={"p50": 268.0, "p95": 310.0, "p99": 352.0}, vram={"headroom_mib": 128}),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert candidate.reason == "misses p95"


def test_the_sla_metric_is_the_one_that_is_checked():
    sample = point(latency_ms={"p50": 120.0, "p95": 150.0, "p99": 900.0})
    assert advise.classify(sample, advise.parse_sla("p95=200ms"), 32).ok
    assert not advise.classify(sample, advise.parse_sla("p99=200ms"), 32).ok


def test_every_rejected_k_has_a_reason():
    recommendation = advise.recommend(
        doc(
            point(k=64, latency_ms={"p50": 268.0, "p95": 310.0, "p99": 352.0}, vram={"headroom_mib": 3400}),
            point(k=92),
            point(k=128, max_graph_concurrency=16),
            point(k=144, status=results.OOM, latency_ms={}),
        ),
        advise.parse_sla("p95=200ms"),
        32,
    )
    for candidate in recommendation.candidates:
        assert candidate.reason, f"K={candidate.k} was rejected without a reason"


# --- no usable K ------------------------------------------------------------


def test_no_k_meets_the_sla_exits_three_and_still_names_the_closest():
    recommendation = advise.recommend(
        doc(point(k=64, latency_ms={"p50": 268.0, "p95": 310.0, "p99": 352.0}),
            point(k=92, latency_ms={"p50": 200.0, "p95": 250.0, "p99": 300.0})),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert recommendation.recommended is None
    assert recommendation.exit_code == advise.EXIT_SLA_UNMET
    assert recommendation.closest.k == 92
    assert any("Closest is K=92" in note for note in recommendation.notes)
    assert "92" in recommendation.launch_command()  # still gives you something to paste


def test_nothing_usable_at_all_exits_four():
    recommendation = advise.recommend(
        doc(point(k=128, status=results.OOM, latency_ms={}), point(k=144, status=results.OOM, latency_ms={})),
        advise.parse_sla("p95=200ms"),
        32,
    )
    assert recommendation.exit_code == advise.EXIT_NO_USABLE_K
    assert recommendation.launch_command() is None


def test_an_empty_results_file_is_an_error_not_a_recommendation():
    with pytest.raises(advise.AdviseError):
        advise.recommend(doc(), advise.parse_sla("p95=200ms"), 32)


def test_a_sweep_run_at_lower_concurrency_is_called_out():
    recommendation = advise.recommend(doc(point(k=92)), advise.parse_sla("p95=200ms"), 64)
    assert any("re-run the sweep" in note for note in recommendation.notes)


# --- the launch command, which is the thing people paste --------------------


def test_launch_command_is_exact():
    assert advise.launch_command("Qwen/Qwen3-30B-A3B", 92, 32) == (
        "python -m sglang.launch_server --model-path Qwen/Qwen3-30B-A3B \\\n"
        "  --enable-paged-experts --paged-experts-num-resident 92 \\\n"
        "  --max-running-requests 32"
    )


def test_launch_command_passes_through_extra_server_args():
    command = advise.launch_command("m", 8, 4, extra_args=["--mem-fraction-static", "0.9"])
    assert command.endswith("--mem-fraction-static 0.9")
    assert command.count("\\\n") == 3


# --- the committed fixture, end to end -------------------------------------


def test_the_committed_fixture_is_valid_and_labelled_synthetic():
    with open(FIXTURE, "r", encoding="utf-8") as handle:
        document = results.validate(json.load(handle))
    assert document["synthetic"] is True
    assert "NOT MEASURED" in document["description"]


def test_advise_on_the_committed_fixture_recommends_92_and_warns_loudly():
    document = results.load(FIXTURE)
    recommendation = advise.recommend(document, advise.parse_sla("p95=200ms"), 32)
    assert recommendation.recommended.k == 92
    rendered = report.render(recommendation)
    assert "Qwen3-30B-A3B on RTX 5070 Ti (16GB)" in rendered
    assert "Recommended: K=92" in rendered
    assert "--paged-experts-num-resident 92" in rendered
    assert "SYNTHETIC DATA" in rendered
    assert "illustrative, not measured" in rendered
    for reason in ("ok", "KV-cache starved", "PCIe bound", "OOM"):
        assert reason in rendered


def test_json_output_carries_the_same_decision():
    document = results.load(FIXTURE)
    payload = advise.recommend(document, advise.parse_sla("p95=200ms"), 32).as_dict()
    assert payload["recommended_k"] == 92
    assert payload["sla_met"] is True
    assert payload["synthetic"] is True
    assert len(payload["candidates"]) == 5
    assert payload["launch_command"].startswith("python -m sglang.launch_server")
