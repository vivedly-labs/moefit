"""pagedbench command line: three subcommands, argparse only.

Nothing but argument parsing and dispatch lives here. Every flag except
--model has a working default, because a tool that needs a config file to
answer one question has not answered it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import NORTH_STAR, __version__

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B"
DEFAULT_CONCURRENCY = 32
DEFAULT_SLA = "p95=200ms"
DEFAULT_PROMPT_TOKENS = 512
DEFAULT_OUTPUT_TOKENS = 128
DEFAULT_PORT = 30000
DEFAULT_SWEEP_BUDGET_S = 600  # 10 minutes; --thorough lifts it
_LOG_HINT = ".pagedbench-run/"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pagedbench",
        description=NORTH_STAR,
        epilog=(
            NORTH_STAR
            + "\n\nMechanically: it picks --paged-experts-num-resident (K) for "
            "SGLang Paged Experts by measuring your model on your hardware, then "
            "prints a launch command you can paste.\n"
            "How the numbers are produced: METHODOLOGY.md"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"pagedbench {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="{sweep,advise,check}")

    sweep = sub.add_parser(
        "sweep",
        help="measure a few values of K on this machine and write a results file",
        description="Measure a few values of K on this machine and write a results file.",
    )
    _add_model_flags(sweep)
    _add_workload_flags(sweep)
    sweep.add_argument(
        "--k",
        dest="k_list",
        default=None,
        help="comma-separated K values to measure (default: a coarse sweep sized to your VRAM)",
    )
    sweep.add_argument("--out", default=None, help="results JSON path (default: results/<model>_<gpu>.json)")
    sweep.add_argument("--iterations", type=int, default=3, help="measured repeats per K (default: 3)")
    sweep.add_argument(
        "--budget-seconds",
        type=int,
        default=DEFAULT_SWEEP_BUDGET_S,
        help=f"stop starting new points after this long (default: {DEFAULT_SWEEP_BUDGET_S})",
    )
    sweep.add_argument("--thorough", action="store_true", help="no time budget; measure every requested K")
    sweep.add_argument("--resume", action="store_true", help="keep points already in --out and measure only what is missing")
    sweep.set_defaults(func=_cmd_sweep)

    advise = sub.add_parser(
        "advise",
        help="read a results file and print the recommended K plus a launch command",
        description="Read a results file and print the recommended K plus a launch command.",
    )
    _add_model_flags(advise)
    advise.add_argument("--results", default=None, help="results JSON to read (default: the newest file in results/ for this model and GPU)")
    advise.add_argument("--sla", default=DEFAULT_SLA, help=f"latency target, e.g. p95=200ms (default: {DEFAULT_SLA})")
    advise.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help=f"concurrent requests you intend to serve (default: {DEFAULT_CONCURRENCY})")
    advise.add_argument("--json", action="store_true", help="print the recommendation as JSON instead of a report")
    advise.set_defaults(func=_cmd_advise)

    check = sub.add_parser(
        "check",
        help="compare a fresh measurement against pagedbench.lock and fail on regression",
        description="Compare a fresh measurement against pagedbench.lock and fail on regression.",
    )
    _add_model_flags(check)
    _add_workload_flags(check)
    check.add_argument("--k", type=int, default=None, help="K to measure (default: the K in the lock file)")
    check.add_argument("--sla", default=DEFAULT_SLA, help=f"recorded in the lock for context (default: {DEFAULT_SLA})")
    check.add_argument("--lock", default="pagedbench.lock", help="lock file to compare against (default: pagedbench.lock)")
    check.add_argument("--write-lock", action="store_true", help="write the lock file from this run instead of comparing")
    check.add_argument("--tolerance", type=float, default=10.0, help="percent a metric may move before it is a regression (default: 10)")
    check.set_defaults(func=_cmd_check)

    return parser


def _add_model_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"model path or HF id (default: {DEFAULT_MODEL})")
    p.add_argument("--device", type=int, default=0, help="CUDA device index to measure on (default: 0)")


def _add_workload_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help=f"concurrent clients in the load (default: {DEFAULT_CONCURRENCY})")
    p.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS, help=f"prompt length in tokens (default: {DEFAULT_PROMPT_TOKENS})")
    p.add_argument("--output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS, help=f"tokens generated per request (default: {DEFAULT_OUTPUT_TOKENS})")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to run the SGLang server on (default: {DEFAULT_PORT})")
    p.add_argument("--sglang-arg", action="append", default=[], metavar="ARG", help="extra argument passed through to sglang.launch_server (repeatable)")


def _cmd_sweep(args: argparse.Namespace) -> int:
    from . import gpuinfo
    from . import results as results_mod
    from . import sweep as sweep_mod
    from .load import WorkloadSpec

    spec = _workload(args)
    try:
        k_list = sweep_mod.parse_k_list(args.k_list)
    except ValueError as exc:
        print(f"pagedbench sweep: {exc}", file=sys.stderr)
        return 2

    budget = None if args.thorough else float(args.budget_seconds)
    try:
        doc, path = sweep_mod.run(
            model=args.model,
            spec=spec,
            k_list=k_list if args.k_list else None,
            out_path=args.out,
            device=args.device,
            port=args.port,
            iterations=args.iterations,
            extra_args=args.sglang_arg,
            budget_seconds=budget,
            resume=args.resume,
        )
    except gpuinfo.GpuDetectionError as exc:
        print(f"pagedbench sweep: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\npagedbench sweep: interrupted. Points measured so far are saved; "
              "re-run with --resume to finish.", file=sys.stderr)
        return 130

    measured = [p for p in doc["points"] if p["status"] == results_mod.OK]
    if not measured:
        print(
            f"pagedbench sweep: no K produced a usable measurement. See {path} and the "
            f"server logs in {_LOG_HINT}.",
            file=sys.stderr,
        )
        return 5

    print("")
    print(f"pagedbench: {len(measured)} of {len(doc['points'])} points usable. Next:")
    print(f"  pagedbench advise --model {args.model} --results {path} --concurrency {spec.concurrency}")
    return 0


def _workload(args: argparse.Namespace):
    """Request and warmup counts are derived from concurrency, not asked for."""
    from .load import WorkloadSpec

    return WorkloadSpec(
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        concurrency=args.concurrency,
        requests=max(32, args.concurrency * 4),
        warmup_requests=max(8, args.concurrency),
    )


def _cmd_advise(args: argparse.Namespace) -> int:
    from . import advise as advise_mod
    from . import report as report_mod
    from . import results as results_mod

    try:
        sla = advise_mod.parse_sla(args.sla)
    except advise_mod.AdviseError as exc:
        print(f"pagedbench advise: {exc}", file=sys.stderr)
        return 2

    path = args.results or _default_results_path(args)
    if path is None:
        print(
            "pagedbench advise: no results file found for this model and GPU. "
            "Run `pagedbench sweep` first, or pass --results.",
            file=sys.stderr,
        )
        return 2

    try:
        doc = results_mod.load(path)
        recommendation = advise_mod.recommend(doc, sla, args.concurrency)
    except (results_mod.ResultsError, advise_mod.AdviseError) as exc:
        print(f"pagedbench advise: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(recommendation.as_dict(), indent=2))
    else:
        print(report_mod.render(recommendation))
    return recommendation.exit_code


def _default_results_path(args: argparse.Namespace) -> Optional[str]:
    """The committed results file for this model and GPU, if there is one."""
    from . import gpuinfo
    from . import results as results_mod

    try:
        slug = gpuinfo.primary(args.device).slug
    except gpuinfo.GpuDetectionError:
        return None
    return results_mod.find_existing(args.model, slug)


def _cmd_check(args: argparse.Namespace) -> int:
    from . import check as check_mod
    from . import gpuinfo
    from . import measure as measure_mod
    from . import results as results_mod
    from . import sweep as sweep_mod

    lock: Optional[dict] = None
    if not args.write_lock:
        try:
            with open(args.lock, "r", encoding="utf-8") as handle:
                lock = check_mod.validate_lock(json.load(handle))
        except FileNotFoundError:
            print(
                f"pagedbench check: no lock file at {args.lock}. Write one first:\n"
                f"  pagedbench check --model {args.model} --k <K> --write-lock",
                file=sys.stderr,
            )
            return 2
        except (ValueError, check_mod.LockError) as exc:
            print(f"pagedbench check: {exc}", file=sys.stderr)
            return 2

    k = args.k or (lock or {}).get("k")
    if not k:
        print(
            "pagedbench check: no K to measure. Pass --k, or run `pagedbench advise` "
            "to find one first.",
            file=sys.stderr,
        )
        return 2

    spec = _workload(args)
    try:
        gpu = gpuinfo.primary(args.device)
    except gpuinfo.GpuDetectionError as exc:
        print(f"pagedbench check: {exc}", file=sys.stderr)
        return 2

    top_k, _ = measure_mod.detect_top_k(args.model)
    workload = dict(spec.as_dict())
    workload["sglang_args"] = list(args.sglang_arg)
    doc = results_mod.new_results(
        model=args.model,
        top_k=top_k,
        hardware=gpu.as_dict(),
        stack=gpuinfo.stack_versions(),
        workload=workload,
    )

    print(f"pagedbench check: measuring K={k} on {gpu.name}")
    try:
        point = measure_mod.measure_k(
            model=args.model,
            k=int(k),
            spec=spec,
            top_k=top_k,
            device=args.device,
            port=args.port,
            iterations=1,
            extra_args=args.sglang_arg,
            vram_total_mib=gpu.vram_mib,
        )
    except KeyboardInterrupt:
        print("\npagedbench check: interrupted.", file=sys.stderr)
        return 130
    results_mod.upsert_point(doc, point)

    if args.write_lock:
        if point["status"] != results_mod.OK:
            print(
                f"pagedbench check: refusing to write a lock from an unusable measurement "
                f"(status {point['status']}: {point.get('error')})",
                file=sys.stderr,
            )
            return check_mod.EXIT_NOT_MEASURED
        new_lock = check_mod.build_lock(doc=doc, point=point, sla=args.sla, tolerance_pct=args.tolerance)
        existed = os.path.exists(args.lock)
        with open(args.lock, "w", encoding="utf-8") as handle:
            json.dump(new_lock, handle, indent=2)
            handle.write("\n")
        print(f"pagedbench check: {'replaced' if existed else 'wrote'} {args.lock} at K={k}")
        print(json.dumps(new_lock["metrics"], indent=2))
        return 0

    report = check_mod.compare(lock, doc, point, tolerance_pct=args.tolerance)
    print(report.render())
    return report.exit_code


def _not_wired(name: str, url: str) -> int:
    print(f"pagedbench {name}: not wired up in this build yet. Tracking: {url}", file=sys.stderr)
    return 70


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
