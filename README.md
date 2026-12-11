# pagedbench

> **pagedbench tells you the cheapest GPU you can serve your MoE model on, and the exact flags to do it.**

```
$ pagedbench advise --model Qwen/Qwen3-30B-A3B --sla p95=200ms --concurrency 32

Qwen3-30B-A3B on RTX 5070 Ti (16GB)

  K=92   p95 148ms  1,840 tok/s  concurrency 32  ok
  K=112  p95 144ms  1,310 tok/s  concurrency 20  KV-cache starved
  K=64   p95 310ms  1,120 tok/s  concurrency 32  PCIe bound
  K=128  p95 141ms    980 tok/s  concurrency 12  KV-cache starved
  K=144  p95 -          - tok/s  concurrency -   OOM

  Recommended: K=92

  python -m sglang.launch_server --model-path Qwen/Qwen3-30B-A3B \
    --enable-paged-experts --paged-experts-num-resident 92 \
    --max-running-requests 32
```

> The numbers in that block come from the committed **synthetic** fixture
> (`results/fixture.json`), not from a measured run — pagedbench labels such
> files `SYNTHETIC DATA` in its own output, and so does this README. No measured
> hardware profile is published yet; see
> [Committed results](#committed-results).

## Install

```
pip install git+https://github.com/vivedly-labs/moefit        # PyPI at v0.1.0
pagedbench sweep --model Qwen/Qwen3-30B-A3B && pagedbench advise --model Qwen/Qwen3-30B-A3B
```

`--model` is the only flag you have to pass. Everything else has a working
default, there is no config file, and the only runtime dependency is the Python
standard library.

## Why K matters

`--paged-experts-num-resident` (**K**) is how many expert slots SGLang keeps
resident in VRAM. Set it too low and the server copies experts across PCIe on
every decode step, so latency goes up while your VRAM sits unused — pagedbench
calls that **PCIe bound**. Set it too high and expert residency has eaten the
VRAM you needed for KV cache, so you can no longer run the concurrency you
wanted — **KV-cache starved**. K is also coupled to batch size, because decode
CUDA graphs are captured only up to a bounded concurrency, so the right K
depends on how many requests you intend to serve at once. The sweet spot is
specific to your card, your model and your concurrency, which is why pagedbench
measures it instead of guessing.

**[How every number is produced → METHODOLOGY.md](METHODOLOGY.md)** — including
what pagedbench deliberately does *not* measure.

## The three commands

```
pagedbench sweep   --model <model>              # measure a few K, write results/<model>_<gpu>.json
pagedbench advise  --model <model> --sla p95=200ms --concurrency 32
pagedbench check   --model <model> --write-lock  # then `pagedbench check` in CI
```

`check` exits non-zero when p95, throughput or achieved concurrency has moved
beyond `--tolerance` (default 10%) from `pagedbench.lock`, and prints exactly
what moved:

```
  FAIL  p95_ms: 150 -> 195 (+30.0%, worse)
  REGRESSION: p95_ms moved beyond 10%.
```

## Committed results

| Model | GPU | VRAM | Measured | File |
|---|---|---|---|---|
| Qwen3-30B-A3B | RTX 5070 Ti | 16GB | **no — synthetic** | [`results/fixture.json`](results/fixture.json) |

Two real hardware profiles are a release blocker for v0.1.0, as is publishing at
least one configuration where paged experts turn out to be the *wrong* choice.
Tracked in the [v0.1.0 milestone](https://github.com/vivedly-labs/moefit/milestone/1).

Measured on something else? A results file plus the output of `pagedbench sweep`
is a welcome pull request — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Scope

pagedbench solves one problem: picking K for SGLang Paged Experts on one GPU.
Not in v1, by choice: other backends, multi-GPU, the SSD/expert-pack path,
config files, a web UI, a database, quality evaluation, and anything that phones
home. There is no telemetry, no account and no cloud component, and there never
will be. Requests for the rest become `v2` issues.

## Exit codes

| Command | Code | Meaning |
|---|---|---|
| `advise` | 0 / 3 / 4 | recommendation / no K meets the SLA / no usable K |
| `sweep` | 0 / 5 / 130 | at least one usable point / nothing usable / interrupted, resumable |
| `check` | 0 / 1 / 6 / 7 | within tolerance / regression / environment mismatch / could not measure |
| any | 2 | bad arguments or no GPU detected |

## Project state

v1 code is complete: `sweep`, `advise` and `check` all work, with 72 tests
running in CI without a GPU. What is **not** done is the part that matters most
for a measurement tool: no profile in `results/` has been produced on real
hardware yet, so nothing here has measured anything.

- [RELEASING.md](RELEASING.md) — the v0.1.0 acceptance criteria, what is met, and the three things still blocking the tag
- [SCOREBOARD.md](SCOREBOARD.md) — the five metrics this project judges itself on, weekly
- [CONTRIBUTING.md](CONTRIBUTING.md) — the standing rules, and what a hardware-profile PR needs

## Development

```
pip install -e ".[dev]"
pytest -q          # the whole suite runs without a GPU
```

## License

Apache-2.0. See [LICENSE](LICENSE).
