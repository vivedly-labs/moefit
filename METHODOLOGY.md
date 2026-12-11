# METHODOLOGY

How every number pagedbench prints is produced. If you cannot follow a number
back to the code that made it, do not trust it — and tell us, because that is
a bug in this document.

Read `pagedbench/load.py` for the definitions and `pagedbench/measure.py` for
the loop. Both are short on purpose.

---

## What pagedbench is measuring

One question: for SGLang's Paged Experts, what value of
`--paged-experts-num-resident` (**K**) should you run, on *your* card, for
*your* model, at *your* concurrency?

K is the number of expert slots kept resident in VRAM. Too low and the server
copies experts across PCIe on every decode step. Too high and the residency has
eaten the VRAM you needed for KV cache, so concurrency collapses. The answer is
hardware-specific, which is why pagedbench measures rather than models it.

---

## Latency

- **Definition:** end-to-end, **client-side**, per request — from the moment the
  request is written to the socket to the moment the last token arrives.
  Server-side queueing is therefore *included*, deliberately: it is what your
  users experience.
- **Population:** measured requests that completed. Warmup requests and failed
  requests are excluded; failures are counted separately and reported.
- **Percentiles:** p50, p95, p99 by linear interpolation between order
  statistics (`load.percentile`). An empty sample returns `null`, never 0 and
  never an invented value.
- **TTFT:** client-side time to the first streamed chunk, reported at p50 and
  p95.

## Iterations and spread

- Default **3 measured iterations** per K, after warmup.
- Percentiles are computed **per iteration**. The headline p95 is the **median
  of the per-iteration p95 values**; the published `p95_spread_ms` is their
  `[min, max]`.
- The spread is printed in the report footer. One iteration is not a
  measurement, and a single number with no spread is a claim, not a result.

## Warmup

- Default **max(8, concurrency)** warmup requests, run as a **separate phase**
  before the measured iterations.
- Warmup results are discarded and never touched again — not averaged in, not
  reported.
- Why: the first requests after a server comes up pay for CUDA-graph capture,
  allocator warmup and the first expert fetches. Including them would measure
  startup, not steady state.

## Workload and arrival pattern

| Default | Value | Flag |
|---|---|---|
| Prompt length | 512 tokens (approximate, see below) | `--prompt-tokens` |
| Output length | 128 tokens, forced | `--output-tokens` |
| Concurrency | 32 | `--concurrency` |
| Measured requests per iteration | `max(32, concurrency × 4)` | derived |
| Warmup requests | `max(8, concurrency)` | derived |
| Arrival | closed-loop | fixed in v1 |

- **Closed-loop** means `concurrency` clients each send a request, wait for it
  to finish, and send the next. That is what a server behind a queue sees. It is
  *not* an open-loop Poisson arrival process; pagedbench does not model one in
  v1.
- Output length is forced with `max_tokens` + `min_tokens` + `ignore_eos`, so
  every request does the same amount of decode work at every K.
- **Prompt length is approximate.** pagedbench does not load the model's
  tokenizer; it builds a fixed prompt from common single-token English words, so
  "512 tokens" means "512 such words". The *same* prompt is used for every K, so
  comparisons between K values are unaffected. Absolute prompt length may be off
  by a few percent.

## VRAM

- A background sampler polls `nvidia-smi --query-gpu=memory.used` every
  **0.5 s**, started before the measured iterations and stopped after them, so
  `peak_mib` is the peak observed **during the measured load** — not after it,
  when allocations may already have been released.
- `headroom_mib = total VRAM − peak_mib`. Total comes from
  `nvidia-smi --query-gpu=memory.total`.
- `kv_cache_mib` is recorded **only** when the server reports it in
  `/get_server_info`. It is never inferred.
- The sampler degrades to `null` rather than failing a run. Note that
  `memory.used` is whole-device, so anything else on the card is included —
  measure on an idle GPU.

## Concurrency ceiling, and the `K // top_k` boundary

K is coupled to batch size: decode CUDA graphs are captured only up to a
bounded concurrency, so a K that is wrong for your batch size shows up as
requests that cannot run concurrently rather than as slow requests.

pagedbench records that ceiling as `max_graph_concurrency`, and says where it
came from, in the point's `notes`:

1. **`server:<field>`** — read from the server's own `/get_server_info`
   (`cuda_graph_max_bs`, `max_running_requests`, `max_num_reqs`). Preferred.
2. **`derived:K//top_k`** — the advisory bound used only when the server reports
   nothing. `top_k` comes from the model config on disk
   (`num_experts_per_tok`) when available, otherwise a recorded default of 8.

`achieved_concurrency` is a separate, measured quantity: the maximum number of
**successful requests in flight at once**, computed client-side from request
start and finish times. Its honest limitation: it sees requests the server
refused or dropped, not requests it merely queued.

## The rejection reasons

`advise` prints one line per K. The reasons are derived from measured fields
only — the rules are in `pagedbench/advise.py:classify`:

| Reason | Rule |
|---|---|
| `ok` | serves the requested concurrency and meets the SLA percentile |
| `KV-cache starved` | `max_graph_concurrency` or `achieved_concurrency` is below the requested concurrency |
| `PCIe bound` | misses the SLA **while** `headroom_mib ≥ 1024` — VRAM is still free, so the time is going into copying experts, and K should go up |
| `misses p95` | misses the SLA with little VRAM free (so it is not a residency problem) |
| `OOM` | the server ran out of VRAM at this K |
| `server failed to start` | the server died during startup |
| `not measured` | skipped by the sweep (time budget, or a smaller K already OOMed) |

The `PCIe bound` threshold is **1024 MiB**, a single constant
(`advise.PCIE_HEADROOM_MIB`). It is a heuristic, not a measurement of PCIe
traffic. If you think it is wrong, change the constant and say so with numbers —
that argument is welcome and is exactly why the threshold lives in one place.

## Selection rule

In order, in `advise.recommend`:

1. Drop every K without a usable measurement (OOM, server failure, skipped).
2. Drop every K that could not serve the requested concurrency.
3. Drop every K that misses the SLA percentile.
4. Of what remains: **highest throughput**, tie-broken by **lower p95**, then by
   **lower K** (a lower K leaves more VRAM for everything else).

`advise` exits `3` when no K meets the SLA and still prints the closest one.

## Environment recorded in every results file

- GPU name, total VRAM, driver version, CUDA version as the driver reports it
- `sglang`, `torch` and Python versions, from installed package metadata
- Model path, `top_k`, and the source of `top_k` and expert count
- The full workload above, plus any `--sglang-arg` passed through
- Tool version, timestamp, sweep duration

Unknown values are recorded as `null`. Nothing is guessed. The exact server
command line is printed on stdout at every launch, with `CUDA_VISIBLE_DEVICES`,
and the server log path is printed next to it.

## Regression checking

`pagedbench check` measures the locked K once (1 iteration) and compares against
`pagedbench.lock`. p50/p95 moving up, or throughput/achieved concurrency moving
down, by more than `--tolerance` (default 10%) is a regression. A changed model,
GPU, VRAM size or workload shape is reported as an **environment mismatch** with
its own exit code rather than being scored — and `--tolerance` cannot override
it. A changed SGLang version is surfaced as a note, because it is usually the
thing that moved.

---

## What pagedbench does NOT measure

Say this part out loud, because it is where tools like this mislead people:

- **Output quality.** Nothing here checks that a K produces the same tokens as
  another K. If paged experts change outputs, pagedbench will not notice.
- **Multi-GPU.** Single device only. No tensor, pipeline or expert parallelism.
- **The SSD / expert-pack path.** Not exercised at all.
- **Backends other than SGLang.** No vLLM, no TensorRT-LLM.
- **Open-loop arrival, bursty traffic, or mixed prompt lengths.** One fixed
  shape per run.
- **Prefill-heavy or long-context behaviour** beyond the configured prompt
  length.
- **Cost.** It reports what fits and how fast; it does not price anything.
- **PCIe traffic directly.** "PCIe bound" is an inference from latency plus free
  VRAM, not a measured byte count.

## Published results, and the honest state of them

Every file in `results/` carries `synthetic: true` or `false`.

- `synthetic: true` means **hand-written, illustrative, not measured.** It
  exists to lock the output format and to test `advise` without a GPU. The
  report prints `SYNTHETIC DATA` and a warning line for these files. Do not cite
  them, in either direction, as evidence about paged experts.
- `synthetic: false` means it came out of `pagedbench sweep` on real hardware,
  with the environment above recorded in the file.

**As of this commit, every committed results file is synthetic.** Real hardware
profiles are tracked as open issues and are a release blocker for v0.1.0, along
with publishing at least one measured configuration where paged experts are the
*wrong* choice. A tool that has only ever published flattering numbers has not
earned anyone's trust.
