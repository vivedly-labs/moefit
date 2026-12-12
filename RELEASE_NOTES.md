<!--
  The notes for the NEXT tag. The release workflow passes this file to
  `gh release create --draft`, so it must be true at the moment the tag is
  pushed. Three sections, in this order, nothing else.

  Before tagging v0.1.0, replace every <FILL> below with real measured
  numbers. If any <FILL> is still here, the acceptance criteria in
  RELEASING.md are not met and the tag is premature.
-->

### What this does

moefit tells you the cheapest GPU you can serve your MoE model on, and the
exact flags to do it. It measures `--paged-experts-num-resident` (K) for
SGLang Paged Experts on your own hardware and prints one recommendation plus a
launch command you can paste.

```
$ moefit advise --model Qwen/Qwen3-30B-A3B --sla p95=200ms --concurrency 32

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

Install:

```
pip install moefit
```

### Measured hardware

Each row is a results file committed in `results/`, written by `moefit sweep`
and not edited by hand.

- <FILL> — <FILL model>, SGLang <FILL version>, driver <FILL>
- <FILL> — <FILL model>, SGLang <FILL version>, driver <FILL>

Where paged experts were the **wrong** choice: <FILL — the configuration, the
numbers, and why. This section is not optional.>

How the numbers are produced, and what would invalidate them:
[METHODOLOGY.md](METHODOLOGY.md).

### Known limits

- Single GPU only. No tensor parallelism, no multi-node.
- SGLang Paged Experts only. No vLLM, no TensorRT-LLM.
- No quality evaluation: moefit measures latency, throughput and VRAM. It does
  not tell you whether the model's output got worse.
- Measurement requires Linux, an NVIDIA GPU and a working SGLang install.
  `advise` on a committed results file runs anywhere.
- Closed-loop synthetic load at a fixed prompt and output length. That is not
  your traffic; treat K as a starting point and confirm with `check`.
- Only the hardware listed above has been measured. Every other card is
  unmeasured, and moefit will say so rather than guess.
