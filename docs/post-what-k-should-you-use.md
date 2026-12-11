# DRAFT — NOT PUBLISHABLE YET

> **Status: unpublished draft.** Every `[[MEASURED: ...]]` marker below is a
> placeholder for a number that does not exist yet. They must be filled from a
> real `pagedbench sweep` on real hardware before this is posted anywhere. Do
> not invent them, do not estimate them, and do not publish this with them in
> place. See [RELEASING.md](../RELEASING.md).

---

# What K should you actually use for Paged Experts on a 16GB card?

## The problem

You have a 30B-parameter mixture-of-experts model and a consumer GPU. On paper
the model does not fit. SGLang's Paged Experts says it does: keep some experts
resident in VRAM, page the rest in as the router asks for them.

Then it asks you for a number. `--paged-experts-num-resident K`. There is no
default that is right for your card, and the two ways of being wrong do not look
alike.

**Too low.** Every decode step needs experts that are not resident, so the
server copies them across PCIe while your GPU waits. Latency climbs. The
tell is that your VRAM is *not* full — you are paying for memory you never
used. [[MEASURED: p95 and free VRAM at a low K]]

**Too high.** Expert residency has eaten the VRAM that KV cache needed. Each
request now costs more memory than you have left, so the server runs fewer of
them at once. Per-request latency can look *better* here, which is the trap: you
are serving a third of the traffic. [[MEASURED: p95, throughput and achieved
concurrency at a high K]]

There is also a coupling that is easy to miss: K constrains how many requests
can decode concurrently, because the decode CUDA graphs are captured only up to
a bounded batch size. So "what K?" is not separable from "how many users at
once?".

## Measuring it instead of arguing about it

[[MEASURED: the sweep table — K, p95, throughput, achieved concurrency, verdict,
for one 16GB card and one H100, with the sweep output pasted verbatim]]

Definitions, warmup policy, how VRAM headroom was sampled and what was *not*
measured: [METHODOLOGY.md](../METHODOLOGY.md). Short version: closed-loop load,
fixed prompt and output length, warmup discarded, three iterations per K, p95
reported as the median across iterations with the min–max spread published next
to it.

## Where paged experts were the wrong choice

[[MEASURED: a configuration where enabling paged experts lost. The numbers, the
environment, and the reason. This section is not optional and it goes before the
tool is mentioned.]]

## The shape of the answer

[[MEASURED: the one or two sentences that generalise — e.g. the band of K that
worked, and what it was bounded by on each side.]]

If you want to run this on your own card, the sweep above is one command:

```
pip install pagedbench
pagedbench sweep --model Qwen/Qwen3-30B-A3B
pagedbench advise --model Qwen/Qwen3-30B-A3B --sla p95=200ms --concurrency 32
```

It prints the recommended K and the launch command, and a reason next to every K
it rejected. It is Apache-2.0, has no telemetry and no accounts, and measures
latency, throughput and memory only — it says nothing about output quality.

Measured something it got wrong? That is the most useful issue you can file.
