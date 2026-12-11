# Contributing

## The one problem

pagedbench picks `--paged-experts-num-resident` (K) for SGLang Paged Experts, on
one GPU, and prints the launch command. That is the whole product. A change that
makes that answer faster, more accurate or more trustworthy is welcome. A change
that adds a second problem usually is not.

## Standing rules

1. **One problem, solved completely.** Picking K. That's it.
2. **New capability requests become `v2` issues, not branches.** vLLM or any
   other backend, a backend plugin interface, multi-GPU, the SSD / expert-pack
   path, config files, a web UI or dashboard, a database or daemon, quality and
   accuracy evaluation: all `v2`. Open an issue, label it `v2`, and we will
   argue about it in the open rather than in a half-merged branch.
3. **Never break a flag.** Semantic versioning from v0.1.0 onward. A flag that
   shipped keeps working, or it keeps working with a deprecation warning for a
   full minor cycle.
4. **No telemetry, accounts or cloud component. Ever.** People self-host
   precisely to avoid those. Nothing in pagedbench may make a network call other
   than to the server it launched on localhost.
5. **Readability of `measure.py` is a feature, not a nicety.** If a contributor
   cannot understand how a number was produced in ten minutes, the number will
   not be trusted. `measure.py` stays under ~200 lines. If it grows, that is
   scope creep wearing a lab coat.
6. **Every number is traceable.** If you add a measured field, add it to
   [METHODOLOGY.md](METHODOLOGY.md) in the same pull request, including how and
   when it is sampled. Unknown values are `null`; nothing is ever guessed or
   back-filled.
7. **Zero required runtime dependencies.** Standard library only. Test-only
   dependencies are fine.

## Running the tests

```
pip install -e ".[dev]"
pytest -q
```

The whole suite runs **without a GPU and without SGLang installed** — a stub HTTP
server stands in for the server, and that is a property worth protecting. A test
that needs real hardware does not belong in CI; put the evidence in the pull
request description instead.

## Contributing a hardware profile

The most valuable contribution is a results file from a card nobody has measured
yet. Breadth of trustworthy data is the whole point.

A hardware-profile pull request should include:

- `results/<model>_<gpu>.json`, produced by `pagedbench sweep` (never
  hand-edited), with `synthetic: false`
- the full terminal output of the sweep and of `pagedbench advise`, pasted in the
  description, including the launch command lines pagedbench printed
- what else was running on the card (ideally: nothing)
- any `--sglang-arg` you passed, and why
- a row added to the results table in the README

**Unflattering results are especially welcome.** A configuration where paged
experts are the wrong choice, with numbers, is worth more to this project than
another one where they look good.

## Pull requests

- One PR per issue where you can; link it with `Closes #N`.
- Say what you verified and how. "Tests pass" is less useful than the output.
- If you changed a default, say what it was, what it is now, and what measurement
  convinced you.
- Issues get a response inside 24 hours. If yours has not, bump it — that is not
  rude, it is the deal.
