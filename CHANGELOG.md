# Changelog

Notable changes to moefit. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[semantic versioning](https://semver.org/) under the flag-stability promise in
[COMPATIBILITY.md](COMPATIBILITY.md).

A line goes in `[Unreleased]` as each PR merges, not in a batch at release
time. Entries describe what a user can now do, not which files moved.

## [Unreleased]

Nothing released yet. v0.1.0 is blocked on the measured hardware profiles
listed in [RELEASING.md](RELEASING.md#acceptance-criteria); the acceptance
criteria, not a date, decide when it ships.

### Added

- `sweep`, `advise` and `check`: measure K on the machine in front of you,
  recommend one, and fail a CI run when a measurement regresses.
- `--thorough` and `--budget-seconds`: the default sweep is capped at ten
  minutes and says so.
- `--resume`: a sweep interrupted with Ctrl-C keeps the points it measured.
- `advise --json`: the recommendation as machine-readable output.
- `check --write-lock` and `--tolerance`: a committed `moefit.lock` plus a
  non-zero exit and a printed diff when a metric moves past the tolerance.
- Every rejected K prints a one-line reason beside it: `PCIe bound`,
  `KV-cache starved`, `OOM`.
- Results files carry `schema_version` and a `synthetic` flag; synthetic data
  is labelled `SYNTHETIC DATA` in moefit's own output.
- Zero required runtime dependencies: the standard library only.
