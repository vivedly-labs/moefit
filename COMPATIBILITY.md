# Compatibility promise

Two sentences, and they are the whole policy.

**Flags are never removed without a deprecation release.** A flag that shipped
keeps working, and keeps meaning what it meant; when one has to go, a release
first prints a warning that names the replacement, and the removal waits for
the release after that.

**Results-file schema changes ship with an automatic migration.** Every
results file and lock file carries `schema_version`; moefit upgrades an older
file silently on read, so a six-month-old `moefit.lock` in someone's CI keeps
passing rather than crashing.

## What this covers

| Surface | Promise |
|---|---|
| Subcommand names (`sweep`, `advise`, `check`) | Stable |
| Flag names and their defaults | Stable; defaults change only in a minor release, and the changelog says so |
| Exit codes | Stable: `0` pass, non-zero fail, and `check` keeps its distinct regression code |
| `advise --json` field names | Stable; fields are added, not renamed or removed |
| Results and lock file schema | Readable forward: a newer moefit reads an older file |
| Human-readable report layout | **Not** stable — parse `--json`, never the report text |
| Measured numbers | Not stable, and not meant to be: that is what `check` is for |

## Versioning

While the version is `0.x.y`, a breaking change takes a **minor** bump and
still requires the deprecation release first. After `1.0.0` it takes a major
bump. `1.0.0` arrives only when the flag surface is one worth committing to
indefinitely, and not before.

A release is **yanked** only when the wheel itself is broken. Versions are
never deleted: someone has pinned it.

## Python and platform

- Python 3.10 and newer. Dropping a Python version is a minor bump with a
  changelog entry.
- Measurement needs Linux, an NVIDIA GPU and a working SGLang install.
  `advise` on a committed results file, and the whole test suite, run anywhere.
