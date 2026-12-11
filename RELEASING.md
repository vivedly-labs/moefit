# Releasing v0.1.0

The order matters more than the date.

## The name

The tool, the import path, the console script, the repo and the PyPI
distribution are all `moefit`. They were not always: the package was built as
`pagedbench` and renamed before v0.1.0, because the repo URL people would
share said `moefit` and two names for one tool is a tax paid forever.

Two consequences for the release:

- `moefit` on PyPI is unclaimed as of this writing and must be registered
  before the tag goes out, or step 3 below publishes nothing.
- The rename was free precisely because nothing had shipped. After v0.1.0 the
  never-break-a-flag rule applies to the command name too, so this is settled.

## Acceptance criteria

v0.1.0 ships when all of these are true. Not before, not after.

- [x] Fresh clone → `pip install -e .` → the CLI runs with no config file
- [x] No arguments required beyond `--model`; everything else defaults
- [x] Default sweep budget is 10 minutes, enforced, with `--thorough` as the escape hatch
- [x] Output is one recommendation plus one copy-pasteable launch command
- [x] Every rejected K has a one-line reason printed next to it
- [x] `check` exits non-zero on a regression and prints what moved
- [x] No leaked server processes after success, failure, or Ctrl-C (covered by tests)
- [x] METHODOLOGY.md exists and is linked from the README's first screen
- [x] `tests/test_advise.py` runs in CI without a GPU
- [ ] **Two hardware profiles committed in `results/`, with `synthetic: false`**
- [ ] **At least one published result that is unflattering to paged experts**
- [ ] **`moefit advise --model Qwen/Qwen3-30B-A3B` answers from committed data on a supported card**

The three unchecked items need a real Linux GPU box; they are tracked as
`blocked-on-hardware` issues in the
[v0.1.0 milestone](https://github.com/vivedly-labs/moefit/milestone/1).
**Do not tag v0.1.0 before they are checked.** Everything in this repo today
is code plus one synthetic fixture, and shipping a measurement tool that has
never measured anything would be the one mistake this project cannot recover
from.

## Release steps, in order

1. **Fill the results table.** Run the sweep on the two target cards. Commit the
   results files exactly as `moefit sweep` wrote them. Update the README
   table and `SCOREBOARD.md`.
2. **Publish the unflattering result.** A configuration where paged experts are
   the wrong choice, with numbers and the environment recorded. This single act
   buys more credibility than everything else in the repo.
3. **Tag and publish.** `git tag v0.1.0`, push the tag, build, upload to PyPI,
   then change the README install line to `pip install moefit`.
4. **Write-up, not an announcement.** Publish
   [docs/post-what-k-should-you-use.md](docs/post-what-k-should-you-use.md):
   problem first, numbers in the body, moefit named in the last fifth. Never
   "Introducing moefit".
5. **Open an upstream issue on the SGLang repo** offering the measured K data
   for a "Choosing K" docs section. Lead with the data, not the tool. An
   upstream docs link is worth more than every other distribution channel
   combined.
6. **Share the write-up, not the repo**, wherever it belongs — HN, the relevant
   Discords and subreddits.
7. **Answer every issue and comment within 24 hours for the next 30 days.**
   Non-negotiable. Responsiveness is the main signal that a tool is safe to
   depend on, and it is the only promise here that cannot be automated.

## After the tag

- Semantic versioning from v0.1.0 onward. A flag that shipped keeps working.
- New capability requests become `v2` issues, not branches.
- Update `SCOREBOARD.md` weekly.
