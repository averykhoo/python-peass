# Orientation note

LIVING. What is true now, the next session's first steps, and facts not derivable from the code
(FRAMEWORK §5.1). The board is `context-engine task list`; this note keeps no copy of it.

The banner is written at the first clean close by `context-engine session close ...
--banner-file <banner.md> --seen none`, which puts a `## Banner (<session key>)` section before
this note's first section. Do not write that heading by hand. It holds durable lines only (the
repo's purpose, owner rules, lessons); `context-engine orient` generates the board, the asks,
the open sessions, the push state and the last close's digest, so the banner never copies them
(FRAMEWORK §5.1), and a close rewrites it only when a durable line changes.

## Banner (2026-12-07a)

- python-peass: a Python port of MATLAB PEASS v2.0.1 (source-separation quality), numpy and torch
  backends.
- The owner's go-ahead is needed for each push, PR, merge, version bump and PyPI release
  (CLAUDE.md).
- Measure deviation against the MATLAB reference, never against the last build; quote only
  `benchmarks/ab.py` timings (docs/perf-rules.md).
- The frozen perf baseline at `e960c5e` is never retaken.

## What is true now (2026-12-12)

- **`main` holds everything through PR #8** (2026-12-07): the 2026-08-18 work (P5, the
  `resample_filter_half_length_factor` guard, the `hypothesis` oracle suite; PR #7) and
  `return_interference_by_source`. Write-ups and measured figures are in `ARCHIVE.md`.
- **`return_interference_by_source` is not released.** PyPI is still at `2.0.1.5`, which
  `adhoc-microphone-array` pins until a release carries it. The release is v2.0.1.6 and is
  PEA-4, which is NOW on the board. `peass/__init__.py` still says `2.0.1.5`; the docs pass
  (DEC-2) wrote `CHANGELOG.md` and brought the README, `pyproject.toml` comments and this note
  up to date for 2.0.1.6. Still to do, each on the owner's go: the version bump, the `v2.0.1.6`
  tag push, and the PyPI publish (the tag run publishes it).
- **`main` is ahead of `origin/main`** (9 commits at 2026-12-12, per
  `git rev-list --count origin/main..HEAD`; `origin/main` is `099d64c`): all of them are
  2026-12-12 engine, board, PEA-1 and docs commits. Nothing is pushed until the owner says.
- **`segmentation_factor != 1` raises `NotImplementedError`** (07ba346); it used to be ignored.
  Documented in the README (NumPy vs PyTorch backends) and `CHANGELOG.md`.
- **The frozen perf baseline must not be retaken.** `benchmarks/results/baseline.json` +
  `baseline_wav/`, captured at `e960c5e`, with the post-P5 `p5` capture beside it.
  `benchmarks/results/` is gitignored, so it exists only on the machine that took it
  (`docs/perf-rules.md`, "Picking this up", item 1).
- **Numba-neutrality was re-measured 2026-12-12** at `99dc8fb` (torch 2.14.0): 4 of 8 differ, the four
  perceptual scores; max 1.085e-9. README's table is current (evidence:
  `docs/evidence/2026-12-12-pea-1-numba-neutrality.md`). The field set is not a contract.
- **The repo adopted `context-engine` on 2026-12-07**, pinned at `9062e76` (framework 0.6). The
  charter (`docs/charter.md`) is still the kit's skeleton: it needs the owner's goals.

## Next session

- **Release v2.0.1.6 (PEA-4) first,** each step on the owner's go: gate, the version bump in
  `peass/__init__.py`, push, CI green on exactly the commit to tag, tag `v2.0.1.6`, confirm it
  is live on PyPI, then the fresh-user install trial (`docs/runbooks/release.md`). Set the
  `CHANGELOG.md` heading to the release date at the bump.
- Fill `docs/charter.md` with the owner (goals, anti-goals, mandates), then set the board's
  `goals`.
- PEA-1 (Numba neutrality) is done (2026-12-12); the board's other next items are PEA-2 and
  PEA-3.
