---
type: Task
id: PEA-8
title: Replace the _EXPECTED_SCORES characterization values with MATLAB-derived scores
brief: Assert with a tolerance, never ==
pri: LATER
state: open
deps: [PEA-7]
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Replace the _EXPECTED_SCORES characterization values with MATLAB-derived scores

the `_EXPECTED_SCORES` characterization values in `test_matlab_regression.py`
are Python-reference numbers (the decomposition now matches MATLAB to ~0.9999,
but we still don't have MATLAB's published OPS/TPS/IPS/APS to assert against);
replace with MATLAB's actual scores for the example clips if/when available.
There is now a second route to this that does not need MATLAB: transcribe the score
path into `reference/` — see the ground-truth reference section below.
Re-checked 2026-08-18: still open and unchanged, and the tolerances absorbed P5 without
edits. Note these values are weakly **Numba-dependent** — some scores differ by ~1e-9 or
less between Numba-present and Numba-absent runs (see "correctness, not perf") — so
whichever numbers eventually replace them must be asserted with a tolerance, never `==`.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
