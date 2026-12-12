---
type: Task
id: PEA-1
title: Re-measure Numba neutrality on the torch path
brief: Do not write a test asserting which fields move
pri: NOW
state: closed
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-12c
updated: 2026-12-12c
status: deprecated
closed: 2026-12-12c
---

# Re-measure Numba neutrality on the torch path

**The cheapest decisive next step is Numba neutrality, and it is three passes overdue.**
It is not a code change: one scoring run with `numba` importable and one without. The
"3 of 8 fields" set under "correctness, not perf" and README's table have been stale since
2026-08-15, were flagged stale again on 2026-08-17, and P5 has now moved torch numerics a
third time. **Neither gate measures this** — the frozen-capture gate compares the tree
against itself before the edits, which says nothing about Numba-present versus
Numba-absent. Do it before anything else; it is nearly free and two documents are wrong
until it is done. Then **do not write a test asserting which fields move** — see the item
for why.

**Numba is no longer numerically neutral on the torch path.** As of 2026-08-15, **3 of
the 8 reported scores differed** between Numba-present and Numba-absent runs; before the
auditory-path pass it was 0 of 8. Roundoff on a 0-100 scale, but it is a difference where
there was none, so installing or removing the optional `numba` extra now changes the last
digits of a score.

**That 3-of-8 field set is stale and probably wrong now, and it is staler than it was.**
Torch numerics have moved three times since it was measured: the 2026-08-15 pass (solver
ridge, float64 frequency grid, ~1 ULP padless polyphase), and now P5's range reduction and
folds — after which `overall_perceptual_score` is **identical on both backends to twelve
digits**. README's table is stale for the same reason and needs re-measuring, not editing
from memory. **This is the cheapest open job in the file; see "start here" item 7.**

Recorded here for one reason: **do not write a test that asserts a specific set of
moved fields.** Which fields move is itself unstable under unrelated ULP-level changes
upstream — one pass alone took it from 0 of 8 to 2 of 8 to 3 of 8, with the field set
changing, and `target_perceptual_score` landed on the *identical* value under two
different changes and under both together (see `ARCHIVE.md`). The durable invariant is
that some scores differ and that the differences are ~1e-9 or smaller; a field-set
assertion would be fragile and would fail on the next unrelated ULP change.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
- 2026-12-12c (claude-code/claude-opus-5-5): 2026-12-12 measured at 99dc8fb, torch 2.14.0, CPython 3.10, MATLAB reference clip, torch backend, numba blocked via sys.modules['numba']=None: 4 of 8 scores differ (the four perceptual scores); the four energy ratios are bit-identical; max abs diff 1.085e-9 on overall_perceptual_score (6.1e-11 relative, differs at 10th significant digit). Independently verified digit for digit; reruns deterministic. README table and paragraph corrected; field set is not a contract. Evidence: docs/evidence/2026-12-12-pea-1-numba-neutrality.md (drivers in docs/evidence/2026-12-12-pea-1/).
- 2026-12-12c (claude-code/claude-opus-5-5): closed: Re-measured 2026-12-12: 4 of 8 differ (perceptual scores), max 1.085e-9; README and HANDOFF corrected; evidence docs/evidence/2026-12-12-pea-1-numba-neutrality.md
