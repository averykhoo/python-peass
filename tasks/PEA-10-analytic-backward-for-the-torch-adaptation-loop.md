---
type: Task
id: PEA-10
title: Analytic backward for the torch adaptation loop
brief: Needs careful gradient validation
pri: LATER
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Analytic backward for the torch adaptation loop

perf/backprop: the torch metrics (auditory adaptation loop) still dominate
backprop — ~1.2x backward/forward, ~39s for 2s audio (2026-07-30, after the
cascade-collapse work in `ARCHIVE.md`) — because it is BPTT through the sequential
recurrence (the decomposition's solve backward is cheap by comparison — measured
when that solve was a `pinv`; since 2026-08-10 it is a Cholesky, so cheaper still).
The gradient path cannot use the fast forward paths since it needs the
straight-through max, so it runs far slower than the no-grad path. A custom
`autograd.Function` with a hand-derived analytic backward for the 5-stage cascade
would make training-scale backprop practical; it's substantial and needs careful
gradient validation. Note the 2026-08-08 Numba kernel does **not** help here — it is
forward-only by design, and neither does the 2026-08-15 fusion that absorbed the
haircell stage into it, for the same reason. **Re-checked 2026-08-15 and this item is
now relatively more urgent, not less**: the no-grad path around it got ~1.75x faster on
the metric path while the gradient path did not move at all, and the 2026-08-15
`utils.py` work moved the no-grad path further ahead again while the gradient path
still has not moved. **Note P5 does NOT widen the gap** (2026-08-18): its decimation fold
is applied on the grad route as well as the no-grad one, deliberately, so both paths took
the same win — the alternative would have given training and inference different numerics.
Re-measure the ratio before quoting it.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
