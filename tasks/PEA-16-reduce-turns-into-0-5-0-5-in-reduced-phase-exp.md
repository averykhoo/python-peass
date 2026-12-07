---
type: Task
id: PEA-16
title: Reduce turns into (-0.5, 0.5] in _reduced_phase_exp
brief: Take only if something downstream needs that decade
pri: HOLD
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Reduce turns into (-0.5, 0.5] in _reduced_phase_exp

**Micro-item, considered and not taken (2026-08-18): reduce `turns` into `(-0.5, 0.5]`
before the exponential.** `_reduced_phase_exp` in `backend_torch/utils.py` currently
reduces into `[0, 1)`. Reducing into `(-0.5, 0.5]` halves the polar argument and measures
**5.16e-16 against 9.14e-16** on a 50-digit `mpmath` reference — a real **1.8x**, and
orthogonal to the `limit_denominator` defect P5 fixed. Not taken because both forms are
already on the float64 floor and ~4 orders below anything the pipeline can see. Filed with
its number so it is not re-derived; take it only if something downstream ever needs that
decade.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
