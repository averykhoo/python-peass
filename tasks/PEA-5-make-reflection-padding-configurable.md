---
type: Task
id: PEA-5
title: Make reflection padding configurable
pri: LATER
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Make reflection padding configurable

**add reflection padding milliseconds as a configurable option** — helpful for short
files (especially under 1 s), see
`test_torch_decomposition.py::test_torch_decomposition_gain_invariance_with_padding`.
**Newly unblocked 2026-08-15.** This item was gated on root-causing the backend
divergence on short clips, on the grounds that tuning padding on top of an unexplained
divergence would tune against a bug. That divergence is now root-caused and fixed — it
was torch's missing `1e-15` solver ridge, not a padding or warm-up effect
(`ARCHIVE.md`, 2026-08-15) — so the short-clip regime is a sane place to work again.

**Two items became unblocked on 2026-08-15 and neither has been started**: generating
reference files for inputs we have no gold for, and configurable reflection padding.
Both were gated on root-causing the onset transient, which is done — it was a missing
solver ridge, not a warm-up.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
