---
type: Task
id: PEA-9
title: Decide the complex-input behaviour of the torch auditory path
pri: LATER
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Decide the complex-input behaviour of the torch auditory path

**Undocumented behaviour change: complex input to the torch auditory path now raises.**
`GammatoneAnalyzerTorch.process_real` raises `ValueError` for a complex input, where the
auditory path previously routed through `process` and computed `.real` of a
complex-filtered *complex* signal. Investigated 2026-08-15: the unreachability was
verified empirically (the resampler in front of it raises first), and the numpy backend
was checked for the same divergence. Failing loud is the better behaviour, so nothing was
changed — but the item is still open, because the decision was never made. Decide
deliberately whether it wants a test pinning the unreachability, or a note in the
docstring, or nothing.

There is now a precedent to decide it against, and it points the same way: the
`resample_filter_half_length_factor` guard (`ARCHIVE.md`, 2026-08-18) took exactly this
shape of question — silently wrong output versus a loud error through a public surface —
and was resolved as **error and halt**, with acceptance tests pinning the boundary. The
difference is that this one is already loud; what it lacks is a decision and a test.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
