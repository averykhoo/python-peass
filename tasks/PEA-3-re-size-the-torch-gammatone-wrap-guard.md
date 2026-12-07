---
type: Task
id: PEA-3
title: Re-size the torch gammatone wrap guard
pri: NEXT
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Re-size the torch gammatone wrap guard

**The torch gammatone's wrap guard is the dominant accuracy term left, and P5 has settled
that by elimination.** 5.4e-6 relative against a 4x-padded oracle, driven by a 0.2 s guard
against a designed `pad_len` of 4800. This file used to call that "very likely *the*
dominant term", which was an inference; it can now be stated. The float64 frequency grid
removed one competitor (2026-08-15) and P5 removed another — the unreduced modulation
phase, worth ~4e-11 — and **everything else now measured on the torch decomposition path
sits at 1e-12 to 1e-15**, five to nine orders below the wrap guard. Nothing is within
reach of it. See "correctness, not perf".

**The torch gammatone's accuracy floor is its wrap guard, not its FFT length.**
Against a 4x-padded oracle the current transform is 5.4e-6 relative, driven by a
0.2 s guard (`backend_torch/gammatone.py:292` and `:347`) against a designed `pad_len`
of 4800. Raising `pad_len` matters far more than any FFT sizing change (see the dropped
sizing item in `ARCHIVE.md`).

**Re-read 2026-08-18: this is now the dominant torch accuracy term by elimination, not by
inference.** The float32 frequency grid, which used to sit near it in magnitude, was fixed
on 2026-08-15; P5 has now removed the other candidate, the unreduced modulation phase at
~4e-11. Everything else measured on that path — the folds themselves, the range reduction,
the padless polyphase — is at 1e-12 to 1e-15. There is nothing else within five orders of
this. Worth re-sizing the guard deliberately rather than leaving it at a round 0.2 s.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
