---
type: Task
id: PEA-6
title: Generate reference files for inputs with no MATLAB gold
brief: Prefer inputs close to the validated regime first
pri: LATER
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Generate reference files for inputs with no MATLAB gold

**Generate reference files for inputs we have no gold for.** This was the original
motivation. **Newly unblocked 2026-08-15**: it was explicitly gated on root-causing the
onset transient first, so that generated ground truth would not be generated on top of
a backend divergence — and that root cause is now found and fixed (the missing `1e-15`
solver ridge, `ARCHIVE.md`). The reference produces ground truth for short clips,
unusual rates and stereo, none of which the single MATLAB gold clip covers. The
reflection-padding item above is the obvious first customer. Caution worth keeping:
the reference is validated on *one* clip, so a transcription bug invisible there would
silently poison everything generated. Prefer generating for inputs close to the
validated regime first, and sanity-check invariants (algebraic reconstruction, gain
invariance) on whatever comes out. Note the property suite now covers a fuzzed *box*
around that clip rather than the clip alone, which narrows but does not close this risk.

Three things to design around if you extend the strategies, all learned the hard way and
all pinned by characterization tests today (details in `ARCHIVE.md`, 2026-08-18):
the reference is deliberately slow, so constrain hard and cap `max_examples`; a *linear*
mix collapses `target_distortion` **and** `artifacts` to ~1.2e-12 of the estimate RMS; and
FIR-related sources make the per-frame Gram rank-deficient — **in mono, between two
sources**, so "constrain to mono" does not buy you out of it.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
