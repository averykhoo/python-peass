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
updated: 2026-12-07b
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

## Ground-truth reference — decomposition done, score path open

`reference/` transcribes MATLAB PEASS v2.0.1's **decomposition path**; landed 2026-08-14,
written up in `ARCHIVE.md`. It is also now a *live* oracle: the `hypothesis` property suite
fuzzes both backends against it (applied 2026-08-18, `ARCHIVE.md`), which closes the gap the
old tests structurally could not — every invariant we had constrains the *form* of the answer
and is satisfied by a wrong one. Remaining work, in rough priority order:

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
- 2026-12-07b (claude-code/claude-sonnet-5-5): The old TODO.md's ground-truth section (at 2ee457c) ranked its remaining work in rough priority order: PEA-6 (generate reference files), then PEA-7 (transcribe the score path), then using reference/ as a refactor gate (now in PEA-2). Its intro paragraph is restored verbatim under ## Ground-truth reference in PEA-6 and PEA-7.
