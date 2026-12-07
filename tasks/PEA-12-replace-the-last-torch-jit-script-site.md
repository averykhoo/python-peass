---
type: Task
id: PEA-12
title: Replace the last torch.jit.script site
pri: SOMEDAY
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Replace the last torch.jit.script site

perf/deprecation: `torch.jit.script` is deprecated in favour of
`torch.compile`/`torch.export`. Only one call site remains (the adaptation-loop
fallback in `backend_torch/auditory_model.py`), it is worth ~2x where it is still
used, and its warning is filtered at that one site. Neither replacement is viable
here — re-verified 2026-08-08: inductor's CPU backend still fails with
`InductorError: Compiler: cl is not found` (no `cl`/`gcc`/`clang` on this box), and
`torch.export` fully unrolls the loop at ~9 graph nodes per timestep — ~437k nodes
and ~30 min export for 2s of audio, re-exported per input length. Revisit only on a
machine with a working inductor backend or a CUDA runtime. Note this is now much
less urgent: the Numba kernel already delivers the fusion this item was chasing,
on the CPU path, at ~1e-14 (exactly zero on the reference platform — see
`ARCHIVE.md` for why that is not a portable guarantee). **Less urgent again as of
2026-08-15**: the kernel now also absorbs the relu, haircell, clamp and dB affine, so
the scripted fallback covers proportionally less work than it did — and it is reached
by fewer callers than the gate reads, since `float32` callers do *not* fall back
(`GammatoneAnalyzerTorch` promotes unconditionally; see README). It is still the one
remaining `jit.script` site and still worth ~2x where it runs. Unchanged 2026-08-18.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
