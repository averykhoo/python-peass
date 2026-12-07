---
type: Task
id: PEA-7
title: Transcribe the PEASS score path into reference/
pri: LATER
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07a
---

# Transcribe the PEASS score path into reference/

**Transcribe the score path** — `audioQualityFeatures.m`, `pemo_internal.m`,
`PEASS_ObjectiveMeasure.m`, `map2SubjScale.m`, `myMapping.m`, `pemo_metric.m`,
`ISR_SIR_SAR_fromNewDecomposition.m`. That would let us finally replace the
`_EXPECTED_SCORES` characterization values above with numbers derived from MATLAB
rather than from our own output. Note `haircell`/`adapt` are MEX with pure-MATLAB
fallbacks, and the adaptation loop is a sequential recurrence, so a naive transcription
will be *very* slow — which is acceptable for a reference. Still untouched.

Deliberately NOT done: a reference for the resampler. There is no route to an independent
one short of real MATLAB — see the Octave investigation in `ARCHIVE.md` — so all four
`resample` call sites are declared deviations rather than transcriptions.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
