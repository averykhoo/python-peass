---
type: Task
id: PEA-2
title: Size and prototype the least-squares assembly, option 2(c)
brief: Near-exact, so the full ground-rule-2 treatment and its own commit
pri: NEXT
state: open
deps: []
source: session 2026-12-07a
created: 2026-12-07
moved: 2026-12-07a
updated: 2026-12-07b
---

# Size and prototype the least-squares assembly, option 2(c)

**THE HEADLINE IS NOW THE LEAST-SQUARES ASSEMBLY, OPTION 2(c) — and it is the last sized
perf candidate in the file.** P5 was the headline and is done (`ARCHIVE.md`, 2026-08-18);
the P-numbered list is now entirely archived. What is left on the torch side is
`perform_time_varying_least_squares_projection_torch`, 21% of mono at 0.247 s cumulative
of which only 0.015 s is `cholesky_ex` — so it is almost entirely data movement and the
Gram/RHS GEMMs. See the item under "perf ideas not yet taken".

**Be honest about what is known: no ratio exists for it at all.** P5 at least had an
isolated-harness figure to discount; 2(c) has never been prototyped, so there is not even
an overstated number. It is near-exact (~7e-16), so it needs the full ground-rule-2
treatment and its own commit. **If it does not pay, this file has no perf headline left**
and item 6 becomes the headline outright.

**The least-squares assembly, option 2(c) — fold the window into the Toeplitz in place**
(`decomposition.py:293-301`). `perform_time_varying_least_squares_projection_torch`
is 21% of mono at 0.247 s cumulative, of which only 0.015 s is `cholesky_ex` — so it is
almost entirely data movement and the Gram/RHS GEMMs. The `window_sq * toeplitz_batched`
temporary at `:300` and the duplicate synthesis-window pass could both be folded into
the Toeplitz as it is built.

**Measure first, and it wants its own commit.** It is near-exact (~7e-16 relative), not
bit-identical, so it needs the full ground-rule-2 treatment: frozen capture, before/after
against the MATLAB gold WAVs, and its own accuracy paragraph. **And note it has never been
prototyped** — unlike every other item that ever sat here, there is no harness figure to
discount, so the first honest job is sizing it at all.

**Its stated dependency may have evaporated — re-check before sizing it.** It was
recorded as needing the `.reshape` at `:295` to become a view, and that was to have been
delivered by replacing `.flip(-1)` with `index_select`. That replacement was attempted on
2026-08-15 and **refuted** — it is not bit-identical, see `ARCHIVE.md` — so it is not
coming. Work out whether 2(c) still needs a view at all, or whether it only ever needed
one because of how the flip item was going to be written.

Options 2(a) (flip the solved weights instead of the Toeplitz block) and 2(b) (batched
HERK for the Hermitian Gram) were both settled on 2026-08-15 and are in `ARCHIVE.md`.
Do not re-derive them.

**Use it as a refactor gate for the queued perf work.** The least-squares assembly
item below has no independent oracle today; `reference/LSDecompose_tv.py` is one now,
and it is what caught the missing solver ridge in the first place.

**Re-measure before trusting any share-of-runtime number below.** These were sized against a
decomposition in which resampling was 60% of runtime. cProfile on a warm torch mono
decomposition put `fast_resample_poly_torch` at 198 calls and 37% cumulative (2026-08-12) —
and **that block has since given up ~3-4% to the 2026-08-15 `utils.py` items and another
~14% of the whole decomposition to P5** (mono phase-1 median 1161 ms → 1000 ms). Treat 37% as
a stale upper bound; the resampler is materially thinner than any figure below assumes, and
the least-squares stage is correspondingly a larger share than it was.

## Read first

- `docs/perf-rules.md` (the ground rules for performance work) and `ARCHIVE.md`'s rejected lists.

## Perf ideas not yet taken

From the decomposition-focused profiles of 2026-08-09, 2026-08-10 and 2026-08-12, plus
the A/Bs run on 2026-08-15. Measured on `tests/resources/database/exp01_*`, and subject to
rule 1 — efficiency and SIMD, no fanning out.

**One item is left here, and it is the only one in this file that was never prototyped.**
The whole P-numbered list is now settled: P1-P4 are archived — P4 landed, P3 was rejected
(the batching experiment the polyphase GEMM obsoleted) — and **P5 landed on 2026-08-18**
(1.1673x mono / 1.1571x stereo, −117.9 MB, `ARCHIVE.md`).

## Log

- 2026-12-07: moved from `TODO.md` at the context-engine adoption, its text unchanged; "this file", its sections and its numbered items mean `TODO.md` as of `2ee457c`.
- 2026-12-07b (claude-code/claude-sonnet-5-5): Restored the dropped preamble of the old TODO.md's 'perf ideas not yet taken' (at 2ee457c) verbatim under ## Perf ideas not yet taken: it is the measured-on basis of this item's figures. Its 'Check ARCHIVE.md before reviving anything' paragraph went to docs/perf-rules.md.
