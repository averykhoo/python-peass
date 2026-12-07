# Ground rules for performance work

LIVING. Moved from `TODO.md` at the context-engine adoption (2026-12-07), text unchanged; the
open work it used to sit beside is now the board (`context-engine task list`), and "this file"
below means the old `TODO.md` (at `2ee457c`). Settled items stay in `ARCHIVE.md`.

**Ground rules for performance work**, since they have decided every call so far and are
not obvious from the code:

1. **The library's own code spawns no threads, no subprocesses, no multiprocessing.**
   Speed comes from efficiency — SIMD/AVX, better memory traffic, fewer allocations,
   less redundant work, better algorithms. Numba `prange` was measured at 1.8x and
   declined on exactly this basis (`ARCHIVE.md`). BLAS threading inherited from the
   user's NumPy is a separate matter and is fine.
2. **Near-exact changes can land. Measure the deviation against the MATLAB reference
   audio, not against the last build.** Reassociation and solver substitutions that
   compute the *same quantity* are landable; a genuine *approximation* is not.
   Bit-identical is still preferred, and the README table still marks which changes
   are.

   The bar is `tests/regression/test_matlab_regression.py`, which decomposes
   `tests/resources/matlab_reference/` and asserts per-component correlation against
   MATLAB PEASS v2.0.1's gold WAVs plus the locked resampler gain offset. Diffing a
   change against the previous release is a fine *development* signal, but it is not
   the bar: each release only ever gets compared to the one before it, so drift
   ratchets in a step at a time and every step looks clean. A fixed reference cannot
   drift with you.

   This rule previously required bit-identical outright, and cited the torch
   decomposition stack as measured, prototyped and deliberately *unlanded* at
   2.10-2.45x. That stack landed on 2026-08-10; see `ARCHIVE.md`, "Decomposition:
   torch ~2.2x, numpy ~1.47x", for what it cost in accuracy and how that was verified.
   The 2026-08-12 pass is the first done the way this rule actually asks — every change
   compared to a capture frozen *before* the whole series, not to the commit before it.
   See `ARCHIVE.md`, "The 2026-08-12 pass, measured cumulatively against the fixed
   reference". Freeze the capture before you start; you cannot reconstruct it after.
3. **Measure, don't estimate** — and be careful what you claim from one machine. Two
   entries in `ARCHIVE.md` exist because a platform-specific observation was written
   down as a universal invariant.

   **Wall-clock before/after does not resolve a change worth less than ~10%.** Learned
   the hard way on 2026-08-12: this machine drifts 6-8% between runs, and on three
   separate occasions an *untouched* backend appeared to move more than the touched one
   — a numpy-only change read 1.19x by before/after and 1.08x when measured properly,
   and one run showed 41.9% spread within six repeats of a single configuration. Use
   `benchmarks/ab.py`: it interleaves the two candidates along the Thue-Morse sequence,
   repeats the whole run with them swapped, and refuses to give a number when the two
   phases disagree. Note also that `min` was the wrong statistic here — the outlier
   structure is one-sided, so medians with bootstrap intervals beat min-of-N.

   **Sharpened 2026-08-18: absolute medians are not comparable ACROSS processes either.**
   The identical `new` code read 995 ms in one P5 A/B and 882 ms in another minutes later
   on the same idle machine — **11.4% apart**. Only *within-run* ratios are quotable; never
   cross-quote the millisecond columns of two `ab.py` runs against each other.

   `benchmarks/` also holds `measure.py` and `compare.py`, which is how you take the
   frozen capture rule 2 asks for. See `benchmarks/README.md`.

**Picking this up? Start here.**

1. **This series' "before" snapshot already exists — do not retake it.**
   `benchmarks/results/baseline.json` + `baseline_wav/` were captured at `e960c5e`
   *before any edit* in the current working tree. Recapturing now would capture the
   changed code and silently destroy the comparison. The ground-rule-2 gate against it has
   now been run **twice** and passed both times (2026-08-17, and again for P5 on
   2026-08-18); keep the capture anyway, so the next change in this tree can be measured
   against the same fixed point. `p5` is the post-P5 capture and sits beside it, so a new
   change can be read against either.

   For a *new* series, take your own capture at the commit you start from, and note
   that `benchmarks/results/` is gitignored so a previous session's capture is not
   yours. **A capture is not the same thing as `reference/`, and one does not replace
   the other.** `reference/` is frozen *code*: an oracle that answers "is this output
   **correct**?". A capture is frozen *data*: the actual waveforms and timings at one
   commit, answering "what did my change **move**?". You need the capture because the
   reference cannot resolve small changes — two different implementations differ from
   each other by far more than a reassociation does, so a 1e-9 shift is invisible
   against it. A capture compares your code to *itself before the edit*, where the only
   difference is your edit, which is how the 2026-08-12 pass measured a 1.18e-9 move on
   `artifacts` and then attributed it. The capture also records timings; the reference
   says nothing about speed.
2. **Read `ARCHIVE.md`'s rejected lists before picking an item.** They are much longer than
   this file's open list, and they include ideas that look obviously right — a numpy
   polyphase GEMM mirroring the torch win measured **3.3x slower**, routing torch's resampler
   at the numpy Numba kernels measured **0.461x**, and P5's own widened real `dgemm` variant
   measured **0.717x**.
3. **Quote no timing number that did not come from `benchmarks/ab.py`.** Wall-clock
   before/after cannot resolve anything under ~10% on this machine; see rule 3. **And do
   not size a change from an isolated kernel harness either** — three measured cases
   overstate by 1.5x or more against the same change measured in situ (`ARCHIVE.md`,
   2026-08-15), and P5 is now a fourth, milder one: 1.351x/1.426x isolated against
   1.105x/1.05-1.07x in situ. Sizing from the wrong profile cuts both ways: the same entry
   records an item that was *under*-sized 2.2x because it counted kernel calls from a
   decomposition profile when the metric path makes six times as many.

   **And measure overlapping changes in BOTH directions** (learned 2026-08-17). Removing one
   item at a time from the current tree reported all three `utils.py` perf items as null,
   point estimates multiplying to ~0.999, against 1.0394x measured for the three together —
   two of them attack the same copy, so each is sufficient and neither is necessary.

   **The rule was re-run on 2026-08-18 and came out the OPPOSITE way, which is what makes it
   a rule rather than an anecdote.** P5's two halves measure 1.1047x / 1.0514x turned ON from
   an all-old baseline and 1.1062x / 1.0735x removed OFF from the finished tree — the two
   directions AGREE, the absolute savings sum to 160-172 ms against 161 ms measured together,
   and the ON-direction product reproduces the headline to 0.5%. So the halves are genuinely
   independent. **You cannot tell the overlapping case from the independent case without
   measuring both directions**, and which one you are in decides whether the per-item numbers
   mean anything.
4. **Know what the last passes took.** 2026-08-15 worked the *auditory/metric* path
   (`ARCHIVE.md`): metric 1.75x, whole pipeline 1.24x, from four changes. The cheap
   structural wins there are spent. Compose those ratios and the metric path went from ~45%
   of torch `predict` to ~32%, so the **decomposition is the larger share** — and it has now
   been worked over by the 2026-08-09/10/12 passes, the 2026-08-15 correctness/utils pass
   (**1.0394x** mono / 1.0334x stereo in situ) and P5 (**1.1673x** mono / **1.1571x** stereo,
   2026-08-18). That is why what is left below is harder than what just landed. 2026-08-17
   added no optimisation — it ran the gates, re-verified the bit-identity claims and fixed
   two test defects.

**From "perf ideas not yet taken"** (the old `TODO.md`'s preamble; the rest of that section is
the board's least-squares task):

**Check `ARCHIVE.md` before reviving anything.** What landed and what was measured and
rejected both live there, and the rejected list is far longer than this one — notably FIR
symmetry folding, Levinson, the batching experiment the polyphase GEMM obsoleted, a numpy
polyphase GEMM that measured 3.3x *slower*, the whole Numba-resampler-for-torch idea at
0.461x, and P5's own widened real `dgemm` at 0.717x.
