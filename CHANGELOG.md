# Changelog

User-visible changes per release. Measured figures are quoted from `README.md` and `ARCHIVE.md`,
where the method and the date are; history before 2.0.1.5 is in git (`git log`, tags `v2.0.1`
onward).

## 2.0.1.6 (unreleased)

### Added

- **`DecompositionConfiguration(return_interference_by_source=True)`** also returns the
  interference split by source: `result.waveforms.interference_by_source`, shape
  `(samples, channels, sources - 1)`, in the order of the inputs after the target. The parts add
  up to `interference` to floating-point rounding. In file mode it also writes
  `<stem>_eInterf1.wav`, `<stem>_eInterf2.wav`, ... and lists them in
  `file_paths.interference_by_source`. With the flag off, the four standard components are
  unchanged bit for bit. Asking for it together with `use_two_stage_projection=True`, or with
  more than one estimate, raises `ValueError` (the parts would no longer add up to
  `interference`). Not part of MATLAB PEASS; the perceptual scores still use the four
  standard components. Caveats (collinear references, filter length depends on the reference
  set, clipping in file mode) are in README Quick Start section 4.

- **`pip install "python-peass[test]"`:** a new `test` extra (`pytest`, `hypothesis`) for
  development and testing only; nothing in `peass/` imports them.
- The sdist now leaves out `reference/`, `benchmarks/`, `.scratch/` (and `tests/`, `.github/`).

### Changed (behaviour you can hit)

- **`resample_filter_half_length_factor < 1` now raises `ValueError`.** It used to be accepted
  and gave silently wrong output on the torch fast path (no-grad and gradient paths disagreed).
- **`segmentation_factor != 1` now raises `NotImplementedError`.** It used to be accepted and
  ignored, so the signal was always decomposed in one piece. The MATLAB option only relieves
  peak memory and was never ported; only the default `1` is accepted.
- **Numba is no longer score-neutral on the torch backend.** The fused haircell and adaptation
  kernel is a different evaluation of the same filter. On the reference clip, 4 of the 8
  scores (the four perceptual scores) differ between Numba present and absent, by at most
  1.085e-9 on `overall_perceptual_score` (relative 6.1e-11); the four energy ratios are
  identical. Evidence: `docs/evidence/2026-12-12-pea-1-numba-neutrality.md`. Do not assert
  which scores move.
- **NumPy backend: `float32` / `complex64` input promotes to double** in the Numba resampler,
  as the SciPy fallback always did.

### Fixed

- **Torch backend, rank-deficient input:** the per-frame solve now applies MATLAB PEASS's own
  `1e-15` diagonal ridge, which the NumPy backend and `reference/` always had. Without it the
  torch backend was wrong, not just different, on silent or rank-deficient frames.
- **Torch backend:** the gammatone frequency grid is built in `float64`, not torch's default
  `float32`.
- Torch gold-WAV correlations against MATLAB moved toward MATLAB on all eight
  component/channel pairs (README, "Regression Verification" and the 2026-08-15 and 2026-08-18
  notes); NumPy did not move.

### Performance (measured; see README for method, dates and confidence intervals)

- Torch decomposition about 2.2x faster, then a further ~1.2x (2026-08-10, 2026-08-12), and
  1.167x mono / 1.157x stereo from folding the modulation into the polyphase filters
  (2026-08-18), which also removes about 118 MB of resident tensors.
- Torch auditory path: `calculate_auditory_quality_features` 1.75x and the full
  `predict_perceptual_evaluation_scores` pipeline 1.24x from the fused kernel and the
  real-output gammatone (2026-08-15).
- Torch forward pass about 2.2x end to end from running the auditory-nerve adaptation loop as a
  Numba kernel (`cd061f3`, 2026-08-10): 2.32x at 1 s and 2.18x at 5 s of mono audio, with
  `torch.equal` holding at the shapes measured (README, "Adaptation loop").
- NumPy decomposition: about 1.47x from the Numba kernel rewrite (2026-08-10), accuracy
  against the SciPy path unchanged to slightly better (8.8e-15 decimating, 4.0e-16
  interpolating); about 1.28-1.32x from batching the per-frame Gram/RHS build and caching the
  modulation matrix (2026-08-09, bit-identical, byte-for-byte; `cd061f3`, "~1.3x
  bit-identical numpy decomposition"); smaller bit-identical changes in the README table.
  The library still spawns no threads or subprocesses.

### Documentation and tooling

- `reference/`: an interlinear transcription of MATLAB PEASS v2.0.1's decomposition path
  (25 modules), an independent second opinion that shares no code with `peass/`, with
  `python -m reference.verify_transcription`.
- The `hypothesis` live-oracle suite (`pytest -m oracle`) is opt-in locally and now runs in CI
  on pushes to `main` and on one pull-request leg.
- `benchmarks/` harness (`measure.py`, `compare.py`, `ab.py`, `per_source_speed.py`).
- Tighter regression bars against the MATLAB gold WAVs, per component.

## 2.0.1.5 (2026-08-05)

From `git log v2.0.1.4..v2.0.1.5`:

- Torch backend about 5.7x faster (cascade collapse, FFT sizing); NumPy decomposition about
  1.2x faster single-threaded (SIMD polyphase, direct LAPACK).
- Dispatch no longer imports torch, so NumPy-only use is not exposed to the Intel OpenMP
  clash on Windows (README, "Intel OpenMP conflict on Windows").
- Numerical note (the NumPy SIMD polyphase resampler): the output is not bitwise identical to
  older releases because two changes reassociate floating-point sums, by ~2e-11 absolute;
  OPS/TPS/IPS/APS agree to 10 significant figures (README, "NumPy backend performance and
  numerical reproducibility").
- MATLAB-parity fixes: ERB form and shade window; the resampler gain offset is locked
  (README, "+0.257% level offset").
