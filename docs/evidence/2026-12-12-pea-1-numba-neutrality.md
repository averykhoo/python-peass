# PEA-1: Numba neutrality on the torch path, re-measured

FROZEN. Measured 2026-12-12 at git HEAD `99dc8fbb0bd321863444883c54e13e99f4f749eb` (99dc8fb). Task PEA-1.
Two independent runs (a measure agent, then a verify agent with its own driver) agree digit for digit.

## Result

**4 of 8 reported scores differ between Numba present and Numba absent: the four perceptual
scores. The four energy ratios are bit-identical.** Max |diff| is 1.085e-9, on
`overall_perceptual_score` (relative 6.1e-11). `overall_perceptual_score` is therefore not
identical to twelve digits: it differs at the 10th significant digit.

| score | Numba present | Numba absent | delta | relative |
| --- | --- | --- | --- | --- |
| overall_perceptual_score | 17.66562065966527 | 17.665620658580533 | +1.085e-09 | 6.1e-11 |
| target_perceptual_score | 60.99054480458514 | 60.990544804568906 | +1.624e-11 | 2.7e-13 |
| interference_perceptual_score | 20.48411193344256 | 20.48411193343515 | +7.411e-12 | 3.6e-13 |
| artifact_perceptual_score | 76.30119318613195 | 76.3011931861114 | +2.055e-11 | 2.7e-13 |
| source_to_distortion_ratio | 0.9106313299035816 | 0.9106313299035816 | 0 | 0 |
| source_to_spatial_distortion_ratio | 7.518381807733501 | 7.518381807733501 | 0 | 0 |
| source_to_interference_ratio | -0.3706651105716721 | -0.3706651105716721 | 0 | 0 |
| source_to_artifacts_ratio | 19.35929547654417 | 19.35929547654417 | 0 | 0 |

## Setup

- Environment: `python-peass` conda env, torch 2.14.0 (the README's earlier figures were torch
  2.12.1), Windows, CPython 3.10 (as measured), CPU, float64 tensors.
- Input: the MATLAB reference clip `tests/resources/matlab_reference` (`targetSrc`, `interfSrc1`,
  `interfSrc2` as the sources, `targetEstimate` as the estimate), fs = 16000, default
  configuration, `peass.predict_perceptual_evaluation_scores`. This is the README's "reference
  clip" and the input of `test_numpy_perceptual_scores_characterization`. The original (August)
  run's exact script was not recorded, so this is the repo's MATLAB regression input, not a
  proven replica of it.
- Each run is a fresh process. Blocking numba: `sys.modules['numba'] = None` before any import, so
  `import numba` raises `ImportError`.
- Proof of presence/absence: present gave `_HAS_NUMBA=True`, `numba` loaded, and the fused
  haircell kernel gate (`_can_fuse_haircell_adaptation`) true once (verify agent: a counting wrapper
  saw `peass.backend_torch.auditory_model._numba_fused_haircell_adaptation` called once). Absent
  gave `sys.modules['numba'] is None`, `_HAS_NUMBA=False` (torch `auditory_model`, and in the
  verify run also the numpy `auditory_model` and `gammatone`), and the gate false once.
- Proof of backend: `resolve_backend` returned `TorchBackend` (`peass.backend_torch`) in every
  run, and the numpy backend predictor was never imported.
- Determinism: every mode was run twice; present == present, absent == absent bit-for-bit on all
  eight fields, in both agents' runs. All runs exited 0.

## Repeating it

In `docs/evidence/2026-12-12-pea-1/`: `measure_driver.py {present|absent} out.json` writes one
run; `measure_cmp.py` (run beside `present.json`, `absent.json`, `present2.json`, `absent2.json`)
prints the table and the determinism check. `verify_driver.py` / `verify_cmp.py` are the second,
independent pair (a call-counting wrapper on the kernels instead of a gate spy). Both drivers
hard-code this machine's repo path; edit it first.

## Limits

- One clip, one machine, one torch build (2.14.0), one CPython (3.10), CPU float64 only. Other
  clips, CPython versions and LLVM/torch builds move the last digits differently.
- Which fields move, and by how much, is not stable under unrelated ULP-level changes upstream.
  The durable fact is only that some scores differ at roughly 1e-9 or below. **The moved-field set
  is not a contract and must not be asserted in a test.**
- The measure agent's input is the repo's regression clip, not a recovered copy of the August
  script; the earlier tables (3 of 8, then 2 of 8) are not comparable run for run.
- The run proves the fused haircell kernel path was taken with numba present; it does not
  separate the fused kernel's contribution from the real-output analysis path's.
