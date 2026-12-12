FROZEN. Measured 2026-12-12 at git HEAD `99dc8fb` (numpy vs torch, `overall_perceptual_score`). Task PEA-1.
Measured once by one agent; independent verification is pending.

# numpy vs torch: overall_perceptual_score agrees to 10 significant digits

## Result

The README claimed `overall_perceptual_score` is identical on both backends to twelve digits. That is
false. On the reference clip the two backends agree to **10 significant digits**: |diff| 7.67e-10
(relative 4.3e-11) with Numba present, 1.376e-09 (relative 7.8e-11) with Numba absent.

## Setup

- Driver: `docs/evidence/2026-12-12-numpy-vs-torch/drv.py` (hard-codes this machine's paths; edit first).
- Env `python-peass` conda, MATLAB reference clip, fs 16000, default configuration, float64 inputs.
- Each run is a fresh process. Numba absent = `sys.modules['numba'] = None` before any import.

## Backend proof

`dispatch.resolve_backend` returned `NumpyBackend` (`peass.backend_numpy`, torch not loaded) or
`TorchBackend` (`peass.backend_torch`) as intended. Absent was proven by `sys.modules['numba']` being `None`.

## Determinism

numpy present x2, numpy absent x2, torch absent x2, torch present x3: all bit-identical per
configuration. One torch run aborted with OMP Error #15 (the Windows libiomp5md conflict, exit 3); reruns exited 0.
Raw outputs were kept in `.scratch/pea-1/numpy-vs-torch/*.json` (untracked); the table below is their content.

## All eight fields, four configurations

| field | numpy+numba | torch+numba | numpy no numba | torch no numba |
|---|---|---|---|---|
| overall | 17.665620658898018 | 17.66562065966527 | 17.66562065720477 | 17.665620658580533 |
| target | 60.99054480420104 | 60.99054480458514 | 60.99054480424433 | 60.990544804568906 |
| interference | 20.484111933216646 | 20.48411193344256 | 20.484111933253676 | 20.48411193343515 |
| artifact | 76.3011931863211 | 76.30119318613195 | 76.3011931863211 | 76.3011931861114 |
| SDR | 0.9106313299035745 | 0.9106313299035816 | 0.9106313299035762 | 0.9106313299035816 |
| SSDR | 7.518381807709349 | 7.518381807733501 | 7.518381807709112 | 7.518381807733501 |
| SIR | -0.37066511056556595 | -0.3706651105716721 | -0.37066511058144097 | -0.3706651105716721 |
| SAR | 19.35929547652724 | 19.35929547654417 | 19.359295476330875 | 19.35929547654417 |

Overall, numpy minus torch: Numba present 7.67e-10 (relative 4.3e-11); Numba absent 1.376e-09 (relative 7.8e-11).

## Limits

- One clip, one machine, CPU float64 only. Other clips and builds move the last digits differently.
- The numpy numbers were measured once by one agent and are pending verification.
- No MATLAB score is stored: `tests/regression/test_matlab_regression.py::_EXPECTED_SCORES` has overall 17.665
  (a numpy-produced characterization, tolerance 1.0), so this compares the backends to each other, not to MATLAB.
