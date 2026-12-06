"""
PEASS Test Suite - the interference split by source against MATLAB and reference/
File path: tests/regression/test_interference_by_source_matlab.py

MATLAB PEASS never writes its per-source projection terms: the gold set in
`tests/resources/matlab_reference/` has the four components for one target only.
So a part cannot be compared to MATLAB on its own. Two things can be:

1. **The parts' sum against the gold `eInterf`** (`regression`, default suite):
   the same per-channel correlation floor and locked resampler gain offset that
   `test_matlab_regression.py` asserts for `interference`.
2. **Each part against the MATLAB transcription's own per-source term**
   (`oracle`, opt-in): `reference/` is patched so its `extractTSIA` hands the
   per-source terms of its joint projection (`yProjAll(:,:,j)`, which MATLAB sums
   into `eInterf`) to its own synthesis. `reference/` imports nothing from `peass/`
   and matches the gold WAVs at the same digits `peass/` does
   (`test_reference_vs_peass_parity.py`), so this is MATLAB's algorithm's per-source
   term, compared in float64 without the gold WAVs' PCM16 floor. ~25 s.
"""

import numpy as np
import pytest
import soundfile as sf

import reference.extractDistortionComponents as reference_module
from peass import decompose_distortion_components
from peass.config import DecompositionConfiguration
from reference.extractDistortionComponents import audioread
from reference.LSDecompose_tv import LSDecompose_tv
from tests.regression.test_matlab_regression import _GAIN_TOLERANCE
from tests.regression.test_matlab_regression import _MATLAB_RESAMPLER_GAIN_OFFSET
from tests.regression.test_matlab_regression import _MAX_CORRELATION_DEFICIT

_NAMES = ("targetSrc.wav", "interfSrc1.wav", "interfSrc2.wav", "targetEstimate.wav")


def _peass_split(resources, reader):
    target, interferer_1, interferer_2, estimate = (reader(resources / n)[0] for n in _NAMES)
    fs = reader(resources / _NAMES[0])[1]
    configuration = DecompositionConfiguration(
        shade_in_milliseconds=10.0, shade_out_milliseconds=10.0, return_interference_by_source=True)
    return decompose_distortion_components(
        [target, interferer_1, interferer_2], estimate, configuration=configuration,
        sampling_frequency_hz=float(fs)).waveforms


@pytest.mark.regression
def test_sum_of_parts_matches_the_matlab_interference(matlab_ref_resources):
    waveforms = _peass_split(matlab_ref_resources, sf.read)
    summed = waveforms.interference_by_source.sum(axis=2)
    gold, _ = sf.read(matlab_ref_resources / "targetEstimate_eInterf.wav")
    length = min(len(summed), len(gold))
    for channel in range(gold.shape[1]):
        produced, wanted = summed[:length, channel], gold[:length, channel]
        deficit = 1.0 - np.corrcoef(produced, wanted)[0, 1]
        assert deficit < _MAX_CORRELATION_DEFICIT["interference"], (channel, deficit)
        ratio = np.sqrt(np.mean(produced ** 2)) / np.sqrt(np.mean(wanted ** 2))
        assert abs(ratio / _MATLAB_RESAMPLER_GAIN_OFFSET - 1.0) < _GAIN_TOLERANCE, (channel, ratio)


def _per_source_extractTSIA(s, sEst, flen, Lw, hop, options):
    """Drop-in for reference's extractTSIA (one estimate, one-stage projection) that
    returns, in its four slots, (part 1, part 2, eInterf, eArtif): the per-source terms
    of the same joint projection MATLAB's extractTSIA computes, so the reference's own
    synthesis renders them. Follows extractTSIA.m line for line otherwise."""
    assert not options["FLAG_2PROJ"]
    L, NChan, NSources = s.shape
    assert NSources == 3 and sEst.shape[2] == 1
    s_flat = np.reshape(s, (L, NSources * NChan), order="F")
    est_flat = np.reshape(sEst, (L, NChan), order="F")
    projections = LSDecompose_tv(est_flat, s_flat, flen, Lw, hop)
    rows = projections.shape[0] - flen + 1
    per_source = [np.sum(projections[:rows, :, j * NChan:(j + 1) * NChan], axis=2)[:, :, None]
                  for j in range(NSources)]
    true = s[:, :, :1]
    spatial = per_source[0] - true
    interference = per_source[0] + per_source[1] + per_source[2] - spatial - true
    artifacts = sEst - true - spatial - interference
    return per_source[1], per_source[2], interference, artifacts


# peass's parts vs the transcription's, relative L2 per part and channel. Measured
# 2026-12-06: 6.9e-11 .. 7.2e-11 (part 2) and 3.2e-10 (part 1, the quieter one, 15%
# of eInterf's energy); the patched eInterf vs peass's reads 1.2e-10. Bar 1e-8, the
# bar test_reference_vs_peass_parity.py holds `interference` to (~30x margin). The
# sum of parts vs the gold eInterf measured a 7.0e-8 / 7.4e-8 correlation deficit
# and 4.7e-7 / 3.3e-7 gain error, identical to the stock `interference`.
_PART_TOL = 1e-8


@pytest.mark.oracle
def test_each_part_matches_the_matlab_transcription(matlab_ref_resources, monkeypatch):
    waveforms = _peass_split(matlab_ref_resources, audioread)
    monkeypatch.setattr(reference_module, "extractTSIA", _per_source_extractTSIA)
    signals = [audioread(matlab_ref_resources / n)[0] for n in _NAMES]
    fs = audioread(matlab_ref_resources / _NAMES[0])[1]
    part_1, part_2, interference, _, _ = reference_module.extractDistortionComponents(
        signals[:3], signals[3], fs)

    length = min(len(part_1), len(waveforms.interference))
    # the patch is faithful: its eInterf is the stock one
    assert np.linalg.norm(interference[:length] - waveforms.interference[:length]) \
        < 1e-8 * np.linalg.norm(interference[:length])
    for j, wanted in enumerate((part_1, part_2)):
        produced = waveforms.interference_by_source[:length, :, j]
        for channel in range(wanted.shape[1]):
            error = (np.linalg.norm(produced[:, channel] - wanted[:length, channel])
                     / np.linalg.norm(wanted[:length, channel]))
            assert error < _PART_TOL, (j + 1, channel, error)
    # and the two parts are not interchangeable, so a swapped source order is caught
    swapped = np.linalg.norm(waveforms.interference_by_source[:length, :, 0] - part_2[:length]) \
        / np.linalg.norm(part_2[:length])
    assert swapped > 0.1, swapped
