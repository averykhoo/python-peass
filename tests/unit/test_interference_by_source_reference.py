"""
PEASS Test Suite - independent validation of the interference split by source
File path: tests/unit/test_interference_by_source_reference.py

`tests/unit/test_interference_by_source.py` pins the feature's own guarantees
(additivity, untouched default, file mode, backend parity). This file checks the
split against things that do not share its code:

1. **A naive re-derivation of the per-band projection** (`_naive_split`), written
   from the definition in Emiya et al. 2011 (papers/text/emiya2011.md, the
   time-varying least-squares projection of the estimate onto the span of all
   sources' delayed versions) and the MATLAB header comment of `LSDecompose_tv.m`
   ("delays between -flen2 and +flen2"). It builds every frame's delayed-source
   matrix by explicit loops, solves with SVD least squares (`np.linalg.lstsq`:
   no normal equations, no Cholesky, no 1e-15 ridge) and imports nothing from
   `peass/`. It is itself checked against `reference/LSDecompose_tv.py`, the MATLAB
   transcription, which imports nothing from `peass/` either.
2. **Known answers end to end**: an estimate that is exactly the target plus
   scaled other sources must split into exactly those scaled sources' renderings;
   a source absent from the estimate must get a ~0 part.
3. **Target-order equivalence**, the use case: one call's part for source k must
   equal `true_target + target_distortion` of a call with source k as the target.

The tolerances are set from measurements recorded beside each constant
(2026-12-06, numpy 2.x / MKL, Windows, the python-peass conda env, Python 3.10).
"""

import numpy as np
import pytest

from peass import DecompositionConfiguration
from peass import decompose_distortion_components
from peass.backend_numpy.decomposition import extract_target_spatial_distortion_interference_artifacts

FS = 8000
SPLIT = DecompositionConfiguration(return_interference_by_source=True)
PARTS = ("true_target", "target_distortion", "interference", "artifacts")


# --------------------------------------------------------------------------- #
# The naive reference (independent of peass/)
# --------------------------------------------------------------------------- #

def _hann_periodic(n):
    """MATLAB hann(n, 'periodic'), spelled out rather than taken from scipy."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def _naive_split(sources, estimate, filter_length, window_length, hop):
    """Per-source terms of the time-varying joint least-squares projection.

    sources: (L, C, J), source j's C channels; estimate: (L, C).
    Returns (L, C, J): for each estimate channel, the projection's term on the span of
    source j's delayed channels, delays -h..h with filter_length = 2h + 1.

    Per frame (rows n = b .. b+Lw-1): minimise || wa * (e[n] - sum_{j,c,d} w_{j,c,d}
    s_{j,c}[n-d]) ||^2, keep wa * (the j-block of columns @ the j-block of weights),
    overlap-add it with the synthesis window and divide by the accumulated wa*ws. The
    signals are zero outside [0, L); the frame grid is MATLAB's (1-based end
    index wEnd = Lw + m*hop while wEnd - Lw/2 <= Lpad - Lw + 1, Lpad = L + flen-1 + Lw-1).
    """
    length, channels, num_sources = sources.shape
    half = (filter_length - 1) // 2
    assert filter_length == 2 * half + 1
    padded_length = length + filter_length - 1 + window_length - 1
    wa = np.sqrt(_hann_periodic(window_length)[::-1])
    ws = wa.copy()

    def sample(x, n):
        return x[n] if 0 <= n < length else 0.0

    dtype = np.result_type(sources.dtype, estimate.dtype)
    accum = np.zeros((padded_length, channels, num_sources), dtype=dtype)
    gain = np.zeros(padded_length)
    begin = 0
    while (begin + window_length) - window_length / 2 <= padded_length - window_length + 1:
        rows = range(begin, begin + window_length)
        columns, owner = [], []
        for j in range(num_sources):
            for c in range(channels):
                for d in range(-half, half + 1):
                    columns.append([sample(sources[:, c, j], n - d) for n in rows])
                    owner.append(j)
        a = wa[:, None] * np.array(columns, dtype=dtype).T
        y = wa[:, None] * np.array([[sample(estimate[:, c], n) for c in range(channels)] for n in rows],
                                   dtype=dtype)
        weights = np.linalg.lstsq(a, y, rcond=None)[0]
        owner = np.array(owner)
        for j in range(num_sources):
            term = a[:, owner == j] @ weights[owner == j]  # already carries one wa
            accum[begin:begin + window_length, :, j] += ws[:, None] * term
        gain[begin:begin + window_length] += wa * ws
        begin += hop
    live = gain != 0
    accum[live] /= gain[live][:, None, None]
    return accum[:length]


def _subband_like(rng, length, channels, num_sources, smooth=4):
    """Complex, low-passed noise per source and channel: subband-shaped test data."""
    kernel = np.hanning(smooth + 2)[1:-1]
    raw = rng.standard_normal((length, channels, num_sources)) + 1j * rng.standard_normal(
        (length, channels, num_sources))
    return np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="same"), 0, raw)


def _rel_l2(got, want):
    return float(np.linalg.norm(np.ravel(got - want)) / np.linalg.norm(np.ravel(want)))


# Band-level cases: (channels, sources, filter_length, window_length, hop, length).
# Lw >= 3 * channels * sources * flen, as PEASS's own sizing guarantees
# (filter_length <= frame / channels / sources / 3), so every frame's columns are
# independent and the per-source split is unique.
_BAND_CASES = [
    (1, 3, 3, 30, 7, 260),
    (1, 4, 5, 64, 16, 300),
    (2, 3, 3, 40, 10, 240),
    (2, 2, 5, 64, 13, 250),
]

# Library vs `_naive_split`, relative L2 per part: measured 2026-12-06 at 1.6e-15 ..
# 2.0e-13 across `_BAND_CASES` (worst: the stereo 3-source case) and 2.1e-15 in the
# silent-stretch case, i.e. float64 roundoff between a Cholesky solve with a 1e-15
# ridge and an SVD solve. The bar is ~50x above the worst and ~1e5 below the
# smallest sabotage (a 1e-6 relative perturbation).
_BAND_TOL = 1e-11


def _library_band(sources, estimate, flen, lw, hop):
    return extract_target_spatial_distortion_interference_artifacts(
        sources, estimate[:, :, None], flen, lw, hop, return_interference_by_source=True)


@pytest.mark.unit
@pytest.mark.parametrize("case", _BAND_CASES, ids=lambda c: "C{}J{}f{}w{}h{}".format(*c[:5]))
def test_band_split_matches_naive_least_squares(case):
    channels, num_sources, flen, lw, hop, length = case
    rng = np.random.default_rng(sum(case))
    sources = _subband_like(rng, length, channels, num_sources)
    gains = rng.uniform(0.2, 1.0, num_sources) * np.exp(1j * rng.uniform(0, 2 * np.pi, num_sources))
    estimate = np.einsum("lcj,j->lc", sources, gains) + 0.3 * _subband_like(rng, length, channels, 1)[:, :, 0]

    true_b, spatial_b, interf_b, _, parts_b = _library_band(sources, estimate, flen, lw, hop)
    naive = _naive_split(sources, estimate, flen, lw, hop)

    assert parts_b.shape == (length, channels, num_sources - 1)
    for k in range(1, num_sources):
        err = _rel_l2(parts_b[:, :, k - 1], naive[:, :, k])
        assert err < _BAND_TOL, (k, err)
    # the target's own term too, so a source-order slip cannot hide
    assert _rel_l2(true_b[:, :, 0] + spatial_b[:, :, 0], naive[:, :, 0]) < _BAND_TOL
    assert _rel_l2(interf_b[:, :, 0], naive[:, :, 1:].sum(axis=2)) < _BAND_TOL


@pytest.mark.unit
def test_band_split_with_a_source_silent_for_a_stretch():
    """A talker silent across whole frames: its columns are zero there, the ridged
    Cholesky still succeeds, and its part must be exactly zero on that stretch."""
    rng = np.random.default_rng(7)
    length, flen, lw, hop = 300, 3, 36, 9
    sources = _subband_like(rng, length, 1, 3)
    sources[80:220, :, 2] = 0.0
    estimate = sources[:, :, 0] + 0.5 * sources[:, :, 1] + 0.4 * sources[:, :, 2] \
        + 0.2 * _subband_like(rng, length, 1, 1)[:, :, 0]
    parts_b = _library_band(sources, estimate, flen, lw, hop)[4]
    naive = _naive_split(sources, estimate, flen, lw, hop)
    for k in (1, 2):
        assert _rel_l2(parts_b[:, :, k - 1], naive[:, :, k]) < _BAND_TOL, k
    # frames entirely inside the silent stretch contribute nothing to source 2
    assert np.max(np.abs(parts_b[80 + lw:220 - lw, 0, 1])) == 0.0


@pytest.mark.unit
def test_naive_reference_agrees_with_the_matlab_transcription():
    """The naive reference is itself checked against reference/LSDecompose_tv.py
    (MATLAB PEASS v2.0.1, transcribed; imports nothing from peass/). Measured
    2026-12-06: 5.1e-14 relative L2."""
    from reference.LSDecompose_tv import LSDecompose_tv

    rng = np.random.default_rng(11)
    length, channels, num_sources, flen, lw, hop = 220, 2, 3, 3, 40, 10
    sources = _subband_like(rng, length, channels, num_sources)
    estimate = sources.sum(axis=2) + 0.3 * _subband_like(rng, length, channels, 1)[:, :, 0]
    flat = sources.reshape(length, num_sources * channels, order="F")
    raw = LSDecompose_tv(estimate, flat, flen, lw, hop)[:length]
    transcribed = np.stack([raw[:, :, j * channels:(j + 1) * channels].sum(axis=2)
                            for j in range(num_sources)], axis=2)
    assert _rel_l2(_naive_split(sources, estimate, flen, lw, hop), transcribed) < _BAND_TOL


# --------------------------------------------------------------------------- #
# Known answers, end to end
# --------------------------------------------------------------------------- #

def _speechlike(rng, n, fs=FS):
    """Coloured noise under a syllable-rate envelope that dips to 5% (never silent)."""
    carrier = np.convolve(rng.standard_normal(n), np.hanning(int(rng.integers(3, 9))), mode="same")
    t = np.arange(n) / fs
    envelope = np.clip(np.sin(2 * np.pi * rng.uniform(2.5, 5.0) * t + rng.uniform(0, 6.3)), 0.05, None)
    return carrier * envelope


def _refs(n_sources, channels=1, seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    return [np.stack([_speechlike(rng, n) for _ in range(channels)], axis=1) for _ in range(n_sources)]


def _decompose(refs, estimate, configuration=None):
    return decompose_distortion_components(refs, estimate, configuration=configuration,
                                           sampling_frequency_hz=FS).waveforms


def _as_target(refs, k, estimate):
    """The call with refs[k] as the target, the others after it in their original order."""
    order = [k] + [j for j in range(len(refs)) if j != k]
    return _decompose([refs[j] for j in order], estimate)


# Scaled copies of the other sources lie exactly in the projection span, so the part
# is exact up to the least-squares roundoff. Measured 2026-12-06, worst over parts:
# 2.9e-13 (mono) and 2.7e-13 (stereo) relative L2. Bar ~300x above.
#
# The clips are 2 s, not 1 s, on purpose: at 8 kHz the lowest band decimates to
# ~59 samples/s, and with a 1 s stereo 3-source clip (flen 7, Lw 133) MATLAB's frame
# rule `wEnd - Lw/2 <= Lpad - Lw + 1` admits no frame at all, so that band projects
# to zero and its whole content is `artifacts` -- in MATLAB PEASS and reference/
# alike, so not a fault of the split, but it breaks any exact-span known answer.
_EXACT_SPAN_TOL = 1e-10


@pytest.mark.unit
@pytest.mark.parametrize("channels", [1, 2])
def test_scaled_sources_split_into_their_own_renderings(channels):
    refs = _refs(4, channels, seed=channels)
    gains = (1.0, 0.5, -0.3, 0.15)
    estimate = sum(g * r for g, r in zip(gains, refs))
    parts = _decompose(refs, estimate, SPLIT).interference_by_source
    for k in range(1, len(refs)):
        want = gains[k] * _as_target(refs, k, estimate).true_target
        err = _rel_l2(parts[:, :, k - 1], want)
        assert err < _EXACT_SPAN_TOL, (k, err)


# Short FIR filters on the other sources. A full-rate filter is not exactly a
# subband filter, so this is approximate: the leak the joint fit misplaces onto
# the wrong source, or leaves as artifact. Measured 2026-12-06, worst over parts:
# relative L2 1.4e-2 (h = 2-sample delay) and 8.2e-3 (h = [0.6, 0.3, 0.1]).
# The bar is 5e-2; the other source's part against the same rendering reads 1.3
# and 1.6, so a swap is caught by ~25x.
_FILTERED_TOL = 5e-2


@pytest.mark.unit
def test_filtered_sources_split_into_their_own_renderings():
    refs = _refs(3, seed=5)
    filters = {1: np.array([0.0, 0.0, 1.0]), 2: np.array([0.6, 0.3, 0.1])}
    gains = {1: 0.6, 2: 0.35}
    leaks = {k: gains[k] * np.convolve(refs[k][:, 0], filters[k])[:len(refs[k])][:, None] for k in (1, 2)}
    estimate = refs[0] + leaks[1] + leaks[2]
    parts = _decompose(refs, estimate, SPLIT).interference_by_source
    for k in (1, 2):
        # the rendering of the leak itself, as PEASS renders any target
        want = _decompose([leaks[k]] + [r for j, r in enumerate(refs) if j != k], estimate).true_target
        err = _rel_l2(parts[:, :, k - 1], want)
        assert err < _FILTERED_TOL, (k, err)


# An absent source's part, as a fraction of the present leak's energy. Measured
# 2026-12-06: 1.9e-27 (exact span) -- roundoff only. With a 0.1 noise artifact
# added it is 9.8e-3: the noise's chance projection onto the absent talker, which
# is why this known answer uses an estimate with no artifact.
_ABSENT_TOL = 1e-12


@pytest.mark.unit
def test_a_source_absent_from_the_estimate_gets_a_zero_part():
    refs = _refs(3, seed=9)
    estimate = refs[0] + 0.5 * refs[1]
    parts = _decompose(refs, estimate, SPLIT).interference_by_source
    ratio = float(np.sum(parts[:, :, 1] ** 2) / np.sum(parts[:, :, 0] ** 2))
    assert ratio < _ABSENT_TOL, ratio


def _tensor(torch, x):
    return torch.from_numpy(np.ascontiguousarray(x))


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("channels", [1, 2])
def test_parts_add_up_and_the_default_is_untouched(backend, channels):
    """Additivity (sum of parts == interference) and the default four components
    bit-for-bit, for both backends. Additivity is to roundoff, not exact: the
    library computes `interference` as sum(projections) - spatial - true, the parts
    as projections[1:], so the two round differently. Measured 2026-12-06, max abs
    error / max |interference|: numpy 6.8e-16 / 5.9e-16, torch 5.5e-16 / 5.9e-16
    (mono / stereo)."""
    refs = _refs(3, channels, seed=20 + channels)
    estimate = refs[0] + 0.4 * refs[1] + 0.2 * refs[2] + 0.05 * _refs(1, channels, seed=99)[0]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        refs_in, est_in = [_tensor(torch, r) for r in refs], _tensor(torch, estimate)
        def to_np(x):
            return x.detach().cpu().numpy()
    else:
        refs_in, est_in = refs, estimate
        def to_np(x):
            return x
    stock = _decompose(refs_in, est_in)
    split = _decompose(refs_in, est_in, SPLIT)
    assert stock.interference_by_source is None
    for name in PARTS:
        assert np.array_equal(to_np(getattr(stock, name)), to_np(getattr(split, name))), name
    parts, interference = to_np(split.interference_by_source), to_np(split.interference)
    assert parts.shape == (len(estimate), channels, len(refs) - 1)
    deviation = np.max(np.abs(parts.sum(axis=2) - interference)) / np.max(np.abs(interference))
    assert deviation < 1e-12, deviation


# --------------------------------------------------------------------------- #
# Target-order equivalence (the use case)
# --------------------------------------------------------------------------- #

# One call's part k vs true_target + target_distortion of the call with source k
# first. The per-band problem is the same span with its columns permuted; what
# differs is the order of the Cholesky elimination (the 1e-15 ridge is on every
# diagonal entry, so it is permutation-invariant) and rounding in the synthesis of
# two terms versus one. So it is not bitwise. Measured 2026-12-06 (4 sources, 2 s,
# 8 kHz), worst over parts: relative L2 9.8e-15 / 3.3e-15 numpy, 1.1e-14 / 3.8e-15
# torch (mono / stereo); max abs 1.1e-14 against part peaks of 0.4-1.0. Bar ~1000x
# above the worst.
_EQUIVALENCE_TOL = 1e-11


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("channels", [1, 2])
def test_one_call_matches_one_call_per_target(backend, channels):
    refs = _refs(4, channels, seed=40 + channels)
    rng = np.random.default_rng(3)
    leak = np.stack([np.convolve(refs[2][:, c], [0.5, 0.3, 0.2])[:len(refs[2])] for c in range(channels)], axis=1)
    mixture = refs[0] + 0.4 * refs[1] + 0.3 * leak + 0.1 * refs[3]
    estimate = np.tanh(1.5 * mixture) / 1.5 + 0.02 * rng.standard_normal(mixture.shape)

    if backend == "torch":
        torch = pytest.importorskip("torch")
        wrap = lambda x: _tensor(torch, x)  # noqa: E731
        unwrap = lambda x: x.detach().cpu().numpy()  # noqa: E731
    else:
        wrap = unwrap = lambda x: x  # noqa: E731
    parts = unwrap(_decompose([wrap(r) for r in refs], wrap(estimate), SPLIT).interference_by_source)
    for k in range(1, len(refs)):
        order = [k] + [j for j in range(len(refs)) if j != k]
        alone = _decompose([wrap(refs[j]) for j in order], wrap(estimate))
        want = unwrap(alone.true_target) + unwrap(alone.target_distortion)
        err = _rel_l2(parts[:, :, k - 1], want)
        assert err < _EQUIVALENCE_TOL, (k, err)
