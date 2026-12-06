"""
PEASS Test Suite - interference split by source
File path: tests/unit/test_interference_by_source.py

`DecompositionConfiguration.return_interference_by_source` returns the joint
projection's term for each non-target source next to the usual four components.
Not part of MATLAB PEASS: the guarantees pinned here are that the default output
does not move, that the parts sum to `interference`, that each part belongs to
its own source, and that both backends agree.
"""

import numpy as np
import pytest
import soundfile as sf

from peass import DecompositionConfiguration
from peass import decompose_distortion_components
from peass.backend_numpy.decomposition import extract_target_spatial_distortion_interference_artifacts

FS = 16000
PARTS = ("true_target", "target_distortion", "interference", "artifacts")


def _sources(n_channels=1, seconds=1.5, seed=0):
    """Three coloured, independent sources and an estimate that leaks two of them."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    srcs = [np.stack([np.convolve(rng.standard_normal(n), np.hanning(k + c), mode="same")
                      for c in range(n_channels)], axis=1) for k in (9, 5, 3)]
    gains = (1.0, 0.3, 0.05)
    est = sum(g * s for g, s in zip(gains, srcs)) + 0.01 * rng.standard_normal((n, n_channels))
    return srcs, est, gains


def _energy(x):
    return float(np.sum(np.asarray(x, float) ** 2))


@pytest.mark.unit
def test_two_stage_projection_and_by_source_cannot_be_combined():
    assert DecompositionConfiguration().return_interference_by_source is False
    with pytest.raises(ValueError, match="return_interference_by_source"):
        DecompositionConfiguration(return_interference_by_source=True, use_two_stage_projection=True)


@pytest.mark.unit
def test_band_level_routine_returns_the_extra_array_only_when_asked():
    rng = np.random.default_rng(1)
    sources = rng.standard_normal((400, 1, 3))
    estimate = sources.sum(axis=2, keepdims=True) + 0.01 * rng.standard_normal((400, 1, 1))
    four = extract_target_spatial_distortion_interference_artifacts(sources, estimate, 5, 60, 15)
    five = extract_target_spatial_distortion_interference_artifacts(
        sources, estimate, 5, 60, 15, return_interference_by_source=True)
    assert len(four) == 4 and len(five) == 5
    for a, b in zip(four, five[:4]):
        assert np.array_equal(a, b)
    assert five[4].shape == (400, 1, 2)
    assert np.allclose(five[4].sum(axis=2), five[2][:, :, 0], atol=1e-12)
    with pytest.raises(ValueError, match="one-stage"):
        extract_target_spatial_distortion_interference_artifacts(
            sources, estimate, 5, 60, 15, use_two_stage_projection=True, return_interference_by_source=True)


@pytest.mark.unit
@pytest.mark.parametrize("n_channels", [1, 2])
def test_parts_sum_to_interference_and_leave_the_default_output_untouched(n_channels):
    srcs, est, _ = _sources(n_channels)
    stock = decompose_distortion_components(srcs, est, sampling_frequency_hz=FS).waveforms
    split = decompose_distortion_components(
        srcs, est, configuration=DecompositionConfiguration(return_interference_by_source=True),
        sampling_frequency_hz=FS).waveforms
    assert stock.interference_by_source is None
    for k in PARTS:
        assert np.array_equal(getattr(stock, k), getattr(split, k)), k
    parts = split.interference_by_source
    assert parts.shape == (est.shape[0], n_channels, len(srcs) - 1)
    scale = np.max(np.abs(split.interference))
    assert np.max(np.abs(parts.sum(axis=2) - split.interference)) < 1e-12 * max(scale, 1.0)


@pytest.mark.unit
def test_each_part_belongs_to_its_own_source():
    srcs, est, gains = _sources()
    parts = decompose_distortion_components(
        srcs, est, configuration=DecompositionConfiguration(return_interference_by_source=True),
        sampling_frequency_hz=FS).waveforms.interference_by_source[:, 0, :]
    # PEASS components are band-limited filterbank renderings, so even a perfect
    # attribution correlates below 1 with the raw leak; the test is own >> other.
    for j, other in ((1, 2), (2, 1)):
        own = np.corrcoef(parts[:, j - 1], srcs[j][:, 0])[0, 1]
        cross = abs(np.corrcoef(parts[:, j - 1], srcs[other][:, 0])[0, 1])
        assert own > 0.75 and cross < 0.1, (j, own, cross)  # measured: 0.94 and 0.81 own, 0.01 cross
    # the louder leak gets the larger part, in about the right proportion
    want = (gains[1] ** 2 * _energy(srcs[1])) / (gains[2] ** 2 * _energy(srcs[2]))
    got = _energy(parts[:, 0]) / _energy(parts[:, 1])
    assert abs(np.log(got / want)) < np.log(1.3), (got, want)


@pytest.mark.unit
def test_file_mode_writes_one_interference_file_per_source(tmp_path):
    srcs, est, _ = _sources()
    names = []
    for i, s in enumerate(srcs):
        names.append(str(tmp_path / f"src{i}.wav"))
        sf.write(names[-1], s, FS, subtype="DOUBLE")
    est_name = str(tmp_path / "est.wav")
    sf.write(est_name, est, FS, subtype="DOUBLE")
    cfg = DecompositionConfiguration(destination_directory=str(tmp_path / "out"),
                                     return_interference_by_source=True)
    result = decompose_distortion_components(names, est_name, configuration=cfg)
    paths = result.file_paths.interference_by_source
    assert [p.rsplit("_", 1)[-1] for p in paths] == ["eInterf1.wav", "eInterf2.wav"]
    for j, p in enumerate(paths):
        data, fs = sf.read(p, always_2d=True)
        assert fs == FS
        # written like the stock components, at soundfile's default 16-bit PCM
        assert np.corrcoef(data[:, 0], result.waveforms.interference_by_source[:, 0, j])[0, 1] > 0.999


_TORCH_PARITY_TOL = 1e-9


@pytest.mark.unit
def test_torch_backend_agrees_with_numpy():
    torch = pytest.importorskip("torch")
    srcs, est, _ = _sources(n_channels=2)
    cfg = DecompositionConfiguration(return_interference_by_source=True)
    ref = decompose_distortion_components(srcs, est, configuration=cfg, sampling_frequency_hz=FS).waveforms
    got = decompose_distortion_components([torch.from_numpy(s) for s in srcs], torch.from_numpy(est),
                                          configuration=cfg, sampling_frequency_hz=FS).waveforms
    parts = got.interference_by_source.detach().cpu().numpy()
    assert parts.shape == ref.interference_by_source.shape
    assert float((got.interference_by_source.sum(-1) - got.interference).abs().max()) < 1e-10
    # Amplitudes, not correlation: a correlation bar is blind to scale and to a few
    # per cent of one part moved into another. Per part, max|numpy - torch| over
    # max|numpy|: measured 2026-12-06 at 4.9e-13 .. 1.2e-12; the bar is ~800x above.
    for c in range(2):
        for j in range(2):
            want = ref.interference_by_source[:, c, j]
            dev = np.max(np.abs(parts[:, c, j] - want)) / np.max(np.abs(want))
            assert dev <= _TORCH_PARITY_TOL, (c, j, dev)
    stock = decompose_distortion_components([torch.from_numpy(s) for s in srcs], torch.from_numpy(est),
                                            sampling_frequency_hz=FS).waveforms
    assert stock.interference_by_source is None


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("n_channels", [1, 2])
def test_target_only_gives_an_empty_split(backend, n_channels):
    """K = 1 (no other source): an empty (samples, channels, 0) array in both
    backends, and the four standard components as without the flag."""
    srcs, est, _ = _sources(n_channels, seconds=1.0)
    srcs = srcs[:1]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        srcs, est = [torch.from_numpy(s) for s in srcs], torch.from_numpy(est)
        def to_np(x):
            return x.detach().cpu().numpy()
    else:
        def to_np(x):
            return x
    stock = decompose_distortion_components(srcs, est, sampling_frequency_hz=FS).waveforms
    split = decompose_distortion_components(
        srcs, est, configuration=DecompositionConfiguration(return_interference_by_source=True),
        sampling_frequency_hz=FS).waveforms
    parts = split.interference_by_source
    assert tuple(parts.shape) == (est.shape[0], n_channels, 0)
    assert parts.dtype == split.interference.dtype
    if backend == "torch":
        assert parts.device == split.interference.device
    for k in PARTS:
        assert np.array_equal(to_np(getattr(stock, k)), to_np(getattr(split, k))), k


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("bad", ["two_stage", "two_estimates"])
def test_band_level_refusal_comes_before_any_projection(backend, bad, monkeypatch):
    """The band-level routine refuses two-stage or several estimates before it
    computes a projection, so a refused call wastes no work."""
    rng = np.random.default_rng(2)
    sources = rng.standard_normal((300, 1, 3))
    n_est = 2 if bad == "two_estimates" else 1
    estimate = rng.standard_normal((300, 1, n_est))
    if backend == "torch":
        torch = pytest.importorskip("torch")
        import peass.backend_torch.decomposition as mod
        fn = mod.extract_target_spatial_distortion_interference_artifacts_torch
        projector = "perform_time_varying_least_squares_projection_torch"
        sources, estimate = torch.from_numpy(sources), torch.from_numpy(estimate)
    else:
        import peass.backend_numpy.decomposition as mod
        fn = mod.extract_target_spatial_distortion_interference_artifacts
        projector = "perform_time_varying_least_squares_projection"

    def no_projection(*args, **kwargs):
        raise AssertionError("projection computed before the refusal")

    monkeypatch.setattr(mod, projector, no_projection)
    with pytest.raises(ValueError, match="one-stage"):
        fn(sources, estimate, 5, 60, 15, use_two_stage_projection=(bad == "two_stage"),
           return_interference_by_source=True)
