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
    for c in range(2):
        for j in range(2):
            assert np.corrcoef(parts[:, c, j], ref.interference_by_source[:, c, j])[0, 1] > 0.9999, (c, j)
    stock = decompose_distortion_components([torch.from_numpy(s) for s in srcs], torch.from_numpy(est),
                                            sampling_frequency_hz=FS).waveforms
    assert stock.interference_by_source is None
