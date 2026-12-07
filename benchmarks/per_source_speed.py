"""
Speed of the interference split by source: ONE call with
`return_interference_by_source=True` versus K default calls, one per reference
as the target (the only way to get every talker's term without the split).

Usage:  python benchmarks/per_source_speed.py [--fs 8000] [--seconds 60]
            [--sources 5] [--repeats 2] [--memory] [--json OUT]

The case mirrors the sibling repo adhoc-microphone-array's scoring: K mono
references (speech-like: coloured noise under a syllable-rate envelope with
pauses), an estimate that is the first reference plus filtered leaks of the
others, a soft nonlinearity and a little noise. numpy backend, default config.

Timing: the two candidates alternate A B B A ... (`--repeats` rounds, each round
A then B, then B then A), so slow drift on a shared machine lands on both. This
is a coarse wall-clock comparison: the expected ratio is ~K, far above the ~10%
this machine's drift hides (docs/perf-rules.md ground rule 3); for anything closer use
`benchmarks/ab.py`.

Also reported, from the timed runs themselves: the target-order equivalence at
this scale, max over k of the relative L2 between the split's part k and
`true_target + target_distortion` of the call with reference k as the target.

`--memory` adds one tracemalloc pass (numpy reports its buffers to tracemalloc):
the peak traced allocation of one split call and of one default call. K default
calls run one after another, so their peak is one call's peak.

Threads: set OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS before
running; the library itself starts no threads (docs/perf-rules.md ground rule 1).
"""

import argparse
import json
import os
import platform
import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peass import DecompositionConfiguration  # noqa: E402
from peass import decompose_distortion_components  # noqa: E402


def speechlike(rng, n, fs):
    carrier = np.convolve(rng.standard_normal(n), np.hanning(int(rng.integers(3, 9))), mode="same")
    t = np.arange(n) / fs
    syllables = np.clip(np.sin(2 * np.pi * rng.uniform(2.5, 5.0) * t + rng.uniform(0, 6.3)), 0.0, None)
    # pauses: a slow gate that silences ~30% of the time
    gate = (np.sin(2 * np.pi * rng.uniform(0.05, 0.15) * t + rng.uniform(0, 6.3)) > -0.6).astype(float)
    return carrier * syllables * gate + 1e-4 * rng.standard_normal(n)


def build_case(fs, seconds, k_sources, seed=0):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    refs = [speechlike(rng, n, fs)[:, None] for _ in range(k_sources)]
    mixture = refs[0].copy()
    for k in range(1, k_sources):
        h = rng.uniform(-0.5, 1.0, int(rng.integers(1, 6)))
        mixture += 0.3 / k * np.convolve(refs[k][:, 0], h)[:n, None]
    estimate = np.tanh(1.5 * mixture) / 1.5 + 0.01 * rng.standard_normal((n, 1))
    return refs, estimate


def one_split_call(refs, estimate, fs):
    configuration = DecompositionConfiguration(return_interference_by_source=True)
    return decompose_distortion_components(refs, estimate, configuration=configuration,
                                           sampling_frequency_hz=fs).waveforms


def k_default_calls(refs, estimate, fs):
    out = []
    for k in range(len(refs)):
        order = [k] + [j for j in range(len(refs)) if j != k]
        out.append(decompose_distortion_components([refs[j] for j in order], estimate,
                                                   sampling_frequency_hz=fs).waveforms)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fs", type=int, default=8000)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--sources", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--json", default=None, help="append one JSON line with the results here")
    args = parser.parse_args()

    refs, estimate = build_case(args.fs, args.seconds, args.sources)
    fs = float(args.fs)
    # warm caches (modulation matrices, LAPACK handles) on a short slice
    short = int(2 * args.fs)
    one_split_call([r[:short] for r in refs], estimate[:short], fs)

    split_s, separate_s = [], []
    split_out = separate_out = None
    for round_idx in range(args.repeats):
        order = ("split", "separate") if round_idx % 2 == 0 else ("separate", "split")
        for which in order:
            t0 = time.perf_counter()
            if which == "split":
                split_out = one_split_call(refs, estimate, fs)
                split_s.append(time.perf_counter() - t0)
            else:
                separate_out = k_default_calls(refs, estimate, fs)
                separate_s.append(time.perf_counter() - t0)
            print(f"{which:8s} {time.perf_counter() - t0:8.2f} s", flush=True)

    deviations = []
    for k in range(1, args.sources):
        want = separate_out[k].true_target + separate_out[k].target_distortion
        got = split_out.interference_by_source[:, :, k - 1]
        deviations.append(float(np.linalg.norm(got - want) / np.linalg.norm(want)))

    result = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fs": args.fs, "seconds": args.seconds, "sources": args.sources, "channels": 1,
        "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "python": platform.python_version(), "numpy": np.__version__,
        "split_call_s": split_s, "k_default_calls_s": separate_s,
        "speedup_median": float(np.median(separate_s) / np.median(split_s)),
        "equivalence_max_rel_l2": max(deviations),
    }
    if args.memory:
        tracemalloc.start()
        one_split_call(refs, estimate, fs)
        result["split_call_peak_traced_mb"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.reset_peak()
        decompose_distortion_components(refs, estimate, sampling_frequency_hz=fs)
        result["default_call_peak_traced_mb"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
    print(json.dumps(result, indent=1), flush=True)
    if args.json:
        with open(args.json, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
