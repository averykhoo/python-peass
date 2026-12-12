"""PEA-1 driver. usage: driver.py {present|absent} out.json
Scores the MATLAB reference clip (tests/resources/matlab_reference) on the torch
backend (float64 CPU tensors, as tests/conftest.py::to_backend_format), default config."""
import sys, json, dataclasses
mode, out = sys.argv[1], sys.argv[2]
if mode == "absent":
    sys.modules["numba"] = None          # any `import numba` raises ImportError
import numpy as np, soundfile as sf, torch
sys.path.insert(0, "C:/Users/user/PycharmProjects/python-peass")
import peass
from peass.core import dispatch
from peass.backend_torch import auditory_model as am
R = "C:/Users/user/PycharmProjects/python-peass/tests/resources/matlab_reference/"
t, fs = sf.read(R + "targetSrc.wav"); i1, _ = sf.read(R + "interfSrc1.wav")
i2, _ = sf.read(R + "interfSrc2.wav"); e, _ = sf.read(R + "targetEstimate.wav")
T = lambda a: torch.tensor(a, dtype=torch.float64)
srcs, est = [T(t), T(i1), T(i2)], T(e)
be = dispatch.resolve_backend(est, srcs)
# spy on the fused kernel gate to prove which path ran
calls = {"fuse_true": 0, "fuse_false": 0}
orig = am._can_fuse_haircell_adaptation
def spy(x):
    r = orig(x); calls["fuse_true" if r else "fuse_false"] += 1; return r
am._can_fuse_haircell_adaptation = spy
s = peass.predict_perceptual_evaluation_scores(srcs, est, sampling_frequency_hz=float(fs))
fields = ["overall_perceptual_score","target_perceptual_score","interference_perceptual_score",
 "artifact_perceptual_score","source_to_distortion_ratio","source_to_spatial_distortion_ratio",
 "source_to_interference_ratio","source_to_artifacts_ratio"]
res = {f: repr(float(getattr(s, f))) for f in fields}
meta = dict(mode=mode, numba_in_sys_modules=repr(sys.modules.get("numba"))[:60],
  numba_HAS=am._HAS_NUMBA, backend=type(be).__name__, backend_module=type(be).__module__,
  torch=torch.__version__, fs=fs, fuse_calls=calls, input_dtype=str(est.dtype),
  numpy_backend_loaded="peass.backend_numpy" in sys.modules)
json.dump(dict(meta=meta, scores=res), open(out, "w"), indent=1)
print(json.dumps(meta))
