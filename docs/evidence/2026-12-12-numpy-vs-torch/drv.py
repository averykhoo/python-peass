import sys, json
backend, mode, out = sys.argv[1:4]
if mode == "absent":
    sys.modules["numba"] = None
import numpy as np, soundfile as sf
sys.path.insert(0, "C:/Users/user/PycharmProjects/python-peass")
import peass
from peass.core import dispatch
R = "C:/Users/user/PycharmProjects/python-peass/tests/resources/matlab_reference/"
t, fs = sf.read(R+"targetSrc.wav"); i1,_ = sf.read(R+"interfSrc1.wav"); i2,_ = sf.read(R+"interfSrc2.wav"); e,_ = sf.read(R+"targetEstimate.wav")
if backend == "torch":
    import torch
    T = lambda a: torch.tensor(a, dtype=torch.float64)
else:
    T = lambda a: np.asarray(a, dtype=np.float64)
srcs, est = [T(t),T(i1),T(i2)], T(e)
be = dispatch.resolve_backend(est, srcs)
s = peass.predict_perceptual_evaluation_scores(srcs, est, sampling_frequency_hz=float(fs))
F = ["overall_perceptual_score","target_perceptual_score","interference_perceptual_score","artifact_perceptual_score","source_to_distortion_ratio","source_to_spatial_distortion_ratio","source_to_interference_ratio","source_to_artifacts_ratio"]
meta = dict(backend=type(be).__name__, mod=type(be).__module__, numba_sys=repr(sys.modules.get("numba"))[:50], torch_loaded="torch" in sys.modules, numpy_backend_loaded="peass.backend_numpy" in sys.modules)
json.dump(dict(meta=meta, scores={f: repr(float(getattr(s,f))) for f in F}), open(out,"w"), indent=1)
print(meta)
