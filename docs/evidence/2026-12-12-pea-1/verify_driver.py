import sys, json, dataclasses
mode, out = sys.argv[1], sys.argv[2]
if mode == "absent":
    sys.modules['numba'] = None
import numpy as np, soundfile as sf, torch
sys.path.insert(0, r"C:/Users/user/PycharmProjects/python-peass")
import peass
from peass.core.dispatch import resolve_backend
import peass.backend_torch.auditory_model as am
import peass.backend_torch.gammatone as tg
import peass.backend_numpy.gammatone as ng
import peass.backend_numpy.auditory_model as nam
calls = {}
if mode == "present":
    for name in ("_numba_fused_haircell_adaptation", "_numba_adaptation_loop"):
        orig = getattr(am, name)
        def mk(o, n):
            def w(*a, **k):
                calls[n] = calls.get(n, 0) + 1
                return o(*a, **k)
            return w
        setattr(am, name, mk(orig, name))
d = r"C:/Users/user/PycharmProjects/python-peass/tests/resources/matlab_reference/"
rd = lambda n: torch.from_numpy(sf.read(d + n)[0].astype(np.float64))
fs = sf.read(d + "targetSrc.wav")[1]
srcs = [rd("targetSrc.wav"), rd("interfSrc1.wav"), rd("interfSrc2.wav")]
est = rd("targetEstimate.wav")
be = type(resolve_backend(est, srcs)).__name__
r = peass.predict_perceptual_evaluation_scores(srcs, est, sampling_frequency_hz=fs)
res = {f.name: repr(float(getattr(r, f.name))) for f in dataclasses.fields(r) if f.name.startswith(("overall","target_p","interf","artifact","source_to"))}
res["_meta"] = dict(fs=fs, backend=be, torch=torch.__version__, numba_in_modules=repr(sys.modules.get('numba'))[:60],
  has_numba=dict(torch_am=am._HAS_NUMBA, numpy_am=nam._HAS_NUMBA, numpy_gt=ng._HAS_NUMBA),
  torch_gt_has_numba=getattr(tg, "_HAS_NUMBA", "n/a"), numba_kernel_calls=calls,
  numpy_backend_loaded="peass.backend_numpy.predictor" in sys.modules)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res["_meta"]))
