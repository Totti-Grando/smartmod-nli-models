"""Check an OpenVINO export against the saved PyTorch predictions on a benchmark sample.

    python verify_openvino.py <ov_model_dir> <probs.npy> <device> [n] [precision]
"""
import json, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "release"))
from nli import NLI

mdir, pfile, device = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 600
prec = sys.argv[5] if len(sys.argv) > 5 else None
ev = json.load(open(ROOT / "experiments/data/eval.json", encoding="utf8"))
ref = np.load(pfile)
idx = np.random.default_rng(0).choice(len(ev), n, replace=False)
pairs = [(ev[i]["premise"], ev[i]["hypothesis"]) for i in idx]
gold = np.array([ev[i]["label"] for i in idx])
t = time.time(); nli = NLI(mdir, device=device, precision=prec); tc = time.time() - t
t = time.time(); p = nli.predict(pairs); ti = time.time() - t
r = ref[idx]
toks = [len(e.ids) for e in nli.tok.encode_batch(pairs)]
print(f"{pathlib.Path(mdir).name} on {nli.device} prec={prec}: load {tc:.0f}s, {n} pairs in {ti:.0f}s "
      f"({1000*ti/n:.0f} ms/pair, mean {np.mean(toks):.0f} tokens, max {max(toks)})")
print(f"  same label as PyTorch: {100*(p.argmax(1)==r.argmax(1)).mean():.1f}%   "
      f"max prob diff {np.abs(p-r).max():.3f}   mean {np.abs(p-r).mean():.4f}   nan {int(np.isnan(p).sum())}")
ok = gold < 3
print(f"  accuracy on sample (3-way rows): OpenVINO {100*(p.argmax(1)==gold)[ok].mean():.1f}%  PyTorch {100*(r.argmax(1)==gold)[ok].mean():.1f}%")
