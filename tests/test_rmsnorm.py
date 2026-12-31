import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
import torch
from transformers.models.bitnet.modeling_bitnet import BitNetRMSNorm
from weights import load_weights
from rmsnorm import rmsnorm

# 1. hand example: mean of squares is 7.5, so rms = 2.7386
out = rmsnorm(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4))
assert np.allclose(out, [0.3651, 0.7303, 1.0954, 1.4606], atol=1e-4)
print("PASS hand example")

# 2. a 10x bigger input gives the same output
rng = np.random.default_rng(0)
x = rng.standard_normal((6, 2560))
assert np.allclose(rmsnorm(x * 10, np.ones(2560)), rmsnorm(x, np.ones(2560)), atol=1e-4)
print("PASS scaling the input by 10 changes nothing")

# 3. all zeros should not give nan (this is what eps is for)
assert (rmsnorm(np.zeros(4), np.ones(4)) == 0).all()
print("PASS all zeros")

# 4. against Hugging Face, with the real weights of every norm in the model
W = {name: w for name, w in load_weights().items() if name.endswith("norm.weight")}
assert len(W) == 121, f"expected 121 norms, found {len(W)}"
worst = 0
for name, w in W.items():
    x = (rng.standard_normal((6, len(w))) * np.array([[0.01], [0.1], [1], [10], [100], [1000]])).astype(np.float32)
    layer = BitNetRMSNorm(len(w), eps=1e-5)
    layer.weight.data = torch.from_numpy(w)
    ref = layer(torch.from_numpy(x)).detach().numpy()
    err = np.linalg.norm(rmsnorm(x, w) - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    worst = max(worst, err.max())
print(f"worst relative error over all 121 norms: {worst:.1e}")
assert worst < 1e-5
print("PASS matches Hugging Face")
