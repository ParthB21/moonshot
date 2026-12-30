import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
import torch
torch._dynamo.config.disable = True  # skip torch.compile
from transformers.integrations.bitnet import ActQuant
from bitlinear import quantize_activations

# 1. hand example: same numbers, but the second token has one huge value
x = np.array([[0.1, -0.2, 0.3,  0.0],
              [0.1, -0.2, 0.3, 50.0]], dtype=np.float32)
q, scale = quantize_activations(x)
print("quantized:\n", q)
print("scales:", np.ravel(scale))
assert q.tolist() == [[42, -85, 127, 0], [0, -1, 1, 127]], "each token needs its own scale"
print("PASS hand example")

# 2. all zeros should not crash or give nan
q, _ = quantize_activations(np.zeros((1, 4), dtype=np.float32))
assert (q == 0).all()
print("PASS all zeros")

# 3. against Hugging Face: 6 tokens of very different sizes
rng = np.random.default_rng(0)
x = (rng.standard_normal((6, 2560)) * np.array([[0.01], [0.1], [1], [10], [100], [1000]])).astype(np.float32)
q, scale = quantize_activations(x)
mine = q / scale                                    # ActQuant returns the values scaled back down
ref = ActQuant.apply(torch.from_numpy(x)).numpy()
err = (np.abs(mine - ref).max(axis=-1) / np.abs(x).max(axis=-1)).max()
print(f"max error vs Hugging Face: {err:.1e} of each token's biggest value")
assert err < 1e-5
print("PASS matches Hugging Face")