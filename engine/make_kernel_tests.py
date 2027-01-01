"""Writes inputs and NumPy answers for test_kernels to engine/build/kernel_tests.bin.
Run from the repo root: python engine/make_kernel_tests.py"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "components"))
from weights import load_weights
from rmsnorm import rmsnorm
from rope import rope

RMSNORM, ROPE = 0, 1
W = load_weights()
rng = np.random.default_rng(0)
cases = []

# RMSNorm: both widths, real weights, inputs from tiny to as big as the real model gets, and all zeros
for name in ("model.layers.0.input_layernorm.weight", "model.layers.17.mlp.ffn_sub_norm.weight", "model.norm.weight"):
    w = W[name]
    for size in (0, 0.01, 1, 7000):
        x = (size * rng.standard_normal(len(w))).astype(np.float32)
        cases.append((RMSNORM, len(w), 0, x, w, rmsnorm(x.astype(np.float64), w)))

# RoPE: q has 20 heads, k has 5
for heads in (20, 5):
    for pos in (0, 1, 7, 512, 4095):
        x = rng.standard_normal((heads, 128)).astype(np.float32)
        cases.append((ROPE, x.size, pos, x, np.zeros(0), rope(x.astype(np.float64), pos)))

path = os.path.join(HERE, "build", "kernel_tests.bin")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "wb") as f:
    f.write(np.int32(len(cases)).tobytes())
    for kind, n, pos, x, w, answer in cases:
        f.write(np.array([kind, n, pos], dtype=np.int32).tobytes())
        for a in (x, w, answer):
            f.write(np.asarray(a, dtype=np.float32).tobytes())
print(f"wrote {len(cases)} cases to {path}")
