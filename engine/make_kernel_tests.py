# makes test questions for the gpu, with the answers from our numpy code
# run from the repo root: python engine/make_kernel_tests.py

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


# rmsnorm: try it with all zeros, tiny numbers, normal numbers and huge numbers
names = (
    "model.layers.0.input_layernorm.weight",
    "model.layers.17.mlp.ffn_sub_norm.weight",
    "model.norm.weight",
)

for name in names:
    w = W[name]

    for size in (0, 0.01, 1, 7000):
        x = (size * rng.standard_normal(len(w))).astype(np.float32)
        answer = rmsnorm(x.astype(np.float64), w)

        cases.append((RMSNORM, len(w), 0, x, w, answer))


# rope: 20 heads for q, 5 heads for k, from the first word to the very last position
for heads in (20, 5):

    for pos in (0, 1, 7, 512, 4095):
        x = rng.standard_normal((heads, 128)).astype(np.float32)
        answer = rope(x.astype(np.float64), pos)

        cases.append((ROPE, x.size, pos, x, np.zeros(0), answer))


# save it all in one file for test_kernels to read
path = os.path.join(HERE, "build", "kernel_tests.bin")
os.makedirs(os.path.dirname(path), exist_ok=True)

with open(path, "wb") as f:
    f.write(np.int32(len(cases)).tobytes())

    for kind, n, pos, x, w, answer in cases:
        f.write(np.array([kind, n, pos], dtype=np.int32).tobytes())

        for a in (x, w, answer):
            f.write(np.asarray(a, dtype=np.float32).tobytes())

print(f"wrote {len(cases)} cases to {path}")
