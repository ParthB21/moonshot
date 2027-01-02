# makes test questions for the quantizer and ternary matmul kernels, with answers from our numpy bitlinear
# run from the repo root: python engine/make_matmul_tests.py

import os
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "components"))

from weights import load_weights
from bitlinear import unpack_weights, quantize_activations, bitlinear


W = load_weights()
gt = load_file(HERE.parent / "gt" / "p0_step0.safetensors")
rng = np.random.default_rng(0)

# each projection and the norm whose output feeds it
projs = (
    ("self_attn.q_proj", "input_layernorm"),
    ("self_attn.k_proj", "input_layernorm"),
    ("self_attn.v_proj", "input_layernorm"),
    ("self_attn.o_proj", "self_attn.attn_sub_norm"),
    ("mlp.gate_proj", "post_attention_layernorm"),
    ("mlp.up_proj", "post_attention_layernorm"),
    ("mlp.down_proj", "mlp.ffn_sub_norm"),
)

cases = []

# real inputs from the ground truth, in the first, a middle and the last layer
for L in (0, 15, 29):
    for proj, source in projs:
        x = gt[f"model.layers.{L}.{source}"].reshape(-1).astype(np.float32)
        cases.append((f"model.layers.{L}.{proj}", x))

# edge cases: all zeros, and one huge number that squashes everything else to 0
n = W["model.layers.0.self_attn.q_proj.weight"].shape[1]
spike = (0.01 * rng.standard_normal(n)).astype(np.float32)
spike[123] = 50.0
cases.append(("model.layers.0.self_attn.q_proj", np.zeros(n, dtype=np.float32)))
cases.append(("model.layers.0.self_attn.q_proj", spike))


path = HERE / "build" / "matmul_tests.bin"
os.makedirs(path.parent, exist_ok=True)

with open(path, "wb") as f:
    f.write(np.int32(len(cases)).tobytes())

    for name, x in cases:
        W_t = unpack_weights(W[name + ".weight"])
        ws = float(W[name + ".weight_scale"].reshape(-1)[0])

        x_q, x_scale = quantize_activations(x)
        y = bitlinear(x, W_t, ws)

        f.write(np.array([len(name)], dtype=np.int32).tobytes())
        f.write(name.encode())
        f.write(np.array([len(x), len(y)], dtype=np.int32).tobytes())
        f.write(x.tobytes())
        f.write(x_q.astype(np.int8).tobytes())
        f.write(np.float32(x_scale.reshape(-1)[0]).tobytes())
        f.write(y.astype(np.float32).tobytes())

print(f"wrote {len(cases)} cases to {path}")
