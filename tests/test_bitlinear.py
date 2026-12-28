import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
from safetensors.numpy import load_file
from weights import load_weights
from bitlinear import unpack_weights, bitlinear
from compare import compare

W = load_weights()

gt = load_file(Path(__file__).resolve().parent.parent / "gt" / "p0_step0.safetensors")

L0 = "model.layers.0."

tests = [
    ("self_attn.q_proj",  "input_layernorm"),
    ("self_attn.k_proj",  "input_layernorm"),
    ("self_attn.v_proj",  "input_layernorm"),
    ("self_attn.o_proj",  "self_attn.attn_sub_norm"),
    ("mlp.gate_proj", "post_attention_layernorm"),
    ("mlp.up_proj", "post_attention_layernorm"),
    ("mlp.down_proj", "mlp.ffn_sub_norm"),
]

passed = 0

for proj, source in tests:
    x = gt[L0 + source].reshape(-1)

    W_t = unpack_weights(W[L0 + proj + ".weight"])

    ws = float(W[L0 + proj + ".weight_scale"].reshape(-1)[0])

    mine = bitlinear(x, W_t, ws)

    ref = gt[L0 + proj].reshape(-1)

    passed += compare(proj, mine, ref)

print(f"\n{passed} of {len(tests)} passed")