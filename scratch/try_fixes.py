import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
from safetensors.numpy import load_file
from weights import load_weights
from bitlinear import unpack_weights, quantize_activations, ternary_matvec_fast
from compare import compare

W = load_weights()
gt = load_file(Path(__file__).resolve().parent.parent / "gt" / "p0_step0.safetensors")
L0 = "model.layers.0."

tests = [
    ("self_attn.q_proj", "input_layernorm"),
    ("self_attn.k_proj", "input_layernorm"),
    ("self_attn.v_proj", "input_layernorm"),
    ("self_attn.o_proj", "self_attn.attn_sub_norm"),
    ("mlp.gate_proj", "post_attention_layernorm"),
    ("mlp.up_proj", "post_attention_layernorm"),
    ("mlp.down_proj", "mlp.ffn_sub_norm"),
]

fixes = {
    "A: divide by both (what we have now)": lambda y, xs, ws: y / (xs * ws),
    "B: multiply by weight scale": lambda y, xs, ws: y * ws / xs,
    "C: ignore weight scale": lambda y, xs, ws: y / xs,
}

for fix_name, shrink in fixes.items():
    print("\n===", fix_name, "===")
    passed = 0
    for proj, source in tests:
        x = gt[L0 + source].reshape(-1)
        W_t = unpack_weights(W[L0 + proj + ".weight"])
        ws = float(W[L0 + proj + ".weight_scale"].reshape(-1)[0])

        x_q, xs = quantize_activations(x)
        y = ternary_matvec_fast(W_t, x_q)

        mine = shrink(y, xs, ws)

        ref = gt[L0 + proj].reshape(-1)
        passed += compare(proj, mine, ref)
    print(f"--> {passed} of {len(tests)} passed")