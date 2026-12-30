"""BitNet feed-forward block (FFN), NumPy reference.

    out = down_proj( ffn_sub_norm( relu2(gate_proj(x)) * up_proj(x) ) )

Where BitNet differs from Llama (modeling_bitnet.py, BitNetMLP.forward):
  - activation is relu2 = relu(x)**2, not SiLU            (config.json: hidden_act "relu2")
  - an extra RMSNorm (ffn_sub_norm, width 6912) sits before down_proj
  - gate/up/down are BitLinear: ternary weights, int8-quantized input (components/bitlinear.py)

x is ONE token's vector: the output of post_attention_layernorm, shape (2560,).
W_* are unpacked ternary weights (use bitlinear.unpack_weights), s_* the weight_scale values.
"""
import numpy as np
from bitlinear import bitlinear
from rmsnorm import rmsnorm


def relu2(x):
    return np.maximum(x, 0) ** 2


def ffn(x, gate_W, gate_s, up_W, up_s, down_W, down_s, sub_norm_w, eps=1e-5):
    gate = bitlinear(x, gate_W, gate_s)        # (6912,)
    up = bitlinear(x, up_W, up_s)              # (6912,)
    h = relu2(gate) * up                       # (6912,)
    h = rmsnorm(h, sub_norm_w, eps)            # extra norm, width 6912
    return bitlinear(h, down_W, down_s)        # (2560,)


if __name__ == "__main__":
    assert np.array_equal(relu2(np.array([-2.0, 0.0, 3.0])), np.array([0.0, 0.0, 9.0])), "relu2 wrong"
    print("ffn.py hand check passed (relu2)")
