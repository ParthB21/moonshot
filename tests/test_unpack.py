import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
from weights import load_weights
from bitlinear import unpack_weights

one_byte = np.array([[0b10000110]], dtype = np.uint8)

print("hand example:", unpack_weights(one_byte).ravel())

W = load_weights()

expected = {
    "model.layers.0.self_attn.q_proj.weight": (2560, 2560),
    "model.layers.0.self_attn.k_proj.weight": (640, 2560),
    "model.layers.0.self_attn.v_proj.weight": (640, 2560),
    "model.layers.0.self_attn.o_proj.weight": (2560, 2560),
    "model.layers.0.mlp.gate_proj.weight":    (6912, 2560),
    "model.layers.0.mlp.up_proj.weight":      (6912, 2560),
    "model.layers.0.mlp.down_proj.weight":    (2560, 6912),
}

for name, shape in expected.items():
    W_t= unpack_weights(W[name])

    shape_ok = W_t.shape == shape
    values_ok = set(np.unique(W_t)) <= {-1, 0, 1}

    zeros = (W_t == 0).mean()

    print(f"{name.split('.')[-2]:10} shape {W_t.shape} ok={shape_ok}  values ok={values_ok}  zeros {zeros:.1%}")