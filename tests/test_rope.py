import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
import torch
from transformers.models.bitnet.configuration_bitnet import BitNetConfig
from transformers.models.bitnet.modeling_bitnet import BitNetRotaryEmbedding, apply_rotary_pos_emb
from common import MODEL_DIR
from rope import rope

# 1. hand example: a single pair turns 1 radian per position, so pi/2 is a 90 degree turn
turn = np.pi / 2
assert np.allclose(rope(np.array([1.0, 0.0]), turn), [0, 1])
assert np.allclose(rope(np.array([3.0, 4.0]), turn), [-4, 3])
print("PASS hand example")

# 2. same gap, same score: positions (3, 1) and (4, 2) both give -5
q, k = np.array([1.0, 2.0]), np.array([3.0, 1.0])
assert np.isclose(rope(q, 3 * turn) @ rope(k, 1 * turn), -5)
assert np.isclose(rope(q, 4 * turn) @ rope(k, 2 * turn), -5)
assert np.isclose(rope(q, 2 * turn) @ rope(k, 2 * turn), 5)
print("PASS same gap gives the same score")

# 3. against Hugging Face: 20 query heads and 5 key heads, up to the last position
rng = np.random.default_rng(0)
pos = np.array([0, 1, 2, 7, 100, 513, 2047, 4095])
q = rng.standard_normal((20, len(pos), 128)).astype(np.float32)
k = rng.standard_normal((5, len(pos), 128)).astype(np.float32)
tq, tk = torch.from_numpy(q)[None], torch.from_numpy(k)[None]
cos, sin = BitNetRotaryEmbedding(BitNetConfig.from_pretrained(MODEL_DIR))(tq, torch.from_numpy(pos)[None])
for name, x, ref in zip("qk", (q, k), apply_rotary_pos_emb(tq, tk, cos, sin)):
    ref = ref[0].numpy()
    err = (np.linalg.norm(rope(x, pos) - ref, axis=-1) / np.linalg.norm(ref, axis=-1)).max()
    print(f"{name}: worst relative error {err:.1e}")
    assert err < 1e-3
print("PASS matches Hugging Face")
