import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
import torch
from common import MODEL_DIR
from transformers import AutoModelForCausalLM, AutoTokenizer
from weights import load_weights
from bitlinear import unpack_weights
from ffn import relu2, ffn

# 1. hand example: negatives become 0, positives get squared
assert relu2(np.array([-2.0, 0.0, 3.0])).tolist() == [0, 0, 9]
print("PASS hand example")

# 2. against the real model: record what goes in and out of every layer's FFN
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).eval()
seen = {}
for L, layer in enumerate(model.model.layers):
    layer.mlp.register_forward_hook(
        lambda m, args, out, L=L: seen.update({L: (args[0][0].float().numpy(), out[0].float().numpy())}))
ids = AutoTokenizer.from_pretrained(MODEL_DIR)("The capital of France is", return_tensors="pt").input_ids
with torch.no_grad():
    model(input_ids=ids, use_cache=False)
assert len(seen) == 30

# 0.05 instead of our usual 0.03: the real FFN in bfloat16 is already up to 0.033 away from itself in float32
LIMIT = 0.05
W = load_weights()
worst_err, worst_cos = 0, 1
for L, (x, ref) in seen.items():
    P = f"model.layers.{L}.mlp."
    args = []
    for name in ("gate_proj", "up_proj", "down_proj"):
        args += [unpack_weights(W[P + name + ".weight"]), W[P + name + ".weight_scale"].item()]
    mine = np.stack([ffn(token, *args, W[P + "ffn_sub_norm.weight"]) for token in x])
    size = np.linalg.norm(ref, axis=-1)
    err = np.linalg.norm(mine - ref, axis=-1) / size
    cos = (mine * ref).sum(axis=-1) / (np.linalg.norm(mine, axis=-1) * size)
    worst_err, worst_cos = max(worst_err, err.max()), min(worst_cos, cos.min())
print(f"30 layers x {len(x)} tokens: worst relative error {worst_err:.4f}, worst cosine {worst_cos:.6f}")
assert worst_err < LIMIT and worst_cos > 0.999
print("PASS matches the real model")
