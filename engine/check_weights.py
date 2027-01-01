"""Prints the same values as moonshot.exe straight from the model file, plus the path to give it.
Run from the repo root: python engine/check_weights.py"""
import glob
import os
import sys
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "components"))
from common import MODEL_DIR

paths = glob.glob(os.path.join(MODEL_DIR, "*.safetensors"))
print("model file(s), give this path to moonshot.exe:")
for p in paths:
    print("  " + p)

names = ["model.embed_tokens.weight",
         "model.layers.0.input_layernorm.weight",
         "model.layers.0.self_attn.q_proj.weight",
         "model.layers.0.self_attn.q_proj.weight_scale",
         "model.layers.29.mlp.down_proj.weight",
         "model.norm.weight"]

with safe_open(paths[0], framework="pt") as f:
    print(f"\n{len(list(f.keys()))} tensors\n")
    for name in names:
        t = f.get_tensor(name)
        n = 1 if name.endswith("weight_scale") else 4
        vals = " ".join(f"{v:.6g}" for v in t.flatten()[:n].float().tolist())
        print(f"{name:46s} {str(t.dtype).replace('torch.', ''):8s} {list(t.shape)}  first values: {vals}")
