import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))
import json
import numpy as np
from safetensors.numpy import load_file
from weights import load_weights
from compare import compare
from attention import load_layer, attention_block

ROOT = Path(__file__).resolve().parent.parent
meta = json.load(open(ROOT / "gt" / "meta.json"))

W = load_weights()

all_files = []
for p in range(5):
    n = len(meta["results"][p]["prompt_ids"])
    files = [load_file(ROOT / "gt" / f"p{p}_prompt{t}.safetensors") for t in range(n - 1)]
    files.append(load_file(ROOT / "gt" / f"p{p}_step0.safetensors"))
    all_files.append(files)

passed, total = 0, 0
qkv_fails = 0 

for L in range(30):
    layer = load_layer(W, L)
    A = f"model.layers.{L}.self_attn."

    for p in range(5):
        files = all_files[p]
        pos = len(files) - 1  

        xs = [f[f"model.layers.{L}.input_layernorm"].reshape(-1) for f in files]

        output, q, K, V = attention_block(xs, layer, pos)

        q_ok = np.allclose(q, files[pos][A + "q_proj"].reshape(-1), rtol=0.05, atol=0.05)
        k_ok = np.allclose(K, np.stack([f[A + "k_proj"].reshape(-1) for f in files]), rtol=0.05, atol=0.05)
        v_ok = np.allclose(V, np.stack([f[A + "v_proj"].reshape(-1) for f in files]), rtol=0.05, atol=0.05)
        if not (q_ok and k_ok and v_ok):
            qkv_fails += 1
            print(f"  note: layer {L} prompt {p}: Q ok={q_ok}, K ok={k_ok}, V ok={v_ok}")

        ref = files[pos][A + "o_proj"].reshape(-1)
        passed += compare(f"layer {L:2d} prompt {p}", output, ref)
        total += 1

print(f"\n{passed} of {total} passed   (Q/K/V side-check flagged {qkv_fails} cases)")