import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))

import json
import numpy as np
from safetensors.numpy import load_file
from common import load_tensor
from compare import compare
from rmsnorm import rmsnorm
from attention import attention

ROOT = Path(__file__).resolve().parent.parent

meta = json.load(open(ROOT / "gt" / "meta.json"))

passed = 0
total = 0

for p in range(5):
    n = len(meta["results"][p]["prompt_ids"])

    files = [load_file(ROOT / "gt" / f"p{p}_prompt{t}.safetensors") for t in range(n - 1)]
    files.append(load_file(ROOT / "gt" / f"p{p}_step0.safetensors"))


    pos = n - 1

    for L in range(30):
        A = f"model.layers.{L}.self_attn."

        q = files[pos][A + "q_proj"].reshape(-1)

        K = np.stack([f[A + "k_proj"].reshape(-1) for f in files])
        V = np.stack([f[A + "v_proj"].reshape(-1) for f in files])

        result, _ = attention(q, K, V, pos)

        norm_weight = load_tensor(A + "attn_sub_norm.weight")
        mine = rmsnorm(result, norm_weight)

        ref = files[pos][A + "attn_sub_norm"].reshape(-1)

        passed += compare(f"prompt {p} layer {L:2d}", mine, ref)
        total += 1

print(f"\n{passed} of {total} passed")
