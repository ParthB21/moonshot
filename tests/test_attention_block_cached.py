import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import json
from safetensors.numpy import load_file
from weights import load_weights
from rmsnorm import rmsnorm
from compare import compare
from attention import load_layer, attention_block
from kv_cache import KVCache, attention_block_cached

ROOT = Path(__file__).resolve().parent.parent
prompts = [r["prompt_ids"] for r in json.load(open(ROOT / "gt" / "meta.json"))["results"]]
W = load_weights()

# 1. layer 0, real weights and real prompts: cached block vs Ethan's block at every position.
#    Layer 0's input is just the normed embedding, so this needs no gt files.
print("--- cache vs no cache, layer 0")
layer = load_layer(W, 0)
passed, total = 0, 0
for p, ids in enumerate(prompts):
    xs = rmsnorm(W["model.embed_tokens.weight"][ids], W["model.layers.0.input_layernorm.weight"])
    cache = KVCache(max_tokens=len(ids))
    for t in range(len(ids)):
        fast = attention_block_cached(xs[t], layer, cache)    # new token only
        slow, *_ = attention_block(xs[:t + 1], layer, t)          # every token so far
        passed += compare(f"prompt {p} token {t:2d}", fast, slow, cos_min=0.99999, rel_max=0.002)
        total += 1
print(f"{passed} of {total} passed\n")
assert passed == total

# 2. all 30 layers vs the real model's output. Needs the gt files.
if not (ROOT / "gt" / "p0_step0.safetensors").exists():
    print("SKIPPED real model check: no gt files (run setup/ground_truth.py on a CUDA GPU)")
    sys.exit()

print("--- cache vs the real model, all layers")
files = []
for p, ids in enumerate(prompts):
    names = [f"p{p}_prompt{t}" for t in range(len(ids) - 1)] + [f"p{p}_step0"]
    files.append([load_file(ROOT / "gt" / f"{name}.safetensors") for name in names])

passed, total = 0, 0
for L in range(30):
    layer = load_layer(W, L)
    for p in range(len(prompts)):
        cache = KVCache(max_tokens=len(files[p]))
        for f in files[p]:                                    # one token at a time
            out = attention_block_cached(f[f"model.layers.{L}.input_layernorm"].reshape(-1), layer, cache)
        ref = files[p][-1][f"model.layers.{L}.self_attn.o_proj"].reshape(-1)
        passed += compare(f"layer {L:2d} prompt {p}", out, ref)
        total += 1
print(f"{passed} of {total} passed")
assert passed == total