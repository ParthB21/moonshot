"""Stage 1: each decoder layer on its own.

Every layer gets the REAL model's input, so an error in one layer can't leak into the next.
A FAIL here points straight at the layer with the problem.
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import json
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
from weights import load_weights
from compare import compare
from kv_cache import KVCache
from model import N_LAYERS, load_decoder_layer, decoder_layer

ROOT = Path(__file__).resolve().parent.parent
prompts = [r["prompt_ids"] for r in json.load(open(ROOT / "gt" / "meta.json"))["results"]]

# What goes INTO layer L is what came OUT of the step before it: the embedding, then layers 0, 1, 2...
# So names[L] is layer L's input and names[L + 1] is its output.
names = ["model.embed_tokens"] + [f"model.layers.{L}" for L in range(N_LAYERS)]


def load_gt(p, t, n):
    """The vectors above for prompt p, position t. The last prompt token is stored as step0."""
    file = f"p{p}_prompt{t}" if t < n - 1 else f"p{p}_step0"
    with safe_open(ROOT / "gt" / f"{file}.safetensors", framework="np") as f:
        return [f.get_tensor(name).reshape(-1) for name in names]     # (1, 1, 2560) -> (2560,)


gt = [[load_gt(p, t, len(ids)) for t in range(len(ids))] for p, ids in enumerate(prompts)]
W = load_weights()


def run_prompt(p, L, layer):
    """Feed prompt p through layer L in order, so the cache fills up. Returns the last token's output."""
    cache = KVCache(max_tokens=len(prompts[p]))
    for vectors in gt[p]:
        out = decoder_layer(vectors[L], layer, cache)
    return out


passed, total = 0, 0
with ThreadPoolExecutor(len(prompts)) as pool:             # the 5 prompts are independent: run them together
    for L in range(N_LAYERS):
        layer = load_decoder_layer(W, L)                   # one layer in memory at a time
        outs = list(pool.map(lambda p: run_prompt(p, L, layer), range(len(prompts))))
        for p, out in enumerate(outs):
            passed += compare(f"layer {L:2d} prompt {p}", out, gt[p][-1][L + 1])
            total += 1

print(f"\n{passed} of {total} passed")
assert passed == total
