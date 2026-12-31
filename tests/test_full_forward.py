"""Stage 2: token id to logits, each layer fed our own previous output."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from safetensors.numpy import load_file
from compare import compare
from model import N_LAYERS, Model
from output_head import pick_next_word

ROOT = Path(__file__).resolve().parent.parent
results = json.load(open(ROOT / "gt" / "meta.json"))["results"]
# Wider than compare.py's defaults: BitNet's rounding amplifies tiny differences over 30 layers.
# Hugging Face's own float32 model drifts up to 9.4% from itself when its input changes by 1e-6.
LIMITS = dict(cos_min=0.99, rel_max=0.12)

model = Model()


def run_prompt(r):
    caches = model.new_caches(len(r["prompt_ids"]))
    for token in r["prompt_ids"]:
        trace = []
        h = model.forward(token, caches, trace)
    return trace, h, model.logits(h)


with ThreadPoolExecutor(len(results)) as pool:
    outs = list(pool.map(run_prompt, results))

gt = [load_file(ROOT / "gt" / f"p{p}_step0.safetensors") for p in range(len(results))]

print("relative error after each layer (one column per prompt)")
for L in range(N_LAYERS):
    refs = [g[f"model.layers.{L}"].reshape(-1) for g in gt]
    errs = [np.linalg.norm(trace[L] - ref) / np.linalg.norm(ref) for (trace, _, _), ref in zip(outs, refs)]
    print(f"  layer {L:2d}: " + "  ".join(f"{e:.4f}" for e in errs))

passed, total = 0, 0
for p, (_, h, scores) in enumerate(outs):
    passed += compare(f"prompt {p} final norm", h, gt[p]["model.norm"].reshape(-1), **LIMITS)
    passed += compare(f"prompt {p} logits", scores, gt[p]["lm_head"].reshape(-1), **LIMITS)
    mine, real = pick_next_word(scores), results[p]["generated_ids"][0]
    print(f"{'PASS' if mine == real else 'FAIL'} prompt {p} top token: ours {mine}, real model {real}")
    passed += mine == real
    total += 3

print(f"\n{passed} of {total} passed")
assert passed == total
