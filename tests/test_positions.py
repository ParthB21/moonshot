"""Stage 3: final norm output at every prompt position."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import json
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
from compare import compare
from model import Model

ROOT = Path(__file__).resolve().parent.parent
prompts = [r["prompt_ids"] for r in json.load(open(ROOT / "gt" / "meta.json"))["results"]]
# Wider than compare.py's defaults: BitNet's rounding amplifies tiny differences over 30 layers.
# Hugging Face's own float32 model drifts up to 9.4% from itself when its input changes by 1e-6.
LIMITS = dict(cos_min=0.99, rel_max=0.12)

model = Model()


def run_prompt(ids):
    caches = model.new_caches(len(ids))
    return [model.forward(token, caches) for token in ids]


with ThreadPoolExecutor(len(prompts)) as pool:
    outs = list(pool.map(run_prompt, prompts))

passed, total = 0, 0
for p, hs in enumerate(outs):
    for t, h in enumerate(hs):
        file = f"p{p}_prompt{t}" if t < len(hs) - 1 else f"p{p}_step0"     # last prompt token = step0
        with safe_open(ROOT / "gt" / f"{file}.safetensors", framework="np") as f:
            ref = f.get_tensor("model.norm").reshape(-1)
        passed += compare(f"prompt {p} position {t:2d}", h, ref, **LIMITS)
        total += 1

print(f"\n{passed} of {total} passed")
assert passed == total
