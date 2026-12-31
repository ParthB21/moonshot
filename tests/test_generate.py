"""Stage 4: 16 greedy tokens per prompt must equal the real model's, except near-ties."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import json
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
from transformers import AutoTokenizer
from common import MODEL_DIR
from model import Model

N_NEW = 16
# If the real model scored our token within this of its own pick, rounding noise decides the winner.
# The texts differ from then on, so the rest of that prompt isn't compared.
NEAR_TIE = 0.5
ROOT = Path(__file__).resolve().parent.parent
results = json.load(open(ROOT / "gt" / "meta.json"))["results"]
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = Model()

with ThreadPoolExecutor(len(results)) as pool:
    outs = list(pool.map(lambda r: list(model.generate(r["prompt_ids"], N_NEW)), results))

passed, ties = 0, 0
for p, (r, mine) in enumerate(zip(results, outs)):
    real = r["generated_ids"][:N_NEW]
    i = next((i for i in range(N_NEW) if mine[i] != real[i]), None)
    verdict = "PASS"
    if i is not None:
        with safe_open(ROOT / "gt" / f"p{p}_step{i}.safetensors", framework="np") as f:
            scores = f.get_tensor("lm_head").reshape(-1)
        gap = scores[real[i]] - scores[mine[i]]
        verdict = "NEAR-TIE" if gap <= NEAR_TIE else "FAIL"
        ties += verdict == "NEAR-TIE"
    passed += verdict != "FAIL"

    print(f"\n{verdict} prompt {p}: {r['prompt']!r} -> {tok.decode(mine)!r}")
    if i is not None:
        print(f"  new token {i}: ours {mine[i]}, real model {real[i]}, real model's score gap {gap:.3f}")
        print(f"  real model: {tok.decode(real)!r}")

print(f"\n{passed} of {len(results)} passed ({ties} by near-tie)")
assert passed == len(results)
