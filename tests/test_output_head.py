import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))

import json
from safetensors.numpy import load_file
from common import load_tensor
from compare import compare
from output_head import output_head, pick_next_word

ROOT = Path(__file__).resolve().parent.parent
E = load_tensor("model.embed_tokens.weight")
meta = json.load(open(ROOT / "gt" / "meta.json"))

for p in range (5):
    gt = load_file(ROOT / "gt" / f"p{p}_step0.safetensors")
    x = gt["model.norm"].reshape(-1)
    real_scores = gt["lm_head"].reshape(-1)

    my_scores = output_head(x, E)
    compare(f"prompt {p} scores", my_scores, real_scores)

    real_word = meta["results"][p]["generated_ids"][0]
    my_word = pick_next_word(my_scores)

    result = "MATCH" if my_word == real_word else "DIFFERENT"
    print(f"  prompt {p}: we picked word {my_word}, real model picked word {real_word} -> {result}")