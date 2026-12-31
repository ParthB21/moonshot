"""Continue a typed prompt. Usage: python scratch/chat.py [number of new tokens]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
from transformers import AutoTokenizer
from common import MODEL_DIR
from model import Model

n_new = int(sys.argv[1]) if len(sys.argv) > 1 else 32
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
print("loading the model...")
model = Model()

while True:
    try:
        prompt = input("\nprompt (empty to quit): ")
    except EOFError:
        break
    if not prompt:
        break

    ids, shown = [], ""
    print(prompt, end="", flush=True)
    for token in model.generate(tok(prompt)["input_ids"], n_new):
        if token == tok.eos_token_id:
            break
        ids.append(token)
        text = tok.decode(ids)
        if not text.endswith("\ufffd"):                    # half of a multi-token character: wait for the rest
            print(text[len(shown):], end="", flush=True)
            shown = text
    print()
