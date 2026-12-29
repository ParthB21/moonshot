import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"   # turn off torch.compile (needs Triton, which doesn't support Windows)
import json, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import save_file

MODEL = "microsoft/bitnet-b1.58-2B-4T"
REV = "04c3b9ad9361b824064a1f25ea60a8be9599b127"
N_NEW = 64
PROMPTS = [
    "The capital of France is",
    "Explain how a GPU executes a matrix multiplication, step by step.",
    "Once upon a time, in a small village by the sea,",
    "def fibonacci(n):",
    "List three facts about the Moon:",
]

os.makedirs("gt", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16).to("cuda").eval()
print(model)  # shows every module name

acts = {}
def hook(name):
    def f(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(o):
            acts[name] = o.detach().float().cpu().contiguous()
    return f
for name, mod in model.named_modules():
    if name:
        mod.register_forward_hook(hook(name))

results = []
for p, prompt in enumerate(PROMPTS):
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
    n = ids.shape[1]
    past, out, nxt = None, [], None
    with torch.no_grad():
        for t in range(n + N_NEW - 1):          # one token at a time, like your engine
            acts.clear()
            x = ids[:, t:t+1] if t < n else nxt
            o = model(input_ids=x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
            step = t - (n - 1)                  # step 0 = first generated token
            if step >= 0:
                # From the last prompt word onward: same as before.
                out.append(nxt.item())
                save_file(dict(acts), f"gt/p{p}_step{step}.safetensors")
            else:
                # NEW: the earlier prompt words. t is the word's position in the prompt,
                # counting from 0 ("The" = 0, "capital" = 1, ...). Attention needs these.
                save_file(dict(acts), f"gt/p{p}_prompt{t}.safetensors")
    results.append({"prompt": prompt, "prompt_ids": ids[0].tolist(),
                    "generated_ids": out, "text": tok.decode(out)})
    print(p, repr(tok.decode(out)))

meta = {"model": MODEL, "revision": REV, "dtype": "bfloat16",
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__, "results": results}
json.dump(meta, open("gt/meta.json", "w"), indent=2)