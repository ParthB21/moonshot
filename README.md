# moonshot

We are rebuilding inference for Microsoft's **BitNet b1.58 2B** model so it runs close to the GPU's memory-speed limit (about 205 tokens/s on the RTX 4060 laptop, see `setup/SPEED_OF_LIGHT.md`).

- **Phase 0 (done):** measure the hardware, work out the speed limit, dump the real model's tensors.
- **Phase 1 (now):** rebuild every part of the model in plain NumPy and check each against the real model.
- **Phase 2 (later):** the same parts as fast CUDA code. The NumPy versions are the answer key.

## Where things are

| Folder / file | What it is |
|---|---|
| `setup/` | **Phase 0 setup.** Speed-of-light write-up (`SPEED_OF_LIGHT.md`), `bw.cu` (measures memory speed), `devquery.cu` (GPU specs), `sol.py` (computes the ceiling from `config.json`), `ground_truth.py` (runs the real model and dumps tensors into `gt/`; needs a CUDA GPU). |
| `gt/` | Reference tensors. `meta.json` is tracked; the big `*.safetensors` files are gitignored and made by `setup/ground_truth.py`. |
| `components/` | **Phase 1.** The NumPy parts of the model, one file per part (table below). |
| `tests/` | Checks for the components. Plain scripts, not pytest. |
| `scratch/` | One-off exploration (`try_fixes.py`, `inspect_weights.py`, `weights.txt` = the model's tensor names and shapes). Not part of the pipeline. |
| `config.json` | The model's config (2560 hidden, 30 layers, 20 heads, 5 KV heads). |

## Components

| Part | Plan owner | File | Status |
|---|---|---|---|
| Embedding | Parth | `components/embedding.py` | Matches the Hugging Face model (max error 0, run on CPU). |
| Weight quantizer, unpack, ternary matmul, BitLinear | Ethan | `components/bitlinear.py`, `components/weights.py` | Commit `7c3c9a1` says layer 0 matches ground truth, 7/7. Needs the `gt` files to re-run. |
| Activation quantizer (absmax int8) | Parth | `quantize_activations` in `components/bitlinear.py` | Matches Hugging Face's `ActQuant` on made-up inputs (error about 1e-7), one scale per token. Not yet checked on dumped tensors. |
| RMSNorm | Jeffrey | `components/rmsnorm.py` | Matches Hugging Face with the real weights of all 121 norms (`tests/test_rmsnorm.py`). |
| RoPE | Jeffrey | `components/rope.py` | Matches BitNet's own rotary code at positions 0 to 4095 (`tests/test_rope.py`). |
| FFN + BitNet extras (sub-norms, ReLU²) | Jeffrey | `components/ffn.py` | Matches the real model in all 30 layers, worst relative error 0.032 (`tests/test_ffn.py`). Uses a 0.05 limit instead of the usual 0.03, for the team to confirm. |
| Attention | Ethan | `components/attention.py`, `tests/test_attention.py`, `tests/test_attention_block.py` | Full block (Q/K/V, sub-norm, output projection), tested against the real model in all 30 layers on all 5 prompts. |
| KV cache | Parth | `components/kv_cache.py`, `tests/test_kv_cache.py`, `tests/test_attention_block_cached.py` | One `KVCache` per layer saves each token's K (already rotated by RoPE) and V, so only the new token's K and V are computed. Matches attention without a cache at every position over 12 made-up tokens (max error about 4e-8), with 12 K/V calculations instead of 78. `attention_block_cached` (the full attention block, one new token at a time) matches `attention_block` in layer 0 with the real weights at every position of all 5 prompts, 48 of 48 (max error about 2e-7). Not yet checked against the real model's outputs in all 30 layers: that part of the test needs the `gt` files. |
| GQA | Parth | `components/gqa.py`, `tests/test_gqa.py` | 20 query heads share 5 KV heads, 4 per group (heads 0–3 use KV head 0, and so on). Attention matches Hugging Face's `eager_attention_forward` on made-up inputs (max error about 1e-7). KV cache is 4x smaller than with 20 KV heads (76.8 KB per token in bf16). Not yet checked on dumped tensors. |
| Output head + sampling | Ethan | `components/output_head.py` | Matches ground truth on all 5 prompts (scores pass `compare`, picks the same first word, e.g. " Paris"). |
| Full model (integration) | Ethan | `components/model.py`, `tests/test_layer.py`, `tests/test_full_forward.py`, `tests/test_positions.py`, `tests/test_generate.py` | Each layer alone: 150 of 150 within the usual 3%. All 30 layers chained: same first token on all 5 prompts, final norm within 9% at all 48 prompt positions (limit 12%, see Known issues). 16 greedy tokens: 4 of 5 prompts identical, 1 differs at a near-tie. |

## How to run

Always run from the repo root.

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python components/rope.py        # a component's own quick checks
python tests/test_matvec.py      # a test
python scratch/chat.py           # type a prompt, watch the full model continue it
```

`components/embedding.py` (through `common.py`) downloads the model, about 1.1 GB, to `~/.cache/huggingface` the first time it runs.

The full model (`chat.py`, `test_full_forward.py`, `test_positions.py`, `test_generate.py`) needs about 4.5 GB of free RAM and takes seconds per token. Run these one at a time.

## Checking a component

Compare your output with the real model's using max absolute error and cosine similarity. **No moving on while a comparison fails.** The model runs in bfloat16, so expect small differences, not exact zeros.

## Known issues (for the team to decide)

1. **Two compare functions:** `components/compare.py` (cosine + relative error, returns True/False) and `compare` in `components/common.py` (max error + cosine, prints). Pick one.
2. `tests/test_compare.py` ends with an intentional error (it feeds a wrong-shaped vector on purpose).
3. `gt/meta.json` says the reference tensors were made with `transformers` 5.20.2, but `requirements.txt` pins `<5`.
4. **The full model can't meet the 3% limit, and neither can the real one.** Activation rounding amplifies tiny differences: changing Hugging Face's float32 input by about 1e-6 moves its own final norm by up to 9.4%. So `test_full_forward.py` and `test_positions.py` allow 12% (cosine 0.99), and `test_generate.py` accepts a different token if the real model scored it within 0.5 of its own pick. This happens once, on prompt 1: 11.125 vs 11.062, and Hugging Face in float32 picks the same token we do.
