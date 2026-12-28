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
| Activation quantizer (absmax int8) | Parth | `quantize_activations` in `components/bitlinear.py` | Exists. Not checked on its own. |
| RMSNorm | Jeffrey | `components/rmsnorm.py` | Formula matches BitNet's own RMSNorm class on CPU (widths 2560 and 6912). Not yet checked with the real learned weights. |
| RoPE | Jeffrey | `components/rope.py` | Matches BitNet's own rotary code at positions 0 to 4095. Not yet checked on dumped tensors. |
| FFN + BitNet extras (sub-norms, ReLU²) | Jeffrey | none yet | Not started. |
| Attention + KV cache | Ethan | none yet | Not started. |
| GQA | Parth | none yet | Not started. |
| Output head + sampling | Ethan | none yet | Not started. |

## How to run

Always run from the repo root.

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python components/rope.py        # a component's own quick checks
python tests/test_matvec.py      # a test
```

`components/embedding.py` (through `common.py`) downloads the model, about 1.1 GB, to `~/.cache/huggingface` the first time it runs.

## Checking a component

Compare your output with the real model's using max absolute error and cosine similarity. **No moving on while a comparison fails.** The model runs in bfloat16, so expect small differences, not exact zeros.

## Known issues (for the team to decide)

1. **Two compare functions:** `components/compare.py` (cosine + relative error, returns True/False) and `compare` in `components/common.py` (max error + cosine, prints). Pick one.
2. **Two ways to load weights:** `components/weights.py` looks in a Windows-style cache path, while `components/common.py` (`load_tensor`) works on any system and downloads the model if missing.
3. `tests/test_bitlinear.py` and `scratch/try_fixes.py` hard-code `C:\bitnet\gt\p0_step0.safetensors`.
4. `tests/test_compare.py` ends with an intentional error (it feeds a wrong-shaped vector on purpose).
5. `gt/meta.json` says the reference tensors were made with `transformers` 5.20.2, but `requirements.txt` pins `<5`.
