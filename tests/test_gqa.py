import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
from types import SimpleNamespace
import numpy as np
import torch
from transformers.models.bitnet.modeling_bitnet import apply_rotary_pos_emb, eager_attention_forward
from attention import attention, N_HEADS, N_KV, HEAD_DIM
from gqa import repeat_kv, kv_cache_bytes
from rope import rope_freqs
from compare import compare

T = 7                 # tokens seen so far
pos = T - 1           # we are computing the newest one
GROUP = N_HEADS // N_KV
rng = np.random.default_rng(0)
q = rng.standard_normal(N_HEADS * HEAD_DIM)
K = rng.standard_normal((T, N_KV * HEAD_DIM))
V = rng.standard_normal((T, N_KV * HEAD_DIM))

# 1. which KV head does each query head use?
labels = np.arange(N_KV).reshape(1, N_KV, 1)
order = repeat_kv(labels, GROUP).ravel()
print("KV head used by query heads 0-19:", order)
assert order.tolist() == [h // GROUP for h in range(N_HEADS)]
print("PASS head sharing")

# 2. our attention against Hugging Face's BitNet attention, same q, K, V
def t(x, heads):      # (tokens, heads * 128) -> (1, heads, tokens, 128)
    return torch.from_numpy(x.reshape(-1, heads, HEAD_DIM)).transpose(0, 1)[None]

angle = np.arange(T)[:, None] * rope_freqs()
angle = torch.from_numpy(np.concatenate([angle, angle], axis=-1))[None]
cos, sin = angle.cos(), angle.sin()
q_all = np.zeros((T, N_HEADS * HEAD_DIM)); q_all[pos] = q
q_hf, k_hf = apply_rotary_pos_emb(t(q_all, N_HEADS), t(K, N_KV), cos, sin)
module = SimpleNamespace(num_key_value_groups=GROUP, training=False)
ref, ref_w = eager_attention_forward(module, q_hf[:, :, -1:], k_hf, t(V, N_KV), None, scaling=HEAD_DIM ** -0.5)

mine, w = attention(q, K, V, pos)
ok = compare("attention output", mine, ref.numpy().ravel(), cos_min=0.999999, rel_max=1e-5)
ok &= compare("attention weights", w, ref_w.numpy()[0, :, 0], cos_min=0.999999, rel_max=1e-5)
assert ok

# 3. cache size: 5 KV heads instead of 20 should be exactly 4x smaller
assert kv_cache_bytes(1) == 76_800
assert kv_cache_bytes(4096, n_kv=N_HEADS) == 4 * kv_cache_bytes(4096)
print("PASS cache size")