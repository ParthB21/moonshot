import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
from bitlinear import bitlinear
from attention import attention
from kv_cache import KVCache, attention_cached
from compare import compare

T = 12                                       # pretend tokens
rng = np.random.default_rng(0)
X = rng.standard_normal((T, 2560)).astype(np.float32)
Wq = rng.integers(-1, 2, (2560, 2560)).astype(np.int8)
Wk = rng.integers(-1, 2, (640, 2560)).astype(np.int8)
Wv = rng.integers(-1, 2, (640, 2560)).astype(np.int8)
SCALE = 0.02

kv_made = {"no cache": 0, "cache": 0}        # how many times we calculate a token's K and V

def make_kv(x, who):
    kv_made[who] += 1
    return bitlinear(x, Wk, SCALE), bitlinear(x, Wv, SCALE)

cache = KVCache(max_tokens=T)
ok = True
for t in range(T):
    q = bitlinear(X[t], Wq, SCALE)

    # without a cache: redo K and V for every token so far
    pairs = [make_kv(X[i], "no cache") for i in range(t + 1)]
    slow, _ = attention(q, np.stack([k for k, _ in pairs]), np.stack([v for _, v in pairs]), t)

    # with a cache: only the new token
    k, v = make_kv(X[t], "cache")
    fast = attention_cached(q, k, v, cache)

    ok &= compare(f"token {t:2d}", fast, slow, cos_min=0.999999, rel_max=1e-5)

assert ok
print("K/V calculations:", kv_made)
assert kv_made == {"no cache": T * (T + 1) // 2, "cache": T}
print("PASS cache gives the same answer with less work")