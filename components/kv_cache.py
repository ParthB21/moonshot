import numpy as np
from rope import rope
from attention import softmax, N_HEADS, N_KV, HEAD_DIM


class KVCache:
    """Saved K and V for ONE layer. The full model needs 30 of these."""

    def __init__(self, max_tokens=4096):
        self.K = np.zeros((max_tokens, N_KV, HEAD_DIM), dtype=np.float32)
        self.V = np.zeros((max_tokens, N_KV, HEAD_DIM), dtype=np.float32)
        self.length = 0                      # how many tokens are saved so far

    def append(self, k, v):
        assert self.length < len(self.K), "cache is full"
        self.K[self.length] = k
        self.V[self.length] = v
        self.length += 1


def attention_cached(q, k, v, cache):
    """q, k, v belong to the NEW token only. Everything older comes from the cache."""
    pos = cache.length                       # the new token's position

    q = rope(q.reshape(N_HEADS, HEAD_DIM), pos)
    k = rope(k.reshape(N_KV, HEAD_DIM), pos)  # rotate once, then save the rotated K
    cache.append(k, v.reshape(N_KV, HEAD_DIM))

    K = cache.K[:cache.length]               # all tokens so far, including the new one
    V = cache.V[:cache.length]

    result = np.zeros((N_HEADS, HEAD_DIM))
    for h in range(N_HEADS):
        kv = h // (N_HEADS // N_KV)          # GQA: 4 heads share one KV head
        w = softmax(K[:, kv] @ q[h] / np.sqrt(HEAD_DIM))
        result[h] = w @ V[:, kv]
    return result.reshape(-1)