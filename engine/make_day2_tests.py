# makes test questions for relu2, attention and the output head, with the answers from our numpy code
# run from the repo root: python engine/make_day2_tests.py

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "components"))

from ffn import relu2
from kv_cache import KVCache, attention_cached
from model import read_tensors
from output_head import output_head, pick_next_word


RELU2, ATTENTION, HEAD, PICK = 0, 1, 2, 3

rng = np.random.default_rng(0)
cases = []


def randoms(size, *shape):
    return (size * rng.standard_normal(shape)).astype(np.float32)


# relu2: normal numbers, big numbers, and gates that are all off
for size in (1, 100):
    gate = randoms(size, 6912)
    up = randoms(size, 6912)

    cases.append((RELU2, 6912, [gate, up], relu2(gate.astype(np.float64)) * up))

gate = -np.abs(randoms(1, 6912))
up = randoms(1, 6912)

cases.append((RELU2, 6912, [gate, up], relu2(gate) * up))


# attention: from the very first token to a full cache
# size 1 spreads the attention out, size 5 puts almost all of it on a few tokens
for tokens in (1, 2, 9, 300, 513, 4096):

    for size in (1, 5):
        q = randoms(size, 2560)
        K = randoms(size, tokens, 5, 128)
        V = randoms(1, tokens, 5, 128)

        # everything but the last token is already in the cache
        # the last one is new, so attention_cached turns its q and k with rope first
        cache = KVCache(tokens)
        cache.K[:-1] = K[:-1]
        cache.V[:-1] = V[:-1]
        cache.length = tokens - 1

        answer = attention_cached(q.astype(np.float64), K[-1].astype(np.float64), V[-1], cache)

        cases.append((ATTENTION, tokens, [q, K, V], answer))


# output head: the real embedding table, all 128256 words
E = read_tensors("model.embed_tokens.")["model.embed_tokens.weight"]

for x in (randoms(1, 2560), randoms(50, 2560), E[0], E[-1], np.zeros(2560, dtype=np.float32)):
    scores = output_head(x, E)

    cases.append((HEAD, pick_next_word(scores), [x], scores))


# picking a word, when two tie for best (the earlier one should win) and when it's the very last one
for winners in ((201, 258), (128255,)):
    scores = randoms(1, 128256)
    scores[list(winners)] = 100

    cases.append((PICK, 128256, [scores], [pick_next_word(scores)]))


# save it all in one file for test_day2 to read
path = os.path.join(HERE, "build", "day2_tests.bin")
os.makedirs(os.path.dirname(path), exist_ok=True)

with open(path, "wb") as f:
    f.write(np.int32(len(cases)).tobytes())

    for kind, n, inputs, answer in cases:
        f.write(np.array([kind, n], dtype=np.int32).tobytes())

        for a in (*inputs, answer):
            f.write(np.asarray(a, dtype=np.float32).tobytes())

print(f"wrote {len(cases)} cases to {path}")
