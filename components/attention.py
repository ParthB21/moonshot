import numpy as np
from rope import rope

N_HEADS = 20
N_KV = 5
HEAD_DIM = 128

def softmax(scores):
    e = np.exp(scores - scores.max())

    return e / e.sum()

def attention(q, K, V, pos):
    T = K.shape[0]

    q = q.reshape(N_HEADS, HEAD_DIM)
    K = K.reshape(T, N_KV, HEAD_DIM)
    V = V.reshape(T, N_KV, HEAD_DIM)

    q = rope(q, pos)
    K = rope(K, np.arrange(T)[:, None])
    result = np.zeros((N_HEADS, HEAD_DIM))
    weights = np.zeros((N_HEADS, T))

    for h in range(N_HEADS):
        kv = h // 4

        scores = K[:, kv, :] @ q[h]

        scores = scores / np.sqrt(HEAD_DIM)

        w = softmax(scores)
        weights[h] = w

        result[h] = w @ V[:, kv, :]

    return result.reshape(-1), weights