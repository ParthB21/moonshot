import numpy as np
from rope import rope
from bitlinear import unpack_weights, bitlinear
from rmsnorm import rmsnorm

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
    K = rope(K, np.arange(T)[:, None])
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

def load_layer(W, L):
    A = f"model.layers.{L}.self_attn."
    layer = {}

    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        layer[proj] = unpack_weights(W[A + proj + ".weight"])
        layer[proj + "_scale"] = float(W[A + proj + ".weight_scale"].reshape(-1)[0])


    layer["attn_sub_norm"] = W[A + "attn_sub_norm.weight"]
    return layer

def attention_block(xs, layer, pos):
    q = bitlinear(xs[pos], layer["q_proj"], layer["q_proj_scale"])

    K = np.stack([bitlinear(x, layer["k_proj"], layer["k_proj_scale"]) for x in xs])
    V = np.stack([bitlinear(x, layer["v_proj"], layer["v_proj_scale"]) for x in xs])

    result, _ = attention(q, K, V, pos)

    normed = rmsnorm(result, layer["attn_sub_norm"])
    output = bitlinear(normed, layer["o_proj"], layer["o_proj_scale"])

    return output, q, K, V