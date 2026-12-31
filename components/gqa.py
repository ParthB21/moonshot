import numpy as np

N_LAYERS = 30
N_HEADS = 20
N_KV = 5
HEAD_DIM = 128


def repeat_kv(x, n_rep):
    """Copy each KV head n_rep times: (T, 5, 128) -> (T, 20, 128).
    Order is 0,0,0,0,1,1,1,1,... so query heads 0-3 share KV head 0, 4-7 share KV head 1, ..."""
    return np.repeat(x, n_rep, axis=1)


def kv_cache_bytes(tokens, n_kv=N_KV, bytes_per_value=2):
    """2 = one K and one V. bytes_per_value=2 is bf16."""
    return 2 * N_LAYERS * n_kv * HEAD_DIM * bytes_per_value * tokens


if __name__ == "__main__":
    for tokens in (1, 1000, 4096):
        gqa = kv_cache_bytes(tokens) / 1e6
        full = kv_cache_bytes(tokens, n_kv=N_HEADS) / 1e6
        print(f"{tokens:5d} tokens: {gqa:8.2f} MB with 5 KV heads, {full:8.2f} MB with 20")