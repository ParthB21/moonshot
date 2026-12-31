"""The full BitNet b1.58 2B4T model, built by chaining the other components.

It works on ONE token at a time. Older tokens are remembered by the KV caches (one per layer).
"""
from attention import load_layer
from bitlinear import unpack_weights
from ffn import ffn
from kv_cache import KVCache, attention_block_cached
from rmsnorm import rmsnorm

N_LAYERS = 30


def load_decoder_layer(W, L):
    """Collect everything layer L needs. The ternary weights are unpacked here, ONCE, not per token."""
    P = f"model.layers.{L}."

    layer = load_layer(W, L)                 # attention part: q/k/v/o_proj, their scales, attn_sub_norm

    for proj in ("gate_proj", "up_proj", "down_proj"):     # FFN part
        layer[proj] = unpack_weights(W[P + "mlp." + proj + ".weight"])
        layer[proj + "_scale"] = float(W[P + "mlp." + proj + ".weight_scale"].reshape(-1)[0])
    layer["ffn_sub_norm"] = W[P + "mlp.ffn_sub_norm.weight"]

    layer["input_layernorm"] = W[P + "input_layernorm.weight"]
    layer["post_attention_layernorm"] = W[P + "post_attention_layernorm.weight"]
    return layer


def decoder_layer(x, layer, cache):
    """One layer, one new token: x is (2560,) in and (2560,) out. Also adds this token to the cache."""
    # 1. Attention: gather information from this token and all earlier ones.
    #    attention_block_cached does q/k/v_proj -> attention_cached -> attn_sub_norm -> o_proj.
    h = rmsnorm(x, layer["input_layernorm"])
    x = x + attention_block_cached(h, layer, cache)        # residual: add to x, don't replace it

    # 2. FFN: process this token on its own.
    h = rmsnorm(x, layer["post_attention_layernorm"])
    x = x + ffn(h,
                layer["gate_proj"], layer["gate_proj_scale"],
                layer["up_proj"], layer["up_proj_scale"],
                layer["down_proj"], layer["down_proj_scale"],
                layer["ffn_sub_norm"])                     # residual again
    return x
