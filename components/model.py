"""The full BitNet b1.58 2B4T model, one token at a time."""
import glob
from safetensors import safe_open
from attention import load_layer
from bitlinear import unpack_weights
from ffn import ffn
from kv_cache import KVCache, attention_block_cached
from output_head import output_head, pick_next_word
from rmsnorm import rmsnorm
from weights import PATTERN

N_LAYERS = 30


def read_tensors(prefix):
    """load_weights() for only the names starting with prefix. Loading everything at once needs too much RAM."""
    found = {}
    for path in glob.glob(PATTERN):
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    t = f.get_tensor(name)
                    found[name] = t.float().numpy() if t.is_floating_point() else t.numpy()
    return found


def load_decoder_layer(W, L):
    P = f"model.layers.{L}."

    layer = load_layer(W, L)

    for proj in ("gate_proj", "up_proj", "down_proj"):
        layer[proj] = unpack_weights(W[P + "mlp." + proj + ".weight"])
        layer[proj + "_scale"] = float(W[P + "mlp." + proj + ".weight_scale"].reshape(-1)[0])
    layer["ffn_sub_norm"] = W[P + "mlp.ffn_sub_norm.weight"]

    layer["input_layernorm"] = W[P + "input_layernorm.weight"]
    layer["post_attention_layernorm"] = W[P + "post_attention_layernorm.weight"]
    return layer


def decoder_layer(x, layer, cache):
    h = rmsnorm(x, layer["input_layernorm"])
    x = x + attention_block_cached(h, layer, cache)

    h = rmsnorm(x, layer["post_attention_layernorm"])
    x = x + ffn(h,
                layer["gate_proj"], layer["gate_proj_scale"],
                layer["up_proj"], layer["up_proj_scale"],
                layer["down_proj"], layer["down_proj_scale"],
                layer["ffn_sub_norm"])
    return x


class Model:
    def __init__(self):
        # not using embedding.py: importing it loads a second 1.3 GB copy of this table
        self.E = read_tensors("model.embed_tokens.")["model.embed_tokens.weight"]
        self.final_norm = read_tensors("model.norm.")["model.norm.weight"]
        self.layers = [load_decoder_layer(read_tensors(f"model.layers.{L}."), L) for L in range(N_LAYERS)]

    def new_caches(self, max_tokens):
        return [KVCache(max_tokens) for _ in range(N_LAYERS)]

    def forward(self, token, caches, trace=None):
        """Returns the final norm output. Pass a list as `trace` to collect x after each layer."""
        x = self.E[token]
        for layer, cache in zip(self.layers, caches):
            x = decoder_layer(x, layer, cache)
            if trace is not None:
                trace.append(x)
        return rmsnorm(x, self.final_norm)

    def logits(self, h):
        return output_head(h, self.E)

    def generate(self, prompt_ids, n_new):
        """Greedy: yields n_new token ids, one at a time."""
        caches = self.new_caches(len(prompt_ids) + n_new)
        for token in prompt_ids:
            h = self.forward(token, caches)
        for i in range(n_new):
            token = pick_next_word(self.logits(h))
            yield token
            if i < n_new - 1:
                h = self.forward(token, caches)
