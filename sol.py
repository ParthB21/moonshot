import json
c = json.load(open("config.json"))
h, f, L = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
kv = c["num_key_value_heads"] * h // c["num_attention_heads"]
tern = L * (h * (2 * h + 2 * kv) + 3 * h * f) * 0.25   # 2 bits per weight
head = c["vocab_size"] * h * 2                          # bf16 LM head
kvc = L * 2 * kv * 2 * 512                              # KV cache at position 512
total = tern + head + kvc
bw = float(input("Your measured GB/s: "))
print(f"ternary {tern/1e6:.0f} MB | head {head/1e6:.0f} MB | KV {kvc/1e6:.0f} MB | total {total/1e9:.3f} GB")
print(f"ceiling: {256e9/total:.0f} tok/s at spec, {bw*1e9/total:.0f} tok/s measured")