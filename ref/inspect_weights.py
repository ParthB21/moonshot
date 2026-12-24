from weights import load_weights

W = load_weights()

print("number of weights: ", len(W))

for name, tensor in sorted(W.items()):
    print(name, tensor.dtype, tensor.shape)