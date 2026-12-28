import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
from weights import load_weights

W = load_weights()

print("number of weights: ", len(W))

for name, tensor in sorted(W.items()):
    print(name, tensor.dtype, tensor.shape)