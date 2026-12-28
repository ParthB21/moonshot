import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
from bitlinear import quantize_weights

W_t, gamma = quantize_weights(np.array([[0.9, -0.05, 0.3, -1.4]]))
print("hand example:", W_t, "gamma: ", gamma)

W = np.random.randn(256, 256)
W_t, gamma = quantize_weights(W)

print("values that appear:", np.unique(W_t))
print("fraction of zeros:", (W_t == 0).mean())