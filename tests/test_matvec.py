import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np

from bitlinear import quantize_weights, ternary_matvec_loops, ternary_matvec_fast

W_small = np.array([[1, -1, 0], [0, 1, -1]])

x_small = np.array([4, 1, 2])

print("small example:", ternary_matvec_loops(W_small, x_small))


W_t, _ = quantize_weights(np.random.randn(64, 256))

x_q = np.random.randint(-128, 128, size=256)

slow = ternary_matvec_loops(W_t, x_q)
fast = ternary_matvec_fast(W_t, x_q)

print("loops match fast version:", np.array_equal(slow, fast))

print("first 5 outputs:", slow[:5])