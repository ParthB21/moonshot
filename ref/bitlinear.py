import numpy as np

def quantize_weights(W):
	gamma = np.abs(W).mean()

	scaled = W / (gamma + 1e-5)

	rounded = np.round(scaled)

	W_t = np.clip(rounded, -1, 1).astype(np.int8)

	return W_t, gamma

def ternary_matvec_loops(W_t, x_q):

	rows, cols = W_t.shape
	y = np.zeros(rows, dtype=np.int64)

	for r in range(rows):
		total = 0
		for c in range(cols):
			w = W_t[r, c]

			if w == 1:
				total += x_q[c]
			elif w == -1:
				total -= x_q[c]

		y[r] = total

	return y

def ternary_matvec_fast(W_t, x_q):
	return W_t.astype(np.int64) @ x_q.astype(np.int64)