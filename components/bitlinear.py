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

def unpack_weights(packed):

	packed_rows, cols = packed.shape

	W_t = np.zeros((packed_rows * 4, cols), dtype = np.int8)

	for i in range (4):
		bits = (packed >> (2 * i)) & 0b11

		start = i * packed_rows
		end = start + packed_rows

		W_t[start:end] = bits

	return W_t - 1

def quantize_activations(x):

	# biggest = max(np.abs(x).max(), 1e-5)
	# this is Parth's step 4.
	biggest = np.maximum(np.abs(x).max(axis=-1, keepdims=True), 1e-5)

	x_scale = 127.0 / biggest

	x_q = np.clip(np.round(x * x_scale), -128, 127).astype(np.int32)

	return x_q, x_scale

def bitlinear(x, W_t, weight_scale):

    x_q, x_scale = quantize_activations(x)

    y = ternary_matvec_fast(W_t, x_q)

    y = y * weight_scale / x_scale

    return y.astype(np.float32)