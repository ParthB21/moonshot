import numpy as np

def quantize_weights(W):
	gamma = np.abs(W).mean()

	scaled = W / (gamma + 1e-5)

	rounded = np.round(scaled)

	W_t = np.clip(rounded, -1, 1).astype(np.int8)

	return W_t, gamma