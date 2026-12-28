import numpy as np

# rms normalization (root mean square normalization)
def rmsnorm(x, weight, eps=1e-5):
    mean_sq = (x ** 2).mean(axis=-1, keepdims=True)
    rms = np.sqrt(mean_sq + eps)
    return x / rms * weight
