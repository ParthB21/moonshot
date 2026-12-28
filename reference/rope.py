import numpy as np

HEAD_DIM = 128      
ROPE_THETA = 500000.0 


def rope_freqs(head_dim=HEAD_DIM, theta=ROPE_THETA):
    return theta ** (-np.arange(0, head_dim, 2) / head_dim)


def rope(x, pos, theta=ROPE_THETA):
    half = x.shape[-1] // 2
    angle = np.asarray(pos)[..., None] * rope_freqs(x.shape[-1], theta)
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    q, k = rng.standard_normal(HEAD_DIM), rng.standard_normal(HEAD_DIM)

    assert np.allclose(rope(q, 0), q), "position 0 must not change anything"
    assert np.isclose(np.linalg.norm(rope(q, 777)), np.linalg.norm(q)), "length must be preserved"

    scores = [rope(q, m) @ rope(k, n) for m, n in [(5, 3), (1000, 998), (4000, 3998)]]
    assert np.allclose(scores, scores[0]), "same gap must give the same score"
    print("rope.py hand checks passed")
