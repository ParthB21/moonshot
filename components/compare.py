import numpy as np

def compare(name, mine, ref, cos_min=0.999, rel_max=0.03):

    mine = np.asarray(mine, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    assert mine.shape == ref.shape, f"{name}: shape {mine.shape} vs reference {ref.shape}"

    a = mine.ravel()
    b = ref.ravel()

    max_err = np.abs(a - b).max()

    cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)

    rel = np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)

    ok = (cos >= cos_min) and (rel <= rel_max)

    result = "PASS" if ok else "FAIL"

    print(f"{result} {name}: cosine {cos:.6f}, relative error {rel:.4f}, max error {max_err:.3e}")

    return ok