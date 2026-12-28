import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "components"))  # finds components/
import numpy as np
from compare import compare

ref = np.random.randn(2560)

compare("tiny rounding noise", ref + 0.001 * np.random.randn(2560), ref)

compare ("10x too big", ref * 10, ref)

compare("scrambled", np.random.permutation(ref), ref)

compare("wrong shape", ref[:100], ref)