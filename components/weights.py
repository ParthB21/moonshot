import glob
import os
from safetensors import safe_open

PATTERN = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--microsoft--bitnet-b1.58-2B-4T\snapshots\*\*.safetensors"
)

def load_weights():
    paths = glob.glob(PATTERN)

    assert len(paths) > 0, f"No model files found at {PATTERN}"

    weights = {}

    for path in paths:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                t = f.get_tensor(name)

                if t.is_floating_point():
                    weights[name] = t.float().numpy()
                else:
                    weights[name] = t.numpy()


    return weights