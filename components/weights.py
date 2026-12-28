import glob
import os
from safetensors import safe_open
from common import MODEL_DIR  # downloads the model if it's missing

# load_tensor in common.py casts to float32; here we keep the packed weights as uint8 for unpack_weights
PATTERN = os.path.join(MODEL_DIR, "*.safetensors")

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