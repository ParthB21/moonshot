import glob
import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
torch._dynamo.config.disable = True #skip torch.compile

MODEL_ID = "microsoft/bitnet-b1.58-2B-4T"
MODEL_DIR = snapshot_download(MODEL_ID)

def load_tensor(name):
    """Load one weight tensor as float32 NumPy"""
    for f in glob.glob(f"{MODEL_DIR}/*.safetensors"):
        with safe_open(f,"pt") as st:
            if name in st.keys():
                return st.get_tensor(name).float().numpy()
    raise KeyError (f"{name} not found in {MODEL_DIR}")

def compare(label, mine, ref):
    """Max abs error + cosine similarity between our output and the reference"""
    mine, ref = np.asarray(mine, np.float32), np.asarray(ref, np.float32)
    assert mine.shape == ref.shape, f"{label}: shape {mine.shape} vs {ref.shape}"
    err = np.abs(mine - ref).max()
    cos = (mine * ref).sum() / (np.linalg.norm(mine)*np.linalg.norm(ref))
    print(f"{label:20s} max abs err {err:.3e} cosine {cos:.6f}")
    return err, cos