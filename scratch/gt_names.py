from pathlib import Path
from safetensors.numpy import load_file

gt = load_file(Path(__file__).resolve().parent.parent / "gt" / "p0_step0.safetensors")

for name in gt.keys():
    if ".layers" not in name:
        print(name, gt[name].shape)