import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import MODEL_DIR, load_tensor, compare

E = load_tensor("model.embed_tokens.weight")    # check the name in our tensor printout
print("embedding matrix:", E.shape)              # expect (128256, 2560)

def embed(ids, E):
    return E[ids]

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok("Hello World", return_tensors="np")["input_ids"][0]
    print("token ids:", ids)

    x_mine = embed(ids, E)

    #one-hot x matrix gives the same answer, but wastefully
    one_hot = np.zeros((len(ids), E.shape[0]), dtype = np.float32)
    one_hot[np.arange(len(ids)), ids] = 1.0
    compare("one-hot vs index", one_hot @ E, x_mine)

    #check against the hf model
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
    with torch.no_grad():
        x_ref = model.model.embed_tokens(torch.tensor(ids)).float().numpy()
    compare("embedding vs HF", x_mine, x_ref)