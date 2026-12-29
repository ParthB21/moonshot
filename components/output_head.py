import numpy as np

def output_head(x, E):
    return x @ E.T

def pick_next_word(scores):
    return int(np.argmax(scores))