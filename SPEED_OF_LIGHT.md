# Speed of Light

## The idea

Each time the model generates a token (a word or piece of a word), the GPU has to read the entire model from its memory. Reading is the slow part; the math is fast. So the fastest speed physically possible is:

**max tokens/s = memory read speed ÷ bytes read per token**

We call that limit the **speed of light**. Our score is how close we get to it:

**% of speed of light = our tokens/s ÷ max tokens/s**

## How fast our GPU reads memory

GPU: NVIDIA RTX 4060 Laptop GPU (24 SMs, 8 GB memory, 83 W power limit) in an ASUS ROG Zephyrus G14 (2024). Driver 566.07, CUDA 12.6, Windows.

- **Spec sheet:** 256 GB/s
- **Measured:** 249.5 GB/s, using `bw.exe`, which reads a 1 GB block of memory over and over and times it

We use the **measured** number, since that's what the GPU really achieves.

## How many bytes we read per token

| What | Why we read it | Size |
|---|---|---|
| Ternary weights | The main model. 2.08 billion weights, each −1, 0 or +1, stored in 2 bits | 521 MB |
| Output layer | Scores all 128,256 possible next tokens. Not ternary: 16 bits per weight | 657 MB |
| KV cache | The model's memory of earlier tokens. Grows with every token; this is the size at token 512 | 39 MB |
| **Total** | | **1.217 GB** |

## Our ceiling

**249.5 GB/s ÷ 1.217 GB = 205 tokens/s**, or about 4.9 ms per token.

The ceiling drops in longer conversations because the KV cache grows: about 187 tokens/s at token 2048.

## The surprise

The output layer is **more than half** of everything we read. Ternary weights are 8× smaller than normal 16-bit weights, but because the output layer stays 16-bit, the whole model only reads **4× less** per token (4.86 GB → 1.22 GB).

Even packing weights more tightly (5 per byte) only raises the ceiling from 205 to 224 tokens/s.

## Rules for reporting

- Measure at token 512, using the measured bandwidth (249.5 GB/s).
- Count the weights in whatever format that version of the engine actually stores them.
- Always report raw tokens/s alongside the percentage.
- Always state the GPU, driver and CUDA version.

## Before every benchmark

Charger plugged in, Windows set to Best performance, Armoury Crate in performance mode, GPU-using apps (browsers, Steam, Spotify) closed, and a few warm-up runs first.

Hardware-accelerated GPU scheduling: **on**. Never change it.

_Measured October 19, 2026._
