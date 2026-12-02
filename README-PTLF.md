# logllama (PTLF for llama.cpp)

**Pure Tribonacci Logarithmic Float (PTLF)** inference and training built on top of `llama.cpp` / `ggml`, with formally verified Coq/Rocq specifications that emit the C/C++ kernels directly.

## What is PTLF?

PTLF is a **pure-integer logarithmic number system** designed to run LLM inference and training without floating-point arithmetic inside the model (only encoding inputs and decoding final output logits/losses at the boundary).

Instead of binary IEEE-754 floating point (`2^e`), PTLF uses the **Tribonacci constant** `T ≈ 1.8392867552141612` (the real root of `T^3 = T^2 + T + 1`) as its base:

- **Native `PTLF16` (`p`-format)**: 16-bit signed logarithmic code (`1` sign bit + `15` magnitude bits, `PTLF_RUNGS16 = 256` sub-steps per tribonacci rung, `PTLF_BIAS16 = 16384`).
- **Quantized `m`-formats (`m7` .. `m2`)**: 32-element Walsh-Hadamard rotated blocks compressed down to 3-8 bits per weight (`B = 2..7` magnitude bits + `1` sign bit), with bit-packed storage (`uint8_t` for `B = 4..7`, 4-bit nibbles for `B = 2..3`).

## How It Works

### 1. Log-Domain Arithmetic (`ptlf16.v` -> `ptlf_lemmas.h`)
In `PTLF16`, a nonzero code `r` represents `T^((r - BIAS16) / 256)`:
- **Multiply / Divide / Square / Sqrt / Rsqrt / Ln**: operate directly on integer codes (`p16_mul`, `p16_div`, `p16_sqrt`, `p16_rsqrt`, `p16_ln`).
- **Row-Level Linear Accumulation (`ptlf_simd.h`)**: GEMM/GEMV accumulates products in a normalized `int32_t` fixed-point accumulator (`ptlf_acc_t { int32_t sum; int32_t q; }`) across the entire row and encodes back to `PTLF16` (`p16_encode_mant`) only once per row, with 4-token register-blocked tiling (`ptlf_p16_gemm`).

### 2. Rotated `m`-Formats (`ptlf_mformats.v`, `ptlf_quant.v` -> `ptlf_graph.h`)
When `PTLF_BPW` is set (`2..7`), weights and activations are quantized in the Walsh-Hadamard rotated domain:
- **Tribonacci Hadamard (`p16_pad_rot32`)**: 32-element FWHT normalized by integer tribonacci rung shifts (`had_trib_exp_c`) with exact Parseval compensation (`had_trib_corr_c`) so rotated-domain dot products match weight-domain dot products without an inverse Hadamard.
- **Narrow 8-Rung Subdivision**: sub-levels use `stride(B) = 16 * 2^(7 - B)` (`16` code steps per level at `B = 7`, covering an 8-rung tribonacci window of `2048` code steps), plus a per-row residual mean correction (`corr_rot`).
- **Bit-Packed Blocks**: `ptlf_m32_block_t` packs 32 elements into 32 bytes (`B = 4..7` and `m7` activations); `ptlf_m32_block4_t` packs 32 elements into 16 bytes of 4-bit nibbles (`B = 2..3` weights).

### 3. Pure-PTLF16 Training (`ptlf_train.v`, `ptlf_ctrain.v` -> `ptlf_train.h`)
Full-parameter training runs end-to-end in `PTLF16` primitives:
- Forward pass with saved per-layer activations and pure-PTLF16 RoPE (`p16_sincos`).
- Full-vocabulary cross-entropy loss and logit gradients in `PTLF16` (`ptlf_p16_cross_entropy_grad`).
- Fused layer-by-layer backward pass + immediate parameter update (`ptlf_p16_adamw_step` or `ptlf_p16_sgd_step`) sharing a single reusable `grad_scratch` buffer (avoiding a full-model gradient copy).
- Formal Shannon energy-loss and KLD bounds (`ptlf_shannon.v`).

### 4. Coq/Rocq Specification -> C/C++ Codegen
All PTLF math, SIMD kernels, `ggml_cgraph` builders, and training kernels live in [docs/ptlf-spec/](docs/ptlf-spec/) and are emitted to [ggml/src/ptlf/](ggml/src/ptlf/):

```sh
sh docs/ptlf-spec/emit_lemmas.sh
```

This compiles the Rocq proofs and regenerates:
- `ggml/src/ptlf/ptlf_lemmas.h` & `ptlf_lemmas_tv.h`
- `ggml/src/ptlf/ptlf_simd.h`
- `ggml/src/ptlf/ptlf_graph.h`
- `ggml/src/ptlf/ptlf_train.h`

## How to Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-perplexity llama-cli ptlf-train -j
```

## How to Run

### Native `PTLF16` (`p`-format) Perplexity / Inference
Leave `PTLF_BPW` unset (or `0`) to run directly on a `PTLF16` GGUF model:

```sh
./build/bin/llama-perplexity \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/wiki.test.raw \
  --chunks 1 -c 128 -t 12
```

### Rotated `m`-Format (`m7` .. `m2`) Perplexity / Inference
Set `PTLF_BPW` to `7` (`m7`), `6` (`m6`), ..., `2` (`m2`) to pack weights into rotated `m`-format blocks at load time:

```sh
PTLF_BPW=7 ./build/bin/llama-perplexity \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/wiki.test.raw \
  --chunks 1 -c 128 -t 12

# 4-bit nibble-packed m3
PTLF_BPW=3 ./build/bin/llama-perplexity \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/wiki.test.raw \
  --chunks 1 -c 128 -t 12
```

### Pure-PTLF16 Full-Parameter Training (`ptlf-train`)
Train directly on a `PTLF16` GGUF model with pure-PTLF16 AdamW or SGD:

```sh
./build/bin/ptlf-train \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/train.txt \
  --steps 10 --seq 16 --lr 1e-4 --opt adamw -t 12
```

Useful flags:
- `--opt adamw|sgd`: select pure-PTLF16 AdamW (default) or SGD with momentum
- `--lr <float>`, `--wd <float>`: learning rate and weight decay (encoded to `PTLF16` at startup)
- `--steps <N>`, `--seq <N>`: number of steps and sequence length per step
- `--repeat`: repeat the same sequence window across steps (useful for verifying convergence)
- `-t <N>`: OpenMP thread count

## Licenses

- PTLF specifications, kernels, and `ptlf-train` are licensed under **PolyForm Noncommercial 1.0.0** (see [LICENSE-PTLF](LICENSE-PTLF), [docs/ptlf-spec/LICENSE](docs/ptlf-spec/LICENSE), [ggml/src/ptlf/LICENSE](ggml/src/ptlf/LICENSE), and [tools/ptlf-train/LICENSE](tools/ptlf-train/LICENSE)).
- Upstream `llama.cpp` / `ggml` components remain under the **MIT License** (see [LICENSE](LICENSE)).
