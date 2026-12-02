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

## Benchmarks

Measured on AWS EC2 `r7i.4xlarge` (8 physical Intel Xeon Sapphire Rapids cores / 16 vCPUs, AVX-512BW + AVX512-VNNI + AMX-INT8, 128 GB RAM) on WikiText-2 (`wiki.test.raw`, `--chunks 1 -c 128`). **Bold KLD values** highlight degraded (worse) KLD relative to each model's best PTLF reference.

### Inference Accuracy and Latency

| Model | Format | PPL | KLD vs F16 | Top-1 (%) | Time/pass (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen3-8B** | F16 baseline | 5.0010 | - | - | 2.63 |
| | PTLF `p16` (ref) | 5.0566 | 0.00541 | 95.24 | 204.70 |
| | PTLF `m7` (VNNI) | 5.0744 | 0.01817 | 90.48 | 27.88 |
| | PTLF `m5` (VNNI) | 4.8099 | **0.03435** | 92.06 | 27.96 |
| | PTLF `m7` (AMX, `-t 8`) | 6.0001 | **0.20186** | 92.06 | 9.01 |
| | PTLF `m3` (pre-Top4) | 8.7855 | **0.57614** | 80.95 | 61.24 |
| **Qwen3-14B** | F16 baseline | 4.8569 | - | - | 5.22 |
| | PTLF `p16` (`vpmaddwd`, ref) | 4.6900 | 0.01640 | 95.24 | 28.71 |
| | PTLF `m7` (VNNI) | 4.7086 | 0.01361 | 96.83 | 49.25 |
| | PTLF `p16` (AVX-512) | 4.9641 | **0.12743** | 95.24 | 29.80 |
| | PTLF `m7` (AMX, `-t 8`) | 5.0084 | **0.12200** | 96.83 | 15.38 |
| | PTLF `m5` (AMX, `-t 8`) | 4.9060 | **0.13539** | 95.24 | 15.47 |
| | PTLF `m3` (AMX + Top-4) | 8.1287 | **0.60430** | 71.43 | 16.93 |
| **Llama-3.1-8B-Instruct** | F16 baseline | 5.7266 | - | - | 2.68 |
| | PTLF `p16` (`vpmaddwd`) | 6.9258 | **0.14231** | 92.06 | 16.36 |
| | PTLF `m7` (scalar AMX) | 6.8309 | 0.13373 | 95.24 | 20.09 |
| | PTLF `m7` (AMX, `-t 8`) | 6.8556 | **0.13770** | 93.65 | 8.63 |
| | PTLF `m5` (AMX, `-t 8`) | 7.0132 | **0.16987** | 88.89 | 13.08 |
| | PTLF `m3` (pre-Top4) | 12.9473 | **0.82310** | 71.43 | 62.58 |
| **Qwen3.8-27B (DeltaNet)** | F16 baseline | 4.5416 | - | - | 10.16 |
| | PTLF `p16` (BAM RoPE) | 9.7382 | 0.68100 | 74.60 | 57.01 |
| | PTLF `m7` (AMX, `-t 8`, BAM RoPE) | 10.0602 | **0.69316** | 73.02 | 33.28 |
| | PTLF `m5` (AMX, `-t 8`, pre-BAM) | 15.9454 | **1.16891** | 58.73 | 33.23 |
| | PTLF `m3` (AMX + Top-4, pre-BAM) | 24.8986 | **1.68777** | 49.21 | 35.49 |
| **gpt-oss-20b (MoE)** | F16 baseline | 213.55 | - | - | 1.84 |
| | PTLF `p16` (sinks + bias + `16592`) | 122.18 | 0.20272 | 60.32 | 71.55 |
| | PTLF `m7` (AMX, `-t 8`, pre-sinks) | 1822.99 | **3.16363** | 11.11 | 11.23 |
| | PTLF `m5` (AMX, `-t 8`, pre-sinks) | 1592.11 | **3.36953** | 7.94 | 11.21 |
| | PTLF `m3` (AMX + Top-4, pre-sinks) | 8685.23 | **3.74206** | 3.18 | 9.86 |
| **Gemma-4-26B-A4B-it** | BF16 baseline | - | - | - | 2.24 |
| | PTLF `m7` / `m5` (AMX) | - | - | - | 3.97 |

Highlights:
- **Vectorized AMX epilogue + `-t 8` physical-core threading**: cuts 8B `m7` latency from `27.88s` (VNNI) down to `8.63-9.01s/pass` (`3.1x` faster than VNNI, `1.8-1.9x` faster than native `p16`), and 14.8B `m7`/`m5` from `49.25s` to `15.38-15.47s` (`3.2x` speedup).
- **Zero-unpacking AMX `m3`**: cuts 14.8B `m3` from `131.98s` to `16.93s/pass` (`7.80x` speedup).
- **Sparse MoE (`Gemma-4-26B-A4B-it`)**: `m7`/`m5` reach `3.97s/pass` (`1.77x` of BF16 `2.24s`).

### Pure-Integer Training (`ptlf-train`, Hadamard `m7`-state AdamW)

3-step convergence (`--repeat --seq 4 --lr 1e-4`, zero floating-point arithmetic inside forward, backward, or optimizer):

| Model | Step 1 Loss | Step 2 Loss | Step 3 Loss |
| :--- | ---: | ---: | ---: |
| Qwen3-8B (with QK-norm) | 662.53 | 114.36 | 11.64 |
| Llama-3.1-8B-Instruct | 758.81 | 8.22 | 20.70 |
| Qwen3-14B (14.8B, with QK-norm) | 883.68 | 5.32 | 46.84 |

(Losses above were recorded prior to the `p16_ln` 256x scaling fix in `ptlf_exp_consts.v`; divide by 256 for nats.)

## Scope: Verified AI Execution vs. Explainable AI (XAI)

`logllama` provides **formally verified, deterministic AI execution**, not **Explainable AI (XAI)** in the model-interpretability sense:

- **Not XAI (model interpretability):** Running standard billion-parameter neural networks (`Llama-3.1`, `Qwen3`, `Gemma-4`, `GPT-OSS`) in `PTLF16` log-integer arithmetic does not explain *why* learned weights prefer a given token, which training examples drove a prediction, or what human concepts internal activations encode (unlike SHAP/LIME, mechanistic interpretability, or inherently interpretable models).
- **Verified and deterministic execution:** Every arithmetic primitive, rounding/saturation rule, overflow bound, and SIMD instruction order is machine-checked in Rocq (Coq) with zero `Admitted` proofs and pure integer math (no IEEE-754 floats inside the model graph). This guarantees bit-exact cross-CPU reproducibility and mathematical soundness of the computation itself.
- **Complement to XAI:** Because `PTLF16` turns multiplicative interactions into additive integer log-rungs (`r_a + r_b`) with formal fixed-point error bounds, it provides an auditable execution substrate on top of which attribution or interpretability methods can be built, while remaining distinct from interpretability itself.

## Licenses

- PTLF specifications, kernels, and `ptlf-train` are licensed under **PolyForm Noncommercial 1.0.0** (see [LICENSE-PTLF](LICENSE-PTLF), [docs/ptlf-spec/LICENSE](docs/ptlf-spec/LICENSE), [ggml/src/ptlf/LICENSE](ggml/src/ptlf/LICENSE), and [tools/ptlf-train/LICENSE](tools/ptlf-train/LICENSE)).
- Upstream `llama.cpp` / `ggml` components remain under the **MIT License** (see [LICENSE](LICENSE)).
