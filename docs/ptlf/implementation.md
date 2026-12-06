# PTLF16 workflow, formats and implemented features

What the `PTLF16` workflow stores, how each number format is laid out, and which kernels and model features are implemented.

To run the tools, read [how to convert, run and train PTLF16 models](usage.md).

## Keep one file for training and serving

A standard process keeps several files for one model. It keeps `FP32` training checkpoints, an `F16` or `BF16` export, and one quantized file for each serving size.

The `PTLF16` workflow keeps one file, `model-PTLF16.gguf`. You use it in 3 steps:

1. Convert. `ptlf-convert` encodes a GGUF file to `PTLF16` in one pass. It needs no calibration data.
2. Train. `ptlf-train` updates every weight in the file and writes a file in the same format. It keeps no `FP32` copy of the weights.
3. Serve. You load the same file at 16 bits, or at a smaller size that the loader packs when it loads the file.

With AdamW, training holds 4.125 bytes of state for each weight in a 2-dimensional tensor:

- 2 bytes for the `PTLF16` weight
- 1.0625 bytes for the first AdamW moment, stored in `m7`
- 1.0625 bytes for the second AdamW moment, stored in `m7`

With the rung update, training holds the 2 bytes for the weight and no moments.

The trainer also holds one gradient buffer, which it reuses for every tensor.

## Number formats

### PTLF16 stores a sign and a logarithm

A `PTLF16` code is a 16-bit unsigned integer. Bit 15 is the sign. The other 15 bits are the magnitude field `r`.

If `r` is 0, the value is exactly zero. For any other `r`, the value is `(-1)^s * T^((r - 16384) / 256)`.

`T` is the tribonacci constant, about 1.839286755. It is the real solution of `T^3 = T^2 + T + 1`.

In this format, the code multiplies 2 values by adding their codes and divides by subtracting them. It takes a square root by halving the exponent. All operations saturate, which means a result that is too large becomes the largest code. No code represents infinity or "not a number".

This table compares `PTLF16` with 2 floating-point formats of the same size.

| Format | Relative step | Largest relative rounding error | Positive range |
| :--- | ---: | ---: | ---: |
| `BF16` (7-bit mantissa) | `0.781%` (`2^-7`) | `0.391%` | `[1.18e-38, 3.39e+38]` |
| `PTLF16` (256 codes for each power of `T`) | `0.238%` (`T^(1/256) - 1`) | `0.119%` | `[1.16e-17, 8.64e+16]` |
| `FP16` (10-bit mantissa) | `0.098%` (`2^-10`) | `0.049%` | `[6.10e-5, 6.55e+4]` |

### The packed formats store small integers in blocks of 32

The loader builds the packed formats from the `PTLF16` weights. For each block of 32 weights, it:

1. flips the signs of 16 of the values, using a fixed mask
2. applies a Walsh-Hadamard transform to the block
3. rounds each result to a signed integer
4. stores the integers with a `PTLF16` scale for the block and a `PTLF16` scale for the row

The number in a format name is the count of magnitude bits. Each value also has a sign.

| Format | Value range | Storage for one block of 32 weights |
| :--- | :--- | :--- |
| `m9` | -511 to 511 | 11 words of 32 bits (44 bytes) |
| `m7` | -127 to 127 | 8 words of 32 bits (32 bytes) |
| `m5` | -31 to 31 | 7 words of 32 bits (28 bytes) |
| `m3` | -7 to 7 | 4 words of 32 bits (16 bytes) |
| `m2` | -3 to 3 | 3 bit planes of 32 bits (12 bytes) |

In these layouts, `m9`, `m7`, `m5` and `m3` pack several values into each 32-bit word as digits of one number. `m2` stores a sign plane and 2 magnitude planes.

The table gives the layouts that the specification defines. In memory, the loader stores 2 formats in a different way:

- `m9` as one 16-bit integer for each value, which is 64 bytes for a block
- `m7` as one 8-bit integer for each value, which is 32 bytes for a block

For these 2 formats, the loader does not build the 32-bit words. For `m7`, this applies when the loader does not build AMX panels.

The sign mask is `0x87777888`. It has 16 bits set. With this mask, a block of 32 equal values gives a first transform output of 0.

`m3` and `m5` also store a correction for each row. `m3` keeps 4 correction terms and `m5` keeps 2. The correction terms are stored in `m7`.

The definitions are in [ptlf_pure_log.v](../ptlf-spec/ptlf_pure_log.v) and [ptlf_loader.v](../ptlf-spec/ptlf_loader.v).

For what the proofs establish about the format, read [properties of the PTLF16 number system](number-system.md).

## Implemented features

### Inference

A `PTLF16` file is a complete format for running a model. The loader is [ptlf_load.cpp](../../src/ptlf_load.cpp). It is part of `libllama`, so the standard tools load the file.

One file runs at `p16` or at any packed format. Activations, norms, attention and the residual stream use integer arithmetic at every size.

### Integer arithmetic

The generation script checks 7 generated headers for the types `float`, `double`, `int64_t` and `uint64_t`. It stops with an error if it finds one. The headers are:

- `ptlf_extracted.h`
- `ptlf_extracted_simd.h`
- `ptlf_lemmas.h`
- `ptlf_lemmas_tv.h`
- `ptlf_simd.h`
- `ptlf_loader.h`
- `ptlf_train.h`

Floating-point values appear in 3 places only:

- `ptlf-convert`, which reads floating-point model files
- the loader, when it reads settings from the model file and builds the position tables
- one marked section of `ptlf_graph.h`, which converts results for the rest of `llama.cpp`

### Proofs in Rocq

The specification in [docs/ptlf-spec](../ptlf-spec/) contains no `Admitted` lemmas. An `Admitted` lemma is one that Rocq accepts without a proof.

The proofs cover these areas:

| Area | Specification file |
| :--- | :--- |
| The number format and its arithmetic | [ptlf16.v](../ptlf-spec/ptlf16.v) |
| Vector instructions and block kernels | [ptlf_simd_isa.v](../ptlf-spec/ptlf_simd_isa.v) |
| x86 AMX and VNNI kernels | [ptlf_isa_amx.v](../ptlf-spec/ptlf_isa_amx.v) |
| ARM NEON kernels | [ptlf_isa_neon_adv.v](../ptlf-spec/ptlf_isa_neon_adv.v) |
| Packed multiply kernels with guard bits | [ptlf_swar_guard.v](../ptlf-spec/ptlf_swar_guard.v) |
| The `m2` bit-plane kernel | [ptlf_isa_m2_bitnet.v](../ptlf-spec/ptlf_isa_m2_bitnet.v) |
| The key-value cache and its link to AltUp | [ptlf_radix_kv_altup.v](../ptlf-spec/ptlf_radix_kv_altup.v) |
| Combined feed-forward and residual operations | [ptlf_graph_ffn.v](../ptlf-spec/ptlf_graph_ffn.v) |
| The cost model for inference | [ptlf_infer_cost.v](../ptlf-spec/ptlf_infer_cost.v) |
| The cost model for training | [ptlf_train_cost.v](../ptlf-spec/ptlf_train_cost.v) |
| The rung update and training that continues from a saved file | [ptlf_stateless_train.v](../ptlf-spec/ptlf_stateless_train.v) |
| The tables that addition uses | [ptlf_log_lut.v](../ptlf-spec/ptlf_log_lut.v) |

### Cost models

The specification has a cost model for inference and one for training. Each model gives every operation 2 counts:

- the number of instructions
- the number of bytes read and written

The models do not measure time. The counts are constants in the specification, not measurements from a processor.

The specification also defines rules that replace 2 or 3 operations with one combined operation. The theorems about these rules compare counts in the model. They include:

| Theorem | What it states |
| :--- | :--- |
| `qwen05b_simplify_pp128_strict_reduction` | For `Qwen2.5-0.5B` at `m7` on AVX2 with 128 prompt tokens, the combined plan has lower counts than the plan before |
| `qwen05b_simplify_tg1_strict_reduction` | The same, for generating 1 token with 128 tokens in the cache |
| `qwen05b_train_t45_strict_all_isas` | For one training step of `Qwen2.5-0.5B` with 128 tokens and AdamW, the combined plan has lower counts on 6 instruction sets |
| `train_m7_gemm_le_m9` | A blocked `m7` matrix product has no more instructions and fewer bytes than a blocked `m9` one |

The first 3 theorems are about one model configuration. The specification has no theorem that states the result for every model.

The code uses the model to make decisions when it runs. The functions that choose block sizes and choose whether to combine operations are translated from the specification to C.

### Combined operations in the inference graph

The graph builder replaces some groups of operations with one operation. Each combined operation needs one pass over the data and no buffer between the steps.

| Rule | What it combines | When the code uses it |
| :--- | :--- | :--- |
| Rule 2 | The gate and up matrix products, the SwiGLU or GeGLU activation, and the `m7` pack | 8 tokens or more, no AMX panels, no CUDA, and a feed-forward width that is a multiple of 32 |
| Rule 3 | A matrix product and the residual add that follows it | 8 tokens or more, no AMX panels, a layer with no post-norm, Laurel, AltUp or bias, and no 16-bit copy of the residual stream |
| Rule G4 | The RMS scale and the matrix product that follows it | 1 to 4 tokens, no Laurel and no CUDA |
| Rule G5 | The position embeddings for the query and the key | The combined query, key and value product is in use, and the layer has no query norm, key norm, query gate or shared cache |

Rule 3 applies to the attention output and to the feed-forward down projection. The down projection also needs a model with no per-layer embeddings.

The theorem `ffn_glu_pack_fused_eq` states that the Rule 2 operation gives the same result as the separate steps. The theorem `gemm_res_add_fused_has_dim` states that the Rule 3 result has the expected dimension.

The graph builder also schedules work in 2 ways:

- attention shares head and token pairs between threads in turn (Rule G1)
- matrix products work through the weights and tokens in blocks

Under Rule G1, thread `i` of `n` takes pairs `i`, `i + n`, `i + 2n` and so on.

The theorem `ptlf_attn_strided_covers_all` states that every pair belongs to a thread.

The block sizes for inference come from `ptlf_infer_block_m` and `ptlf_infer_block_n`:

| Instruction set | Tokens in a block | Rows in a block, `m7` or smaller | Rows in a block, `m9` |
| :--- | ---: | ---: | ---: |
| AMX, AVX-512, VNNI | 128 | 64 | 32 |
| AVX2, NEON | 128 | 32 | 16 |
| None of these | 64 | 16 | 16 |

### CPU kernels

The code checks for AMX and VNNI when it runs. The compiler settings choose between the AVX-512, AVX2 and NEON kernels when you build.

On x86 processors:

- AMX: the loader packs weights into 16 by 16 panels when it loads the file, and the kernel multiplies whole panels
- AVX-512 with VNNI: a kernel multiplies 16 rows by one token, for generating one token at a time
- any x86 processor: a fallback kernel packs 2 values into one 32-bit multiply, with guard bits between them

On ARM processors:

- NEON with `i8mm`: a kernel multiplies 4 rows by 2 tokens
- NEON with `dotprod`: a kernel uses the signed dot product instruction

For `m9` and `m7` weights, the kernels read the unpacked integers that the loader stores. They do not unpack on every call.

For `m2` weights, a bit-plane kernel adds and subtracts without multiplying. The code uses it when `PTLF_BPW` is 2 and there are fewer than 16 tokens.

### CUDA kernels

To use an NVIDIA graphics card, build with `-DGGML_CUDA=ON` and set `PTLF_CUDA=1`. The kernels are in [ptlf_cuda.cuh](../../ggml/src/ptlf/ptlf_cuda.cuh).

The code uses the graphics card for 3 things:

- matrix products in training, with the signed 8-bit dot product instruction `__dp4a` or with 8-bit Tensor Cores
- the `m7` AdamW update in training, for tensors with 4,096 values or more
- attention when you run a model at `PTLF_BPW=0`, for heads of 256 dimensions or fewer

If a kernel cannot run, the code falls back to the CPU.

The Tensor Core kernel needs a card with compute capability 7.5 or later.

When you run a model at a packed format, the matrix products run on the CPU.

### Model features

The loader chooses most operations from the tensors that a model file contains. It checks the architecture name in 2 cases: Gemma models and Qwen3 mixture-of-experts models.

The implemented features are:

- grouped-query attention
- QK-norm, Q-gate and attention sinks
- sparse mixture-of-experts layers
- Gated DeltaNet recurrent layers
- AltUp, Laurel, per-layer embeddings and dual feed-forward layers
- GeGLU activation and logit soft-capping
- a key-value cache that shares common prompt prefixes
- partial rotary position embeddings in the `NEOX`, `MROPE` and `IMROPE` layouts

The position embeddings store angles as 32-bit integers, where 2^32 is one full turn.

Measurements cover one model. Read the [limits of these measurements](benchmarks.md#limits-of-these-measurements).

### Training

[ptlf-train](../../tools/ptlf-train/ptlf-train.cpp) trains every weight in a model. It includes:

- forward and backward passes with the CPU kernels or the CUDA kernels
- matrix products on signed 8-bit values, worked through in blocks
- AdamW, and SGD with momentum, with optimizer state stored in `m7`
- a rung update that keeps no optimizer state
- attention limited to a window of tokens
- evaluation on held-out text
- a loss target that stops training
- `:::MLLOG` log lines in the MLPerf style

The trainer keeps every weight as a 16-bit `PTLF16` code. For each matrix product, it converts both inputs to signed 8-bit values in temporary buffers. It does this when each matrix has 4 rows or more and the shared dimension is 32 or more. Smaller products use 16-bit values.

The trainer works through each matrix product in blocks of 64 by 64. With no vector instructions, the blocks are 32 by 32. The block sizes are `ptlf_train_block_m` and `ptlf_train_block_n` in [ptlf_train_cost.v](../ptlf-spec/ptlf_train_cost.v). The rule for 8-bit values is `ptlf_train_gemm_bpw` in the same file.

With `--window`, attention in training reads a limited number of earlier tokens. The theorem `ptlf_train_sw_bounds` states that each token reads at least 1 key and at most the window size.

The trainer works on weights in the transformed basis. It does not apply the inverse transform to weights or gradients during training. It applies it once when it saves the file.

For the steps to train a model, read [how to train a PTLF16 model](training.md).
