# PTLF16 workflow, formats and implemented features

What the `PTLF16` workflow stores, how the number formats are laid out, and which kernels and model features are implemented.

## Keep one file for training and serving

The standard process keeps `FP32` training checkpoints, an `F16` / `BF16` export, and one post-training quantized file per serving width (`Q8_0`, `Q6_K`, `Q4_K_M`, optionally with `imatrix` calibration). The PTLF workflow keeps one file, `model-PTLF16.gguf`:

1. Convert. Encode an `F16` / `BF16` GGUF to `model-PTLF16.gguf` with [scripts/f16_to_ptlf16.py](../../scripts/f16_to_ptlf16.py). One deterministic pass, no calibration data.
2. Train. Run full-parameter integer training with `ptlf-train` on `model-PTLF16.gguf` (Intel AMX-INT8 or NVIDIA CUDA INT8) and export a `PTLF16` GGUF checkpoint. There are no `FP32` master weights and no loss scaling.
3. Serve. Load the same file at `p16` (16-bit) or at any of `m7` (8-bit) down to `m2` (3-bit). Low-bit formats are packed from the `PTLF16` weights at load time.

Training state is 4.125 bytes per parameter for 2D projections (2 for the `PTLF16` weight, `1 + 2/32` for each of the two `m7` AdamW moments), plus one reused gradient buffer. See [Comparison with the Standard Process](benchmarks.md#comparison-with-the-standard-process-computed) for the standard figures and for cost per token.

## Number formats

In a Logarithmic Number System (LNS), multiplication and division are integer addition and subtraction of log codes, and `sqrt` / `rsqrt` are single-bit shifts. `PTLF16` uses the Tribonacci constant `T = 1.839286755...` (the real root of `T^3 = T^2 + T + 1`) as its base:

- Bit layout (`PTLF16` / `p16`): 16-bit unsigned integer (1 sign bit + 15 magnitude bits). Magnitude `r = 0` is exact zero; any non-zero code represents `(-1)^s * T^((r - 16384) / 256)`.
- Rotated low-bit formats (`m7` down to `m2`): 32-element blocks rotated by a sign-masked Walsh-Hadamard transform and quantized to 2..7 magnitude bits + 1 sign bit with one `PTLF16` block scale, for AVX512-VNNI, AMX-INT8, CUDA `__dp4a`, and INT8 Tensor Cores.

| Format | Relative step | Max rel. rounding error | Positive range |
| :--- | ---: | ---: | ---: |
| `BF16` (7-bit mantissa) | `0.781%` (`2^-7`) | `0.391%` | `[1.18e-38, 3.39e+38]` |
| `PTLF16` (256 codes per `T`) | `0.238%` (`T^(1/256) - 1`) | `0.119%` | `[1.16e-17, 8.64e+16]` |
| `FP16` (10-bit mantissa) | `0.098%` (`2^-10`) | `0.049%` | `[6.10e-5, 6.55e+4]` |

All `PTLF16` operations saturate; no code represents NaN or infinity.

## Implemented features

- Inference: a `PTLF16` GGUF is a complete inference format. It loads through `libllama` ([src/ptlf_load.cpp](../../src/ptlf_load.cpp)) and runs at `p16` or any of `m7` to `m2` from the same file, with activations, norms, attention, and the residual stream in `PTLF16` at every width.
- Integer execution: zero `float`, zero `double`, and zero `int64_t` in `ggml/src/ptlf/ptlf_extracted.h`, `ptlf_extracted_simd.h`, `ptlf_lemmas.h`, `ptlf_simd.h`, `ptlf_loader.h`, `ptlf_train.h`, and `ptlf_cuda.cuh` (checked at generation time by `emit_ocaml_c.sh`). PTLF16 -> `m`-format packing is 100% pure integer; `double` is used only at the external GGUF/host API boundary (`ptlf-convert` and scalar hyperparameter loading in `src/ptlf_load.cpp`).
- Formal verification in Rocq: 33 modules, zero `Admitted` lemmas in [docs/ptlf-spec/](../ptlf-spec/), including proved x86 AMX/VNNI ISA kernels ([ptlf_isa_amx.v](../ptlf-spec/ptlf_isa_amx.v)), ARMv8.6-A `i8mm`/`dotprod` NEON kernels ([ptlf_isa_neon_adv.v](../ptlf-spec/ptlf_isa_neon_adv.v)), and formal Radix KV -> Laurel/AltUp equivalence + AltUp session checkpoint specs ([ptlf_radix_kv_altup.v](../ptlf-spec/ptlf_radix_kv_altup.v)).
- CPU kernels: load-time pre-packed AMX-INT8 panels (`16x16` single-config `tdpbusd` + ZMM epilogue across `gemm_op`, fused Gate/Up, and fused QKV), 16-row ZMM `vpdpbusd` GEMV (`ptlf_isa_amx_gemv_16x1`) for zero-unpack `tg`, 512-bit ZMM `b8_dpbusd_pair`, pre-unpacked `m9` (`raw_i16`), zero-unpack Radix KV decode (`qi16` + `isa_wsum_v_i16_mac_b32`), and ARMv8.6-A `smmla`/`sdot` NEON kernels.
- CUDA kernels ([ggml/src/ptlf/ptlf_cuda.cuh](../../ggml/src/ptlf/ptlf_cuda.cuh)): signed `__dp4a` GEMV/GEMM, 16x16x32 INT8 Tensor Core WMMA GEMM, warp-parallel RMSNorm/Softmax, tiled online-softmax attention, and GPU `m7` AdamW, selected at runtime with `PTLF_CUDA=1`.
- RoPE: 32-bit Binary Angular Measurement (BAM) partial RoPE (`NEOX`, `MROPE`, `IMROPE`) with zero float and zero 64-bit arithmetic.
- Hadamard sign mask `0x87777888U`: 16 set bits, `WH[0] = 0`, spectrum of 16 zeros and 16 coefficients of magnitude 8.
- `m3`: direct `int8` storage in AMX panel layout with cross-block Top-4 `m7` residual correction.
- Tensor-presence dispatch: zero `LLM_ARCH_*` branches in [src/ptlf_load.cpp](../../src/ptlf_load.cpp) and `ptlf_graph.h`. Covers dense GQA, QK-norm, Q-gate, attention sinks, sparse MoE, Gated DeltaNet, AltUp / Laurel / PLE / Dual-FFN, GeGLU, logit softcapping, and an integer radix KV cache.
- Training (`ptlf-train`): float-free and `int64_t`-free training in [tools/ptlf-train/ptlf-train.cpp](../../tools/ptlf-train/ptlf-train.cpp) with AMX-INT8 forward/backward (`dX` / `dW`), Hadamard-basis `m7`-state AdamW and SGD, held-out evaluation, a stopping target, and MLPerf-style `:::MLLOG` output.
