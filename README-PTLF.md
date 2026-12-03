# LogLLaMA (PTLF for `llama.cpp`)

**LogLLaMA** slashes LLM **training memory by ~3x** and **eliminates IEEE-754 floating-point compute** inside the model graph by replacing `FP16`/`BF16`/`FP32` with **PTLF16** (**Pure Tribonacci Logarithmic Float**) and Walsh-Hadamard rotated low-bit integer formats (`m7`, `m5`, `m3`) on top of `llama.cpp` / `ggml`.

> [!IMPORTANT]
> Every arithmetic primitive, overflow bound, SIMD/CUDA instruction ordering, architectural operator, and training kernel is machine-checked in **Rocq (Coq)** across **34 specification modules with zero `Admitted` lemmas**. All five generated headers (`ptlf_lemmas.h`, `ptlf_simd.h`, `ptlf_graph.h`, `ptlf_train.h`, `ptlf_cuda.cuh`) are emitted deterministically from a typed pure-integer Rocq C-AST (`docs/ptlf-spec/ptlf_cast.v`).

## How PTLF Slashes Training Memory and Compute

Standard mixed-precision LLM training (`FP16`/`BF16` + `FP32` AdamW) is bottlenecked by two structural costs: (1) keeping `FP32` master weights, `FP32` gradients, and `FP32` optimizer moments (`m`, `v`) to avoid `FP16` overflow (`65,504`) and `BF16` precision stagnation (`0.781%` step), and (2) IEEE-754 floating-point multiply-accumulate units.

PTLF eliminates both:

- **~3x lower full-parameter training memory (`50.3 GB` vs. `~144 GB` for 8B AdamW)**:
  - **Zero `FP32` master weights and zero loss scaling**: `PTLF16` spans `[1.14e-17, 8.75e+16]` with a uniform `0.238%` step (`3.28x` finer than `BF16`), so weights train directly in 16-bit `PTLF16` (`16 GB` for 8B) without a `32 GB` `FP32` shadow copy or `GradScaler`.
  - **4x smaller optimizer states (`m7` AdamW)**: First and second moments (`m`, `v`) are stored in 1-byte/param `m7`-compressed blocks (`~16 GB` total instead of `64 GB` in `FP32`).
  - **32x smaller gradient buffer**: Fused layer-by-layer backward + immediate parameter update reuses a single `~1 GB` `grad_scratch` buffer instead of materializing a `32 GB` full-model gradient tensor.
  - **Fits 8B full-parameter AdamW in `50.3 GB` measured RSS** (standard `FP16`/`BF16` + `FP32` AdamW requires `~144 GB` and OOMs on a `128 GB` host).
- **Pure-integer compute on INT8 matrix engines (AMX-INT8 and CUDA Tensor Cores)**:
  - **Zero floating-point hardware required inside the model**: Multiplication and division become integer add/sub of 15-bit log codes; `sqrt`/`rsqrt` become 1-bit shifts; `mant_poly3` and 4-bit `inv_q` replace LUT gathers with register-only integer arithmetic.
  - **8.4x–9.2x faster CPU training via AMX-INT8**: Full-parameter `Llama-3.1-8B` (`seq=64`) training drops from `~930s/step` to **`110.8s/step`** (`101.1s` step 1) with monotonic held-out C4 convergence (`2.5184 -> 2.4621` nats in 3 steps, within 1 ULP of exact `p16`).
  - **CUDA INT8 Tensor Cores + GPU `m7` AdamW (`ptlf_cuda.cuh`)**: On a single NVIDIA Tesla T4 (`sm_75`), verified pure-integer WMMA INT8 Tensor Core GEMM reaches **`1.17 TOPS/s`** (`3.678 ms` for `4096x4096x128`, `2.62x` faster than DP4A and `2.0x` faster than Sapphire Rapids AMX), DP4A GEMV reaches **`430.0 GOPS/s`** (`0.078 ms`), and GPU `m7` AdamW updates **`0.95 Gparams/s`** (`17.6 ms` for 16.8M params, ~8s for all 8B parameters).
  - **NaN / Inf impossible by construction**: Saturating pure-integer arithmetic cannot diverge to `NaN` or `Inf`.

## Unified 3-Step Workflow: Convert -> Train -> Deploy at Any Width

Instead of maintaining separate `FP32` training checkpoints, `BF16` export weights, and multiple post-training quantized artifacts (`Q8_0`, `Q4_K_M`, `imatrix`), PTLF unifies the entire lifecycle around a **single `model-PTLF16.gguf` artifact**:

1. **Convert once to `PTLF16`**: Encode any `F16`/`BF16` GGUF model to `model-PTLF16.gguf` in a single deterministic pass (zero calibration dataset required).
2. **Train / fine-tune directly in `PTLF16`**: Run full-parameter pure-integer `ptlf-train` on `model-PTLF16.gguf` using `~3x` less memory (`50.3 GB` vs. `~144 GB` for 8B AdamW, no `FP32` master weights or loss scaling) on Intel AMX-INT8 or NVIDIA CUDA INT8 Tensor Cores. *(Note: `ptlf-train` currently updates weights in memory; persistent `--save-out` GGUF checkpoint export is the next CLI addition to hand off Step 2 directly to Step 3 on disk.)*
3. **Deploy at your preferred bit-width (`PTLF_BPW`)**: Load the same `model-PTLF16.gguf` at any target width — `p16` (`PTLF_BPW=0`), `m7` (`8-bit`, `PTLF_BPW=7`), `m5` (`6-bit`, `PTLF_BPW=5`), or `m3` (`4-bit`, `PTLF_BPW=3`) — packed on-the-fly with balanced bent Hadamard rotation and Top-$K$ residual correction, with zero separate GPTQ/AWQ/imatrix quantization runs.

**Why this saves time, money, and time-to-market:**
- **Lower hardware cost**: `~3x` smaller training memory footprint and zero floating-point FPU requirement inside the model graph.
- **Single-artifact MLOps**: One verified `PTLF16` model file covers training and `16/8/6/4-bit` deployment across CPU (AMX-INT8/VNNI) and GPU (CUDA DP4A/INT8 Tensor Cores).
- **Faster iteration**: No separate calibration, requantization, or mixed-precision loss-scaling tuning between training and deployment.

## Why Tribonacci LNS (`PTLF16`)?

In a Logarithmic Number System (LNS), multiplication and division become integer addition and subtraction of log codes, and `sqrt` / `rsqrt` become single-bit integer shifts. Eliminating floating-point units inside the model graph removes non-associative IEEE-754 rounding drift and makes overflow, saturation, and instruction orderings tractable to prove formally.

Instead of base-2 exponents, `PTLF16` uses the **Tribonacci constant** `T = 1.839286755...` (the unique real root of `T^3 = T^2 + T + 1`):

- **Bit layout (`PTLF16` / `p16`)**: 16-bit unsigned integer (`1` sign bit + `15` magnitude bits). Magnitude `r = 0` is exact zero; any non-zero code represents `(-1)^s * T^((r - 16384) / 256)` (`256` sub-rungs per rung, bias `16384`).
- **Rotated low-bit formats (`m7`, `m5`, `m3`)**: 32-element blocks rotated by a balanced bent Walsh-Hadamard transform and quantized to `3..7` magnitude bits + `1` sign bit with a single `PTLF16` block scale for native AVX512-VNNI and AMX-INT8 execution.

| Format | Relative Step (1 ULP) | Max Rel. Error | Positive Dynamic Range |
| :--- | ---: | ---: | ---: |
| `BF16` (7-bit mantissa) | `0.781%` (`2^-7`) | `0.391%` | `[1.18e-38, 3.39e+38]` |
| **`PTLF16` (256 rungs/`T`)** | **`0.238%`** (`T^(1/256) - 1`) | **`0.119%`** | **`[1.14e-17, 8.75e+16]`** |
| `FP16` (10-bit mantissa) | `0.098%` (`2^-10`) | `0.049%` | `[6.10e-5, 6.55e+4]` |

`PTLF16` delivers **`3.28x` finer worst-case relative precision than `BF16`** with uniform logarithmic spacing, while avoiding `FP16`'s `65,504` overflow ceiling (`10^12x` wider positive dynamic range than `FP16`).

## What's Implemented

- **Pure-integer execution**: Zero `float`, zero `double`, and zero `int64_t` in `ggml/src/ptlf/ptlf_lemmas.h`, `ggml/src/ptlf/ptlf_simd.h`, `ggml/src/ptlf/ptlf_train.h`, and `ggml/src/ptlf/ptlf_cuda.cuh`. Only three quarantined API boundary codecs (`ptlf16_decode_f32_once`, `ptlf_encode_f64`, `ptlf_graph_decode_f32_op`) exist in `ggml/src/ptlf/ptlf_graph.h` to interface with `llama.cpp`'s host API.
- **End-to-end formal verification in Rocq**: **34 modules, zero `Admitted` lemmas** in [docs/ptlf-spec/](docs/ptlf-spec/). A typed pure-integer C-AST ([docs/ptlf-spec/ptlf_cast.v](docs/ptlf-spec/ptlf_cast.v), zero raw C strings) emits `ptlf_lemmas.h`, `ptlf_simd.h`, `ptlf_graph.h`, `ptlf_train.h`, and `ptlf_cuda.cuh` with machine-checked `decls_pure_int`, `decls_no_float`, and executable `ceval_fn` semantic equivalence proofs.
- **Gather-free AMX-INT8 + AVX-512 and CUDA INT8 Tensor Core kernels**:
  - Register-arithmetic 16-wide AVX-512 epilogue (`582.3 GOPS/s` microbenchmark, `47x` faster than LUT `vpgatherdd` gather).
  - Pure-integer CUDA kernels ([ggml/src/ptlf/ptlf_cuda.cuh](ggml/src/ptlf/ptlf_cuda.cuh)): signed `__dp4a` GEMV (`430.0 GOPS/s` on Tesla T4), 16x16x32 INT8 Tensor Core WMMA GEMM (`1.17 TOPS/s` on Tesla T4), warp-parallel RMSNorm/Softmax, 32-bit BAM RoPE, and GPU `m7` AdamW (`0.95 Gparams/s`), selectable at runtime via `PTLF_CUDA=1`.
  - 32-bit Binary Angular Measurement (BAM) partial RoPE (`NEOX`, `MROPE`, `IMROPE`) with zero float and zero 64-bit arithmetic.
  - Balanced bent Hadamard sign mask (`0x87777888U`, `WH[0] = 0`, `max|WH| = 8`) that eliminates DC-bin outliers.
  - Zero-unpacking `int8` storage for `m3` paired with cross-block Top-4 `m7` residual correction.
- **Model-agnostic tensor-presence dispatch**: Zero `LLM_ARCH_*` architecture branches in [src/ptlf_load.cpp](src/ptlf_load.cpp) and `ptlf_graph.h`. Dynamically dispatches from GGUF tensor presence: Dense GQA, QK-norm, Q-gate, Attention Sinks, Sparse MoE (flat 3D stacks, CSR expert routing, clamped SwiGLU, 2D biases), Gated DeltaNet, AltUp / Laurel / PLE / Dual-FFN, GeGLU, logit softcapping, and a pure-integer Radix KV cache.
- **Pure-integer full-parameter training (`ptlf-train`)**: End-to-end float-free and `int64_t`-free training in [tools/ptlf-train/ptlf-train.cpp](tools/ptlf-train/ptlf-train.cpp) with AMX-INT8 forward/backward (`dX`/`dW`), Hadamard-basis `m7`-state AdamW and SGD, MoE router/expert gradient feedback, Gated DeltaNet BPTT, and MLPerf Training `:::MLLOG` instrumentation (`--eval-file`, `--eval-every`, `--eval-batches`, `--target-loss`, `--mllog`).

## Quick Start

### 1. Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-perplexity llama-cli ptlf-train -j
```

### 2. Convert an `F16` / `BF16` GGUF to `PTLF16`

`PTLF16` is registered as `GGMLQuantizationType.PTLF16 = 79` in [gguf-py/gguf/constants.py](gguf-py/gguf/constants.py) and `GGML_TYPE_PTLF16 = 79` in [ggml/include/ggml.h](ggml/include/ggml.h). To encode an existing `F16` GGUF model to `PTLF16` using `gguf-py`:

```sh
PYTHONPATH=gguf-py python3 -c '
import math, sys, numpy as np, gguf

INV_LN_T = 256.0 / math.log(1.8392867552141612)
def encode_ptlf16(arr):
    x = arr.astype(np.float64, copy=False)
    out = np.zeros(x.shape, dtype=np.uint16)
    nz = x != 0.0
    if np.any(nz):
        ax = np.abs(x[nz])
        r = np.rint(np.log(ax) * INV_LN_T).astype(np.int64) + 16384
        r = np.clip(r, 1, 32767).astype(np.uint16)
        out[nz] = np.where(x[nz] < 0.0, np.uint16(0x8000) | r, r)
    return out

reader = gguf.GGUFReader(sys.argv[1])
arch = str(reader.fields["general.architecture"].parts[-1].tobytes(), "utf-8")
writer = gguf.GGUFWriter(sys.argv[2], arch=arch)
for k, f in reader.fields.items():
    if not k.startswith("GGUF."):
        writer.add_key_value(k, f.contents(), f.types[0])
for t in reader.tensors:
    if t.tensor_type in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F32):
        data = encode_ptlf16(t.data)
        writer.add_tensor(t.name, data, raw_dtype=gguf.GGMLQuantizationType.PTLF16)
    else:
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
' /path/to/model-F16.gguf /path/to/model-PTLF16.gguf
```

### 3. Run Inference (`p16`, `m7`, `m5`, `m3`)

Control the weight format at load time via `PTLF_BPW` (unset or `0` = native `p16`; `7` = `m7`; `5` = `m5`; `3` = `m3`). On AMX-capable CPUs, use one thread per physical core (e.g., `-t 8` on an 8-core socket) to avoid SMT contention on AMX TMUL units:

```sh
# Native PTLF16 (p16)
./build/bin/llama-perplexity \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/wiki.test.raw \
  --chunks 1 -c 128 -t 8

# Rotated m7 (8-bit, AMX-INT8 / AVX512-VNNI)
PTLF_BPW=7 ./build/bin/llama-perplexity \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/wiki.test.raw \
  --chunks 1 -c 128 -t 8

# Rotated m5 (6-bit) and m3 (4-bit zero-unpacking + Top-4 residual)
PTLF_BPW=5 ./build/bin/llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 128 -t 8
PTLF_BPW=3 ./build/bin/llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 128 -t 8
```

### 4. Run Pure-Integer Training (`ptlf-train`)

```sh
# Full-parameter AMX-INT8 training with held-out C4 evaluation and MLPerf :::MLLOG output
./build/bin/ptlf-train \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/c4_train.txt \
  --eval-file /path/to/c4_val.txt \
  --eval-every 1 --eval-batches 2 \
  --steps 3 --seq 64 --lr 1e-5 --opt adamw \
  --target-loss 2.40 --mllog -t 8
```

Key flags:
- `--opt adamw|sgd`: pure-integer Hadamard `m7`-state AdamW (default) or SGD with momentum.
- `--lr <float>`, `--wd <float>`: learning rate (`0` enables fast eval-only mode) and weight decay.
- `--steps <N>`, `--seq <N>`, `--repeat`: training steps, sequence length, and optional fixed-window convergence test.
- `--eval-file <path>`, `--eval-every <N>`, `--eval-batches <N>`, `--target-loss <float>`, `--mllog`: held-out evaluation and structured MLPerf `:::MLLOG` JSON logging.
- `-t <N>`: OpenMP thread count (use physical core count for AMX-INT8).

### 5. Verify Rocq Proofs and Regenerate C Headers

```sh
sh docs/ptlf-spec/emit_lemmas.sh
```

This compiles all 32 Rocq modules in [docs/ptlf-spec/](docs/ptlf-spec/) (verifying zero `Admitted` proofs and all purity/equivalence theorems) and regenerates:
- `ggml/src/ptlf/ptlf_lemmas.h` & `ggml/src/ptlf/ptlf_lemmas_tv.h`
- `ggml/src/ptlf/ptlf_simd.h`
- `ggml/src/ptlf/ptlf_graph.h`
- `ggml/src/ptlf/ptlf_train.h`

## Benchmarks

All measurements were run on AWS EC2 `r7i.4xlarge` (8 physical Intel Xeon Sapphire Rapids cores / 16 vCPUs, AVX-512BW + AVX512-VNNI + AMX-INT8, 128 GB RAM).

### Inference Accuracy and Latency (WikiText-2, `--chunks 1 -c 128`)

**Bold KLD values** highlight degraded (higher) KL divergence relative to each model's best PTLF format.

| Model | Format | PPL | KLD vs F16 | Top-1 (%) | Time/pass (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (Dense, 8B) | F16 baseline | 5.0010 +/- 1.74 | - | - | 2.63 |
| | PTLF `p16` | 5.0566 +/- 1.79 | 0.00541 | 95.24 | 16.19 |
| | PTLF `m7` (VNNI / AMX) | 5.0744 +/- 1.80 | **0.01817** | 90.48 | 9.01* |
| | PTLF `m5` (VNNI) | 4.8099 +/- 1.68 | **0.03435** | 92.06 | 27.96 |
| | PTLF `m3` | 8.7855 +/- 2.93 | **0.57614** | 80.95 | 61.24 |
| **Qwen3-14B** (Dense, 14.8B) | F16 baseline | 4.8569 +/- 1.64 | - | - | 5.22 |
| | PTLF `p16` | 4.6900 +/- 1.58 | **0.01640** | 95.24 | 28.71 |
| | PTLF `m7` (AMX, `-t 8`) | 4.7086 +/- 1.60 | 0.01361 | 96.83 | 15.38* |
| | PTLF `m5` (AMX, `-t 8`) | 4.9060 +/- 1.41 | **0.13539** | 95.24 | 15.47 |
| | PTLF `m3` (AMX + Top-4) | 8.1287 +/- 2.72 | **0.60430** | 71.43 | 16.93 |
| **Llama-3.1-8B-Instruct** (Dense, 8B) | F16 baseline | 5.7266 +/- 1.59 | - | - | 2.68 |
| | PTLF `p16` | 6.7226 +/- 1.74 | **0.10550** | 93.65 | 15.55 |
| | PTLF `m7` (AMX, `-t 8`) | 6.5966 +/- 1.70 | 0.09985 | 92.06 | 8.70 |
| | PTLF `m5` (AMX, `-t 8`) | 6.6686 +/- 1.71 | **0.12921** | 93.65 | 8.73 |
| | PTLF `m3` | 12.9473 +/- 3.60 | **0.82310** | 71.43 | 62.58 |
| **Qwen3.8-27B** (Gated DeltaNet, 27B) | F16 baseline | 4.5416 +/- 1.25 | - | - | 10.16 |
| | PTLF `p16` | 9.7382 +/- 3.15 | 0.68100 | 74.60 | 57.01 |
| | PTLF `m7` (AMX, `-t 8`) | 10.0602 +/- 3.28 | **0.69316** | 73.02 | 33.28 |
| | PTLF `m3` (AMX + Top-4) | 24.8986 +/- 9.63 | **1.68777** | 49.21 | 35.49 |
| **gpt-oss-20b** (MoE, 21B) | F16 baseline | 213.55 +/- 83.6 | - | - | 1.84 |
| | PTLF `p16` | 122.18 +/- 47.4 | 0.20272 | 60.32 | 71.55 |
| | PTLF `m7` (AMX, `-t 8`) | 156.68 +/- 59.8 | **0.25234** | 50.79 | 12.00 |
| **Gemma-4-26B-A4B-it** (MoE, 26B) | BF16 baseline | -** | - | - | 2.24 |
| | PTLF `m7` / `m5` (AMX) | -** | - | - | 3.97 |

> [!NOTE]
> `*` AMX `-t 8` latency paired with the verified `vpmaddwd`/VNNI reference accuracy row. `**` Upstream `llama.cpp` BF16 baseline exhibits converter PPL divergence on `Gemma-4-26B-A4B-it`; timings reflect full graph execution.

**Comparison vs. GGUF Quantization Tiers & `F16`/`BF16`:**
- **Near-lossless `Q8_0` / `Q4_K_M` quality**: In `llama.cpp` conventions, `KLD <= 0.01` (`>= 95%` top-1) corresponds to near-lossless `Q8_0`, and `KLD in [0.01, 0.05]` corresponds to `Q4_K_M`. `Qwen3-8B` (`p16`: `0.00541` KLD, `95.24%` top-1) and `Qwen3-14B` (`m7`: `0.01361` KLD, `96.83%` top-1) match the `Q8_0` tier with zero floats inside the model graph.
- **AMX-INT8 throughput**: Dense 8B `m7` (`8.70-9.01s/pass`) is **`3.1x` faster than AVX512-VNNI** (`27.88s`), **`1.8-1.9x` faster than native `p16`** (`15.55-16.19s`), and within `3.2x` of native `F16` (`2.68s`). Zero-unpacking `m3` cuts 14.8B `m3` latency by **`7.80x`** (`131.98s -> 16.93s`). On sparse MoE (`Gemma-4-26B-A4B-it`), AMX `m7`/`m5` runs in **`3.97s/pass`** (`1.77x` of `BF16` `2.24s`).

### Pure-Integer Training (`ptlf-train`) vs. Standard `FP16`/`BF16` + `FP32` AdamW

Full-parameter 8B training (`Llama-3.1-8B-Instruct`, non-repeating English C4, `--seq 64 --lr 1e-5 --opt adamw`, 128 GB `r7i.4xlarge`):

| Dimension | Standard `FP16`/`BF16` + `FP32` AdamW | LogLLaMA AMX-INT8 `ptlf-train` |
| :--- | :--- | :--- |
| **Memory footprint (8B full-param)** | `~144 GB` (32G FP32 master + 16G FP16 + 32G grads + 64G FP32 `m,v`; **OOMs on 128 GB**) | **`50.3 GB` measured** (`~3x` smaller: 16G PTLF16 + `~16G` `m7` `m,v` + `~1G` reused `grad_scratch`) |
| **FP32 master weights / loss scaling** | Required for `FP16` (overflows at `65,504`, underflows at `6.1e-5`) | **Not needed** (`PTLF16` spans `[1.14e-17, 8.75e+16]`, `0.238%` step = `3.28x` finer than `BF16`) |
| **NaN / Inf behavior** | Possible in `FP16` (requires dynamic `GradScaler`) | **Impossible** (saturating pure-integer `PTLF16` arithmetic) |
| **Step latency (`seq=64`, 8B CPU)** | Fast AMX-BF16 GEMMs (requires `> 144 GB` RAM) | **`110.8s/step` avg** (**`8.4x` speedup** over `~930s/step` non-AMX `p16`; `101.1s` / **`9.2x`** on step 1) |
| **Numerical parity (AMX vs. non-AMX)** | - | **Bit-tight to 1 ULP (`0.24%`)**: step-1 train loss `3.3830` (`16896`) vs. `3.3749` (`16895`) |
| **Held-out C4 eval convergence** | Standard float baseline | **Monotonic every step**: `2.5184 -> 2.5183 -> 2.4797 -> 2.4621` nats (`-0.0563` nats, PPL `12.41 -> 11.73`) |

## Scope: Verified AI Execution vs. Explainable AI (XAI)

LogLLaMA provides **formally verified, deterministic AI execution**, not **Explainable AI (XAI)** in the model-interpretability sense:

- **Not XAI (model interpretability)**: Running billion-parameter neural networks (`Llama-3.1`, `Qwen3`, `Gemma-4`, `gpt-oss`) in `PTLF16` logarithmic integer arithmetic does not explain *why* learned weights prefer a token, which training examples drove a prediction, or what human concepts internal activations encode.
- **Verified and deterministic execution**: Every arithmetic primitive, saturation rule, overflow bound, and SIMD instruction ordering is machine-checked in Rocq with zero `Admitted` lemmas and pure integer math, guaranteeing bit-exact cross-CPU reproducibility and mathematical soundness of the computation itself.
- **Complement to XAI**: LogLLaMA verifies *how* a model computes rather than *why* its learned parameters behave as they do, providing an auditable, deterministic execution substrate on top of which interpretability or attribution tools can be layered.

## Paper and Licenses

- **Technical Paper**: [LogLLaMA: Formally Verified Pure-Integer Tribonacci Logarithmic Inference and Training for Large Language Models (PDF)](docs/ptlf-paper/ptlf_arxiv.pdf) ([LaTeX source](docs/ptlf-paper/ptlf_arxiv.tex)).
- **PTLF License**: PTLF specifications, kernels, and `ptlf-train` are licensed under **PolyForm Noncommercial 1.0.0** (see [LICENSE-PTLF](LICENSE-PTLF), [docs/ptlf-spec/LICENSE](docs/ptlf-spec/LICENSE), [ggml/src/ptlf/LICENSE](ggml/src/ptlf/LICENSE), and [tools/ptlf-train/LICENSE](tools/ptlf-train/LICENSE)).
- **Upstream `llama.cpp` / `ggml`**: Remains under the **MIT License** (see [LICENSE](LICENSE)).
