# Convert, run and train PTLF16 models

How to build the tools, convert a model to `PTLF16`, choose a weight width, train, and regenerate the C headers from the Rocq specification.

For an overview of the project, read the [LogLLaMA introduction](../../README.md).

## Build the tools

You need CMake and a C++ compiler. The build is the same as for `llama.cpp`.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-perplexity llama-cli llama-bench ptlf-convert ptlf-train -j
```

## Convert a model to PTLF16

`ptlf-convert` reads a GGUF file and writes a `PTLF16` GGUF file. It accepts `F32`, `BF16`, `F16`, `Q8_0`, `Q8_1` and `Q8_K` tensors.

```sh
./build/bin/ptlf-convert /path/to/model.gguf /path/to/model-PTLF16.gguf -t 8 -v
```

It copies `PTLF16`, integer and `F64` tensors without changing them.

To convert other quantized types, such as `Q4_K` or `Q6_K`, add `--allow-any-quant`.

```sh
./build/bin/ptlf-convert /path/to/model.gguf /path/to/model-PTLF16.gguf --allow-any-quant -t 8
```

The converter reads tensors in 4 MB row chunks. It keeps all metadata and tensor shapes. It needs no calibration data.

You can also convert `F16`, `BF16` and `F32` files with the Python script [f16_to_ptlf16.py](../../scripts/f16_to_ptlf16.py).

`PTLF16` has type number 79. It is `GGML_TYPE_PTLF16` in [ggml.h](../../ggml/include/ggml.h) and `GGMLQuantizationType.PTLF16` in [the GGUF constants file](../../gguf-py/gguf/constants.py).

## Run a model

Use the guarded launcher [ptlf-run.sh](../../scripts/ptlf-run.sh) to run `PTLF16` models with optimal defaults. It enforces each model's optimal runtime settings (including causal block diffusion enabled by default) and blocks random non-optimal switches or environment overrides.

```sh
./scripts/ptlf-run.sh llama-cli -m /path/to/model-PTLF16.gguf -t 8
./scripts/ptlf-run.sh llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 512 -t 8
```

Optimal defaults applied automatically at model load (see `ptlf_model_opt_settings` in [ptlf_load.cpp](../../src/ptlf_load.cpp) and `opt_settings_of` in [ptlf_model_common.v](../ptlf-spec/ptlf_model_common.v)):

| Setting | Causal decoder default | Non-causal / encoder default | Purpose |
| :--- | ---: | ---: | :--- |
| `PTLF_BPW` | `7` (`m7`) | `7` (`m7`) | Optimal speed/quality packed weight format |
| `PTLF_DIFFUSION` | `8` | `0` | Causal block-diffusion lookahead enabled by default |
| `PTLF_ORACLE_REFRESH` | `32` | `0` | Amortized rotated-m7 LM-head sign oracle refresh |
| `PTLF_ORACLE_KFRAC_Q8` | `16` | `16` | Oracle top-K candidate budget (`16/256 = 6.25%`) |
| `PTLF_TG_STAGED` | `0` | `0` | Two-stage token-generation LM head (off by default) |

When a model loads, `ptlf_load.cpp` logs its active configuration:

- Optimal run: `[ptlf-config] arch=... status=optimal bpw=7 diffusion=8 oracle_refresh=32 oracle_kfrac_q8=16 tg_staged=0`
- Overridden run: `[ptlf-config] OVERRIDDEN <VAR>=<val> (optimal=<opt>)` followed by `status=OVERRIDDEN`

`scripts/ptlf-run.sh` rejects non-optimal environment overrides, unknown `PTLF_*` variables, and conflicting CLI flags (`--no-mmap`, `--mlock`, `-fa off`, `-ctk`/`-ctv`, `-nkvo`, `-kvu`, `--no-op-offload`, `--numa`, `-ngl > 0` without `PTLF_CUDA=1`, and `-ub < 512` on `llama-perplexity`). To run an intentional diagnostic or width ablation, pass `--allow-override` (which logs `[ptlf-run] OVERRIDDEN: ...`):

```sh
PTLF_BPW=3 ./scripts/ptlf-run.sh --allow-override llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 128 -t 8
```

Use `--dry-run` to validate flags and environment settings without launching the binary. On a CPU with AMX, use one thread for each physical core.

## Choose a weight width

Set the `PTLF_BPW` environment variable before you start a tool. The loader packs the weights into that format when it loads the file. The file on disk does not change.

| `PTLF_BPW` | Format | Bits for each weight |
| :--- | :--- | ---: |
| `0` | `p16` | 16 |
| `9` or more | `m9` | 10 |
| `7` or `8`, or not set | `m7` | 8 |
| `5` or `6` | `m5` | 6 |
| `3` or `4` | `m3` | 4 |
| `2` or less, above 0 | `m2` | 3 |

The number in a format name is the count of magnitude bits. Each weight also has a sign bit.

The width you choose applies to the 2-dimensional linear weights. The loader packs the output layer, mixture-of-experts tensors and 3-dimensional tensors at `m9`. Embeddings and norms stay at 16 bits. The rule is `ptlf_select_bpw_z` in [ptlf_pure_log.v](../ptlf-spec/ptlf_pure_log.v).

```sh
# 16-bit
PTLF_BPW=0 ./build/bin/llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 128 -t 8

# 8-bit
PTLF_BPW=7 ./build/bin/llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 128 -t 8

# 4-bit
PTLF_BPW=3 ./build/bin/llama-perplexity -m /path/to/model-PTLF16.gguf -f /path/to/wiki.test.raw --chunks 1 -c 128 -t 8
```

## Use an NVIDIA graphics card

Build with CUDA turned on.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target llama-perplexity llama-cli ptlf-convert ptlf-train -j
```

Then set `PTLF_CUDA=1` when you run a tool. If you do not set it, or you set it to `0`, the tools use the CPU.

```sh
PTLF_CUDA=1 ./build/bin/ptlf-train -m /path/to/model-PTLF16.gguf -f /path/to/c4_train.txt --steps 3 --seq 64 --lr 1e-5
```

The graphics card runs the matrix products in training. It also runs the AdamW update for tensors with 4,096 values or more. It also runs attention when you run a model at `PTLF_BPW=0`. At the packed formats, the matrix products run on the CPU.

## Train a model

`ptlf-train` updates the weights of a `PTLF16` file and writes a new `PTLF16` file. You can run the new file without a separate quantization step.

```sh
./build/bin/ptlf-train \
  -m /path/to/model-PTLF16.gguf \
  -f /path/to/c4_train.txt \
  --eval-file /path/to/c4_val.txt \
  --eval-every 1 --eval-batches 2 \
  --steps 3 --seq 64 --lr 1e-5 --opt adamw \
  --target-loss 2.40 --mllog \
  --save-out /path/to/trained-PTLF16.gguf -t 8
```

| Option | What it does |
| :--- | :--- |
| `--opt adamw`, `--opt sgd` or `--opt rung` | Chooses AdamW, SGD with momentum, or the rung update. AdamW is the default. |
| `--delta-r <N>` | Sets the number of codes that the rung update moves each weight. The default is 1. |
| `--lr <float>` | Sets the learning rate for AdamW and SGD. A value of 0 runs evaluation only. |
| `--wd <float>` | Sets the weight decay. |
| `--steps <N>` | Sets the number of steps. |
| `--seq <N>` | Sets the sequence length in tokens. |
| `--token-offset <N>` | Starts at token N of the training file. The default is 0. |
| `--repeat` | Trains on the same window of text at every step. |
| `--seed <N>` | Sets the random seed. |
| `--eval-file <path>` | Names the held-out text file. |
| `--eval-every <N>` | Evaluates every N steps. |
| `--eval-batches <N>` | Sets the number of held-out batches for each evaluation. |
| `--target-loss <float>` | Stops when the loss is at or below this value. It uses the held-out loss if you set `--eval-file`, and the training loss if not. |
| `--mllog` | Prints `:::MLLOG` events. |
| `--window <N>` | Limits attention in training to the last N tokens. The default is 0, which means no limit. |
| `--radix-kv` | Carries keys and values from the previous step into the window. It has an effect only with `--window`. |
| `--save-out <path>` | Writes the trained `PTLF16` file. |
| `--altup` | Writes an AltUp session checkpoint when training reaches the target, or when you set no target. |
| `--altup-out <path>` | Sets the path of the AltUp checkpoint. It turns on `--altup`. |
| `--altup-streams <N>` | Sets the AltUp stream count, from 2 to 8. The default is 4. It turns on `--altup`. |
| `-t <N>` | Sets the thread count. On a CPU with AMX, use the physical core count. |

For the steps from preparing data to checking the result, read [how to train a PTLF16 model](training.md).

`ptlf-train` has no learning-rate warmup and no gradient clipping.

## Check the proofs and regenerate the C headers

You need `rocq`, `ocamlopt` with `compiler-libs`, `gcc` and `g++`. If `clang` is installed, the script also checks the ARM build.

```sh
sh docs/ptlf-spec/emit_ocaml_c.sh
```

The script does 4 things:

1. It compiles the Rocq modules, which checks the proofs and extracts the specification to OCaml.
2. It compiles the OCaml, then translates it to C.
3. It writes the headers in [ggml/src/ptlf](../../ggml/src/ptlf/).
4. It checks that the headers contain no floating-point types and that they compile as C99 and C++17.

When it finishes, the script prints a line that starts `OK:`. In the latest run, it wrote 250 functions and constants to `ptlf_extracted.h` and 110 vector kernels to `ptlf_extracted_simd.h`.

The script keeps its build files in `/tmp/ptlf-rocq-cache`. To use a different directory, set `PTLF_ROCQ_CACHE`.

The script writes these headers:

| Header | Contents |
| :--- | :--- |
| `ptlf_extracted.h` | Scalar arithmetic, tables and format rules, translated from the specification |
| `ptlf_extracted_simd.h` | Vector instructions for AVX2, AVX-512, AMX and NEON, with a scalar fallback |
| `ptlf_lemmas.h` | Constants and scalar operations used by the other headers |
| `ptlf_lemmas_tv.h` | Test vectors computed by running the extracted OCaml |
| `ptlf_simd.h` | Vector kernels for dot products, matrix products and format packing |
| `ptlf_graph.h` | Model graph operations and the graph builder |
| `ptlf_loader.h` | Packing of `PTLF16` tensors into the low-bit formats at load time |
| `ptlf_train.h` | Forward pass, backward pass and optimizer for training |

Do not edit these headers by hand. Change the files in [docs/ptlf-spec](../ptlf-spec/) and run the script again.
