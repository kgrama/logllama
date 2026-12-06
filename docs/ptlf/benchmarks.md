# PTLF16 benchmarks and limits

Measured speed, perplexity and training results for a `PTLF16` model, with the conditions of each run.

To run the tools yourself, read [how to convert, run and train PTLF16 models](usage.md).

## Conditions of the runs

All runs use one model, `Qwen2.5-0.5B-Instruct`, converted to `PTLF16`. The file is 942.35 MiB and has 494.03 million weights.

All runs use the CPU with 6 threads.

The logs do not record the processor, the commands or the build. The model path in the training log is on a machine with an AMD Ryzen 5 PRO 5675U. That processor has 6 cores, AVX2 and no AVX-512.

The logs are not in the repository.

## Inference speed

These figures are from `llama-bench`.

`pp128` is the speed of processing a prompt of 128 tokens. `tg32` is the speed of generating 32 tokens. Values are tokens for each second, with the spread that `llama-bench` reports.

| Format | `pp128` | `tg32` |
| :--- | ---: | ---: |
| `m3` | 66.18 +/- 1.07 | 32.60 +/- 0.79 |
| `m5` | 83.30 +/- 0.24 | 29.98 +/- 0.02 |
| `m7` | 141.47 +/- 1.34 | 46.95 +/- 0.22 |
| `m9` | 221.35 +/- 2.12 | 32.29 +/- 0.05 |

To choose a format, read [how to choose a weight width](usage.md#choose-a-weight-width).

## Perplexity

These figures are from `llama-perplexity`. Each row is one chunk of text.

| Format | Perplexity | Time to the result (s) |
| :--- | ---: | ---: |
| `m7` | 11.1664 +/- 1.98066 | 6.30 |
| `m9` | 11.1061 +/- 1.97109 | 5.16 |

The time is the timestamp on the result line. It counts from the start of the process, so it includes loading the model.

The log does not record the text file or the context length.

## Training

These figures are from `ptlf-train`. The run used:

- AdamW with a learning rate of 0.0001
- sequences of 64 tokens
- 5 steps
- `--repeat`, so every step trained on the same 64 tokens
- no held-out file and no target

| Step | Training loss (nats) | Loss code | Step time (s) |
| ---: | ---: | ---: | ---: |
| 1 | 3.1498 | 16866 | 12.13 |
| 2 | 1.9474 | 16664 | 16.07 |
| 3 | 2.3060 | 16735 | 16.19 |
| 4 | 2.5851 | 16783 | 16.11 |
| 5 | 0.6423 | 16198 | 15.47 |

The total is 75.97 s for 320 tokens. The mean step time is 15.19 s. The time does not include loading the model.

The loss code is the loss as a `PTLF16` code.

## Limits of these measurements

- The runs cover one model on one processor.
- There is no `F16` result for this model, so the perplexity figures have no reference.
- The perplexity figures score one chunk of text.
- The training loss is on the tokens the model trained on. No run measures loss on held-out text.
- No run measures `p16`, `m2`, AMX, AVX-512, NEON or CUDA.
- The logs do not record the commands, so you cannot repeat the runs exactly.

## What the proofs cover

The Rocq proofs cover integer arithmetic: value ranges, saturation, instruction order and indexing.

They do not cover:

- the learned weights
- the accuracy of a converted or trained model
- code outside the generated headers

The cost models in the specification count instructions and bytes. They do not predict the speeds on this page.
