# PTLF16 benchmarks and limits

Measured speed, perplexity and training results for a `PTLF16` model, with the conditions of each run.

To run the tools yourself, read [how to convert, run and train PTLF16 models](usage.md).

## Conditions of the runs

All runs use one model, `Qwen2.5-0.5B-Instruct`, converted to `PTLF16`. The file is 942.35 MiB and has 494.03 million weights.

All runs use the CPU. The inference runs use 6 threads and the training runs use 12.

The logs do not record the processor, the commands or the build. The model path in the training logs is on a machine with an AMD Ryzen 5 PRO 5675U. That processor has 6 cores, 12 threads, AVX2 and no AVX-512.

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

These figures are from 2 runs of `ptlf-train`. Both runs used:

- SGD with a learning rate of 0.0001
- sequences of 256 tokens
- 3 steps
- 12 threads
- windows in the order they appear in the training file
- no held-out file and no target

The runs differ in the attention setting. The log does not print this setting. It comes from the names of the log files:

- `qwen05b_seq256_full_causal_12t.log`: each token reads every earlier token
- `qwen05b_seq256_w64_radix_12t.log`: a window of 64 tokens, with keys and values carried from the previous step

| Step | Loss, full attention (nats) | Step time (s) | Loss, window of 64 (nats) | Step time (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.8843 | 9.23 | 6.0327 | 8.58 |
| 2 | 3.0466 | 9.89 | 5.1067 | 10.48 |
| 3 | 3.3034 | 10.59 | 4.9159 | 9.40 |

| Run | Total time (s) | Tokens | Mean step time (s) |
| :--- | ---: | ---: | ---: |
| Full attention | 29.71 | 768 | 9.90 |
| Window of 64 | 28.46 | 768 | 9.49 |

The time does not include loading the model.

Each step trains on a different window of text. The loss at each step is on that step's window, before the update from that step.

## Limits of these measurements

- The runs cover one model on one processor.
- There is no `F16` result for this model, so the perplexity figures have no reference.
- The perplexity figures score one chunk of text.
- No run measures loss on held-out text. The training runs have 3 steps each.
- The 2 training runs are one run each. The logs give no spread for the step times.
- No run measures `p16`, `m2`, AMX, AVX-512, NEON or CUDA.
- The logs do not record the commands, so you cannot repeat the runs exactly.

## What the proofs cover

The Rocq proofs cover integer arithmetic: value ranges, saturation, instruction order and indexing.

They do not cover:

- the learned weights
- the accuracy of a converted or trained model
- code outside the generated headers

The cost models in the specification count instructions and bytes. They do not predict the speeds on this page.
