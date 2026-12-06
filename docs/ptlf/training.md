# Train a PTLF16 model

How to prepare data, run `ptlf-train`, read its output, save the result and check the trained model.

For the full list of options, read [how to convert, run and train PTLF16 models](usage.md#train-a-model).

## What training does

`ptlf-train` reads a `PTLF16` model file and a text file. At each step it takes one sequence of tokens from the text, predicts each next token, and updates every weight in the model.

It then writes a new `PTLF16` file. You can run that file at any weight size without a separate quantization step.

The measured training results cover one model. Read the [limits of these measurements](benchmarks.md#limits-of-these-measurements) before you train another model.

## Follow the training workflow

1. Convert the model to `PTLF16`.
2. Prepare a training text file and a held-out text file.
3. Measure the starting loss.
4. Choose a target loss and a step limit.
5. Run the training.
6. Read the output to see whether training reached the target.
7. Check the saved model at the sizes you want to serve.

The sections below cover each step.

## Convert the model

Training needs a `PTLF16` file. If your model is in another format, [convert the model to PTLF16](usage.md#convert-a-model-to-ptlf16) first.

`ptlf-train` stops with the message `model is not PTLF16` if the file is in another format.

## Prepare the text files

You need 2 plain text files:

- a training file, which you pass with `-f`
- a held-out file, which you pass with `--eval-file`

The held-out file is optional. Use one so that you measure the loss on text the model has not trained on.

`ptlf-train` reads each file whole and splits it into tokens with the model's own tokenizer. Each file needs more tokens than the sequence length plus 1.

The trainer cuts the training tokens into windows of `--seq` tokens, one after another. Each step uses one window. When it reaches the last window, it starts again from the first.

The order of the windows depends on 2 options:

| Option | Order of windows |
| :--- | :--- |
| Neither option | The order they appear in the file |
| `--seed <N>` | A shuffled order, fixed by the seed |
| `--repeat`, with or without `--seed` | The first window at every step |

## Measure the starting loss

Run 1 step with a learning rate of 0. With a learning rate of 0, the trainer computes the loss and does not change the weights.

```sh
./build/bin/ptlf-train -m model-PTLF16.gguf -f train.txt \
  --eval-file val.txt --eval-batches 4 --seq 64 --steps 1 --lr 0 -t 8
```

The line that starts `eval step 0` gives the starting loss on the held-out file. The values in this example show the layout only.

```text
eval step 0 | tokens = 0 | elapsed_s = 15.21 | eval_loss = 4.4639 | eval_ppl = 86.8263
```

The loss is in nats for each token. The perplexity is `e` to the power of the loss.

## Choose a target and a step limit

Set `--target-loss` to the held-out loss you want to reach. Set `--steps` to the largest number of steps you will accept.

Training stops at the first evaluation where the loss is at or below the target. If it does not reach the target, it stops at the step limit.

A target of 0 turns the target off. This is the default.

## Run the training

```sh
./build/bin/ptlf-train \
  -m model-PTLF16.gguf \
  -f train.txt \
  --eval-file val.txt --eval-every 3 --eval-batches 4 \
  --steps 15 --seq 64 --lr 1e-5 --opt adamw \
  --target-loss 4.3639 --seed 42 \
  --save-out trained-PTLF16.gguf -t 8
```

If you leave an option out, the trainer uses these values:

| Option | Default |
| :--- | :--- |
| `--steps` | 10 |
| `--seq` | 8 |
| `--lr` | 0.0001 |
| `--delta-r` | 1 |
| `--wd` | 0 |
| `--opt` | `adamw` |
| `--token-offset` | 0 |
| `--window` | 0, which means no limit |
| `--eval-every` | 10 |
| `--eval-batches` | 4 |
| `--target-loss` | 0, which means no target |
| `-t` | 12 |

### Choose the hardware

On a CPU with AMX, set `-t` to the number of physical cores. The trainer uses AMX when the processor has it.

On other processors, the trainer uses AVX-512, AVX2 or NEON kernels. The compiler settings choose between them when you build.

To train on an NVIDIA graphics card, build with CUDA and set `PTLF_CUDA=1`. Read [how to use an NVIDIA graphics card](usage.md#use-an-nvidia-graphics-card).

### Check that the model fits in memory

With AdamW, training holds about 4.125 bytes for each weight, plus one gradient buffer the size of the largest tensor. An 8 billion weight model needs about 35 GB.

With `--opt rung`, the trainer keeps no optimizer state. It holds 2 bytes for each weight, plus the gradient buffer.

For the figures behind this, read [how the workflow keeps one file for training and serving](implementation.md#keep-one-file-for-training-and-serving).

## How the trainer updates the weights

Each step runs a forward pass, computes the cross-entropy loss, and runs a backward pass. The trainer updates each tensor as soon as it has that tensor's gradient.

With `--opt adamw`, the trainer uses the AdamW method. Its constants are fixed in [ptlf_train.v](../ptlf-spec/ptlf_train.v):

- beta 1 is about 0.9
- beta 2 is about 0.998
- epsilon is about 0.000001

With `--opt sgd`, the trainer uses SGD with momentum. The momentum constant is beta 1.

The trainer has no learning-rate schedule, no warmup and no gradient clipping. The learning rate stays at the value you set.

Weight decay from `--wd` applies to the matrix weights. It does not apply to norm weights or biases.

### The rung update keeps no optimizer state

With `--opt rung`, the trainer moves each weight by a fixed number of codes at each step. You set the number with `--delta-r`. The default is 1.

One code is one step of the `PTLF16` scale, so a step of 1 changes the size of a weight by about 0.24%.

The update uses the sign of the gradient and not its size:

- if the gradient is zero, the weight does not change
- if the gradient has the same sign as the weight, the weight moves `--delta-r` codes towards zero
- if the gradient has the opposite sign, the weight moves `--delta-r` codes away from zero
- if the weight is zero, it becomes a small value with the opposite sign to the gradient

The small value is the code 14,336, which is `T^-8`. A weight that moves past the smallest code becomes zero.

With this update, `--lr` has no effect. The rung update does not apply weight decay.

The definition is `ptlf_rung_step_z` in [ptlf_stateless_train.v](../ptlf-spec/ptlf_stateless_train.v). The same file proves that:

- the result is always a valid code (`ptlf_rung_step_valid_code`)
- one step moves a weight that is not zero by `--delta-r` codes at most (`ptlf_rung_step_no_warmup_bounded_drift`)
- 2 gradients with the same sign give the same result (`ptlf_rung_step_scale_invariant`)

### Continue a training run from a saved file

The rung update depends only on the weights and the tokens. You can stop a run, save the file, and start again from the saved file.

Use `--token-offset <N>` to start at token N of the training file. This example trains on the first 2,560 tokens, then on the next 2,560.

```sh
./build/bin/ptlf-train -m model-PTLF16.gguf -f train.txt \
  --opt rung --delta-r 1 --seq 256 --steps 10 \
  --save-out run1-PTLF16.gguf -t 8

./build/bin/ptlf-train -m run1-PTLF16.gguf -f train.txt \
  --opt rung --delta-r 1 --seq 256 --steps 10 --token-offset 2560 \
  --save-out run2-PTLF16.gguf -t 8
```

The header line of each run prints `delta_r` and `token_offset`, so you can check the values the trainer used. If fewer than `--seq` plus 2 tokens remain after N, the trainer ignores the offset.

The theorem `st_exact_resume` states the property for a trainer whose step depends only on the model and the token. For that trainer, one run over 2 lists of tokens gives the same model as 2 runs, one after the other. The theorem does not model the windows or the options of `ptlf-train`.

AdamW and SGD keep moments that the trainer does not save. A run that starts from a saved file starts with moments of zero.

The trainer always trains at 16 bits. It sets `PTLF_BPW=0` itself, so any value you set has no effect.

## Read the output

The first line shows the settings the trainer used. The values in the examples below show the layout only.

```text
ptlf-train: model=model-PTLF16.gguf layers=28 embd=1024 vocab=151936 tokens=20480 eval_tokens=4096 seq=64 steps=15 opt=adamw repeat=0 lr=1e-05 delta_r=1 token_offset=0 threads=8 inplace=1
```

`inplace=1` means the trainer updates the loaded weights without making a second copy. `inplace=0` means it made a copy.

Each step prints one line.

```text
step 3/15 | tokens = 192 | elapsed_s = 59.05 | loss = 4.5012 | ppl = 90.1250 (ptlf16=17016)
```

| Field | Meaning |
| :--- | :--- |
| `tokens` | Tokens processed so far |
| `elapsed_s` | Seconds since training started, not counting the time to load the model |
| `loss` | Training loss for this step's sequence, in nats for each token |
| `ppl` | Perplexity for this step's sequence |
| `ptlf16` | The loss as a `PTLF16` code |

Each evaluation prints a line that starts `eval step`. The trainer evaluates:

- once before the first step
- after every `--eval-every` steps
- after the last step

Each evaluation uses the first `--eval-batches` windows of the held-out file. It uses the same windows every time, so you can compare one evaluation with the next.

If the held-out file is shorter than the windows need, the trainer starts again from the beginning of the file.

If you set `--eval-every 0`, the trainer evaluates once before the first step and does not check the target.

When training reaches the target, the trainer prints a line that starts `TARGET_REACHED` and stops.

The last line is a summary.

```text
TRAIN_SUMMARY | seed=42 | steps_done=6 | tokens=384 | elapsed_s=117.83 | converged=1
```

`converged=1` means training reached the target. `converged=0` means it stopped at the step limit, or you set no target.

If you do not use `--eval-file`, the trainer checks the target against the training loss after every step.

### Write log events for other tools

Add `--mllog` to print one line for each event in the MLPerf logging format. Each line starts with `:::MLLOG`.

| Event | When the trainer writes it |
| :--- | :--- |
| `init_start`, `init_stop` | Before and after it sets up training |
| `run_start` | When training starts |
| `eval_accuracy` | After each evaluation, with the loss as the value |
| `run_stop` | When training ends, with status `success` if it reached the target and `aborted` if not |

## Save the trained model

Add `--save-out <path>` to save the result. If you leave it out, the trainer does not save anything.

The trainer copies the input file to the new path. It then writes the trained weights over the old ones in the copy. All metadata and any tensor it did not train stay the same.

If `--save-out` names the input file, the trainer writes the trained weights into that file. It does not make a copy first.

If the file stores a tensor as `F32`, the trainer writes that tensor back as `F32`.

The saved file is a standard `PTLF16` file. The trainer works on transformed weights, and it reverses the transform before it writes them.

## Check the trained model

Run the saved file with `llama-perplexity` on the held-out text, at each size you plan to serve.

```sh
PTLF_BPW=7 ./build/bin/llama-perplexity -m trained-PTLF16.gguf -f val.txt -c 256 --chunks 1
PTLF_BPW=3 ./build/bin/llama-perplexity -m trained-PTLF16.gguf -f val.txt -c 256 --chunks 1
```

Run the same commands on the file from before training, and compare the results.

`llama-perplexity` reports a standard error with each result. A change smaller than the standard error can come from the choice of tokens.

## Save an AltUp checkpoint

AltUp is a model design that keeps several copies of the hidden state, called streams, and updates one of them in each layer. An AltUp checkpoint is the trained model with the extra tensors that an AltUp model needs.

Add `--altup` to write one. The trainer writes it when either:

- you set no target
- training reached the target

If you set a target and training does not reach it, the trainer prints `--altup skipped` and writes no checkpoint.

| Option | What it does |
| :--- | :--- |
| `--altup-out <path>` | Sets the path of the checkpoint |
| `--altup-streams <N>` | Sets the number of streams, from 2 to 8. The default is 4 |

If you do not set a path, the trainer uses the `--save-out` path with `.gguf` replaced by `.altup.gguf`. If you set no `--save-out` path, it uses the input path in the same way.

The checkpoint contains:

- every tensor from the trained model
- the AltUp tensors, set to starting values, if the model does not already have them
- metadata that records the stream count, the active stream and whether training reached the target
- metadata that records the steps done, the tokens processed, the target loss, the final loss and the seed

The starting values make the AltUp tensors pass the hidden state through unchanged. The definitions are in [ptlf_radix_kv_altup.v](../ptlf-spec/ptlf_radix_kv_altup.v).

## If training does not work

| What you see | What to check |
| :--- | :--- |
| `error: model is not PTLF16` | Convert the model first |
| `error: need more than seq_len+1=<N> tokens` | Use a longer text file or a smaller `--seq` |
| The loss rises from one evaluation to the next | Use a smaller `--lr`. The trainer has no warmup or gradient clipping |
| `converged=0` in the summary | Raise `--steps`, or set a target closer to the starting loss |
| The process runs out of memory | Check the memory figure above against your machine |
| The program stops with a segmentation fault | Check which models the [limits of these measurements](benchmarks.md#limits-of-these-measurements) cover |
