# LogLLaMA

<div align="center">

<b>Run and train language models with integer arithmetic in a logarithmic number format</b>

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE-PTLF)

</div>

LogLLaMA is a version of `llama.cpp` that stores model weights as 16-bit logarithms and does the model arithmetic with integers. You convert a model once. You can then run it at several sizes, or train it, from the same file.

The number format is called `PTLF16`. The arithmetic is specified and proved in the Rocq proof assistant, and the C code is generated from that specification.

LogLLaMA is research software. You can use it for non-commercial and educational work only.

## What you can do with it

You can:

- convert a GGUF model file to a `PTLF16` file, with no calibration data
- run the `PTLF16` file with the standard `llama.cpp` tools
- choose the weight size when you load the file, from 16 bits down to 3 bits for each weight
- train the file with `ptlf-train` and run the result without a separate quantization step
- check the proofs and regenerate the C code from the specification

## How it works

### Numbers are stored as logarithms

A `PTLF16` number is a 16-bit code. One bit holds the sign. The other 15 bits hold the logarithm of the size of the number.

The base of the logarithm is the tribonacci constant `T`, which is about 1.839. It is the real solution of `T^3 = T^2 + T + 1`. There are 256 codes between each power of `T`, so the step from one code to the next is about 0.24%.

Storing logarithms makes some operations cheap. To multiply 2 numbers, the code adds their codes. To take a square root, it halves a code. Code 0 means exactly zero. No code means infinity or "not a number", so results that are too large stop at the largest code.

### The loader packs weights into smaller formats

A `PTLF16` file holds every weight at 16 bits. When you load the file, you can ask for a smaller format. The loader then splits each row of weights into blocks of 32. It applies a Walsh-Hadamard transform to each block. It then rounds each value to a small integer. It keeps a scale for each block and a scale for each row.

The smaller formats are called `m9`, `m7`, `m5`, `m3` and `m2`. The number is the count of bits for the size of each weight. Each weight also has a sign bit.

The file on disk does not change. You get a different size by loading the same file with a different setting.

### Integer kernels do the arithmetic

A kernel is a short routine that does one piece of arithmetic, such as a dot product, on many numbers at once. LogLLaMA has kernels for:

- x86 processors with AVX2, AVX-512, VNNI or AMX
- ARM processors with NEON
- NVIDIA graphics cards with CUDA

The kernels use integers inside the model. Floating-point numbers appear only where LogLLaMA reads a model file or passes results to the rest of `llama.cpp`.

### The arithmetic is proved and the C code is generated

The folder `docs/ptlf-spec` holds the specification, written for the Rocq proof assistant. Rocq was formerly called Coq. The specification defines each operation and proves properties of it, such as that a sum cannot overflow 32 bits.

A script turns the specification into C in 3 steps:

1. Rocq checks the proofs and writes the definitions out as OCaml code.
2. A translator turns the OCaml code into C.
3. The script writes the C headers that the rest of the project uses.

The proofs cover the integer arithmetic. They do not cover the learned weights or the accuracy of a model. Read [what the proofs cover](docs/ptlf/benchmarks.md#what-the-proofs-cover) for the full statement.

### Training updates the 16-bit weights directly

`ptlf-train` reads a `PTLF16` file, updates every weight, and writes a file in the same format. It uses the AdamW or SGD method. It keeps the AdamW state in the `m7` format, which takes about 2 bytes for each weight.

A third method, the rung update, keeps no state. It moves each weight by a fixed number of codes, in the direction the gradient gives.

## Get started

You need CMake and a C++ compiler.

1. Build the tools.

   ```sh
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target llama-cli ptlf-convert ptlf-train -j
   ```

2. Convert a GGUF model to `PTLF16`.

   ```sh
   ./build/bin/ptlf-convert /path/to/model.gguf /path/to/model-PTLF16.gguf -t 8
   ```

3. Chat with the model at 8 bits for each weight.

   ```sh
   PTLF_BPW=7 ./build/bin/llama-cli -m /path/to/model-PTLF16.gguf -t 8
   ```

To run at 16 bits, set `PTLF_BPW=0`. To run at 4 bits, set `PTLF_BPW=3`.

For all the options, including running on a graphics card, read [how to convert, run and train PTLF16 models](docs/ptlf/usage.md).

To train a model, read [how to train a PTLF16 model](docs/ptlf/training.md).

## Find the details

Measured speed, perplexity and training results are in the [PTLF16 benchmarks and limits](docs/ptlf/benchmarks.md). The measurements cover one model on one processor.

The layout of each number format, and the list of kernels and model features, are in [PTLF16 workflow, formats and implemented features](docs/ptlf/implementation.md).

The properties of the number system, and what the proofs say about them, are in [properties of the PTLF16 number system](docs/ptlf/number-system.md).

The reasoning behind the format is in the [PTLF technical paper (PDF, 270KB)](docs/ptlf-paper/ptlf_arxiv_v2.pdf).

The code is in 4 places:

| Folder | Contents |
| :--- | :--- |
| [docs/ptlf-spec](docs/ptlf-spec/) | The Rocq specification, the proofs and the script that generates the C headers |
| [ggml/src/ptlf](ggml/src/ptlf/) | The generated C headers and the CUDA kernels |
| [tools/ptlf-convert](tools/ptlf-convert/ptlf-convert.cpp) | The converter |
| [tools/ptlf-train](tools/ptlf-train/ptlf-train.cpp) | The trainer |

LogLLaMA builds on the [llama.cpp project on GitHub](https://github.com/ggml-org/llama.cpp). Its documents explain the standard tools, such as `llama-cli`.

## Licence

The `PTLF16` specification, the kernels and `ptlf-train` are under the [PolyForm Noncommercial 1.0.0 licence](LICENSE-PTLF). You cannot use them in production or for commercial work.

The `llama.cpp` and `ggml` code stays under the [MIT licence](LICENSE).
