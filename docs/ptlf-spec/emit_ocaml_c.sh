#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#
# End-to-end pipeline: Rocq proofs -> Extraction (OCaml) -> ocaml_to_c -> C99.
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${PTLF_ROCQ_CACHE:-/tmp/ptlf-rocq-cache}"
OUT_H="$ROOT_DIR/ggml/src/ptlf/ptlf_extracted.h"

mkdir -p "$BUILD_DIR"

# Sync Rocq spec sources needed by ptlf_extract.v
SPEC_FILES="ptlf_trib.v ptlf16.v ptlf_hadamard.v ptlf_mformats.v ptlf_quant.v ptlf_shannon.v ptlf_ops.v ptlf_kernels.v ptlf_amx_epilogue.v ptlf_graph_ffn.v ptlf_graph_attn.v ptlf_radix_kv.v ptlf_altup_ple.v ptlf_radix_kv_altup.v ptlf_log_lut.v ptlf_pure_log.v ptlf_loader.v ptlf_simd_isa.v ptlf_isa_amx.v ptlf_isa_neon_adv.v ptlf_isa_m2_bitnet.v ptlf_swar_guard.v ptlf_lmhead_tg.v ptlf_infer_cost.v ptlf_train_cost.v ptlf_stateless_train.v ptlf_train.v ptlf_train_amx_moe_ssm.v ptlf_oracle.v ptlf_extract.v"
for f in $SPEC_FILES; do
  if [ ! -f "$BUILD_DIR/$f" ] || ! cmp -s "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"; then
    cp "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"
  fi
done

# 1. Compile Rocq proofs and extract OCaml
cd "$BUILD_DIR"
dirty=0
for f in $SPEC_FILES; do
  vo="${f%.v}.vo"
  if [ "$dirty" -eq 1 ] || [ ! -f "$vo" ] || [ "$f" -nt "$vo" ] || [ "$f" = "ptlf_extract.v" ]; then
    rocq compile -Q . PTLF "$f"
    dirty=1
  fi
done

# 2. Verify extracted OCaml compiles natively with ocamlopt
ocamlopt -c ptlf_extracted.mli ptlf_extracted.ml

# 3. Compile OCaml-to-C99 transpiler (using OCaml compiler-libs) and emit headers
cp "$SCRIPT_DIR/ocaml_to_c.ml" "$BUILD_DIR/ocaml_to_c.ml"
cp "$SCRIPT_DIR/emit_lemmas_wrapper.ml" "$BUILD_DIR/emit_lemmas_wrapper.ml"
cp "$SCRIPT_DIR/emit_tv_ocaml.ml" "$BUILD_DIR/emit_tv_ocaml.ml"
cp "$SCRIPT_DIR/emit_simd_wrapper.ml" "$BUILD_DIR/emit_simd_wrapper.ml"
cp "$SCRIPT_DIR/emit_graph_wrapper.ml" "$BUILD_DIR/emit_graph_wrapper.ml"
cp "$SCRIPT_DIR/emit_loader_wrapper.ml" "$BUILD_DIR/emit_loader_wrapper.ml"
cp "$SCRIPT_DIR/emit_train_wrapper.ml" "$BUILD_DIR/emit_train_wrapper.ml"
ocamlopt -I +compiler-libs ocamlcommon.cmxa "$BUILD_DIR/ocaml_to_c.ml" -o "$BUILD_DIR/ocaml_to_c"
ocamlopt "$BUILD_DIR/emit_lemmas_wrapper.ml" -o "$BUILD_DIR/emit_lemmas_wrapper"
ocamlopt -I "$BUILD_DIR" "$BUILD_DIR/ptlf_extracted.cmx" "$BUILD_DIR/emit_tv_ocaml.ml" -o "$BUILD_DIR/emit_tv_ocaml"
ocamlopt "$BUILD_DIR/emit_simd_wrapper.ml" -o "$BUILD_DIR/emit_simd_wrapper"
ocamlopt "$BUILD_DIR/emit_graph_wrapper.ml" -o "$BUILD_DIR/emit_graph_wrapper"
ocamlopt "$BUILD_DIR/emit_loader_wrapper.ml" -o "$BUILD_DIR/emit_loader_wrapper"
ocamlopt "$BUILD_DIR/emit_train_wrapper.ml" -o "$BUILD_DIR/emit_train_wrapper"
OUT_SIMD="$ROOT_DIR/ggml/src/ptlf/ptlf_extracted_simd.h"
OUT_LEMMAS="$ROOT_DIR/ggml/src/ptlf/ptlf_lemmas.h"
OUT_TV="$ROOT_DIR/ggml/src/ptlf/ptlf_lemmas_tv.h"
OUT_KSIMD="$ROOT_DIR/ggml/src/ptlf/ptlf_simd.h"
OUT_GRAPH="$ROOT_DIR/ggml/src/ptlf/ptlf_graph.h"
OUT_LOADER="$ROOT_DIR/ggml/src/ptlf/ptlf_loader.h"
OUT_TRAIN="$ROOT_DIR/ggml/src/ptlf/ptlf_train.h"
"$BUILD_DIR/ocaml_to_c" "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OUT_H" "$OUT_SIMD"
"$BUILD_DIR/emit_lemmas_wrapper" "$OUT_LEMMAS"
"$BUILD_DIR/emit_tv_ocaml" "$OUT_TV"
"$BUILD_DIR/emit_simd_wrapper" "$OUT_KSIMD"
"$BUILD_DIR/emit_graph_wrapper" "$OUT_GRAPH"
"$BUILD_DIR/emit_loader_wrapper" "$OUT_LOADER"
"$BUILD_DIR/emit_train_wrapper" "$OUT_TRAIN"

# 4. Verify zero float / double / int64_t in emitted pure-integer C99 headers
for hdr in "$OUT_H" "$OUT_SIMD" "$OUT_LEMMAS" "$OUT_TV" "$OUT_KSIMD" "$OUT_LOADER" "$OUT_TRAIN"; do
  if grep -E '\b(float|double|int64_t|uint64_t)\b' "$hdr" | grep -vE '^\s*/\*'; then
    echo "ERROR: forbidden float/double/64-bit type found in $hdr" >&2
    exit 1
  fi
done

# 4b. Verify zero raw hardware SIMD intrinsics or #ifdef __AVX*/__ARM_NEON in ptlf_simd.h and ptlf_train.h
for hdr in "$OUT_KSIMD" "$OUT_TRAIN"; do
  if grep -E '(__AVX|__ARM_NEON|__AMX|_mm256_|_mm512_|_mm_|vld1|vst1|immintrin\.h|arm_neon\.h)' "$hdr" | grep -vE '^\s*/\*'; then
    echo "ERROR: raw hardware SIMD intrinsics found in $hdr (must live strictly in ptlf_extracted_simd.h)" >&2
    exit 1
  fi
done

# 5. Verify strict C99 and C++17 compilation (AVX-512, AVX2, and scalar)
gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_H"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_H"
gcc -std=c99 -mavx512f -mavx512bw -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
gcc -std=c99 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mamx-tile -mamx-int8 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
gcc -std=c99 -mavx2 -mavxvnni -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
gcc -std=c99 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
g++ -std=c++17 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_SIMD"
gcc -std=c99 -mno-avx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
if command -v clang >/dev/null 2>&1; then
  clang --target=aarch64-linux-gnu -march=armv8-a -ffreestanding -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
  clang --target=aarch64-linux-gnu -march=armv8.6-a+i8mm+dotprod -ffreestanding -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
fi
gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_LEMMAS"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_LEMMAS"
gcc -std=c99 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mamx-tile -mamx-int8 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_KSIMD"
gcc -std=c99 -mavx2 -mavxvnni -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_KSIMD"
gcc -std=c99 -mavx512f -mavx512bw -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_KSIMD"
gcc -std=c99 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_KSIMD"
g++ -std=c++17 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_KSIMD"
gcc -std=c99 -mno-avx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_KSIMD"
gcc -std=c99 -mavx512f -mavx512bw -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_LOADER"
gcc -std=c99 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_LOADER"
gcc -std=c99 -mno-avx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_LOADER"
gcc -std=c99 -mavx512f -mavx512bw -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_TRAIN"
gcc -std=c99 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_TRAIN"
g++ -std=c++17 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_TRAIN"
gcc -std=c99 -mno-avx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/include" -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_TRAIN"

# 6. Verify ROCm/HIP AMD GPU machine-code emission (gfx90c) if hipcc is installed
if [ -x /opt/rocm/bin/hipcc ]; then
  /opt/rocm/bin/hipcc -O3 -x hip --offload-arch=gfx90c -Wno-parentheses-equality -Wno-unused-value -c -I"$ROOT_DIR/ggml/src/ptlf" "$ROOT_DIR/ggml/src/ptlf/ptlf_cuda_runtime.cu" -o /tmp/ptlf_cuda_runtime_hip.o
fi

# 7. Verify all 6 model-class specs + 192 per-architecture model specs
sh "$SCRIPT_DIR/verify_models.sh"

echo "OK: Rocq -> OCaml -> C99+SIMD emitted and verified: $OUT_H + $OUT_SIMD + $OUT_LEMMAS + $OUT_TV + $OUT_KSIMD + $OUT_GRAPH + $OUT_LOADER + $OUT_TRAIN"
