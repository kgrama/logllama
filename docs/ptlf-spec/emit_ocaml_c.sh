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
SPEC_FILES="ptlf_trib.v ptlf16.v ptlf_hadamard.v ptlf_mformats.v ptlf_quant.v ptlf_ops.v ptlf_kernels.v ptlf_amx_epilogue.v ptlf_pure_log.v ptlf_simd_isa.v ptlf_extract.v"
for f in $SPEC_FILES; do
  if [ ! -f "$BUILD_DIR/$f" ] || ! cmp -s "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"; then
    cp "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"
  fi
done

# 1. Compile Rocq proofs and extract OCaml
cd "$BUILD_DIR"
for f in $SPEC_FILES; do
  vo="${f%.v}.vo"
  if [ ! -f "$vo" ] || [ "$f" -nt "$vo" ] || [ "$f" = "ptlf_extract.v" ]; then
    rocq compile -Q . PTLF "$f"
  fi
done

# 2. Verify extracted OCaml compiles natively with ocamlopt
ocamlopt -c ptlf_extracted.mli ptlf_extracted.ml

# 3. Compile OCaml-to-C99 transpiler (using OCaml compiler-libs) and emit headers
cp "$SCRIPT_DIR/ocaml_to_c.ml" "$BUILD_DIR/ocaml_to_c.ml"
cp "$SCRIPT_DIR/emit_lemmas_wrapper.ml" "$BUILD_DIR/emit_lemmas_wrapper.ml"
cp "$SCRIPT_DIR/emit_tv_ocaml.ml" "$BUILD_DIR/emit_tv_ocaml.ml"
ocamlopt -I +compiler-libs ocamlcommon.cmxa "$BUILD_DIR/ocaml_to_c.ml" -o "$BUILD_DIR/ocaml_to_c"
ocamlopt "$BUILD_DIR/emit_lemmas_wrapper.ml" -o "$BUILD_DIR/emit_lemmas_wrapper"
ocamlopt -I "$BUILD_DIR" "$BUILD_DIR/ptlf_extracted.cmx" "$BUILD_DIR/emit_tv_ocaml.ml" -o "$BUILD_DIR/emit_tv_ocaml"
OUT_SIMD="$ROOT_DIR/ggml/src/ptlf/ptlf_extracted_simd.h"
"$BUILD_DIR/ocaml_to_c" "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OUT_H" "$OUT_SIMD"
OUT_LEMMAS="$ROOT_DIR/ggml/src/ptlf/ptlf_lemmas.h"
OUT_TV="$ROOT_DIR/ggml/src/ptlf/ptlf_lemmas_tv.h"
"$BUILD_DIR/emit_lemmas_wrapper" "$OUT_LEMMAS"
"$BUILD_DIR/emit_tv_ocaml" "$OUT_TV"

# 4. Verify zero float / double / int64_t in emitted C99 code
for hdr in "$OUT_H" "$OUT_SIMD" "$OUT_LEMMAS" "$OUT_TV"; do
  if grep -E '\b(float|double|int64_t|uint64_t)\b' "$hdr" | grep -vE '^\s*/\*'; then
    echo "ERROR: forbidden float/double/64-bit type found in $hdr" >&2
    exit 1
  fi
done

# 5. Verify strict C99 and C++17 compilation (both AVX2 and scalar)
gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_H"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_H"
gcc -std=c99 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
g++ -std=c++17 -mavx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_SIMD"
gcc -std=c99 -mno-avx2 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_SIMD"
gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c "$OUT_LEMMAS"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -I"$ROOT_DIR/ggml/src/ptlf" -x c++ "$OUT_LEMMAS"

echo "OK: Rocq -> OCaml -> C99+SIMD emitted and verified: $OUT_H + $OUT_SIMD + $OUT_LEMMAS + $OUT_TV"
