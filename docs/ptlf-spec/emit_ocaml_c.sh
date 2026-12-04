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
SPEC_FILES="ptlf_trib.v ptlf16.v ptlf_hadamard.v ptlf_mformats.v ptlf_quant.v ptlf_ops.v ptlf_kernels.v ptlf_amx_epilogue.v ptlf_extract.v"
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

# 3. Compile OCaml-to-C99 transpiler (using OCaml compiler-libs) and emit header
cp "$SCRIPT_DIR/ocaml_to_c.ml" "$BUILD_DIR/ocaml_to_c.ml"
ocamlopt -I +compiler-libs ocamlcommon.cmxa "$BUILD_DIR/ocaml_to_c.ml" -o "$BUILD_DIR/ocaml_to_c"
"$BUILD_DIR/ocaml_to_c" "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OUT_H"

# 4. Verify zero float / double / int64_t in emitted C99 code
if grep -E '\b(float|double|int64_t|uint64_t)\b' "$OUT_H" | grep -vE '^\s*/\*'; then
  echo "ERROR: forbidden float/double/64-bit type found in $OUT_H" >&2
  exit 1
fi

# 5. Verify strict C99 and C++17 compilation
gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -x c "$OUT_H"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -x c++ "$OUT_H"

echo "OK: Rocq -> OCaml -> C99 emitted and verified: $OUT_H"
