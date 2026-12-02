#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
# Build the PTLF spec and write the printed kernel headers.
# usage: emit_kernels.sh [out_dir]   (default: ggml/src/ptlf)
set -e

spec_dir=$(cd "$(dirname "$0")" && pwd)
out_dir=${1:-$spec_dir/../../ggml/src/ptlf}
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

cp "$spec_dir"/*.v "$build_dir"/
cd "$build_dir"
for f in ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant ptlf_ops ptlf_kernel ptlf_cprint; do
    coqc -Q . PTLF "$f.v"
done
coqc -Q . PTLF ptlf_emit.v > emit.out

mkdir -p "$out_dir"

# each file text ends with one empty line from the Rocq message printer, drop it
awk -v dir="$out_dir" '
function flush() { if (has && held != "") print held > f; if (f != "") close(f); has = 0 }
/^@@FILE / { flush(); f = dir "/" $2; printf "" > f; next }
{ if (has) print held > f; held = $0; has = 1 }
END { flush() }
' emit.out
