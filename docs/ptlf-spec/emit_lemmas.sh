#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
# Compile the PTLF Rocq specs and emit ptlf_lemmas.h + ptlf_lemmas_tv.h.
# usage: emit_lemmas.sh [out_dir]   (default: ggml/src/ptlf)
set -e

spec_dir=$(cd "$(dirname "$0")" && pwd)
out_dir=${1:-$spec_dir/../../ggml/src/ptlf}
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

cp "$spec_dir"/*.v "$build_dir"/
cd "$build_dir"
for f in ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant ptlf_ops ptlf_kernels ptlf_graph_ffn ptlf_graph_attn ptlf_radix_kv ptlf_loader ptlf_kernel ptlf_cprint ptlf_cast ptlf_shannon ptlf_train ptlf_moe ptlf_moe_proofs ptlf_gemma4 ptlf_deltanet ptlf_amx_epilogue ptlf_simd_isa ptlf_m3_top4 ptlf_attn_sinks_glu ptlf_rope_partial ptlf_altup_ple ptlf_exp_consts ptlf_train_amx_moe_ssm ptlf_cuda_proofs; do
    rocq compile -Q . PTLF "$f.v"
done
rocq compile -Q . PTLF ptlf_clemmas.v > emit.out
rocq compile -Q . PTLF ptlf_moe_proofs.v
rocq compile -Q . PTLF ptlf_csimd.v >> emit.out
rocq compile -Q . PTLF ptlf_cgraph.v >> emit.out
rocq compile -Q . PTLF ptlf_ctrain.v >> emit.out
rocq compile -Q . PTLF ptlf_ccuda.v >> emit.out

mkdir -p "$out_dir"
awk -v dir="$out_dir" '
function flush() { if (has && held != "") print held > f; if (f != "") close(f); has = 0 }
/^@@FILE / { flush(); f = dir "/" $2; printf "" > f; next }
{ if (has) print held > f; held = $0; has = 1 }
END { flush() }
' emit.out
