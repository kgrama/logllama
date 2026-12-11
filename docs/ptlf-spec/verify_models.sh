#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#
# Verify all model-class Coq specs (ptlf_model_*.v) and per-architecture specs (models/*.v).
# Uses incremental .vo caching in $PTLF_ROCQ_CACHE and parallel compilation across CPU cores.
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${PTLF_ROCQ_CACHE:-/tmp/ptlf-rocq-cache}"
MODELS_BUILD="$BUILD_DIR/models"
mkdir -p "$BUILD_DIR" "$MODELS_BUILD"

# 1. Sync prerequisite base + model-class specs
BASE_FILES="ptlf_trib.v ptlf16.v ptlf_hadamard.v ptlf_mformats.v ptlf_quant.v ptlf_shannon.v ptlf_ops.v ptlf_kernels.v ptlf_amx_epilogue.v ptlf_graph_ffn.v ptlf_graph_attn.v ptlf_radix_kv.v ptlf_altup_ple.v ptlf_radix_kv_altup.v ptlf_log_lut.v ptlf_pure_log.v ptlf_oracle.v ptlf_loader.v ptlf_moe.v ptlf_moe_proofs.v ptlf_deltanet.v ptlf_attn_sinks_glu.v ptlf_model_common.v ptlf_model_dense.v ptlf_model_sandwich.v ptlf_model_moe.v ptlf_model_recurrent.v ptlf_model_features.v"

for f in $BASE_FILES; do
  if [ ! -f "$BUILD_DIR/$f" ] || ! cmp -s "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"; then
    cp "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"
  fi
done

cd "$BUILD_DIR"
dirty=0
for f in $BASE_FILES; do
  vo="${f%.v}.vo"
  if [ "$dirty" -eq 1 ] || [ ! -f "$vo" ] || [ "$f" -nt "$vo" ]; then
    rocq compile -Q . PTLF "$f"
    dirty=1
  fi
done

# 2. Sync per-model specs and compile any dirty/missing ones in parallel
JOBS="$(nproc 2>/dev/null || echo 4)"
TODO=""
COUNT=0
for src in "$SCRIPT_DIR"/models/*.v; do
  base="$(basename "$src")"
  dst="$MODELS_BUILD/$base"
  vo="$MODELS_BUILD/${base%.v}.vo"
  COUNT=$((COUNT + 1))
  if [ ! -f "$dst" ] || ! cmp -s "$src" "$dst"; then
    cp "$src" "$dst"
  fi
  if [ "$dirty" -eq 1 ] || [ ! -f "$vo" ] || [ "$dst" -nt "$vo" ]; then
    TODO="$TODO $dst"
  fi
done

if [ -n "$TODO" ]; then
  printf '%s\n' $TODO | xargs -n 1 -P "$JOBS" rocq compile -Q "$BUILD_DIR" PTLF -Q "$MODELS_BUILD" PTLF.models
fi

# 3. Ensure zero Admitted or Axiom across all model specs
if grep -rnE '^\s*(Admitted\.|Axiom\s)' "$SCRIPT_DIR"/ptlf_model_*.v "$SCRIPT_DIR"/models/*.v >/dev/null 2>&1; then
  echo "ERROR: Admitted or Axiom found in model specs!" >&2
  grep -rnE '^\s*(Admitted\.|Axiom\s)' "$SCRIPT_DIR"/ptlf_model_*.v "$SCRIPT_DIR"/models/*.v >&2
  exit 1
fi

echo "OK: verified 6 model-class specs + $COUNT per-architecture model specs (zero Admitted/Axiom)"
