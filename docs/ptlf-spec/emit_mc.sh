#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#
# Direct pipeline: Rocq proofs -> Extraction (OCaml) -> ptlf_mc -> raw ELF64 .o (zero C compiler, zero assembler).
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${PTLF_ROCQ_CACHE:-/tmp/ptlf-rocq-cache}"
MC_DIR="$SCRIPT_DIR/mc"
OBJ_DIR="$ROOT_DIR/ggml/src/ptlf/obj"

mkdir -p "$BUILD_DIR" "$OBJ_DIR"

# 1. Ensure Rocq extraction is up to date (reuses cache in $BUILD_DIR)
SPEC_FILES="ptlf_trib.v ptlf16.v ptlf_hadamard.v ptlf_mformats.v ptlf_quant.v ptlf_shannon.v ptlf_ops.v ptlf_kernels.v ptlf_amx_epilogue.v ptlf_graph_ffn.v ptlf_graph_attn.v ptlf_radix_kv.v ptlf_altup_ple.v ptlf_radix_kv_altup.v ptlf_log_lut.v ptlf_pure_log.v ptlf_loader.v ptlf_simd_isa.v ptlf_isa_amx.v ptlf_isa_neon_adv.v ptlf_isa_m2_bitnet.v ptlf_swar_guard.v ptlf_lmhead_tg.v ptlf_infer_cost.v ptlf_train_cost.v ptlf_stateless_train.v ptlf_train.v ptlf_train_amx_moe_ssm.v ptlf_oracle.v ptlf_forward_verified.v ptlf_extract.v"
for f in $SPEC_FILES; do
  if [ ! -f "$BUILD_DIR/$f" ] || ! cmp -s "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"; then
    cp "$SCRIPT_DIR/$f" "$BUILD_DIR/$f"
  fi
done

cd "$BUILD_DIR"
dirty=0
for f in $SPEC_FILES; do
  vo="${f%.v}.vo"
  if [ "$dirty" -eq 1 ] || [ ! -f "$vo" ] || [ "$f" -nt "$vo" ] || [ ! -f ptlf_extracted.ml ]; then
    rocq compile -Q . PTLF "$f"
    dirty=1
  fi
done

# 2. Build direct machine-code compiler (ptlf_mc)
for f in elf64.ml mir.ml opt_mir.ml regalloc.ml frontend_ast.ml mc_lemmas.ml mc_block_isa.ml mc_loader.ml mc_simd.ml mc_simd_quant.ml mc_simd_gemm.ml mc_simd_tiles.ml mc_train.ml mc_graph.ml mc_diffusion.ml mc_oracle.ml mc_ffn.ml mc_graph_fused.ml mc_attn.ml enc_x86_64.ml enc_aarch64.ml abi_header.ml ptlf_mc.ml; do
  cp "$MC_DIR/$f" "$BUILD_DIR/$f"
done

ocamlopt -I +compiler-libs ocamlcommon.cmxa \
  "$BUILD_DIR/elf64.ml" \
  "$BUILD_DIR/mir.ml" \
  "$BUILD_DIR/opt_mir.ml" \
  "$BUILD_DIR/regalloc.ml" \
  "$BUILD_DIR/frontend_ast.ml" \
  "$BUILD_DIR/mc_lemmas.ml" \
  "$BUILD_DIR/mc_block_isa.ml" \
  "$BUILD_DIR/mc_simd.ml" \
  "$BUILD_DIR/mc_simd_quant.ml" \
  "$BUILD_DIR/mc_simd_gemm.ml" \
  "$BUILD_DIR/mc_simd_tiles.ml" \
  "$BUILD_DIR/mc_loader.ml" \
  "$BUILD_DIR/mc_train.ml" \
  "$BUILD_DIR/mc_graph.ml" \
  "$BUILD_DIR/mc_diffusion.ml" \
  "$BUILD_DIR/mc_oracle.ml" \
  "$BUILD_DIR/mc_ffn.ml" \
  "$BUILD_DIR/mc_graph_fused.ml" \
  "$BUILD_DIR/mc_attn.ml" \
  "$BUILD_DIR/enc_x86_64.ml" \
  "$BUILD_DIR/enc_aarch64.ml" \
  "$BUILD_DIR/abi_header.ml" \
  "$BUILD_DIR/ptlf_mc.ml" \
  -o "$BUILD_DIR/ptlf_mc"

# 3. Emit raw ELF64 .o objects for all 4 target ISAs directly from Rocq-extracted OCaml
OUT_ABI="$ROOT_DIR/ggml/src/ptlf/ptlf_extracted.h"
OUT_LEM="$ROOT_DIR/ggml/src/ptlf/ptlf_lemmas.h"
"$BUILD_DIR/ptlf_mc" x86_64-avx2       "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OBJ_DIR/ptlf_extracted_x86_64_avx2.o" "$OUT_ABI" "$OUT_LEM"
"$BUILD_DIR/ptlf_mc" x86_64-avx512-amx "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OBJ_DIR/ptlf_extracted_x86_64_avx512_amx.o"
"$BUILD_DIR/ptlf_mc" aarch64-neon      "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OBJ_DIR/ptlf_extracted_aarch64_neon.o"
"$BUILD_DIR/ptlf_mc" aarch64-i8mm      "$BUILD_DIR/ptlf_extracted.mli" "$BUILD_DIR/ptlf_extracted.ml" "$OBJ_DIR/ptlf_extracted_aarch64_i8mm.o"

# 4. Validate ELF64 structure and disassembly (zero bad opcodes)
for obj in "$OBJ_DIR/ptlf_extracted_x86_64_avx2.o" "$OBJ_DIR/ptlf_extracted_x86_64_avx512_amx.o"; do
  readelf -h "$obj" >/dev/null
  readelf -S "$obj" >/dev/null
  bad=$(objdump -d "$obj" | grep -c "(bad)" || true)
  if [ "$bad" -ne 0 ]; then
    echo "ERROR: $bad bad opcode(s) in $obj" >&2
    exit 1
  fi
done
bad_m2b=$(objdump -d "$OBJ_DIR/ptlf_extracted_x86_64_avx512_amx.o" | grep -c "vpmovm2b" || true)
if [ "$bad_m2b" -ne 0 ]; then
  echo "ERROR: $bad_m2b accidental vpmovm2b opcode(s) in AVX-512 object (expected vpmovm2w)" >&2
  exit 1
fi
for obj in "$OBJ_DIR/ptlf_extracted_aarch64_neon.o" "$OBJ_DIR/ptlf_extracted_aarch64_i8mm.o"; do
  readelf -h "$obj" | grep -q "AArch64"
  readelf -S "$obj" >/dev/null
done

# 5. Verify all 6 model-class specs + 192 per-architecture model specs
sh "$SCRIPT_DIR/verify_models.sh"

echo "OK: Direct Rocq -> ELF64 machine code emitted and verified for all 4 ISAs in $OBJ_DIR"
