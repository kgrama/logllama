/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_simd.h -- Declaration-only C ABI header for PTLF SIMD kernels.
 *
 * All implementations are compiled directly from Rocq/MIR to ELF64
 * machine code (.o) by docs/ptlf-spec/emit_mc.sh (zero C bodies).
 * ===================================================================== */
#ifndef PTLF_SIMD_H
#define PTLF_SIMD_H
#include "ptlf_lemmas.h"
#include "ptlf_extracted_simd.h"
#include <stdlib.h>
#include <string.h>

typedef struct { int32_t sum; int32_t q; } ptlf_acc_t;

#ifdef __cplusplus
extern "C" {
#endif
extern void ptlf_m32_mixed_rel_prod_vec(uint16_t * out, int Bw, int Ba, const uint8_t * ws, const uint8_t * as_, size_t n);
extern void ptlf_p16_mul_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n);
extern void ptlf_p16_div_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n);
extern void ptlf_p16_div_scalar_vec(uint16_t * dst, const uint16_t * a, uint16_t s, size_t n);
extern void ptlf_p16_mul_scalar_vec(uint16_t * dst, const uint16_t * a, uint16_t s, size_t n);
extern void ptlf_p16_relu_vec(uint16_t * dst, const uint16_t * src, size_t n);
extern void ptlf_p16_neg_vec(uint16_t * dst, const uint16_t * src, size_t n);
extern void ptlf_p16_add_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n);
extern void ptlf_p16_sub_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n);
extern void ptlf_p16_exp_vec(uint16_t * dst, const uint16_t * src, size_t n);
extern void ptlf_p16_silu_vec(uint16_t * dst, const uint16_t * src, size_t n);
extern void ptlf_p16_swiglu_vec(uint16_t * dst, const uint16_t * gate, const uint16_t * up, size_t n);
extern void ptlf_fwht32_vec(uint16_t * v);
extern uint16_t ptlf_p16_max_r_vec_simd(const uint16_t * v, size_t n);
extern int32_t ptlf_p16_sum_block_acc(const uint16_t * v, size_t n, uint16_t r_max, int32_t * out_q);
extern void ptlf_acc_merge(ptlf_acc_t * acc, int32_t c_sum, int32_t c_q);
extern uint16_t ptlf_acc_finish(ptlf_acc_t acc);
extern uint16_t ptlf_p16_sum_block256_rmax_vec(const uint16_t * v, size_t n, uint16_t r_max);
extern uint16_t ptlf_p16_sum_block256_vec(const uint16_t * v, size_t n);
extern uint16_t ptlf_p16_sum32_vec(const uint16_t * v);
extern uint16_t ptlf_p16_sum_n_vec(const uint16_t * v, size_t n);
extern void ptlf_p16_softmax_vec(uint16_t * dst, const uint16_t * x, size_t n);
extern uint16_t ptlf_p16_dot_vec(const uint16_t * w, const uint16_t * x, size_t n);
extern void ptlf_p16_gemv(uint16_t * dst, const uint16_t * W, const uint16_t * x, size_t n_rows, size_t n_cols, size_t r0, size_t r1);
extern int ptlf_p16_block32_to_i16(int16_t * dst32, const uint16_t * src, size_t len, int32_t * out_q);
extern int32_t ptlf_dot32_i16_vec(const int16_t * a, const int16_t * b);
extern void ptlf_p16_gemm_blas(uint16_t * dst, const uint16_t * W, const uint16_t * X, size_t n_rows, size_t n_cols, size_t n_tokens, size_t r0, size_t r1);
extern void ptlf_p16_gemm(uint16_t * dst, const uint16_t * W, const uint16_t * X, size_t n_rows, size_t n_cols, size_t n_tokens, size_t r0, size_t r1);
extern int32_t ptlf_mant_poly3_s32(int32_t k);
extern int32_t ptlf_scale_down_binexp_s32(int32_t s, int32_t d);
extern void ptlf_fwht32_i32_simd(int32_t * v);
extern void ptlf_decode_rot_fx_vec_simd(int32_t * dst_fx, const uint16_t * src_p16, size_t n, int32_t q_max_u);
extern void ptlf_decode_rot_fx_exact_vec_simd(int32_t * dst_fx, const uint16_t * src_p16, size_t n, int32_t q_max_u, int pre_sh);
extern void ptlf_mirror_sign32_p16(uint16_t tmp[32], const uint16_t * src, size_t len);
extern void ptlf_pad_rot32_simd(uint16_t * rot32, const uint16_t * src, size_t len);
extern void ptlf_pad_rot32_exact(uint16_t * rot32, const uint16_t * src, size_t len);
extern void ptlf_pack_poly_blk_u32(uint32_t * dst_u32, const int32_t qv[32], int B);
extern void ptlf_rot32_to_m9_act_simd(uint32_t * dst_u32, int16_t * dst_i16, uint16_t * out_sc, const uint16_t * src, size_t len);
extern void ptlf_quant32_exact_b8_all(int32_t qv[32], const int32_t fx[32], int32_t max_abs, int B);
extern void ptlf_rot32_to_m_exact(uint32_t * dst_u32, uint16_t * out_sc, uint16_t * out_res32, const uint16_t * src, size_t len, int B);
extern void ptlf_quant32_exact_m7_i8_simd(int8_t * dst_i8, const int32_t hm[32], int32_t max_abs);
extern void ptlf_already_rot32_to_m9_simd(int16_t * dst_i16, uint16_t * out_sc, const uint16_t * rot32);
extern void ptlf_m9_dequant_block_p16(uint16_t * dst, const int16_t * xq, uint16_t xsc, size_t len);
extern void ptlf_unrot32_p16_simd(uint16_t * dst, const uint16_t * rot32);
extern void ptlf_m9_block_add_simd(int16_t * dst_i16, uint16_t * out_sc, const int16_t * aq, uint16_t asc, const int16_t * bq, uint16_t bsc);
extern void ptlf_m9_pack_hmodes_from_m9_simd(int16_t * dst_hi16, uint16_t * dst_hsc, const int16_t * x_i16, const uint16_t * x_sc, size_t nb, size_t nb_pow2, int k_pow2);
extern void ptlf_m9_to_i8_block_simd(int8_t * dst_i8, const int16_t * src_i16);
extern void ptlf_m9_compute_rel_scales_simd(int16_t * x_rel, int16_t * out_tok_q, uint16_t * out_tok_nz, const uint16_t * x_sc, size_t nb);
extern uint16_t ptlf_m_q8_encode_hsum(int32_t hsum, int32_t r_bias, int32_t sh_tot);
extern void ptlf_unpack_poly_m9_i16_simd(int16_t * dst32, const uint32_t * u);
extern void ptlf_unpack_poly_i8_simd(int8_t * dst32, const uint32_t * u, int B);
extern void ptlf_unpack_tile4_poly_m9_i16(int16_t * dst_tile, const uint32_t * wu32_tile, size_t nb);
extern void ptlf_unpack_tile4_poly_i8(int8_t * dst_tile, const uint32_t * wu32_tile, size_t nb, int B);
extern int32_t ptlf_dot32_i16_i8_raw_simd(const int16_t * x_i16, const int8_t * w_i8);
extern int32_t ptlf_q8_row1_i16_simd(const int16_t * wi16_base, const int16_t * wrel_base, size_t blk_stride, const int16_t * xi16, const int16_t * xrel, size_t nb, int sh_chunk);
extern int32_t ptlf_q8_row1_i8_simd(const int8_t * wi8_base, const int16_t * wrel_base, size_t blk_stride, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern int32_t ptlf_q8_row1_poly_i16_simd(int B, const uint32_t * wu32_base, const int16_t * wrel_base, size_t blk_stride, const int16_t * xi16, const int16_t * xrel, size_t nb, int sh_chunk);
extern int32_t ptlf_q8_row1_poly_i8_simd(int B, const uint32_t * wu32_base, const int16_t * wrel_base, size_t blk_stride, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern uint16_t ptlf_m9_dot_q8_simd(const int16_t * ax_i16, const int16_t * a_rel, int16_t a_q, uint16_t a_nz, const int16_t * bx_i16, const int16_t * b_rel, int16_t b_q, uint16_t b_nz, size_t nb);
extern uint16_t ptlf_m9_dot_poly_q8_simd(const uint32_t * ku32, const int16_t * k_rel, int16_t k_q, uint16_t k_nz, const int16_t * qi16, const int16_t * q_rel, int16_t q_q, uint16_t q_nz, size_t nb);
extern uint16_t ptlf_m9_rms_scale_q8_simd(uint16_t eps, const int16_t * x_i16, const int16_t * x_rel, int16_t tok_q, uint16_t tok_nz, size_t nb, size_t n_elems);
extern void ptlf_m9_wsum_v_poly_chunk_simd(int32_t va_tot[32], const uint32_t * const * v_ptrs, const int16_t * pv_rel, size_t n_ctx, int sh_v);
extern void ptlf_m9_wsum_v_i16_chunk_simd(int32_t va_tot[32], const int16_t * const * v_ptrs, const int16_t * pv_rel, size_t n_ctx, int sh_v);
extern void ptlf_zpad_rot32_to_m9_simd(int16_t * dst_i16, uint16_t * out_sc, const uint16_t * src, size_t len);
extern void ptlf_had32_fwd32_exact_simd(uint16_t * dst32, const uint16_t * src32, uint16_t c5);
extern void ptlf_had32_inv32_exact_simd(uint16_t * dst32, const uint16_t * rot32, uint16_t c5);
extern void ptlf_opt_m7_unpack32_simd(int8_t dst32[32], const uint32_t qu32[8]);
extern void ptlf_opt_m7_pack32_simd(uint32_t qu32[8], const int32_t qv[32]);
extern void ptlf_q8_tile4x2_raw_i16_simd(int32_t out_hsum[2][4], int B, const int16_t * wi16_tile, const int16_t * wrel_tile, const int16_t * xi16_0, const int16_t * xrel_0, const int16_t * xi16_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x1_raw_i16_simd(int32_t out_hsum[4], int B, const int16_t * wi16_tile, const int16_t * wrel_tile, const int16_t * xi16, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x2_raw_i8_simd(int32_t out_hsum[2][4], const int8_t * wi8_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x1_raw_i8_simd(int32_t out_hsum[4], const int8_t * wi8_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x2_poly_i16_simd(int32_t out_hsum[2][4], int B, const uint32_t * wu32_tile, const int16_t * wrel_tile, const int16_t * xi16_0, const int16_t * xrel_0, const int16_t * xi16_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x1_poly_i16_simd(int32_t out_hsum[4], int B, const uint32_t * wu32_tile, const int16_t * wrel_tile, const int16_t * xi16, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_isa_tile4x2_m7(int32_t out_hsum[2][4], const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_isa_tile4x2_m5(int32_t out_hsum[2][4], const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_isa_tile4x2_m3(int32_t out_hsum[2][4], const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_isa_tile4x1_m7(int32_t out_hsum[4], const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_isa_tile4x1_m5(int32_t out_hsum[4], const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_isa_tile4x1_m3(int32_t out_hsum[4], const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x2_poly_i8_simd(int32_t out_hsum[2][4], int B, const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x1_poly_i8_simd(int32_t out_hsum[4], int B, const uint32_t * wu32_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_isa_amx_u8_bias128_b32(uint8_t * dst32, const int8_t * src32);
extern void ptlf_isa_amx_pack_b16_k32(int8_t * dst512, int32_t wsum128[16], const int8_t * r0_3, const int8_t * r4_7, const int8_t * r8_11, const int8_t * r12_15);
extern void ptlf_isa_amx_gemm_16x16_fallback(int32_t out_hsum[16][16], const uint8_t * a_u8_panel, const int16_t * a_rel_panel, const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel, size_t nb, int sh_chunk);
extern void ptlf_isa_amx_gemv_16x1_fallback(int32_t out_hsum[16], const uint8_t * a_u8, const int16_t * a_rel, const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel, size_t nb, int sh_chunk);
extern void ptlf_isa_m2_bitnet_pack_tile4(uint32_t * bp_tile, const int8_t * w_tile4, size_t nb);
extern void ptlf_isa_m2_bitnet_gemv_4x1_fallback(int32_t out_hsum[4], const uint32_t * bp_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_isa_swar2_pack_tile4_i16(int16_t * dst_tile, const int8_t * w_tile4, size_t nb, int g);
extern void ptlf_isa_swar2_pack_tile4_i32(int32_t * dst_tile, const int8_t * w_tile4, size_t nb);
extern void ptlf_q8_tile4x1_swar2_i16_simd(int32_t out_hsum[4], int B, const int16_t * swar2_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x2_swar2_i16_simd(int32_t out_hsum[2][4], int B, const int16_t * swar2_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x1_swar2_m5_simd(int32_t out_hsum[4], const int32_t * swar2_tile, const int16_t * wrel_tile, const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_q8_tile4x2_swar2_m5_simd(int32_t out_hsum[2][4], const int32_t * swar2_tile, const int16_t * wrel_tile, const int8_t * xi8_0, const int16_t * xrel_0, const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
#ifdef __cplusplus
}
#endif

static inline void ptlf_isa_amx_gemm_16x16(
        int32_t out_hsum[16][16],
        const uint8_t * a_u8_panel, const int16_t * a_rel_panel,
        const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel,
        size_t nb, int sh_chunk) {
    if (ptlf_isa_amx_gemm_16x16_fast(out_hsum, a_u8_panel, a_rel_panel, b_amx_panel, b_wsum128_panel, b_rel_panel, nb, sh_chunk)) {
        return;
    }
    ptlf_isa_amx_gemm_16x16_fallback(out_hsum, a_u8_panel, a_rel_panel, b_amx_panel, b_wsum128_panel, b_rel_panel, nb, sh_chunk);
}

static inline void ptlf_isa_amx_gemv_16x1(
        int32_t out_hsum[16],
        const uint8_t * a_u8, const int16_t * a_rel,
        const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel,
        size_t nb, int sh_chunk) {
    if (ptlf_isa_amx_gemv_16x1_fast(out_hsum, a_u8, a_rel, b_amx_panel, b_wsum128_panel, b_rel_panel, nb, sh_chunk)) {
        return;
    }
    ptlf_isa_amx_gemv_16x1_fallback(out_hsum, a_u8, a_rel, b_amx_panel, b_wsum128_panel, b_rel_panel, nb, sh_chunk);
}

static inline void ptlf_isa_m2_bitnet_gemv_4x1(
        int32_t out_hsum[4],
        const uint32_t * bp_tile, const int16_t * wrel_tile,
        const int8_t * xi8, const int16_t * xrel,
        size_t nb, int sh_chunk) {
    if (ptlf_isa_m2_bitnet_gemv_4x1_fast(out_hsum, bp_tile, wrel_tile, xi8, xrel, nb, sh_chunk)) {
        return;
    }
    ptlf_isa_m2_bitnet_gemv_4x1_fallback(out_hsum, bp_tile, wrel_tile, xi8, xrel, nb, sh_chunk);
}

#endif /* PTLF_SIMD_H */
