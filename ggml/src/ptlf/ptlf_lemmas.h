/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_lemmas.h -- Declaration-only ABI header for direct-MC PTLF lemmas.
 *
 * AUTO-GENERATED via: Rocq -> ptlf_mc -> raw ELF64 .o.
 * ZERO C function bodies: all implementations are linked directly from
 * ggml/src/ptlf/obj/ptlf_extracted_<target>.o.
 * ===================================================================== */
#ifndef PTLF_LEMMAS_H
#define PTLF_LEMMAS_H

#include <stddef.h>
#include <stdint.h>
#include "ptlf_extracted.h"

#define PTLF_RUNGS16 256
#define PTLF_BIAS16 16384
#define PTLF_SIGN16 32768
#define PTLF_CODE_MAX16 32767
#define PTLF_ONE16 16384
#define PTLF_CORR_BPW 7
#define PTLF_ADD_CUTOFF 14
#define PTLF_INV_LN_T16 16592
#define PTLF_LOG_ADD_CUTOFF 2848
#define PTLF_HAD32_SIGN_MASK 2272753800u

typedef struct {
    uint8_t neg;
    uint8_t mag;
} ptlf_m32_elem_t;

typedef struct {
    uint16_t scale;
    uint8_t len;
    uint8_t qs[32];
} ptlf_m32_block_t;

typedef struct {
    uint16_t scale;
    uint8_t len;
    uint8_t qs[16];
} ptlf_m32_block4_t;

typedef struct {
    ptlf_m32_block_t blk;
    uint16_t corr_rot[32];
} ptlf_m7_1blk_t;

typedef struct {
    ptlf_m7_1blk_t k;
    ptlf_m7_1blk_t v;
} ptlf_kv_entry_1blk_t;

typedef enum {
    PTLF_ROLE_NORM_1D = 0,
    PTLF_ROLE_TENSOR_3D = 1,
    PTLF_ROLE_ALTUP = 2,
    PTLF_ROLE_MOE = 3,
    PTLF_ROLE_EMBED = 4,
    PTLF_ROLE_LMHEAD = 5,
    PTLF_ROLE_LORA = 6,
    PTLF_ROLE_LINEAR_2D = 7,
} ptlf_role_t;

#ifdef __cplusplus
extern "C" {
#endif

extern ptlf_m32_elem_t m32_make_elem(uint8_t neg, uint8_t mag);
extern uint8_t m32_pack_u8(ptlf_m32_elem_t q);
extern ptlf_m32_elem_t m32_unpack_u8(uint8_t b);
extern ptlf_m32_elem_t m32_get_u4(const uint8_t * qs4, size_t i);
extern void m32_set_u4(uint8_t * qs4, size_t i, ptlf_m32_elem_t q);

extern uint16_t p16_code_r(uint16_t c);
extern int p16_code_neg(uint16_t c);
extern int32_t p16_q(int32_t e);
extern int32_t p16_k(int32_t e);
extern int32_t p16_div_rnd(int32_t num, int32_t den);
extern const int32_t * p16_mant_table(void);
extern const int32_t * p16_inv_q_table(void);
extern uint16_t p16_encode_mant(int neg, int32_t q_out, int32_t s);
extern uint16_t p16_neg(uint16_t c);
extern uint16_t p16_relu(uint16_t c);
extern uint16_t p16_combine_ge(int neg1, uint16_t r1, int same_sign, uint16_t r2);
extern uint16_t p16_add(uint16_t c1, uint16_t c2);
extern uint16_t p16_sub(uint16_t c1, uint16_t c2);
extern uint16_t p16_mul(uint16_t c1, uint16_t c2);
extern uint16_t p16_div(uint16_t c1, uint16_t c2);
extern uint16_t p16_shift_rung(int32_t dq, uint16_t c);
extern uint16_t p16_sqrt(uint16_t c);
extern uint16_t p16_rsqrt(uint16_t c);
extern uint16_t p16_exp(uint16_t c);
extern uint16_t p16_sigmoid(uint16_t c);
extern uint16_t p16_silu(uint16_t c);
extern uint16_t p16_swiglu(uint16_t gate, uint16_t up);
extern uint16_t p16_of_pos_int(int32_t n);
extern uint16_t p16_ln(uint16_t c);
extern uint16_t p16_softplus(uint16_t x);
extern uint16_t p16_inv_sqrt_dim(int32_t d);
extern int p16_le_signed(uint16_t a, uint16_t b);
extern int32_t had_trib_exp_c(int k);
extern uint16_t had_trib_corr_c(int k);
extern ptlf_m32_elem_t m32_quant_elem(int B, uint16_t s_B, uint16_t c);
extern uint16_t m32_dequant_elem(int B, uint16_t s_B, ptlf_m32_elem_t q);
extern uint16_t m32_mixed_rel_prod(int Bw, int Ba, ptlf_m32_elem_t qw, ptlf_m32_elem_t qa);

extern void ptlf_sqrt(uint16_t * dst, const uint16_t * src, size_t n);
extern void ptlf_rsqrt(uint16_t * dst, const uint16_t * src, size_t n);
extern int32_t ptlf_rung_delta(int dq);
extern void ptlf_shift_rung(uint16_t * dst, const uint16_t * src, size_t n, int32_t dq);
extern uint16_t p16_sum_kahan(const uint16_t * v, size_t n);
extern uint16_t p16_sum_block256(const uint16_t * v, size_t n);
extern uint16_t p16_sum_n(const uint16_t * v, size_t n);
extern uint16_t p16_sum32(const uint16_t * v);
extern void p16_fwht(int k, uint16_t * v);
extern void p16_pad_rot32(uint16_t * rot32, const uint16_t * src, size_t len);
extern void p16_block_rot(uint16_t * v, size_t n);
extern uint16_t p16_parseval_block_dot(const uint16_t * w, const uint16_t * a, size_t n);
extern uint16_t m32_mixed_block_dot_corr(int Bw, int Ba, const ptlf_m32_block_t * wb, const ptlf_m32_block_t * ab, const uint16_t * wc, const uint16_t * ac);
extern uint16_t m32_mixed_block4_dot_corr(int Bw, int Ba, const ptlf_m32_block4_t * wb, const ptlf_m32_block_t * ab, const uint16_t * wc, const uint16_t * ac);
extern void vk_rmsnorm(uint16_t * dst, uint16_t eps, const uint16_t * gamma, const uint16_t * x, size_t n);
extern void vk_layernorm(uint16_t * dst, uint16_t eps, const uint16_t * gamma, const uint16_t * beta, const uint16_t * x, size_t n);
extern void vk_softmax(uint16_t * dst, const uint16_t * x, size_t n);
extern void vk_rope(uint16_t * dst, const uint16_t * angles, const uint16_t * x, size_t n);
extern uint16_t p16_max_r_vec(const uint16_t * v, size_t n);
extern void m7_of_rot_1blk(ptlf_m7_1blk_t * out, const uint16_t * rot, size_t n);
extern void m7_pack_1blk(ptlf_m7_1blk_t * out, const uint16_t * v, size_t n);
extern void m7_rot_coeffs_1blk(uint16_t * dst, const ptlf_m7_1blk_t * x);
extern void m7_add_1blk(ptlf_m7_1blk_t * dst, const ptlf_m7_1blk_t * x, const ptlf_m7_1blk_t * y);
extern uint16_t m7_dot_1blk(const ptlf_m7_1blk_t * x, const ptlf_m7_1blk_t * y);
extern uint16_t m7_rms_scale_1blk(uint16_t eps, const ptlf_m7_1blk_t * x);
extern void m7_wsum_1blk(ptlf_m7_1blk_t * dst, const uint16_t * ps, const ptlf_kv_entry_1blk_t * cache, size_t n_tok);
extern int ptlf_select_bpw(int B_user, int rank, ptlf_role_t role);

#ifdef __cplusplus
}
#endif

#endif /* PTLF_LEMMAS_H */
