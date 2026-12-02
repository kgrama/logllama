// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// SIMD-vectorized hot inner loops for mixed-m m32 block products (AVX2, NEON, scalar).
// Branchless, zero gather, zero scatter, zero shuffle.
#pragma once

#include "ptlf_lemmas.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Vectorized branchless mixed-m (Bw, Ba) relative element product:
// Computes out[i] = m32_mixed_rel_prod(Bw, Ba, ws[i], as_[i]) for i in [0, n)
// using 16-bit SIMD lanes (no branches, no gather/scatter/shuffle).
static inline void ptlf_m32_mixed_rel_prod_vec(
        uint16_t * out, int Bw, int Ba,
        const ptlf_m32_elem_t * ws, const ptlf_m32_elem_t * as_, size_t n) {
    const int16_t lvls_w   = (int16_t) ((1 << Bw) - 1);
    const int16_t lvls_a   = (int16_t) ((1 << Ba) - 1);
    const int16_t stride_w = (int16_t) (1 << (10 - Bw));
    const int16_t stride_a = (int16_t) (1 << (10 - Ba));
    size_t i = 0;

#if defined(__AVX2__)
    const __m256i v_zero   = _mm256_setzero_si256();
    const __m256i v_bias   = _mm256_set1_epi16((int16_t) PTLF_BIAS16);
    const __m256i v_one    = _mm256_set1_epi16(1);
    const __m256i v_sign16 = _mm256_set1_epi16((int16_t) PTLF_SIGN16);
    const __m256i v_lw     = _mm256_set1_epi16(lvls_w);
    const __m256i v_la     = _mm256_set1_epi16(lvls_a);
    const __m256i v_sw     = _mm256_set1_epi16(stride_w);
    const __m256i v_sa     = _mm256_set1_epi16(stride_a);
    const __m256i v_mask8  = _mm256_set1_epi16(0x00ff);

    for (; i + 16 <= n; i += 16) {
        // Load 16 ptlf_m32_elem_t (2 bytes each = 32 bytes): low byte = neg, high byte = mag
        const __m256i vw_raw = _mm256_loadu_si256((const __m256i *) (ws  + i));
        const __m256i va_raw = _mm256_loadu_si256((const __m256i *) (as_ + i));

        const __m256i v_jw = _mm256_srli_epi16(vw_raw, 8);
        const __m256i v_ja = _mm256_srli_epi16(va_raw, 8);
        const __m256i v_nw = _mm256_and_si256(vw_raw, v_mask8);
        const __m256i v_na = _mm256_and_si256(va_raw, v_mask8);

        // nz_mask = (jw > 0) & (ja > 0)
        const __m256i v_nz_w = _mm256_cmpgt_epi16(v_jw, v_zero);
        const __m256i v_nz_a = _mm256_cmpgt_epi16(v_ja, v_zero);
        const __m256i v_nz   = _mm256_and_si256(v_nz_w, v_nz_a);

        // dw + da = (lw - jw) * sw + (la - ja) * sa
        const __m256i v_dw = _mm256_mullo_epi16(_mm256_sub_epi16(v_lw, v_jw), v_sw);
        const __m256i v_da = _mm256_mullo_epi16(_mm256_sub_epi16(v_la, v_ja), v_sa);
        const __m256i v_r  = _mm256_max_epi16(v_one, _mm256_sub_epi16(v_bias, _mm256_add_epi16(v_dw, v_da)));

        // sign_bit = ((nw ^ na) != 0) ? 0x8000 : 0
        const __m256i v_sxor = _mm256_cmpgt_epi16(_mm256_xor_si256(v_nw, v_na), v_zero);
        const __m256i v_sg   = _mm256_or_si256(v_r, _mm256_and_si256(v_sxor, v_sign16));
        const __m256i v_res  = _mm256_and_si256(v_nz, v_sg);

        _mm256_storeu_si256((__m256i *) (out + i), v_res);
    }
#elif defined(__ARM_NEON)
    const int16x8_t  v_zero   = vdupq_n_s16(0);
    const int16x8_t  v_bias   = vdupq_n_s16((int16_t) PTLF_BIAS16);
    const int16x8_t  v_one    = vdupq_n_s16(1);
    const uint16x8_t v_sign16 = vdupq_n_u16((uint16_t) PTLF_SIGN16);
    const int16x8_t  v_lw     = vdupq_n_s16(lvls_w);
    const int16x8_t  v_la     = vdupq_n_s16(lvls_a);
    const int16x8_t  v_sw     = vdupq_n_s16(stride_w);
    const int16x8_t  v_sa     = vdupq_n_s16(stride_a);

    for (; i + 8 <= n; i += 8) {
        const uint8x8x2_t vw = vld2_u8((const uint8_t *) (ws  + i));
        const uint8x8x2_t va = vld2_u8((const uint8_t *) (as_ + i));

        const int16x8_t v_jw = vreinterpretq_s16_u16(vmovl_u8(vw.val[1]));
        const int16x8_t v_ja = vreinterpretq_s16_u16(vmovl_u8(va.val[1]));
        const uint8x8_t v_nx = veor_u8(vw.val[0], va.val[0]);

        const uint16x8_t v_nz = vandq_u16(vcgtq_s16(v_jw, v_zero), vcgtq_s16(v_ja, v_zero));
        const int16x8_t  v_dw = vmulq_s16(vsubq_s16(v_lw, v_jw), v_sw);
        const int16x8_t  v_da = vmulq_s16(vsubq_s16(v_la, v_ja), v_sa);
        const uint16x8_t v_r  = vreinterpretq_u16_s16(vmaxq_s16(v_one, vsubq_s16(v_bias, vaddq_s16(v_dw, v_da))));

        const uint16x8_t v_sxor = vcgtq_s16(vreinterpretq_s16_u16(vmovl_u8(v_nx)), v_zero);
        const uint16x8_t v_sg   = vorrq_u16(v_r, vandq_u16(v_sxor, v_sign16));
        vst1q_u16(out + i, vandq_u16(v_nz, v_sg));
    }
#endif

    for (; i < n; ++i) {
        out[i] = m32_mixed_rel_prod(Bw, Ba, ws[i], as_[i]);
    }
}
