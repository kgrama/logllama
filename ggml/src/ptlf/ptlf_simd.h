// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
// SIMD-vectorized hot vector ops for PTLF16 and mixed-m m32 (AVX512, AVX2, NEON, AMX, scalar).
// Scalar math backed by Rocq->OCaml->C99 ptlf_extracted.h + ptlf_lemmas.h.
#pragma once
#include "ptlf_lemmas.h"
#include "ptlf_extracted_simd.h"
#include <stdlib.h>
#include <string.h>
#if defined(__AVX512BW__) || defined(__AVX2__) || defined(__AMX_TILE__)
#include <immintrin.h>
#else
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#endif
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
// Vectorized branchless mixed-m (Bw, Ba) relative element product via Rocq->OCaml->SIMD ISA.
static inline void ptlf_m32_mixed_rel_prod_vec(uint16_t * out, int Bw, int Ba, const uint8_t * ws, const uint8_t * as_, size_t n) {
    size_t i = 0;
    const ptlf_isa_v16_t v_lw = ptlf_isa_v16_set1(ptlf_ext_m32_levels(Bw));
    const ptlf_isa_v16_t v_la = ptlf_isa_v16_set1(ptlf_ext_m32_levels(Ba));
    const ptlf_isa_v16_t v_sw = ptlf_isa_v16_set1(ptlf_ext_m32_stride(Bw));
    const ptlf_isa_v16_t v_sa = ptlf_isa_v16_set1(ptlf_ext_m32_stride(Ba));
    for (; i + PTLF_ISA_V16_LANES <= n; i += PTLF_ISA_V16_LANES) {
        ptlf_isa_v16_storeu(out + i, ptlf_ext_isa_m32_mixed_rel_prod_v16(
            v_lw, v_sw, v_la, v_sa,
            ptlf_isa_v16_loadu_u8(ws + i), ptlf_isa_v16_loadu_u8(as_ + i)));
    }
    for (; i < n; ++i) {
        out[i] = m32_mixed_rel_prod(Bw, Ba, m32_unpack_u8(ws[i]), m32_unpack_u8(as_[i]));
    }
}
// Vectorized branchless mixed-m (Bw<=3 nibble-packed, Ba u8) relative element product.
static inline void ptlf_m32_mixed_rel_prod_u4_vec(uint16_t * out, int Bw, int Ba, const uint8_t * ws4, const uint8_t * as_, size_t n) {
    size_t i = 0;
#if defined(__AVX512BW__)
    const int16_t lvls_w = ((int16_t)(((1 << Bw) - 1)));
    const int16_t lvls_a = ((int16_t)(((1 << Ba) - 1)));
    const int16_t stride_w = ((int16_t)((16 * (1 << (7 - Bw)))));
    const int16_t stride_a = ((int16_t)((16 * (1 << (7 - Ba)))));
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_bias = _mm512_set1_epi16(((int16_t)(PTLF_BIAS16)));
    const __m512i v_one = _mm512_set1_epi16(1);
    const __m512i v_sign16 = _mm512_set1_epi16(((int16_t)(PTLF_SIGN16)));
    const __m512i v_lw = _mm512_set1_epi16(lvls_w);
    const __m512i v_la = _mm512_set1_epi16(lvls_a);
    const __m512i v_sw = _mm512_set1_epi16(stride_w);
    const __m512i v_sa = _mm512_set1_epi16(stride_a);
    const __m128i v_nib = _mm_set1_epi8(15);
    const __m512i v_mask07 = _mm512_set1_epi16(7);
    const __m512i v_mask08 = _mm512_set1_epi16(8);
    const __m512i v_mask7f = _mm512_set1_epi16(127);
    const __m512i v_mask80 = _mm512_set1_epi16(128);
    for (; ((i + 32) <= n); i += 32) {
        const __m128i raw16 = _mm_loadu_si128(((const __m128i *)((ws4 + (i >> 1)))));
        const __m128i lo = _mm_and_si128(raw16, v_nib);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), v_nib);
        const __m256i unp32 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)), _mm_unpackhi_epi8(lo, hi), 1);
        const __m512i vw_raw = _mm512_cvtepu8_epi16(unp32);
        const __m512i va_raw = _mm512_cvtepu8_epi16(_mm256_loadu_si256(((const __m256i *)((as_ + i)))));
        const __m512i v_jw = _mm512_and_si512(vw_raw, v_mask07);
        const __m512i v_ja = _mm512_and_si512(va_raw, v_mask7f);
        const __m512i v_nw = _mm512_slli_epi16(_mm512_and_si512(vw_raw, v_mask08), 4);
        const __m512i v_na = _mm512_and_si512(va_raw, v_mask80);
        const __mmask32 k_nz = ((__mmask32)((_mm512_cmpgt_epi16_mask(v_jw, v_zero) & _mm512_cmpgt_epi16_mask(v_ja, v_zero))));
        const __m512i v_dw = _mm512_mullo_epi16(_mm512_sub_epi16(v_lw, v_jw), v_sw);
        const __m512i v_da = _mm512_mullo_epi16(_mm512_sub_epi16(v_la, v_ja), v_sa);
        const __m512i v_r = _mm512_max_epi16(v_one, _mm512_sub_epi16(v_bias, _mm512_add_epi16(v_dw, v_da)));
        const __mmask32 k_sx = _mm512_cmpgt_epi16_mask(_mm512_xor_si512(v_nw, v_na), v_zero);
        const __m512i v_sg = _mm512_or_si512(v_r, _mm512_maskz_mov_epi16(k_sx, v_sign16));
        _mm512_storeu_si512(((__m512i *)((out + i))), _mm512_maskz_mov_epi16(k_nz, v_sg));
    }
#else
#if defined(__AVX2__)
    const int16_t lvls_w = ((int16_t)(((1 << Bw) - 1)));
    const int16_t lvls_a = ((int16_t)(((1 << Ba) - 1)));
    const int16_t stride_w = ((int16_t)((16 * (1 << (7 - Bw)))));
    const int16_t stride_a = ((int16_t)((16 * (1 << (7 - Ba)))));
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_bias = _mm256_set1_epi16(((int16_t)(PTLF_BIAS16)));
    const __m256i v_one = _mm256_set1_epi16(1);
    const __m256i v_sign16 = _mm256_set1_epi16(((int16_t)(PTLF_SIGN16)));
    const __m256i v_lw = _mm256_set1_epi16(lvls_w);
    const __m256i v_la = _mm256_set1_epi16(lvls_a);
    const __m256i v_sw = _mm256_set1_epi16(stride_w);
    const __m256i v_sa = _mm256_set1_epi16(stride_a);
    const __m128i v_nib = _mm_set1_epi8(15);
    const __m256i v_mask07 = _mm256_set1_epi16(7);
    const __m256i v_mask08 = _mm256_set1_epi16(8);
    const __m256i v_mask7f = _mm256_set1_epi16(127);
    const __m256i v_mask80 = _mm256_set1_epi16(128);
    for (; ((i + 16) <= n); i += 16) {
        const __m128i raw8 = _mm_loadl_epi64(((const __m128i *)((ws4 + (i >> 1)))));
        const __m128i lo = _mm_and_si128(raw8, v_nib);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), v_nib);
        const __m256i vw_raw = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
        const __m256i va_raw = _mm256_cvtepu8_epi16(_mm_loadu_si128(((const __m128i *)((as_ + i)))));
        const __m256i v_jw = _mm256_and_si256(vw_raw, v_mask07);
        const __m256i v_ja = _mm256_and_si256(va_raw, v_mask7f);
        const __m256i v_nw = _mm256_slli_epi16(_mm256_and_si256(vw_raw, v_mask08), 4);
        const __m256i v_na = _mm256_and_si256(va_raw, v_mask80);
        const __m256i v_nz = _mm256_and_si256(_mm256_cmpgt_epi16(v_jw, v_zero), _mm256_cmpgt_epi16(v_ja, v_zero));
        const __m256i v_dw = _mm256_mullo_epi16(_mm256_sub_epi16(v_lw, v_jw), v_sw);
        const __m256i v_da = _mm256_mullo_epi16(_mm256_sub_epi16(v_la, v_ja), v_sa);
        const __m256i v_r = _mm256_max_epi16(v_one, _mm256_sub_epi16(v_bias, _mm256_add_epi16(v_dw, v_da)));
        const __m256i v_sxor = _mm256_cmpgt_epi16(_mm256_xor_si256(v_nw, v_na), v_zero);
        const __m256i v_sg = _mm256_or_si256(v_r, _mm256_and_si256(v_sxor, v_sign16));
        _mm256_storeu_si256(((__m256i *)((out + i))), _mm256_and_si256(v_nz, v_sg));
    }
#else
#if defined(__ARM_NEON)
    const int16_t lvls_w = ((int16_t)(((1 << Bw) - 1)));
    const int16_t lvls_a = ((int16_t)(((1 << Ba) - 1)));
    const int16_t stride_w = ((int16_t)((16 * (1 << (7 - Bw)))));
    const int16_t stride_a = ((int16_t)((16 * (1 << (7 - Ba)))));
    const int16x8_t v_zero = vdupq_n_s16(0);
    const int16x8_t v_bias = vdupq_n_s16(((int16_t)(PTLF_BIAS16)));
    const int16x8_t v_one = vdupq_n_s16(1);
    const uint16x8_t v_sign16 = vdupq_n_u16(((uint16_t)(PTLF_SIGN16)));
    const int16x8_t v_lw = vdupq_n_s16(lvls_w);
    const int16x8_t v_la = vdupq_n_s16(lvls_a);
    const int16x8_t v_sw = vdupq_n_s16(stride_w);
    const int16x8_t v_sa = vdupq_n_s16(stride_a);
    const uint8x8_t v_nib = vdup_n_u8(15);
    const uint8x8_t v_mask07 = vdup_n_u8(7);
    const uint8x8_t v_mask08 = vdup_n_u8(8);
    const uint8x8_t v_mask7f = vdup_n_u8(127);
    const uint8x8_t v_mask80 = vdup_n_u8(128);
    for (; ((i + 16) <= n); i += 16) {
        const uint8x8_t raw8 = vld1_u8((ws4 + (i >> 1)));
        const uint8x8x2_t zp = vzip_u8(vand_u8(raw8, v_nib), vshr_n_u8(raw8, 4));
        for (int h = 0; (h < 2); (++h)) {
            const uint8x8_t vw_raw = zp.val[h];
            const uint8x8_t va_raw = vld1_u8(((as_ + i) + ((size_t)((h * 8)))));
            const int16x8_t v_jw = vreinterpretq_s16_u16(vmovl_u8(vand_u8(vw_raw, v_mask07)));
            const int16x8_t v_ja = vreinterpretq_s16_u16(vmovl_u8(vand_u8(va_raw, v_mask7f)));
            const uint8x8_t v_nw = vshl_n_u8(vand_u8(vw_raw, v_mask08), 4);
            const uint8x8_t v_nx = veor_u8(v_nw, vand_u8(va_raw, v_mask80));
            const uint16x8_t v_nz = vandq_u16(vcgtq_s16(v_jw, v_zero), vcgtq_s16(v_ja, v_zero));
            const int16x8_t v_dw = vmulq_s16(vsubq_s16(v_lw, v_jw), v_sw);
            const int16x8_t v_da = vmulq_s16(vsubq_s16(v_la, v_ja), v_sa);
            const uint16x8_t v_r = vreinterpretq_u16_s16(vmaxq_s16(v_one, vsubq_s16(v_bias, vaddq_s16(v_dw, v_da))));
            const uint16x8_t v_sxor = vcgtq_s16(vreinterpretq_s16_u16(vmovl_u8(v_nx)), v_zero);
            const uint16x8_t v_sg = vorrq_u16(v_r, vandq_u16(v_sxor, v_sign16));
            vst1q_u16(((out + i) + ((size_t)((h * 8)))), vandq_u16(v_nz, v_sg));
        }
    }
#endif
#endif
#endif
    for (; (i < n); (++i)) {
        out[i] = m32_mixed_rel_prod(Bw, Ba, m32_get_u4(ws4, i), m32_unpack_u8(as_[i]));
    }
}
// Vectorized branchless PTLF16 multiply/divide/relu/neg via Rocq->OCaml->SIMD ISA
static inline void ptlf_p16_mul_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n) {
    size_t i = 0;
    for (; i + PTLF_ISA_V16_LANES <= n; i += PTLF_ISA_V16_LANES) {
        ptlf_isa_v16_storeu(dst + i, ptlf_ext_isa_p16_mul_v16(ptlf_isa_v16_loadu(a + i), ptlf_isa_v16_loadu(b + i)));
    }
    for (; i < n; ++i) {
        dst[i] = p16_mul(a[i], b[i]);
    }
}

static inline void ptlf_p16_div_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n) {
    size_t i = 0;
    for (; i + PTLF_ISA_V16_LANES <= n; i += PTLF_ISA_V16_LANES) {
        ptlf_isa_v16_storeu(dst + i, ptlf_ext_isa_p16_div_v16(ptlf_isa_v16_loadu(a + i), ptlf_isa_v16_loadu(b + i)));
    }
    for (; i < n; ++i) {
        dst[i] = p16_div(a[i], b[i]);
    }
}

static inline void ptlf_p16_relu_vec(uint16_t * dst, const uint16_t * src, size_t n) {
    size_t i = 0;
    for (; i + PTLF_ISA_V16_LANES <= n; i += PTLF_ISA_V16_LANES) {
        ptlf_isa_v16_storeu(dst + i, ptlf_ext_isa_p16_relu_v16(ptlf_isa_v16_loadu(src + i)));
    }
    for (; i < n; ++i) {
        dst[i] = p16_relu(src[i]);
    }
}

static inline void ptlf_p16_neg_vec(uint16_t * dst, const uint16_t * src, size_t n) {
    size_t i = 0;
    for (; i + PTLF_ISA_V16_LANES <= n; i += PTLF_ISA_V16_LANES) {
        ptlf_isa_v16_storeu(dst + i, ptlf_ext_isa_p16_neg_v16(ptlf_isa_v16_loadu(src + i)));
    }
    for (; i < n; ++i) {
        dst[i] = p16_neg(src[i]);
    }
}
// Vectorized PTLF16 add / sub / silu / swiglu
static inline void ptlf_p16_add_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n) {
    for (size_t i = 0; (i < n); (++i)) {
        dst[i] = p16_add(a[i], b[i]);
    }
}
static inline void ptlf_p16_sub_vec(uint16_t * dst, const uint16_t * a, const uint16_t * b, size_t n) {
    for (size_t i = 0; (i < n); (++i)) {
        dst[i] = p16_sub(a[i], b[i]);
    }
}
static inline void ptlf_p16_silu_vec(uint16_t * dst, const uint16_t * src, size_t n) {
    for (size_t i = 0; (i < n); (++i)) {
        dst[i] = p16_silu(src[i]);
    }
}
static inline void ptlf_p16_swiglu_vec(uint16_t * dst, const uint16_t * gate, const uint16_t * up, size_t n) {
    ptlf_p16_silu_vec(dst, gate, n);
    ptlf_p16_mul_vec(dst, dst, up, n);
}
// 32-element Hadamard butterfly vector op (full padded 32-element block)
static inline void ptlf_fwht32_vec(uint16_t * v) {
    p16_fwht(5, v);
    for (size_t i = 0; (i < 32); (++i)) {
        v[i] = p16_shift_rung(-3, v[i]);
    }
}
// SIMD horizontal max-r over uint16_t array
static inline uint16_t ptlf_p16_max_r_vec_simd(const uint16_t * v, size_t n) {
    uint16_t r_max = 0;
    size_t i = 0;
#if defined(__AVX512BW__)
    const __m512i v_cmax = _mm512_set1_epi16(((int16_t)(PTLF_CODE_MAX16)));
    __m512i vmax = _mm512_setzero_si512();
    for (; ((i + 32) <= n); i += 32) {
        const __m512i vc = _mm512_loadu_si512(((const __m512i *)((v + i))));
        vmax = _mm512_max_epu16(vmax, _mm512_and_si512(vc, v_cmax));
    }
    __m256i v256 = _mm256_max_epu16(_mm512_castsi512_si256(vmax), _mm512_extracti64x4_epi64(vmax, 1));
    __m128i mx = _mm_max_epu16(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1));
    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 78));
    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 177));
    mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 177));
    r_max = ((uint16_t)(_mm_extract_epi16(mx, 0)));
#else
#if defined(__AVX2__)
    const __m256i v_cmax = _mm256_set1_epi16(((int16_t)(PTLF_CODE_MAX16)));
    __m256i vmax = _mm256_setzero_si256();
    for (; ((i + 16) <= n); i += 16) {
        const __m256i vc = _mm256_loadu_si256(((const __m256i *)((v + i))));
        vmax = _mm256_max_epu16(vmax, _mm256_and_si256(vc, v_cmax));
    }
    __m128i mx = _mm_max_epu16(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 78));
    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 177));
    mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 177));
    r_max = ((uint16_t)(_mm_extract_epi16(mx, 0)));
#else
#if defined(__ARM_NEON)
    const uint16x8_t v_cmax = vdupq_n_u16(((uint16_t)(PTLF_CODE_MAX16)));
    uint16x8_t vmax = vdupq_n_u16(0);
    for (; ((i + 8) <= n); i += 8) {
        const uint16x8_t vc = vld1q_u16((v + i));
        vmax = vmaxq_u16(vmax, vandq_u16(vc, v_cmax));
    }
#if defined(__aarch64__)
    r_max = vmaxvq_u16(vmax);
#else
    uint16x4_t m4 = vmax_u16(vget_low_u16(vmax), vget_high_u16(vmax));
    m4 = vpmax_u16(m4, m4);
    m4 = vpmax_u16(m4, m4);
    r_max = vget_lane_u16(m4, 0);
#endif
#endif
#endif
#endif
    for (; (i < n); (++i)) {
        uint16_t r = ((uint16_t)((v[i] & PTLF_CODE_MAX16)));
        if ((r > r_max)) {
            r_max = r;
        }
    }
    return r_max;
}
// Row-level linear int32_t accumulator (do not emit PTLF16 until row is complete)
typedef struct {
    int32_t sum;
    int32_t q;
} ptlf_acc_t;
static inline int32_t ptlf_p16_sum_block_acc(const uint16_t * v, size_t n, uint16_t r_max, int32_t * out_q) {
    if ((r_max == 0)) {
        (*out_q) = 0;
        return 0;
    }
    const int32_t * mant = p16_mant_table();
    const int32_t * inv_q = p16_inv_q_table();
    const int32_t q_max_u = ((int32_t)((r_max >> 8)));
    const int32_t q_max = (q_max_u - (PTLF_BIAS16 / PTLF_RUNGS16));
    int32_t sum = 0;
    for (size_t i = 0; (i < n); (++i)) {
        uint16_t c = v[i];
        uint16_t r = ((uint16_t)((c & PTLF_CODE_MAX16)));
        if ((r == 0)) {
            continue;
        }
        int32_t d = (q_max_u - ((int32_t)((r >> 8))));
        if ((d >= PTLF_ADD_CUTOFF)) {
            continue;
        }
        int32_t val = (mant[(r & 255)] * inv_q[d]);
        sum += ((c & PTLF_SIGN16) ? (-val) : val);
    }
    if ((sum == 0)) {
        (*out_q) = 0;
        return 0;
    }
    int neg = (sum < 0);
    int32_t s = (neg ? (-sum) : sum);
    if ((s < 16384)) {
        uint16_t exact = p16_sum_kahan(v, n);
        uint16_t re = p16_code_r(exact);
        if ((re == 0)) {
            (*out_q) = 0;
            return 0;
        }
        (*out_q) = (((int32_t)((re >> 8))) - (PTLF_BIAS16 / PTLF_RUNGS16));
        int32_t val = (mant[(re & 255)] * 2);
        return ((exact & PTLF_SIGN16) ? (-val) : val);
    }
    (*out_q) = q_max;
    return (sum >> 10);
}
static inline void ptlf_acc_merge(ptlf_acc_t * acc, int32_t c_sum, int32_t c_q) {
    if ((c_sum == 0)) {
        return;
    }
    if ((acc->sum == 0)) {
        acc->sum = c_sum;
        acc->q = c_q;
    } else {
        const int32_t * inv_q = p16_inv_q_table();
        if ((c_q == acc->q)) {
            acc->sum += c_sum;
        } else {
            if ((c_q > acc->q)) {
                int32_t d = (c_q - acc->q);
                acc->sum = (c_sum + ((d < PTLF_ADD_CUTOFF) ? ((acc->sum * inv_q[d]) >> 11) : 0));
                acc->q = c_q;
            } else {
                int32_t d = (acc->q - c_q);
                if ((d < PTLF_ADD_CUTOFF)) {
                    acc->sum += ((c_sum * inv_q[d]) >> 11);
                }
            }
        }
    }
    int32_t s = ptlf_ext_abs(acc->sum);
    while (s >= (1 << 20)) {
        ptlf_ext_pair2_t norm = ptlf_ext_acc_norm1(acc->sum, acc->q);
        acc->sum = norm.fst;
        acc->q = norm.snd;
        s = ptlf_ext_abs(acc->sum);
    }
}
static inline uint16_t ptlf_acc_finish(ptlf_acc_t acc) {
    if ((acc.sum == 0)) {
        return 0;
    }
    int neg = (acc.sum < 0);
    int32_t s = (neg ? (-acc.sum) : acc.sum);
    while ((s >= (1 << 20))) {
        s = ((s * 1113) >> 11);
        (++acc.q);
    }
    return p16_encode_mant(neg, acc.q, (s << 10));
}
// Fixed-point PTLF16 block reduction with known r_max (bit-exact with p16_sum_block256)
static inline uint16_t ptlf_p16_sum_block256_rmax_vec(const uint16_t * v, size_t n, uint16_t r_max) {
    if ((r_max == 0)) {
        return 0;
    }
    const int32_t * mant = p16_mant_table();
    const int32_t * inv_q = p16_inv_q_table();
    const int32_t q_max_u = ((int32_t)((r_max >> 8)));
    const int32_t q_max = (q_max_u - (PTLF_BIAS16 / PTLF_RUNGS16));
    int32_t sum = 0;
    for (size_t i = 0; (i < n); (++i)) {
        uint16_t c = v[i];
        uint16_t r = ((uint16_t)((c & PTLF_CODE_MAX16)));
        if ((r == 0)) {
            continue;
        }
        int32_t d = (q_max_u - ((int32_t)((r >> 8))));
        if ((d >= PTLF_ADD_CUTOFF)) {
            continue;
        }
        int32_t val = (mant[(r & 255)] * inv_q[d]);
        sum += ((c & PTLF_SIGN16) ? (-val) : val);
    }
    if ((sum == 0)) {
        return 0;
    }
    int neg = (sum < 0);
    int32_t s = (neg ? (-sum) : sum);
    if ((s < 16384)) {
        return p16_sum_kahan(v, n);
    }
    return p16_encode_mant(neg, q_max, s);
}
static inline uint16_t ptlf_p16_sum_block256_vec(const uint16_t * v, size_t n) {
    return ptlf_p16_sum_block256_rmax_vec(v, n, ptlf_p16_max_r_vec_simd(v, n));
}
static inline uint16_t ptlf_p16_sum32_vec(const uint16_t * v) {
    return ptlf_p16_sum_block256_vec(v, 32);
}
static inline uint16_t ptlf_p16_sum_n_vec(const uint16_t * v, size_t n) {
    if ((n <= 256)) {
        return ptlf_p16_sum_block256_vec(v, n);
    }
    uint16_t partials[256];
    size_t np = 0;
    for (size_t off = 0; ((off < n) && (np < 256)); off += 256) {
        size_t len = (((n - off) < 256) ? (n - off) : 256);
        partials[(np++)] = ptlf_p16_sum_block256_vec((v + off), len);
    }
    return ptlf_p16_sum_block256_vec(partials, np);
}
// Native PTLF16 SIMD dot product (accumulates across chunks, emits once at end)
static inline uint16_t ptlf_p16_dot_vec(const uint16_t * w, const uint16_t * x, size_t n) {
    ptlf_acc_t acc = {0, 0};
    for (size_t off = 0; (off < n); off += 256) {
        uint16_t prod[256];
        size_t len = (((n - off) < 256) ? (n - off) : 256);
        ptlf_p16_mul_vec(prod, (w + off), (x + off), len);
        int32_t cq = 0;
        int32_t cs = ptlf_p16_sum_block_acc(prod, len, ptlf_p16_max_r_vec_simd(prod, len), (&cq));
        ptlf_acc_merge((&acc), cs, cq);
    }
    return ptlf_acc_finish(acc);
}
// Native PTLF16 GEMV: dst[r] = dot(W[r], x)
static inline void ptlf_p16_gemv(uint16_t * dst, const uint16_t * W, const uint16_t * x, size_t n_rows, size_t n_cols, size_t r0, size_t r1) {
    ((void)(n_rows));
    for (size_t r = r0; (r < r1); (++r)) {
        dst[r] = ptlf_p16_dot_vec((W + (r * n_cols)), x, n_cols);
    }
}
// Convert a 32-element PTLF16 block to signed int16_t (1.0 * T^q = 4096, max |v| = 7532 <= 8191 -> zero int32 overflow in dot32)
static inline int ptlf_p16_block32_to_i16(int16_t * dst32, const uint16_t * src, size_t len, int32_t * out_q) {
    uint16_t r_max = ptlf_p16_max_r_vec_simd(src, len);
    if ((r_max == 0)) {
        (*out_q) = 0;
        memset(dst32, 0, (32 * sizeof(int16_t)));
        return 0;
    }
    const int32_t * mant = p16_mant_table();
    const int32_t * inv_q = p16_inv_q_table();
    const int32_t q_max_u = ((int32_t)((r_max >> 8)));
    (*out_q) = (q_max_u - (PTLF_BIAS16 / PTLF_RUNGS16));
    for (size_t i = 0; (i < len); (++i)) {
        uint16_t c = src[i];
        uint16_t r = ((uint16_t)((c & PTLF_CODE_MAX16)));
        if ((r == 0)) {
            dst32[i] = 0;
            continue;
        }
        int32_t d = (q_max_u - ((int32_t)((r >> 8))));
        if ((d >= PTLF_ADD_CUTOFF)) {
            dst32[i] = 0;
            continue;
        }
        int32_t v = ((mant[(r & 255)] * inv_q[d]) >> 10);
        dst32[i] = ((c & PTLF_SIGN16) ? ((int16_t)((-v))) : ((int16_t)(v)));
    }
    for (size_t i = len; (i < 32); (++i)) {
        dst32[i] = 0;
    }
    return 1;
}
// 32-element int16 x int16 -> int32 dot product via vpmaddwd (zero gather/scatter/shuffle/float)
static inline int32_t ptlf_dot32_i16_vec(const int16_t * a, const int16_t * b) {
#if defined(__AVX512F__)
    __m512i va = _mm512_loadu_si512(((const __m512i *)(a)));
    __m512i vb = _mm512_loadu_si512(((const __m512i *)(b)));
    return _mm512_reduce_add_epi32(_mm512_madd_epi16(va, vb));
#else
#if defined(__AVX2__)
    __m256i p0 = _mm256_madd_epi16(_mm256_loadu_si256(((const __m256i *)(a))), _mm256_loadu_si256(((const __m256i *)(b))));
    __m256i p1 = _mm256_madd_epi16(_mm256_loadu_si256(((const __m256i *)((a + 16)))), _mm256_loadu_si256(((const __m256i *)((b + 16)))));
    __m256i acc = _mm256_add_epi32(p0, p1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    return _mm_cvtsi128_si32(s1);
#else
#if defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    for (int off = 0; (off < 32); off += 8) {
        int16x8_t va = vld1q_s16((a + off));
        int16x8_t vb = vld1q_s16((b + off));
        acc = vmlal_s16(acc, vget_low_s16(va), vget_low_s16(vb));
        acc = vmlal_s16(acc, vget_high_s16(va), vget_high_s16(vb));
    }
#if defined(__aarch64__)
    return vaddvq_s32(acc);
#else
    int32x2_t s2 = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    return vget_lane_s32(vpadd_s32(s2, s2), 0);
#endif
#else
    int32_t sum = 0;
    for (int i = 0; (i < 32); (++i)) {
        sum += (((int32_t)(a[i])) * ((int32_t)(b[i])));
    }
    return sum;
#endif
#endif
#endif
}
// Native PTLF16 GEMM: 4-row x N-token vpmaddwd BLAS tile (converts X once and each W block once across all tokens)
static inline void ptlf_p16_gemm_blas(uint16_t * dst, const uint16_t * W, const uint16_t * X, size_t n_rows, size_t n_cols, size_t n_tokens, size_t r0, size_t r1) {
    if (((r0 >= r1) || ((n_tokens == 0) || (n_cols == 0)))) {
        return;
    }
    if ((n_tokens == 1)) {
        ptlf_p16_gemv(dst, W, X, n_rows, n_cols, r0, r1);
        return;
    }
    const size_t nb = ((n_cols + 31) / 32);
    int16_t * x_i16 = ((int16_t *)(malloc((((n_tokens * nb) * 32) * sizeof(int16_t)))));
    int32_t * x_q = ((int32_t *)(malloc(((n_tokens * nb) * sizeof(int32_t)))));
    uint8_t * x_nz = ((uint8_t *)(malloc(((n_tokens * nb) * sizeof(uint8_t)))));
    for (size_t t = 0; (t < n_tokens); (++t)) {
        const uint16_t * xt = (X + (t * n_cols));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((n_cols - off) < 32) ? (n_cols - off) : 32);
            x_nz[((b * n_tokens) + t)] = ((uint8_t)(ptlf_p16_block32_to_i16((x_i16 + (((b * n_tokens) + t) * 32)), (xt + off), len, (&x_q[((b * n_tokens) + t)]))));
        }
    }
    ptlf_acc_t acc_stack[1024];
    ptlf_acc_t * acc = ((n_tokens <= 256) ? acc_stack : ((ptlf_acc_t *)(malloc(((4 * n_tokens) * sizeof(ptlf_acc_t))))));
    size_t r = r0;
    for (; ((r + 4) <= r1); r += 4) {
        memset(acc, 0, ((4 * n_tokens) * sizeof(ptlf_acc_t)));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((n_cols - off) < 32) ? (n_cols - off) : 32);
            int16_t w_i16[4][32];
            int32_t w_q[4];
            int w_nz[4];
            for (int ri = 0; (ri < 4); (++ri)) {
                w_nz[ri] = ptlf_p16_block32_to_i16(w_i16[ri], ((W + ((r + ((size_t)(ri))) * n_cols)) + off), len, (&w_q[ri]));
            }
            const int16_t * xb_i16 = (x_i16 + ((b * n_tokens) * 32));
            const int32_t * xb_q = (x_q + (b * n_tokens));
            const uint8_t * xb_nz = (x_nz + (b * n_tokens));
            for (size_t t = 0; (t < n_tokens); (++t)) {
                if ((!xb_nz[t])) {
                    continue;
                }
                const int16_t * xt_i16 = (xb_i16 + (t * 32));
                const int32_t xt_q = xb_q[t];
                for (int ri = 0; (ri < 4); (++ri)) {
                    if ((!w_nz[ri])) {
                        continue;
                    }
                    int32_t dot = ptlf_dot32_i16_vec(w_i16[ri], xt_i16);
                    int32_t cs = (dot >> 12);
                    if ((cs != 0)) {
                        ptlf_acc_merge((&acc[((((size_t)(ri)) * n_tokens) + t)]), cs, (w_q[ri] + xt_q));
                    }
                }
            }
        }
        for (int ri = 0; (ri < 4); (++ri)) {
            for (size_t t = 0; (t < n_tokens); (++t)) {
                dst[((t * n_rows) + (r + ((size_t)(ri))))] = ptlf_acc_finish(acc[((((size_t)(ri)) * n_tokens) + t)]);
            }
        }
    }
    for (; (r < r1); (++r)) {
        memset(acc, 0, (n_tokens * sizeof(ptlf_acc_t)));
        for (size_t b = 0; (b < nb); (++b)) {
            size_t off = (b * 32);
            size_t len = (((n_cols - off) < 32) ? (n_cols - off) : 32);
            int16_t w_i16[32];
            int32_t w_q = 0;
            if ((!ptlf_p16_block32_to_i16(w_i16, ((W + (r * n_cols)) + off), len, (&w_q)))) {
                continue;
            }
            const int16_t * xb_i16 = (x_i16 + ((b * n_tokens) * 32));
            const int32_t * xb_q = (x_q + (b * n_tokens));
            const uint8_t * xb_nz = (x_nz + (b * n_tokens));
            for (size_t t = 0; (t < n_tokens); (++t)) {
                if ((!xb_nz[t])) {
                    continue;
                }
                int32_t dot = ptlf_dot32_i16_vec(w_i16, (xb_i16 + (t * 32)));
                int32_t cs = (dot >> 12);
                if ((cs != 0)) {
                    ptlf_acc_merge((&acc[t]), cs, (w_q + xb_q[t]));
                }
            }
        }
        for (size_t t = 0; (t < n_tokens); (++t)) {
            dst[((t * n_rows) + r)] = ptlf_acc_finish(acc[t]);
        }
    }
    if ((acc != acc_stack)) {
        free(acc);
    }
    free(x_nz);
    free(x_q);
    free(x_i16);
}
// Native PTLF16 GEMM: dispatches to 4-row x N-token vpmaddwd BLAS tile
static inline void ptlf_p16_gemm(uint16_t * dst, const uint16_t * W, const uint16_t * X, size_t n_rows, size_t n_cols, size_t n_tokens, size_t r0, size_t r1) {
    ptlf_p16_gemm_blas(dst, W, X, n_rows, n_cols, n_tokens, r0, r1);
    return;
    for (size_t r = r0; (r < r1); (++r)) {
        const uint16_t * w_row = (W + (r * n_cols));
        size_t t = 0;
#if defined(__AVX512BW__)
        const __m512i v_zero = _mm512_setzero_si512();
        const __m512i v_one = _mm512_set1_epi16(1);
        const __m512i v_bias = _mm512_set1_epi16(((int16_t)(PTLF_BIAS16)));
        const __m512i v_cmax = _mm512_set1_epi16(((int16_t)(PTLF_CODE_MAX16)));
        const __m512i v_sign16 = _mm512_set1_epi16(((int16_t)(PTLF_SIGN16)));
        for (; ((t + 4) <= n_tokens); t += 4) {
            const uint16_t * x0 = (X + ((t + 0) * n_cols));
            const uint16_t * x1 = (X + ((t + 1) * n_cols));
            const uint16_t * x2 = (X + ((t + 2) * n_cols));
            const uint16_t * x3 = (X + ((t + 3) * n_cols));
            ptlf_acc_t acc[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
            for (size_t off = 0; (off < n_cols); off += 256) {
                size_t len = (((n_cols - off) < 256) ? (n_cols - off) : 256);
                uint16_t prod[4][256];
                __m512i vmax0 = v_zero;
                __m512i vmax1 = v_zero;
                __m512i vmax2 = v_zero;
                __m512i vmax3 = v_zero;
                size_t i = 0;
                for (; ((i + 32) <= len); i += 32) {
                    const __m512i vw = _mm512_loadu_si512(((const __m512i *)(((w_row + off) + i))));
                    const __m512i rw = _mm512_and_si512(vw, v_cmax);
                    const __mmask32 nzw = _mm512_cmpgt_epi16_mask(rw, v_zero);
                    const __m512i vx0 = _mm512_loadu_si512(((const __m512i *)(((x0 + off) + i))));
                    const __m512i rx0 = _mm512_and_si512(vx0, v_cmax);
                    const __m512i r0c = _mm512_min_epu16(v_cmax, _mm512_max_epu16(v_one, _mm512_subs_epu16(_mm512_adds_epu16(rw, rx0), v_bias)));
                    const __mmask32 nz0 = ((__mmask32)((nzw & _mm512_cmpgt_epi16_mask(rx0, v_zero))));
                    const __m512i p0 = _mm512_maskz_mov_epi16(nz0, _mm512_or_si512(r0c, _mm512_and_si512(_mm512_xor_si512(vw, vx0), v_sign16)));
                    const __m512i vx1 = _mm512_loadu_si512(((const __m512i *)(((x1 + off) + i))));
                    const __m512i rx1 = _mm512_and_si512(vx1, v_cmax);
                    const __m512i r1c = _mm512_min_epu16(v_cmax, _mm512_max_epu16(v_one, _mm512_subs_epu16(_mm512_adds_epu16(rw, rx1), v_bias)));
                    const __mmask32 nz1 = ((__mmask32)((nzw & _mm512_cmpgt_epi16_mask(rx1, v_zero))));
                    const __m512i p1 = _mm512_maskz_mov_epi16(nz1, _mm512_or_si512(r1c, _mm512_and_si512(_mm512_xor_si512(vw, vx1), v_sign16)));
                    const __m512i vx2 = _mm512_loadu_si512(((const __m512i *)(((x2 + off) + i))));
                    const __m512i rx2 = _mm512_and_si512(vx2, v_cmax);
                    const __m512i r2c = _mm512_min_epu16(v_cmax, _mm512_max_epu16(v_one, _mm512_subs_epu16(_mm512_adds_epu16(rw, rx2), v_bias)));
                    const __mmask32 nz2 = ((__mmask32)((nzw & _mm512_cmpgt_epi16_mask(rx2, v_zero))));
                    const __m512i p2 = _mm512_maskz_mov_epi16(nz2, _mm512_or_si512(r2c, _mm512_and_si512(_mm512_xor_si512(vw, vx2), v_sign16)));
                    const __m512i vx3 = _mm512_loadu_si512(((const __m512i *)(((x3 + off) + i))));
                    const __m512i rx3 = _mm512_and_si512(vx3, v_cmax);
                    const __m512i r3c = _mm512_min_epu16(v_cmax, _mm512_max_epu16(v_one, _mm512_subs_epu16(_mm512_adds_epu16(rw, rx3), v_bias)));
                    const __mmask32 nz3 = ((__mmask32)((nzw & _mm512_cmpgt_epi16_mask(rx3, v_zero))));
                    const __m512i p3 = _mm512_maskz_mov_epi16(nz3, _mm512_or_si512(r3c, _mm512_and_si512(_mm512_xor_si512(vw, vx3), v_sign16)));
                    _mm512_storeu_si512(((__m512i *)((prod[0] + i))), p0);
                    _mm512_storeu_si512(((__m512i *)((prod[1] + i))), p1);
                    _mm512_storeu_si512(((__m512i *)((prod[2] + i))), p2);
                    _mm512_storeu_si512(((__m512i *)((prod[3] + i))), p3);
                    vmax0 = _mm512_max_epu16(vmax0, _mm512_maskz_mov_epi16(nz0, r0c));
                    vmax1 = _mm512_max_epu16(vmax1, _mm512_maskz_mov_epi16(nz1, r1c));
                    vmax2 = _mm512_max_epu16(vmax2, _mm512_maskz_mov_epi16(nz2, r2c));
                    vmax3 = _mm512_max_epu16(vmax3, _mm512_maskz_mov_epi16(nz3, r3c));
                }
                const __m512i vmax_arr[4] = {vmax0, vmax1, vmax2, vmax3};
                const uint16_t * xs_arr[4] = {x0, x1, x2, x3};
                for (int k = 0; (k < 4); (++k)) {
                    __m256i v256 = _mm256_max_epu16(_mm512_castsi512_si256(vmax_arr[k]), _mm512_extracti64x4_epi64(vmax_arr[k], 1));
                    __m128i mx = _mm_max_epu16(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1));
                    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 78));
                    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 177));
                    mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 177));
                    uint16_t rm = ((uint16_t)(_mm_extract_epi16(mx, 0)));
                    for (size_t j = i; (j < len); (++j)) {
                        uint16_t pv = p16_mul(w_row[(off + j)], xs_arr[k][(off + j)]);
                        prod[k][j] = pv;
                        uint16_t rv = ((uint16_t)((pv & PTLF_CODE_MAX16)));
                        if ((rv > rm)) {
                            rm = rv;
                        }
                    }
                    int32_t cq = 0;
                    int32_t cs = ptlf_p16_sum_block_acc(prod[k], len, rm, (&cq));
                    ptlf_acc_merge((&acc[k]), cs, cq);
                }
            }
            for (int k = 0; (k < 4); (++k)) {
                dst[(((t + ((size_t)(k))) * n_rows) + r)] = ptlf_acc_finish(acc[k]);
            }
        }
#else
#if defined(__AVX2__)
        const __m256i v_zero = _mm256_setzero_si256();
        const __m256i v_one = _mm256_set1_epi16(1);
        const __m256i v_bias = _mm256_set1_epi16(((int16_t)(PTLF_BIAS16)));
        const __m256i v_cmax = _mm256_set1_epi16(((int16_t)(PTLF_CODE_MAX16)));
        const __m256i v_sign16 = _mm256_set1_epi16(((int16_t)(PTLF_SIGN16)));
        for (; ((t + 4) <= n_tokens); t += 4) {
            const uint16_t * x0 = (X + ((t + 0) * n_cols));
            const uint16_t * x1 = (X + ((t + 1) * n_cols));
            const uint16_t * x2 = (X + ((t + 2) * n_cols));
            const uint16_t * x3 = (X + ((t + 3) * n_cols));
            ptlf_acc_t acc[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
            for (size_t off = 0; (off < n_cols); off += 256) {
                size_t len = (((n_cols - off) < 256) ? (n_cols - off) : 256);
                uint16_t prod[4][256];
                __m256i vmax0 = v_zero;
                __m256i vmax1 = v_zero;
                __m256i vmax2 = v_zero;
                __m256i vmax3 = v_zero;
                size_t i = 0;
                for (; ((i + 16) <= len); i += 16) {
                    const __m256i vw = _mm256_loadu_si256(((const __m256i *)(((w_row + off) + i))));
                    const __m256i rw = _mm256_and_si256(vw, v_cmax);
                    const __m256i nzw = _mm256_cmpgt_epi16(rw, v_zero);
                    const __m256i vx0 = _mm256_loadu_si256(((const __m256i *)(((x0 + off) + i))));
                    const __m256i rx0 = _mm256_and_si256(vx0, v_cmax);
                    const __m256i r0c = _mm256_min_epu16(v_cmax, _mm256_max_epu16(v_one, _mm256_subs_epu16(_mm256_adds_epu16(rw, rx0), v_bias)));
                    const __m256i nz0 = _mm256_and_si256(nzw, _mm256_cmpgt_epi16(rx0, v_zero));
                    const __m256i p0 = _mm256_and_si256(nz0, _mm256_or_si256(r0c, _mm256_and_si256(_mm256_xor_si256(vw, vx0), v_sign16)));
                    const __m256i vx1 = _mm256_loadu_si256(((const __m256i *)(((x1 + off) + i))));
                    const __m256i rx1 = _mm256_and_si256(vx1, v_cmax);
                    const __m256i r1c = _mm256_min_epu16(v_cmax, _mm256_max_epu16(v_one, _mm256_subs_epu16(_mm256_adds_epu16(rw, rx1), v_bias)));
                    const __m256i nz1 = _mm256_and_si256(nzw, _mm256_cmpgt_epi16(rx1, v_zero));
                    const __m256i p1 = _mm256_and_si256(nz1, _mm256_or_si256(r1c, _mm256_and_si256(_mm256_xor_si256(vw, vx1), v_sign16)));
                    const __m256i vx2 = _mm256_loadu_si256(((const __m256i *)(((x2 + off) + i))));
                    const __m256i rx2 = _mm256_and_si256(vx2, v_cmax);
                    const __m256i r2c = _mm256_min_epu16(v_cmax, _mm256_max_epu16(v_one, _mm256_subs_epu16(_mm256_adds_epu16(rw, rx2), v_bias)));
                    const __m256i nz2 = _mm256_and_si256(nzw, _mm256_cmpgt_epi16(rx2, v_zero));
                    const __m256i p2 = _mm256_and_si256(nz2, _mm256_or_si256(r2c, _mm256_and_si256(_mm256_xor_si256(vw, vx2), v_sign16)));
                    const __m256i vx3 = _mm256_loadu_si256(((const __m256i *)(((x3 + off) + i))));
                    const __m256i rx3 = _mm256_and_si256(vx3, v_cmax);
                    const __m256i r3c = _mm256_min_epu16(v_cmax, _mm256_max_epu16(v_one, _mm256_subs_epu16(_mm256_adds_epu16(rw, rx3), v_bias)));
                    const __m256i nz3 = _mm256_and_si256(nzw, _mm256_cmpgt_epi16(rx3, v_zero));
                    const __m256i p3 = _mm256_and_si256(nz3, _mm256_or_si256(r3c, _mm256_and_si256(_mm256_xor_si256(vw, vx3), v_sign16)));
                    _mm256_storeu_si256(((__m256i *)((prod[0] + i))), p0);
                    _mm256_storeu_si256(((__m256i *)((prod[1] + i))), p1);
                    _mm256_storeu_si256(((__m256i *)((prod[2] + i))), p2);
                    _mm256_storeu_si256(((__m256i *)((prod[3] + i))), p3);
                    vmax0 = _mm256_max_epu16(vmax0, _mm256_and_si256(r0c, nz0));
                    vmax1 = _mm256_max_epu16(vmax1, _mm256_and_si256(r1c, nz1));
                    vmax2 = _mm256_max_epu16(vmax2, _mm256_and_si256(r2c, nz2));
                    vmax3 = _mm256_max_epu16(vmax3, _mm256_and_si256(r3c, nz3));
                }
                const __m256i vmax_arr[4] = {vmax0, vmax1, vmax2, vmax3};
                const uint16_t * xs_arr[4] = {x0, x1, x2, x3};
                for (int k = 0; (k < 4); (++k)) {
                    __m128i mx = _mm_max_epu16(_mm256_castsi256_si128(vmax_arr[k]), _mm256_extracti128_si256(vmax_arr[k], 1));
                    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 78));
                    mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 177));
                    mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 177));
                    uint16_t rm = ((uint16_t)(_mm_extract_epi16(mx, 0)));
                    for (size_t j = i; (j < len); (++j)) {
                        uint16_t pv = p16_mul(w_row[(off + j)], xs_arr[k][(off + j)]);
                        prod[k][j] = pv;
                        uint16_t rv = ((uint16_t)((pv & PTLF_CODE_MAX16)));
                        if ((rv > rm)) {
                            rm = rv;
                        }
                    }
                    int32_t cq = 0;
                    int32_t cs = ptlf_p16_sum_block_acc(prod[k], len, rm, (&cq));
                    ptlf_acc_merge((&acc[k]), cs, cq);
                }
            }
            for (int k = 0; (k < 4); (++k)) {
                dst[(((t + ((size_t)(k))) * n_rows) + r)] = ptlf_acc_finish(acc[k]);
            }
        }
#else
#if defined(__ARM_NEON)
        const uint16x8_t v_zero = vdupq_n_u16(0);
        const int16x8_t v_one = vdupq_n_s16(1);
        const uint16x8_t v_bias = vdupq_n_u16(((uint16_t)(PTLF_BIAS16)));
        const uint16x8_t v_cmax_u = vdupq_n_u16(((uint16_t)(PTLF_CODE_MAX16)));
        const int16x8_t v_cmax_s = vdupq_n_s16(((int16_t)(PTLF_CODE_MAX16)));
        const uint16x8_t v_sign16 = vdupq_n_u16(((uint16_t)(PTLF_SIGN16)));
        for (; ((t + 4) <= n_tokens); t += 4) {
            const uint16_t * x0 = (X + ((t + 0) * n_cols));
            const uint16_t * x1 = (X + ((t + 1) * n_cols));
            const uint16_t * x2 = (X + ((t + 2) * n_cols));
            const uint16_t * x3 = (X + ((t + 3) * n_cols));
            ptlf_acc_t acc[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
            for (size_t off = 0; (off < n_cols); off += 256) {
                size_t len = (((n_cols - off) < 256) ? (n_cols - off) : 256);
                uint16_t prod[4][256];
                uint16x8_t vmax0 = v_zero;
                uint16x8_t vmax1 = v_zero;
                uint16x8_t vmax2 = v_zero;
                uint16x8_t vmax3 = v_zero;
                size_t i = 0;
                for (; ((i + 8) <= len); i += 8) {
                    const uint16x8_t vw = vld1q_u16(((w_row + off) + i));
                    const uint16x8_t rw = vandq_u16(vw, v_cmax_u);
                    const uint16x8_t nzw = vcgtq_u16(rw, v_zero);
                    const uint16x8_t vx0 = vld1q_u16(((x0 + off) + i));
                    const uint16x8_t rx0 = vandq_u16(vx0, v_cmax_u);
                    const uint16x8_t r0c = vreinterpretq_u16_s16(vminq_s16(v_cmax_s, vmaxq_s16(v_one, vreinterpretq_s16_u16(vqsubq_u16(vqaddq_u16(rw, rx0), v_bias)))));
                    const uint16x8_t nz0 = vandq_u16(nzw, vcgtq_u16(rx0, v_zero));
                    const uint16x8_t p0 = vandq_u16(nz0, vorrq_u16(r0c, vandq_u16(veorq_u16(vw, vx0), v_sign16)));
                    const uint16x8_t vx1 = vld1q_u16(((x1 + off) + i));
                    const uint16x8_t rx1 = vandq_u16(vx1, v_cmax_u);
                    const uint16x8_t r1c = vreinterpretq_u16_s16(vminq_s16(v_cmax_s, vmaxq_s16(v_one, vreinterpretq_s16_u16(vqsubq_u16(vqaddq_u16(rw, rx1), v_bias)))));
                    const uint16x8_t nz1 = vandq_u16(nzw, vcgtq_u16(rx1, v_zero));
                    const uint16x8_t p1 = vandq_u16(nz1, vorrq_u16(r1c, vandq_u16(veorq_u16(vw, vx1), v_sign16)));
                    const uint16x8_t vx2 = vld1q_u16(((x2 + off) + i));
                    const uint16x8_t rx2 = vandq_u16(vx2, v_cmax_u);
                    const uint16x8_t r2c = vreinterpretq_u16_s16(vminq_s16(v_cmax_s, vmaxq_s16(v_one, vreinterpretq_s16_u16(vqsubq_u16(vqaddq_u16(rw, rx2), v_bias)))));
                    const uint16x8_t nz2 = vandq_u16(nzw, vcgtq_u16(rx2, v_zero));
                    const uint16x8_t p2 = vandq_u16(nz2, vorrq_u16(r2c, vandq_u16(veorq_u16(vw, vx2), v_sign16)));
                    const uint16x8_t vx3 = vld1q_u16(((x3 + off) + i));
                    const uint16x8_t rx3 = vandq_u16(vx3, v_cmax_u);
                    const uint16x8_t r3c = vreinterpretq_u16_s16(vminq_s16(v_cmax_s, vmaxq_s16(v_one, vreinterpretq_s16_u16(vqsubq_u16(vqaddq_u16(rw, rx3), v_bias)))));
                    const uint16x8_t nz3 = vandq_u16(nzw, vcgtq_u16(rx3, v_zero));
                    const uint16x8_t p3 = vandq_u16(nz3, vorrq_u16(r3c, vandq_u16(veorq_u16(vw, vx3), v_sign16)));
                    vst1q_u16((prod[0] + i), p0);
                    vst1q_u16((prod[1] + i), p1);
                    vst1q_u16((prod[2] + i), p2);
                    vst1q_u16((prod[3] + i), p3);
                    vmax0 = vmaxq_u16(vmax0, vandq_u16(r0c, nz0));
                    vmax1 = vmaxq_u16(vmax1, vandq_u16(r1c, nz1));
                    vmax2 = vmaxq_u16(vmax2, vandq_u16(r2c, nz2));
                    vmax3 = vmaxq_u16(vmax3, vandq_u16(r3c, nz3));
                }
                const uint16x8_t vmax_arr[4] = {vmax0, vmax1, vmax2, vmax3};
                const uint16_t * xs_arr[4] = {x0, x1, x2, x3};
                for (int k = 0; (k < 4); (++k)) {
#if defined(__aarch64__)
                    uint16_t rm = vmaxvq_u16(vmax_arr[k]);
#else
                    uint16x4_t m4 = vmax_u16(vget_low_u16(vmax_arr[k]), vget_high_u16(vmax_arr[k]));
                    m4 = vpmax_u16(m4, m4);
                    m4 = vpmax_u16(m4, m4);
                    uint16_t rm = vget_lane_u16(m4, 0);
#endif
                    for (size_t j = i; (j < len); (++j)) {
                        uint16_t pv = p16_mul(w_row[(off + j)], xs_arr[k][(off + j)]);
                        prod[k][j] = pv;
                        uint16_t rv = ((uint16_t)((pv & PTLF_CODE_MAX16)));
                        if ((rv > rm)) {
                            rm = rv;
                        }
                    }
                    int32_t cq = 0;
                    int32_t cs = ptlf_p16_sum_block_acc(prod[k], len, rm, (&cq));
                    ptlf_acc_merge((&acc[k]), cs, cq);
                }
            }
            for (int k = 0; (k < 4); (++k)) {
                dst[(((t + ((size_t)(k))) * n_rows) + r)] = ptlf_acc_finish(acc[k]);
            }
        }
#endif
#endif
#endif
        for (; (t < n_tokens); (++t)) {
            dst[((t * n_rows) + r)] = ptlf_p16_dot_vec(w_row, (X + (t * n_cols)), n_cols);
        }
    }
}
// Pure-integer mB mag -> signed int8_t magnitude table (127 * T^(-(lvls - mag) * stride(B) / 256))
static inline const int8_t * ptlf_m32_level_i8_table(int B) {
    static int8_t tbl[8][128];
    static int inited = 0;
    if ((!inited)) {
        const int32_t * mant = p16_mant_table();
        const int32_t * inv_q = p16_inv_q_table();
        for (int b = 2; (b <= 7); (++b)) {
            const int32_t stride = (16 * (1 << (7 - b)));
            const int32_t lvls = ((1 << b) - 1);
            tbl[b][0] = 0;
            for (int32_t m = 1; (m <= lvls); (++m)) {
                int32_t diff = ((lvls - m) * stride);
                int32_t q = (diff >> 8);
                int32_t k = (diff & 255);
                int32_t mag;
                if ((k == 0)) {
                    mag = ((q < PTLF_ADD_CUTOFF) ? (((127 * inv_q[q]) + 1024) >> 11) : 0);
                } else {
                    int32_t t = (((q + 1) < PTLF_ADD_CUTOFF) ? ((mant[(256 - k)] * inv_q[(q + 1)]) >> 11) : 0);
                    mag = (((127 * t) + 1024) >> 11);
                }
                if ((mag > 127)) {
                    mag = 127;
                }
                tbl[b][m] = ((int8_t)(mag));
            }
        }
        inited = 1;
    }
    return tbl[(((B >= 2) && (B <= 7)) ? B : 7)];
}
static inline int8_t ptlf_m32_elem_to_i8(int B, ptlf_m32_elem_t q) {
    if ((q.mag == 0)) {
        return 0;
    }
    int8_t mag = ptlf_m32_level_i8_table(B)[q.mag];
    return (q.neg ? ((int8_t)((-mag))) : mag);
}
// 16-entry signed int8 LUT + SIMD pshufb/vtbl nibble unpacker for m3/m2 (exact)
static inline const int8_t * ptlf_m32_u4_lut16(int B) {
    static int8_t lut[4][16];
    static int inited = 0;
    if ((!inited)) {
        for (int b = 2; (b <= 3); (++b)) {
            for (int n = 0; (n < 16); (++n)) {
                lut[b][n] = ptlf_m32_elem_to_i8(b, m32_make_elem(((uint8_t)(((n >> 3) & 1))), ((uint8_t)((n & 7)))));
            }
        }
        inited = 1;
    }
    return lut[((B == 2) ? 2 : 3)];
}
static inline void ptlf_unpack_u4_block_i8_simd(int8_t * dst32, int B, const uint8_t * qs16) {
    const int8_t * lut = ptlf_m32_u4_lut16(B);
#if defined(__AVX2__)
    __m128i raw = _mm_loadu_si128(((const __m128i *)(qs16)));
    __m128i mask = _mm_set1_epi8(15);
    __m128i lo = _mm_and_si128(raw, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    __m128i nib0 = _mm_unpacklo_epi8(lo, hi);
    __m128i nib1 = _mm_unpackhi_epi8(lo, hi);
    __m256i nibs = _mm256_inserti128_si256(_mm256_castsi128_si256(nib0), nib1, 1);
    __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(((const __m128i *)(lut))));
    __m256i out = _mm256_shuffle_epi8(lut256, nibs);
    _mm256_storeu_si256(((__m256i *)(dst32)), out);
#else
#if defined(__aarch64__)
    uint8x16_t raw = vld1q_u8(qs16);
    uint8x16_t lo = vandq_u8(raw, vdupq_n_u8(15));
    uint8x16_t hi = vshrq_n_u8(raw, 4);
    int8x16_t tbl = vld1q_s8(lut);
    int8x16_t r_lo = vqtbl1q_s8(tbl, lo);
    int8x16_t r_hi = vqtbl1q_s8(tbl, hi);
    vst1q_s8(dst32, vzip1q_s8(r_lo, r_hi));
    vst1q_s8((dst32 + 16), vzip2q_s8(r_lo, r_hi));
#else
    for (size_t i = 0; (i < 16); (++i)) {
        uint8_t b = qs16[i];
        dst32[(i * 2)] = lut[(b & 15)];
        dst32[((i * 2) + 1)] = lut[(b >> 4)];
    }
#endif
#endif
}
// 256-entry m7 packed->u8 LUT + AVX2 block32 m7 quantizer + gather-free 4-wide SIMD bucket term kernel
static inline const uint8_t * ptlf_m7_u8_lut(void) {
    static uint8_t lut[256];
    static int inited = 0;
    if ((!inited)) {
        for (int p = 0; (p < 256); (++p)) {
            ptlf_m32_elem_t q = m32_unpack_u8(((uint8_t)(p)));
            lut[p] = ((uint8_t)((((uint8_t)(ptlf_m32_elem_to_i8(7, q))) ^ 128u)));
        }
        inited = 1;
    }
    return lut;
}
static inline void ptlf_m7_quant_block32_u8(uint8_t * dst_qs, uint8_t * dst_xu, uint16_t sc, const uint16_t * rot) {
    if ((sc == 0)) {
        if (dst_qs) {
            memset(dst_qs, 0, 32);
        }
        if (dst_xu) {
            memset(dst_xu, 128, 32);
        }
        return;
    }
    const uint8_t * lut = (dst_xu ? ptlf_m7_u8_lut() : NULL);
#if defined(__AVX2__)
    __m256i vsc = _mm256_set1_epi16(((int16_t)(sc)));
    __m256i vmask_r = _mm256_set1_epi16(32767);
    __m256i vmask_s = _mm256_set1_epi16(((int16_t)(-32768)));
    __m256i v8 = _mm256_set1_epi16(8);
    __m256i v127 = _mm256_set1_epi16(127);
    __m256i v0 = _mm256_setzero_si256();
    __m256i vc0 = _mm256_loadu_si256(((const __m256i *)(rot)));
    __m256i vr0 = _mm256_and_si256(vc0, vmask_r);
    __m256i vi0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_subs_epu16(vsc, vr0), v8), 4);
    __m256i vm0 = _mm256_andnot_si256(_mm256_cmpeq_epi16(vr0, v0), _mm256_subs_epu16(v127, vi0));
    __m256i vs0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_and_si256(vc0, vmask_s), 8), _mm256_cmpgt_epi16(vm0, v0));
    __m256i vp0 = _mm256_or_si256(vm0, vs0);
    __m256i vc1 = _mm256_loadu_si256(((const __m256i *)((rot + 16))));
    __m256i vr1 = _mm256_and_si256(vc1, vmask_r);
    __m256i vi1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_subs_epu16(vsc, vr1), v8), 4);
    __m256i vm1 = _mm256_andnot_si256(_mm256_cmpeq_epi16(vr1, v0), _mm256_subs_epu16(v127, vi1));
    __m256i vs1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_and_si256(vc1, vmask_s), 8), _mm256_cmpgt_epi16(vm1, v0));
    __m256i vp1 = _mm256_or_si256(vm1, vs1);
    __m256i vq32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(vp0, vp1), 216);
    uint8_t qtmp[32];
    uint8_t * qp = (dst_qs ? dst_qs : qtmp);
    _mm256_storeu_si256(((__m256i *)(qp)), vq32);
    if (dst_xu) {
        for (size_t i = 0; (i < 32); (++i)) {
            dst_xu[i] = lut[qp[i]];
        }
    }
#else
    for (size_t i = 0; (i < 32); (++i)) {
        ptlf_m32_elem_t q = m32_quant_elem(7, sc, rot[i]);
        uint8_t p = m32_pack_u8(q);
        if (dst_qs) {
            dst_qs[i] = p;
        }
        if (dst_xu) {
            dst_xu[i] = lut[p];
        }
    }
#endif
}
static inline int32_t ptlf_mant_poly3_s32(int32_t k) {
    int32_t t1 = (((k * 87) >> 8) + 388);
    int32_t t2 = (((t1 * k) >> 8) + 1244);
    return (2048 + (((t2 * k) + 128) >> 8));
}
static inline int32_t ptlf_scale_down_binexp_s32(int32_t s, int32_t d) {
    if ((d >= 14)) {
        return 0;
    }
    if ((d & 1)) {
        s = ((s * 1113) >> 11);
    }
    if ((d & 2)) {
        s = ((s * 605) >> 11);
    }
    if ((d & 4)) {
        s = ((s * 179) >> 11);
    }
    if ((d & 8)) {
        s = ((s * 16) >> 11);
    }
    return s;
}
static inline void ptlf_bucket_terms_x4(int32_t * out_qi4, int32_t * out_term4, const int32_t * dot4, uint16_t ws0, uint16_t ws1, uint16_t ws2, uint16_t ws3, uint16_t xs, const int32_t * mant) {
    ((void)(mant));
#if defined(__AVX2__)
    __m128i vws = _mm_set_epi32(((int32_t)(ws3)), ((int32_t)(ws2)), ((int32_t)(ws1)), ((int32_t)(ws0)));
    __m128i vxs = _mm_set1_epi32((((int32_t)(xs)) - PTLF_BIAS16));
    __m128i vrs = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(vws, vxs), _mm_set1_epi32(1)), _mm_set1_epi32(PTLF_CODE_MAX16));
    __m128i vqi = _mm_srli_epi32(vrs, 8);
    __m128i vk = _mm_and_si128(vrs, _mm_set1_epi32(255));
    __m128i vt1 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vk, _mm_set1_epi32(87)), 8), _mm_set1_epi32(388));
    __m128i vt2 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vt1, vk), 8), _mm_set1_epi32(1244));
    __m128i vm = _mm_add_epi32(_mm_set1_epi32(2048), _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(vt2, vk), _mm_set1_epi32(128)), 8));
    __m128i vd = _mm_loadu_si128(((const __m128i *)(dot4)));
    __m128i vt = _mm_srai_epi32(_mm_mullo_epi32(vd, vm), 13);
    _mm_storeu_si128(((__m128i *)(out_qi4)), vqi);
    _mm_storeu_si128(((__m128i *)(out_term4)), vt);
#else
#if defined(__ARM_NEON)
    int32_t wsa[4] = {((int32_t)(ws0)), ((int32_t)(ws1)), ((int32_t)(ws2)), ((int32_t)(ws3))};
    int32x4_t vws = vld1q_s32(wsa);
    int32x4_t vxs = vdupq_n_s32((((int32_t)(xs)) - PTLF_BIAS16));
    int32x4_t vrs = vminq_s32(vmaxq_s32(vaddq_s32(vws, vxs), vdupq_n_s32(1)), vdupq_n_s32(PTLF_CODE_MAX16));
    int32x4_t vqi = vshrq_n_s32(vrs, 8);
    int32x4_t vk = vandq_s32(vrs, vdupq_n_s32(255));
    int32x4_t vt1 = vaddq_s32(vshrq_n_s32(vmulq_s32(vk, vdupq_n_s32(87)), 8), vdupq_n_s32(388));
    int32x4_t vt2 = vaddq_s32(vshrq_n_s32(vmulq_s32(vt1, vk), 8), vdupq_n_s32(1244));
    int32x4_t vm = vaddq_s32(vdupq_n_s32(2048), vshrq_n_s32(vaddq_s32(vmulq_s32(vt2, vk), vdupq_n_s32(128)), 8));
    int32x4_t vd = vld1q_s32(dot4);
    int32x4_t vt = vshrq_n_s32(vmulq_s32(vd, vm), 13);
    vst1q_s32(out_qi4, vqi);
    vst1q_s32(out_term4, vt);
#else
    uint16_t wsa[4] = {ws0, ws1, ws2, ws3};
    int32_t xs_b = (((int32_t)(xs)) - PTLF_BIAS16);
    for (int i = 0; (i < 4); (++i)) {
        int32_t rs_raw = (((int32_t)(wsa[i])) + xs_b);
        int32_t rs = ((rs_raw < 1) ? 1 : ((rs_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rs_raw));
        out_qi4[i] = (rs >> 8);
        out_term4[i] = ((dot4[i] * ptlf_mant_poly3_s32((rs & 255))) >> 13);
    }
#endif
#endif
}
// 32-element uint8(x_i8 + 128) x int8(w_i8) dot product (4x4 transpose-reduced on AVX512-VNNI/AVX2, NEON, scalar)
static inline int32_t ptlf_dot32_u8_i8_vec(const uint8_t * x_u8, const int8_t * w_i8, int16_t w_qsum) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    __m256i xv = _mm256_loadu_si256(((const __m256i *)(x_u8)));
    __m256i wv = _mm256_loadu_si256(((const __m256i *)(w_i8)));
    __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, wv);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    return (_mm_cvtsi128_si32(s1) - (((int32_t)(w_qsum)) << 7));
#else
#if defined(__AVX2__)
    __m256i x_i8 = _mm256_xor_si256(_mm256_loadu_si256(((const __m256i *)(x_u8))), _mm256_set1_epi8(((char)(128))));
    __m256i w_v = _mm256_loadu_si256(((const __m256i *)(w_i8)));
    __m256i ax = _mm256_abs_epi8(x_i8);
    __m256i sw = _mm256_sign_epi8(w_v, x_i8);
    __m256i p16 = _mm256_maddubs_epi16(ax, sw);
    __m256i acc = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    ((void)(w_qsum));
    return _mm_cvtsi128_si32(s1);
#else
#if defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    const uint8x16_t v_xor = vdupq_n_u8(128);
    for (int off = 0; (off < 32); off += 16) {
        int8x16_t xv = vreinterpretq_s8_u8(veorq_u8(vld1q_u8((x_u8 + off)), v_xor));
        int8x16_t wv = vld1q_s8((w_i8 + off));
        int16x8_t lo = vmull_s8(vget_low_s8(xv), vget_low_s8(wv));
        int16x8_t hi = vmull_s8(vget_high_s8(xv), vget_high_s8(wv));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
    }
    ((void)(w_qsum));
#if defined(__aarch64__)
    return vaddvq_s32(acc);
#else
    int32x2_t s2 = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    return vget_lane_s32(vpadd_s32(s2, s2), 0);
#endif
#else
    int32_t sum = 0;
    for (int i = 0; (i < 32); (++i)) {
        sum += (((int32_t)(((int8_t)((x_u8[i] ^ 128u))))) * ((int32_t)(w_i8[i])));
    }
    ((void)(w_qsum));
    return sum;
#endif
#endif
#endif
}
static inline void ptlf_dot32_u8_i8_x2(int32_t * out2, const uint8_t * x_u8, const int8_t * w0, const int8_t * w1, int16_t wq0, int16_t wq1) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    __m256i xv = _mm256_loadu_si256(((const __m256i *)(x_u8)));
    __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, _mm256_loadu_si256(((const __m256i *)(w0))));
    __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, _mm256_loadu_si256(((const __m256i *)(w1))));
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    __m128i h01 = _mm_hadd_epi32(s0, s1);
    __m128i r01 = _mm_hadd_epi32(h01, h01);
    out2[0] = (_mm_cvtsi128_si32(r01) - (((int32_t)(wq0)) << 7));
    out2[1] = (_mm_extract_epi32(r01, 1) - (((int32_t)(wq1)) << 7));
#else
#if defined(__AVX2__)
    __m256i x_i8 = _mm256_xor_si256(_mm256_loadu_si256(((const __m256i *)(x_u8))), _mm256_set1_epi8(((char)(128))));
    __m256i ax = _mm256_abs_epi8(x_i8);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(((const __m256i *)(w0))), x_i8)), ones);
    __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(((const __m256i *)(w1))), x_i8)), ones);
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    __m128i h01 = _mm_hadd_epi32(s0, s1);
    __m128i r01 = _mm_hadd_epi32(h01, h01);
    ((void)(wq0));
    ((void)(wq1));
    out2[0] = _mm_cvtsi128_si32(r01);
    out2[1] = _mm_extract_epi32(r01, 1);
#else
    out2[0] = ptlf_dot32_u8_i8_vec(x_u8, w0, wq0);
    out2[1] = ptlf_dot32_u8_i8_vec(x_u8, w1, wq1);
#endif
#endif
}
static inline void ptlf_dot32_u8_i8_x4(int32_t * out4, const uint8_t * x_u8, const int8_t * w0, const int8_t * w1, const int8_t * w2, const int8_t * w3, int16_t wq0, int16_t wq1, int16_t wq2, int16_t wq3) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    __m256i xv = _mm256_loadu_si256(((const __m256i *)(x_u8)));
    __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, _mm256_loadu_si256(((const __m256i *)(w0))));
    __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, _mm256_loadu_si256(((const __m256i *)(w1))));
    __m256i a2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, _mm256_loadu_si256(((const __m256i *)(w2))));
    __m256i a3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, _mm256_loadu_si256(((const __m256i *)(w3))));
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i s3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
    __m128i t0 = _mm_unpacklo_epi32(s0, s1);
    __m128i t1 = _mm_unpacklo_epi32(s2, s3);
    __m128i t2 = _mm_unpackhi_epi32(s0, s1);
    __m128i t3 = _mm_unpackhi_epi32(s2, s3);
    __m128i col0 = _mm_unpacklo_epi64(t0, t1);
    __m128i col1 = _mm_unpackhi_epi64(t0, t1);
    __m128i col2 = _mm_unpacklo_epi64(t2, t3);
    __m128i col3 = _mm_unpackhi_epi64(t2, t3);
    __m128i r4 = _mm_add_epi32(_mm_add_epi32(col0, col1), _mm_add_epi32(col2, col3));
    __m128i q4 = _mm_slli_epi32(_mm_set_epi32(((int32_t)(wq3)), ((int32_t)(wq2)), ((int32_t)(wq1)), ((int32_t)(wq0))), 7);
    _mm_storeu_si128(((__m128i *)(out4)), _mm_sub_epi32(r4, q4));
#else
#if defined(__AVX2__)
    __m256i x_i8 = _mm256_xor_si256(_mm256_loadu_si256(((const __m256i *)(x_u8))), _mm256_set1_epi8(((char)(128))));
    __m256i ax = _mm256_abs_epi8(x_i8);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(((const __m256i *)(w0))), x_i8)), ones);
    __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(((const __m256i *)(w1))), x_i8)), ones);
    __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(((const __m256i *)(w2))), x_i8)), ones);
    __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(((const __m256i *)(w3))), x_i8)), ones);
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i s3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
    __m128i t0 = _mm_unpacklo_epi32(s0, s1);
    __m128i t1 = _mm_unpacklo_epi32(s2, s3);
    __m128i t2 = _mm_unpackhi_epi32(s0, s1);
    __m128i t3 = _mm_unpackhi_epi32(s2, s3);
    __m128i col0 = _mm_unpacklo_epi64(t0, t1);
    __m128i col1 = _mm_unpackhi_epi64(t0, t1);
    __m128i col2 = _mm_unpacklo_epi64(t2, t3);
    __m128i col3 = _mm_unpackhi_epi64(t2, t3);
    __m128i r4 = _mm_add_epi32(_mm_add_epi32(col0, col1), _mm_add_epi32(col2, col3));
    ((void)(wq0));
    ((void)(wq1));
    ((void)(wq2));
    ((void)(wq3));
    _mm_storeu_si128(((__m128i *)(out4)), r4);
#else
#if defined(__ARM_NEON)
    const uint8x16_t v_xor = vdupq_n_u8(128);
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0);
    for (int off = 0; (off < 32); off += 16) {
        int8x16_t xv = vreinterpretq_s8_u8(veorq_u8(vld1q_u8((x_u8 + off)), v_xor));
        int8x16_t wv0 = vld1q_s8((w0 + off));
        int8x16_t wv1 = vld1q_s8((w1 + off));
        int8x16_t wv2 = vld1q_s8((w2 + off));
        int8x16_t wv3 = vld1q_s8((w3 + off));
        a0 = vpadalq_s16(vpadalq_s16(a0, vmull_s8(vget_low_s8(xv), vget_low_s8(wv0))), vmull_s8(vget_high_s8(xv), vget_high_s8(wv0)));
        a1 = vpadalq_s16(vpadalq_s16(a1, vmull_s8(vget_low_s8(xv), vget_low_s8(wv1))), vmull_s8(vget_high_s8(xv), vget_high_s8(wv1)));
        a2 = vpadalq_s16(vpadalq_s16(a2, vmull_s8(vget_low_s8(xv), vget_low_s8(wv2))), vmull_s8(vget_high_s8(xv), vget_high_s8(wv2)));
        a3 = vpadalq_s16(vpadalq_s16(a3, vmull_s8(vget_low_s8(xv), vget_low_s8(wv3))), vmull_s8(vget_high_s8(xv), vget_high_s8(wv3)));
    }
    ((void)(wq0));
    ((void)(wq1));
    ((void)(wq2));
    ((void)(wq3));
#if defined(__aarch64__)
    int32x4_t p01 = vpaddq_s32(a0, a1);
    int32x4_t p23 = vpaddq_s32(a2, a3);
    vst1q_s32(out4, vpaddq_s32(p01, p23));
#else
    out4[0] = vget_lane_s32(vpadd_s32(vadd_s32(vget_low_s32(a0), vget_high_s32(a0)), vadd_s32(vget_low_s32(a0), vget_high_s32(a0))), 0);
    out4[1] = vget_lane_s32(vpadd_s32(vadd_s32(vget_low_s32(a1), vget_high_s32(a1)), vadd_s32(vget_low_s32(a1), vget_high_s32(a1))), 0);
    out4[2] = vget_lane_s32(vpadd_s32(vadd_s32(vget_low_s32(a2), vget_high_s32(a2)), vadd_s32(vget_low_s32(a2), vget_high_s32(a2))), 0);
    out4[3] = vget_lane_s32(vpadd_s32(vadd_s32(vget_low_s32(a3), vget_high_s32(a3)), vadd_s32(vget_low_s32(a3), vget_high_s32(a3))), 0);
#endif
#else
    out4[0] = ptlf_dot32_u8_i8_vec(x_u8, w0, wq0);
    out4[1] = ptlf_dot32_u8_i8_vec(x_u8, w1, wq1);
    out4[2] = ptlf_dot32_u8_i8_vec(x_u8, w2, wq2);
    out4[3] = ptlf_dot32_u8_i8_vec(x_u8, w3, wq3);
#endif
#endif
#endif
}
// Register-resident 4-wide SIMD accumulator (mant_poly3 + scale_down_binexp, zero gather, zero stack buckets)
typedef struct {
    int32_t sum[4];
    int32_t q[4];
} ptlf_acc4_t;
static inline void ptlf_acc4_init(ptlf_acc4_t * a) {
    for (int i = 0; (i < 4); (++i)) {
        a->sum[i] = 0;
        a->q[i] = 0;
    }
}
#if defined(__AVX2__)
static inline __m128i ptlf_sse_scale_down_binexp(__m128i s, __m128i d) {
    __m128i m_zero = _mm_cmpgt_epi32(d, _mm_set1_epi32(13));
    s = _mm_andnot_si128(m_zero, s);
    __m128i m0 = _mm_cmpeq_epi32(_mm_and_si128(d, _mm_set1_epi32(1)), _mm_set1_epi32(1));
    s = _mm_blendv_epi8(s, _mm_srai_epi32(_mm_mullo_epi32(s, _mm_set1_epi32(1113)), 11), m0);
    __m128i m1 = _mm_cmpeq_epi32(_mm_and_si128(d, _mm_set1_epi32(2)), _mm_set1_epi32(2));
    s = _mm_blendv_epi8(s, _mm_srai_epi32(_mm_mullo_epi32(s, _mm_set1_epi32(605)), 11), m1);
    __m128i m2 = _mm_cmpeq_epi32(_mm_and_si128(d, _mm_set1_epi32(4)), _mm_set1_epi32(4));
    s = _mm_blendv_epi8(s, _mm_srai_epi32(_mm_mullo_epi32(s, _mm_set1_epi32(179)), 11), m2);
    __m128i m3 = _mm_cmpeq_epi32(_mm_and_si128(d, _mm_set1_epi32(8)), _mm_set1_epi32(8));
    s = _mm_blendv_epi8(s, _mm_srai_epi32(_mm_mullo_epi32(s, _mm_set1_epi32(16)), 11), m3);
    return s;
}
#endif
#if defined(__ARM_NEON)
static inline int32x4_t ptlf_neon_scale_down_binexp(int32x4_t s, int32x4_t d) {
    uint32x4_t m_zero = vcgeq_s32(d, vdupq_n_s32(14));
    s = vbslq_s32(m_zero, vdupq_n_s32(0), s);
    uint32x4_t m0 = vtstq_s32(d, vdupq_n_s32(1));
    s = vbslq_s32(m0, vshrq_n_s32(vmulq_s32(s, vdupq_n_s32(1113)), 11), s);
    uint32x4_t m1 = vtstq_s32(d, vdupq_n_s32(2));
    s = vbslq_s32(m1, vshrq_n_s32(vmulq_s32(s, vdupq_n_s32(605)), 11), s);
    uint32x4_t m2 = vtstq_s32(d, vdupq_n_s32(4));
    s = vbslq_s32(m2, vshrq_n_s32(vmulq_s32(s, vdupq_n_s32(179)), 11), s);
    uint32x4_t m3 = vtstq_s32(d, vdupq_n_s32(8));
    s = vbslq_s32(m3, vshrq_n_s32(vmulq_s32(s, vdupq_n_s32(16)), 11), s);
    return s;
}
#endif
static inline void ptlf_acc4_merge_cs_cq(ptlf_acc4_t * acc, const int32_t * cs4, const int32_t * cq4) {
#if defined(__AVX2__)
    __m128i v_zero = _mm_setzero_si128();
    __m128i v_cs = _mm_loadu_si128(((const __m128i *)(cs4)));
    __m128i m_cs_z = _mm_cmpeq_epi32(v_cs, v_zero);
    if ((_mm_movemask_epi8(m_cs_z) == 65535)) {
        return;
    }
    __m128i v_cq = _mm_loadu_si128(((const __m128i *)(cq4)));
    __m128i as = _mm_loadu_si128(((const __m128i *)(acc->sum)));
    __m128i aq = _mm_loadu_si128(((const __m128i *)(acc->q)));
    __m128i m_as_z = _mm_cmpeq_epi32(as, v_zero);
    __m128i q_new = _mm_max_epi32(aq, v_cq);
    __m128i s_acc = ptlf_sse_scale_down_binexp(as, _mm_sub_epi32(q_new, aq));
    __m128i s_c = ptlf_sse_scale_down_binexp(v_cs, _mm_sub_epi32(q_new, v_cq));
    __m128i sum1 = _mm_add_epi32(s_acc, s_c);
    __m128i res_s = _mm_blendv_epi8(_mm_blendv_epi8(sum1, v_cs, m_as_z), as, m_cs_z);
    __m128i res_q = _mm_blendv_epi8(_mm_blendv_epi8(q_new, v_cq, m_as_z), aq, m_cs_z);
    __m128i v_lim = _mm_set1_epi32(1048575);
    __m128i m_hi = _mm_cmpgt_epi32(_mm_abs_epi32(res_s), v_lim);
    if (_mm_movemask_epi8(m_hi)) {
        __m128i v_1113 = _mm_set1_epi32(1113);
        __m128i v_one = _mm_set1_epi32(1);
        res_s = _mm_blendv_epi8(res_s, _mm_srai_epi32(_mm_mullo_epi32(_mm_srai_epi32(res_s, 1), v_1113), 10), m_hi);
        res_q = _mm_blendv_epi8(res_q, _mm_add_epi32(res_q, v_one), m_hi);
        m_hi = _mm_cmpgt_epi32(_mm_abs_epi32(res_s), v_lim);
        if (_mm_movemask_epi8(m_hi)) {
            res_s = _mm_blendv_epi8(res_s, _mm_srai_epi32(_mm_mullo_epi32(_mm_srai_epi32(res_s, 1), v_1113), 10), m_hi);
            res_q = _mm_blendv_epi8(res_q, _mm_add_epi32(res_q, v_one), m_hi);
        }
    }
    _mm_storeu_si128(((__m128i *)(acc->sum)), res_s);
    _mm_storeu_si128(((__m128i *)(acc->q)), res_q);
#else
#if defined(__ARM_NEON)
    int32x4_t v_zero = vdupq_n_s32(0);
    int32x4_t v_cs = vld1q_s32(cs4);
    uint32x4_t m_cs_z = vceqq_s32(v_cs, v_zero);
    int32x4_t v_cq = vld1q_s32(cq4);
    int32x4_t as = vld1q_s32(acc->sum);
    int32x4_t aq = vld1q_s32(acc->q);
    uint32x4_t m_as_z = vceqq_s32(as, v_zero);
    int32x4_t q_new = vmaxq_s32(aq, v_cq);
    int32x4_t s_acc = ptlf_neon_scale_down_binexp(as, vsubq_s32(q_new, aq));
    int32x4_t s_c = ptlf_neon_scale_down_binexp(v_cs, vsubq_s32(q_new, v_cq));
    int32x4_t sum1 = vaddq_s32(s_acc, s_c);
    int32x4_t res_s = vbslq_s32(m_cs_z, as, vbslq_s32(m_as_z, v_cs, sum1));
    int32x4_t res_q = vbslq_s32(m_cs_z, aq, vbslq_s32(m_as_z, v_cq, q_new));
    int32x4_t v_lim = vdupq_n_s32(1048576);
    int32x4_t v_1113 = vdupq_n_s32(1113);
    int32x4_t v_one = vdupq_n_s32(1);
    uint32x4_t m_hi = vcgeq_s32(vabsq_s32(res_s), v_lim);
    res_s = vbslq_s32(m_hi, vshrq_n_s32(vmulq_s32(vshrq_n_s32(res_s, 1), v_1113), 10), res_s);
    res_q = vbslq_s32(m_hi, vaddq_s32(res_q, v_one), res_q);
    m_hi = vcgeq_s32(vabsq_s32(res_s), v_lim);
    res_s = vbslq_s32(m_hi, vshrq_n_s32(vmulq_s32(vshrq_n_s32(res_s, 1), v_1113), 10), res_s);
    res_q = vbslq_s32(m_hi, vaddq_s32(res_q, v_one), res_q);
    vst1q_s32(acc->sum, res_s);
    vst1q_s32(acc->q, res_q);
#else
    for (int i = 0; (i < 4); (++i)) {
        int32_t cs = cs4[i];
        if ((cs == 0)) {
            continue;
        }
        int32_t cq = cq4[i];
        int32_t as = acc->sum[i];
        int32_t aq = acc->q[i];
        int32_t res_s = 0;
        int32_t res_q = 0;
        if ((as == 0)) {
            res_s = cs;
            res_q = cq;
        } else {
            int32_t q_new = ((aq >= cq) ? aq : cq);
            res_s = (ptlf_scale_down_binexp_s32(as, (q_new - aq)) + ptlf_scale_down_binexp_s32(cs, (q_new - cq)));
            res_q = q_new;
        }
        if (((res_s >= 1048576) || (res_s <= -1048576))) {
            res_s = (((res_s >> 1) * 1113) >> 10);
            (++res_q);
            if (((res_s >= 1048576) || (res_s <= -1048576))) {
                res_s = (((res_s >> 1) * 1113) >> 10);
                (++res_q);
            }
        }
        acc->sum[i] = res_s;
        acc->q[i] = res_q;
    }
#endif
#endif
}
static inline void ptlf_acc4_merge_dots(ptlf_acc4_t * acc, const int32_t * dot4, uint16_t ws0, uint16_t ws1, uint16_t ws2, uint16_t ws3, uint16_t xs) {
    if ((xs == 0)) {
        return;
    }
#if defined(__AVX2__)
    __m128i v_zero = _mm_setzero_si128();
    __m128i vws = _mm_set_epi32(((int32_t)(ws3)), ((int32_t)(ws2)), ((int32_t)(ws1)), ((int32_t)(ws0)));
    __m128i m_wnz = _mm_cmpgt_epi32(vws, v_zero);
    __m128i vxs = _mm_set1_epi32((((int32_t)(xs)) - PTLF_BIAS16));
    __m128i vrs = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(vws, vxs), _mm_set1_epi32(1)), _mm_set1_epi32(PTLF_CODE_MAX16));
    __m128i v_cq = _mm_sub_epi32(_mm_srli_epi32(vrs, 8), _mm_set1_epi32((PTLF_BIAS16 / PTLF_RUNGS16)));
    __m128i vk = _mm_and_si128(vrs, _mm_set1_epi32(255));
    __m128i vt1 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vk, _mm_set1_epi32(87)), 8), _mm_set1_epi32(388));
    __m128i vt2 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vt1, vk), 8), _mm_set1_epi32(1244));
    __m128i vm = _mm_add_epi32(_mm_set1_epi32(2048), _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(vt2, vk), _mm_set1_epi32(128)), 8));
    __m128i vd = _mm_loadu_si128(((const __m128i *)(dot4)));
    __m128i v_cs = _mm_and_si128(m_wnz, _mm_srai_epi32(_mm_mullo_epi32(vd, vm), 13));
    int32_t cs4[4];
    int32_t cq4[4];
    _mm_storeu_si128(((__m128i *)(cs4)), v_cs);
    _mm_storeu_si128(((__m128i *)(cq4)), v_cq);
    ptlf_acc4_merge_cs_cq(acc, cs4, cq4);
#else
#if defined(__ARM_NEON)
    int32_t wsa[4] = {((int32_t)(ws0)), ((int32_t)(ws1)), ((int32_t)(ws2)), ((int32_t)(ws3))};
    int32x4_t vws = vld1q_s32(wsa);
    uint32x4_t m_wnz = vcgtq_s32(vws, vdupq_n_s32(0));
    int32x4_t vxs = vdupq_n_s32((((int32_t)(xs)) - PTLF_BIAS16));
    int32x4_t vrs = vminq_s32(vmaxq_s32(vaddq_s32(vws, vxs), vdupq_n_s32(1)), vdupq_n_s32(PTLF_CODE_MAX16));
    int32x4_t v_cq = vsubq_s32(vshrq_n_s32(vrs, 8), vdupq_n_s32((PTLF_BIAS16 / PTLF_RUNGS16)));
    int32x4_t vk = vandq_s32(vrs, vdupq_n_s32(255));
    int32x4_t vt1 = vaddq_s32(vshrq_n_s32(vmulq_s32(vk, vdupq_n_s32(87)), 8), vdupq_n_s32(388));
    int32x4_t vt2 = vaddq_s32(vshrq_n_s32(vmulq_s32(vt1, vk), 8), vdupq_n_s32(1244));
    int32x4_t vm = vaddq_s32(vdupq_n_s32(2048), vshrq_n_s32(vaddq_s32(vmulq_s32(vt2, vk), vdupq_n_s32(128)), 8));
    int32x4_t vd = vld1q_s32(dot4);
    int32x4_t v_cs = vbslq_s32(m_wnz, vshrq_n_s32(vmulq_s32(vd, vm), 13), vdupq_n_s32(0));
    int32_t cs4[4];
    int32_t cq4[4];
    vst1q_s32(cs4, v_cs);
    vst1q_s32(cq4, v_cq);
    ptlf_acc4_merge_cs_cq(acc, cs4, cq4);
#else
    uint16_t wsa[4] = {ws0, ws1, ws2, ws3};
    int32_t cs4[4];
    int32_t cq4[4];
    int32_t xs_b = (((int32_t)(xs)) - PTLF_BIAS16);
    for (int i = 0; (i < 4); (++i)) {
        if (((wsa[i] == 0) || (dot4[i] == 0))) {
            cs4[i] = 0;
            cq4[i] = 0;
        } else {
            int32_t rs_raw = (((int32_t)(wsa[i])) + xs_b);
            int32_t rs = ((rs_raw < 1) ? 1 : ((rs_raw > PTLF_CODE_MAX16) ? PTLF_CODE_MAX16 : rs_raw));
            cq4[i] = ((rs >> 8) - (PTLF_BIAS16 / PTLF_RUNGS16));
            cs4[i] = ((dot4[i] * ptlf_mant_poly3_s32((rs & 255))) >> 13);
        }
    }
    ptlf_acc4_merge_cs_cq(acc, cs4, cq4);
#endif
#endif
}
static inline void ptlf_acc4_finish(uint16_t * out4, const ptlf_acc4_t * acc) {
    for (int i = 0; (i < 4); (++i)) {
        ptlf_acc_t a = {acc->sum[i], acc->q[i]};
        out4[i] = ptlf_acc_finish(a);
    }
}
// Vectorized 5-stage fixed-point FWHT32 + pad_rot32 (proved in fwht32_stage5_equiv, fwht32_i32_no_overflow)
static inline void ptlf_fwht32_i32_simd(int32_t * v) {
#if defined(__AVX2__)
    __m256i r0 = _mm256_loadu_si256(((const __m256i *)(v)));
    __m256i r1 = _mm256_loadu_si256(((const __m256i *)((v + 8))));
    __m256i r2 = _mm256_loadu_si256(((const __m256i *)((v + 16))));
    __m256i r3 = _mm256_loadu_si256(((const __m256i *)((v + 24))));
    __m256i t0 = _mm256_add_epi32(r0, r2);
    __m256i t2 = _mm256_sub_epi32(r0, r2);
    __m256i t1 = _mm256_add_epi32(r1, r3);
    __m256i t3 = _mm256_sub_epi32(r1, r3);
    r0 = _mm256_add_epi32(t0, t1);
    r1 = _mm256_sub_epi32(t0, t1);
    r2 = _mm256_add_epi32(t2, t3);
    r3 = _mm256_sub_epi32(t2, t3);
    __m256i r0_sw = _mm256_permute2x128_si256(r0, r0, 1);
    r0 = _mm256_blend_epi32(_mm256_add_epi32(r0, r0_sw), _mm256_sub_epi32(r0_sw, r0), 240);
    __m256i r1_sw = _mm256_permute2x128_si256(r1, r1, 1);
    r1 = _mm256_blend_epi32(_mm256_add_epi32(r1, r1_sw), _mm256_sub_epi32(r1_sw, r1), 240);
    __m256i r2_sw = _mm256_permute2x128_si256(r2, r2, 1);
    r2 = _mm256_blend_epi32(_mm256_add_epi32(r2, r2_sw), _mm256_sub_epi32(r2_sw, r2), 240);
    __m256i r3_sw = _mm256_permute2x128_si256(r3, r3, 1);
    r3 = _mm256_blend_epi32(_mm256_add_epi32(r3, r3_sw), _mm256_sub_epi32(r3_sw, r3), 240);
    __m256i r0_s4 = _mm256_shuffle_epi32(r0, 78);
    r0 = _mm256_blend_epi32(_mm256_add_epi32(r0, r0_s4), _mm256_sub_epi32(r0_s4, r0), 204);
    __m256i r1_s4 = _mm256_shuffle_epi32(r1, 78);
    r1 = _mm256_blend_epi32(_mm256_add_epi32(r1, r1_s4), _mm256_sub_epi32(r1_s4, r1), 204);
    __m256i r2_s4 = _mm256_shuffle_epi32(r2, 78);
    r2 = _mm256_blend_epi32(_mm256_add_epi32(r2, r2_s4), _mm256_sub_epi32(r2_s4, r2), 204);
    __m256i r3_s4 = _mm256_shuffle_epi32(r3, 78);
    r3 = _mm256_blend_epi32(_mm256_add_epi32(r3, r3_s4), _mm256_sub_epi32(r3_s4, r3), 204);
    __m256i r0_s5 = _mm256_shuffle_epi32(r0, 177);
    r0 = _mm256_blend_epi32(_mm256_add_epi32(r0, r0_s5), _mm256_sub_epi32(r0_s5, r0), 170);
    __m256i r1_s5 = _mm256_shuffle_epi32(r1, 177);
    r1 = _mm256_blend_epi32(_mm256_add_epi32(r1, r1_s5), _mm256_sub_epi32(r1_s5, r1), 170);
    __m256i r2_s5 = _mm256_shuffle_epi32(r2, 177);
    r2 = _mm256_blend_epi32(_mm256_add_epi32(r2, r2_s5), _mm256_sub_epi32(r2_s5, r2), 170);
    __m256i r3_s5 = _mm256_shuffle_epi32(r3, 177);
    r3 = _mm256_blend_epi32(_mm256_add_epi32(r3, r3_s5), _mm256_sub_epi32(r3_s5, r3), 170);
    _mm256_storeu_si256(((__m256i *)(v)), r0);
    _mm256_storeu_si256(((__m256i *)((v + 8))), r1);
    _mm256_storeu_si256(((__m256i *)((v + 16))), r2);
    _mm256_storeu_si256(((__m256i *)((v + 24))), r3);
#else
    for (int i = 0; (i < 16); (++i)) {
        int32_t a = v[i];
        int32_t b = v[(i + 16)];
        v[i] = (a + b);
        v[(i + 16)] = (a - b);
    }
    for (int b = 0; (b < 32); b += 16) {
        for (int i = 0; (i < 8); (++i)) {
            int32_t a = v[(b + i)];
            int32_t c = v[((b + i) + 8)];
            v[(b + i)] = (a + c);
            v[((b + i) + 8)] = (a - c);
        }
    }
    for (int b = 0; (b < 32); b += 8) {
        for (int i = 0; (i < 4); (++i)) {
            int32_t a = v[(b + i)];
            int32_t c = v[((b + i) + 4)];
            v[(b + i)] = (a + c);
            v[((b + i) + 4)] = (a - c);
        }
    }
    for (int b = 0; (b < 32); b += 4) {
        for (int i = 0; (i < 2); (++i)) {
            int32_t a = v[(b + i)];
            int32_t c = v[((b + i) + 2)];
            v[(b + i)] = (a + c);
            v[((b + i) + 2)] = (a - c);
        }
    }
    for (int b = 0; (b < 32); b += 2) {
        int32_t a = v[b];
        int32_t c = v[(b + 1)];
        v[b] = (a + c);
        v[(b + 1)] = (a - c);
    }
#endif
}
static inline void ptlf_pad_rot32_simd(uint16_t * rot32, const uint16_t * src, size_t len) {
    if ((len == 0)) {
        memset(rot32, 0, (32 * sizeof(uint16_t)));
        return;
    }
    uint16_t tmp[32];
    if ((len == 32)) {
        for (size_t i = 0; (i < 32); (++i)) {
            uint16_t c = src[i];
            tmp[i] = (((PTLF_HAD32_SIGN_MASK >> i) & 1u) ? p16_neg(c) : c);
        }
    } else {
        size_t period = (2 * len);
        for (size_t i = 0; (i < 32); (++i)) {
            size_t m = (i % period);
            size_t si = ((m < len) ? m : ((period - 1) - m));
            uint16_t c = src[si];
            tmp[i] = (((PTLF_HAD32_SIGN_MASK >> i) & 1u) ? p16_neg(c) : c);
        }
    }
    uint16_t r_max = ptlf_p16_max_r_vec_simd(tmp, 32);
    if ((r_max == 0)) {
        memset(rot32, 0, (32 * sizeof(uint16_t)));
        return;
    }
    const int32_t q_max_u = ((int32_t)((r_max >> 8)));
    const int32_t q_max = (q_max_u - (PTLF_BIAS16 / PTLF_RUNGS16));
    int32_t fx[32];
#if defined(__AVX2__)
    __m128i v_qmax = _mm_set1_epi32(q_max_u);
    __m128i v_rmask = _mm_set1_epi32(PTLF_CODE_MAX16);
    __m128i v_smask = _mm_set1_epi32(PTLF_SIGN16);
    __m128i v_zero = _mm_setzero_si128();
    for (size_t i = 0; (i < 32); i += 4) {
        __m128i vc = _mm_cvtepu16_epi32(_mm_loadl_epi64(((const __m128i *)((tmp + i)))));
        __m128i vr = _mm_and_si128(vc, v_rmask);
        __m128i mnz = _mm_cmpgt_epi32(vr, v_zero);
        __m128i vd = _mm_sub_epi32(v_qmax, _mm_srli_epi32(vr, 8));
        __m128i vk = _mm_and_si128(vr, _mm_set1_epi32(255));
        __m128i vt1 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vk, _mm_set1_epi32(87)), 8), _mm_set1_epi32(388));
        __m128i vt2 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vt1, vk), 8), _mm_set1_epi32(1244));
        __m128i vm = _mm_add_epi32(_mm_set1_epi32(2048), _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(vt2, vk), _mm_set1_epi32(128)), 8));
        __m128i vsc = _mm_and_si128(mnz, ptlf_sse_scale_down_binexp(vm, vd));
        __m128i mneg = _mm_cmpeq_epi32(_mm_and_si128(vc, v_smask), v_smask);
        __m128i vout = _mm_blendv_epi8(vsc, _mm_sub_epi32(v_zero, vsc), mneg);
        _mm_storeu_si128(((__m128i *)((fx + i))), vout);
    }
#else
    for (size_t i = 0; (i < 32); (++i)) {
        uint16_t c = tmp[i];
        uint16_t r = ((uint16_t)((c & PTLF_CODE_MAX16)));
        if ((r == 0)) {
            fx[i] = 0;
        } else {
            int32_t d = (q_max_u - ((int32_t)((r >> 8))));
            int32_t v = ptlf_scale_down_binexp_s32(ptlf_mant_poly3_s32((r & 255)), d);
            fx[i] = ((c & PTLF_SIGN16) ? (-v) : v);
        }
    }
#endif
    ptlf_fwht32_i32_simd(fx);
    int32_t q_out = (q_max - 3);
    uint16_t scale = (((len > 0) && (len < 32)) ? p16_sqrt(p16_div(p16_of_pos_int(((int32_t)(len))), p16_of_pos_int(32))) : PTLF_ONE16);
    for (size_t i = 0; (i < 32); (++i)) {
        int32_t v = fx[i];
        if ((v == 0)) {
            rot32[i] = 0;
        } else {
            int is_neg = (v < 0);
            int32_t mag = (is_neg ? (-v) : v);
            uint16_t code = p16_encode_mant(is_neg, q_out, (mag << 11));
            rot32[i] = ((scale != PTLF_ONE16) ? p16_mul(code, scale) : code);
        }
    }
}
// 8-wide AVX2 register-resident accumulator (acc_merge_x8) & fused FWHT32 -> i8/u8+qsum quantizer
typedef struct {
    int32_t sum[8];
    int32_t q[8];
} ptlf_acc8_t;
static inline void ptlf_acc8_init(ptlf_acc8_t * a) {
    for (int i = 0; (i < 8); (++i)) {
        a->sum[i] = 0;
        a->q[i] = 0;
    }
}
#if defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512BW__))
static inline __m256i ptlf_avx2_scale_down_binexp(__m256i s, __m256i d) {
    return ptlf_ext_isa_scale_down_binexp_v32(s, d);
}
#elif defined(__AVX2__)
static inline __m256i ptlf_avx2_scale_down_binexp(__m256i s, __m256i d) {
    __m256i m_zero = _mm256_cmpgt_epi32(d, _mm256_set1_epi32(13));
    s = _mm256_andnot_si256(m_zero, s);
    __m256i m0 = _mm256_cmpeq_epi32(_mm256_and_si256(d, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));
    s = _mm256_blendv_epi8(s, _mm256_srai_epi32(_mm256_mullo_epi32(s, _mm256_set1_epi32(1113)), 11), m0);
    __m256i m1 = _mm256_cmpeq_epi32(_mm256_and_si256(d, _mm256_set1_epi32(2)), _mm256_set1_epi32(2));
    s = _mm256_blendv_epi8(s, _mm256_srai_epi32(_mm256_mullo_epi32(s, _mm256_set1_epi32(605)), 11), m1);
    __m256i m2 = _mm256_cmpeq_epi32(_mm256_and_si256(d, _mm256_set1_epi32(4)), _mm256_set1_epi32(4));
    s = _mm256_blendv_epi8(s, _mm256_srai_epi32(_mm256_mullo_epi32(s, _mm256_set1_epi32(179)), 11), m2);
    __m256i m3 = _mm256_cmpeq_epi32(_mm256_and_si256(d, _mm256_set1_epi32(8)), _mm256_set1_epi32(8));
    s = _mm256_blendv_epi8(s, _mm256_srai_epi32(_mm256_mullo_epi32(s, _mm256_set1_epi32(16)), 11), m3);
    return s;
}
#endif
static inline void ptlf_acc8_merge_dots(ptlf_acc8_t * acc, const int32_t * dot8, uint16_t ws0, uint16_t ws1, uint16_t ws2, uint16_t ws3, uint16_t ws4, uint16_t ws5, uint16_t ws6, uint16_t ws7, uint16_t xs) {
    if ((xs == 0)) {
        return;
    }
#if defined(__AVX2__)
    __m256i v_zero = _mm256_setzero_si256();
    __m256i vws = _mm256_set_epi32(((int32_t)(ws7)), ((int32_t)(ws6)), ((int32_t)(ws5)), ((int32_t)(ws4)), ((int32_t)(ws3)), ((int32_t)(ws2)), ((int32_t)(ws1)), ((int32_t)(ws0)));
    __m256i m_wnz = _mm256_cmpgt_epi32(vws, v_zero);
    __m256i vxs = _mm256_set1_epi32((((int32_t)(xs)) - PTLF_BIAS16));
    __m256i vrs = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vws, vxs), _mm256_set1_epi32(1)), _mm256_set1_epi32(PTLF_CODE_MAX16));
    __m256i v_cq = _mm256_sub_epi32(_mm256_srli_epi32(vrs, 8), _mm256_set1_epi32((PTLF_BIAS16 / PTLF_RUNGS16)));
    __m256i vk = _mm256_and_si256(vrs, _mm256_set1_epi32(255));
    __m256i vt1 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(vk, _mm256_set1_epi32(87)), 8), _mm256_set1_epi32(388));
    __m256i vt2 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(vt1, vk), 8), _mm256_set1_epi32(1244));
    __m256i vm = _mm256_add_epi32(_mm256_set1_epi32(2048), _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(vt2, vk), _mm256_set1_epi32(128)), 8));
    __m256i vd = _mm256_loadu_si256(((const __m256i *)(dot8)));
    __m256i v_cs = _mm256_and_si256(m_wnz, _mm256_srai_epi32(_mm256_mullo_epi32(vd, vm), 13));
    __m256i m_cs_z = _mm256_cmpeq_epi32(v_cs, v_zero);
    if ((_mm256_movemask_epi8(m_cs_z) == -1)) {
        return;
    }
    __m256i as = _mm256_loadu_si256(((const __m256i *)(acc->sum)));
    __m256i aq = _mm256_loadu_si256(((const __m256i *)(acc->q)));
    __m256i m_as_z = _mm256_cmpeq_epi32(as, v_zero);
    __m256i q_new = _mm256_max_epi32(aq, v_cq);
    __m256i s_acc = ptlf_avx2_scale_down_binexp(as, _mm256_sub_epi32(q_new, aq));
    __m256i s_c = ptlf_avx2_scale_down_binexp(v_cs, _mm256_sub_epi32(q_new, v_cq));
    __m256i sum1 = _mm256_add_epi32(s_acc, s_c);
    __m256i res_s = _mm256_blendv_epi8(_mm256_blendv_epi8(sum1, v_cs, m_as_z), as, m_cs_z);
    __m256i res_q = _mm256_blendv_epi8(_mm256_blendv_epi8(q_new, v_cq, m_as_z), aq, m_cs_z);
    __m256i v_lim = _mm256_set1_epi32(1048575);
    __m256i m_hi = _mm256_cmpgt_epi32(_mm256_abs_epi32(res_s), v_lim);
    if (_mm256_movemask_epi8(m_hi)) {
        __m256i v_1113 = _mm256_set1_epi32(1113);
        __m256i v_one = _mm256_set1_epi32(1);
        res_s = _mm256_blendv_epi8(res_s, _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(res_s, 1), v_1113), 10), m_hi);
        res_q = _mm256_blendv_epi8(res_q, _mm256_add_epi32(res_q, v_one), m_hi);
        m_hi = _mm256_cmpgt_epi32(_mm256_abs_epi32(res_s), v_lim);
        if (_mm256_movemask_epi8(m_hi)) {
            res_s = _mm256_blendv_epi8(res_s, _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(res_s, 1), v_1113), 10), m_hi);
            res_q = _mm256_blendv_epi8(res_q, _mm256_add_epi32(res_q, v_one), m_hi);
        }
    }
    _mm256_storeu_si256(((__m256i *)(acc->sum)), res_s);
    _mm256_storeu_si256(((__m256i *)(acc->q)), res_q);
#else
    ptlf_acc4_t lo = {{acc->sum[0], acc->sum[1], acc->sum[2], acc->sum[3]}, {acc->q[0], acc->q[1], acc->q[2], acc->q[3]}};
    ptlf_acc4_t hi = {{acc->sum[4], acc->sum[5], acc->sum[6], acc->sum[7]}, {acc->q[4], acc->q[5], acc->q[6], acc->q[7]}};
    ptlf_acc4_merge_dots((&lo), dot8, ws0, ws1, ws2, ws3, xs);
    ptlf_acc4_merge_dots((&hi), (dot8 + 4), ws4, ws5, ws6, ws7, xs);
    for (int i = 0; (i < 4); (++i)) {
        acc->sum[i] = lo.sum[i];
        acc->q[i] = lo.q[i];
        acc->sum[(i + 4)] = hi.sum[i];
        acc->q[(i + 4)] = hi.q[i];
    }
#endif
}
static inline void ptlf_acc8_finish(uint16_t * out8, const ptlf_acc8_t * acc) {
    for (int i = 0; (i < 8); (++i)) {
        ptlf_acc_t a = {acc->sum[i], acc->q[i]};
        out8[i] = ptlf_acc_finish(a);
    }
}
static inline void ptlf_rot32_to_i8_qsum_simd(int8_t * dst_i8, uint8_t * dst_u8, uint16_t * out_sc, int16_t * out_qsum, const uint16_t * src, size_t len) {
    if ((len == 0)) {
        if (dst_i8) {
            memset(dst_i8, 0, 32);
        }
        if (dst_u8) {
            memset(dst_u8, 128, 32);
        }
        (*out_sc) = 0;
        if (out_qsum) {
            (*out_qsum) = 0;
        }
        return;
    }
    uint16_t tmp[32];
    if ((len == 32)) {
        for (size_t i = 0; (i < 32); (++i)) {
            uint16_t c = src[i];
            tmp[i] = (((PTLF_HAD32_SIGN_MASK >> i) & 1u) ? p16_neg(c) : c);
        }
    } else {
        size_t period = (2 * len);
        for (size_t i = 0; (i < 32); (++i)) {
            size_t m = (i % period);
            size_t si = ((m < len) ? m : ((period - 1) - m));
            uint16_t c = src[si];
            tmp[i] = (((PTLF_HAD32_SIGN_MASK >> i) & 1u) ? p16_neg(c) : c);
        }
    }
    uint16_t r_max = ptlf_p16_max_r_vec_simd(tmp, 32);
    if ((r_max == 0)) {
        if (dst_i8) {
            memset(dst_i8, 0, 32);
        }
        if (dst_u8) {
            memset(dst_u8, 128, 32);
        }
        (*out_sc) = 0;
        if (out_qsum) {
            (*out_qsum) = 0;
        }
        return;
    }
    const int32_t q_max_u = ((int32_t)((r_max >> 8)));
    const int32_t q_max = (q_max_u - (PTLF_BIAS16 / PTLF_RUNGS16));
    int32_t fx[32];
#if defined(__AVX2__)
    __m128i v_qmax = _mm_set1_epi32(q_max_u);
    __m128i v_rmask = _mm_set1_epi32(PTLF_CODE_MAX16);
    __m128i v_smask = _mm_set1_epi32(PTLF_SIGN16);
    __m128i v_zero = _mm_setzero_si128();
    for (size_t i = 0; (i < 32); i += 4) {
        __m128i vc = _mm_cvtepu16_epi32(_mm_loadl_epi64(((const __m128i *)((tmp + i)))));
        __m128i vr = _mm_and_si128(vc, v_rmask);
        __m128i mnz = _mm_cmpgt_epi32(vr, v_zero);
        __m128i vd = _mm_sub_epi32(v_qmax, _mm_srli_epi32(vr, 8));
        __m128i vk = _mm_and_si128(vr, _mm_set1_epi32(255));
        __m128i vt1 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vk, _mm_set1_epi32(87)), 8), _mm_set1_epi32(388));
        __m128i vt2 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vt1, vk), 8), _mm_set1_epi32(1244));
        __m128i vm = _mm_add_epi32(_mm_set1_epi32(2048), _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(vt2, vk), _mm_set1_epi32(128)), 8));
        __m128i vsc = _mm_and_si128(mnz, ptlf_sse_scale_down_binexp(vm, vd));
        __m128i mneg = _mm_cmpeq_epi32(_mm_and_si128(vc, v_smask), v_smask);
        __m128i vout = _mm_blendv_epi8(vsc, _mm_sub_epi32(v_zero, vsc), mneg);
        _mm_storeu_si128(((__m128i *)((fx + i))), vout);
    }
#else
    for (size_t i = 0; (i < 32); (++i)) {
        uint16_t c = tmp[i];
        uint16_t r = ((uint16_t)((c & PTLF_CODE_MAX16)));
        if ((r == 0)) {
            fx[i] = 0;
        } else {
            int32_t d = (q_max_u - ((int32_t)((r >> 8))));
            int32_t v = ptlf_scale_down_binexp_s32(ptlf_mant_poly3_s32((r & 255)), d);
            fx[i] = ((c & PTLF_SIGN16) ? (-v) : v);
        }
    }
#endif
    ptlf_fwht32_i32_simd(fx);
    int32_t max_abs = 0;
    for (size_t i = 0; (i < 32); (++i)) {
        int32_t a = ((fx[i] < 0) ? (-fx[i]) : fx[i]);
        if ((a > max_abs)) {
            max_abs = a;
        }
    }
    if ((max_abs == 0)) {
        if (dst_i8) {
            memset(dst_i8, 0, 32);
        }
        if (dst_u8) {
            memset(dst_u8, 128, 32);
        }
        (*out_sc) = 0;
        if (out_qsum) {
            (*out_qsum) = 0;
        }
        return;
    }
    uint16_t sc = p16_encode_mant(0, (q_max - 3), (max_abs << 11));
    if ((len < 32)) {
        uint16_t scale = p16_sqrt(p16_div(p16_of_pos_int(((int32_t)(len))), p16_of_pos_int(32)));
        sc = p16_mul(sc, scale);
    }
    (*out_sc) = sc;
    const int32_t rec = ((4161536 + (max_abs >> 1)) / max_abs);
    int32_t qsum = 0;
#if defined(__AVX2__)
    __m256i vrec = _mm256_set1_epi32(rec);
    __m256i v16k = _mm256_set1_epi32(16384);
    __m256i v127 = _mm256_set1_epi32(127);
    __m256i vx0 = _mm256_loadu_si256(((const __m256i *)(fx)));
    __m256i vx1 = _mm256_loadu_si256(((const __m256i *)((fx + 8))));
    __m256i vx2 = _mm256_loadu_si256(((const __m256i *)((fx + 16))));
    __m256i vx3 = _mm256_loadu_si256(((const __m256i *)((fx + 24))));
    __m256i q0 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx0), vrec), v16k), 15)), vx0);
    __m256i q1 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx1), vrec), v16k), 15)), vx1);
    __m256i q2 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx2), vrec), v16k), 15)), vx2);
    __m256i q3 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx3), vrec), v16k), 15)), vx3);
    if (out_qsum) {
        __m256i qs8 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        __m128i qs4 = _mm_add_epi32(_mm256_castsi256_si128(qs8), _mm256_extracti128_si256(qs8, 1));
        __m128i qs2 = _mm_add_epi32(qs4, _mm_srli_si128(qs4, 8));
        __m128i qs1 = _mm_add_epi32(qs2, _mm_srli_si128(qs2, 4));
        qsum = _mm_cvtsi128_si32(qs1);
    }
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 216);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 216);
    __m256i qi8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 216);
    if (dst_i8) {
        _mm256_storeu_si256(((__m256i *)(dst_i8)), qi8);
    }
    if (dst_u8) {
        _mm256_storeu_si256(((__m256i *)(dst_u8)), _mm256_xor_si256(qi8, _mm256_set1_epi8(((char)(128)))));
    }
#else
    for (size_t i = 0; (i < 32); (++i)) {
        int32_t v = fx[i];
        int32_t a = ((v < 0) ? (-v) : v);
        int32_t m = (((a * rec) + 16384) >> 15);
        if ((m > 127)) {
            m = 127;
        }
        int32_t qv = ((v < 0) ? (-m) : m);
        qsum += qv;
        if (dst_i8) {
            dst_i8[i] = ((int8_t)(qv));
        }
        if (dst_u8) {
            dst_u8[i] = ((uint8_t)((((uint8_t)(((int8_t)(qv)))) ^ 128u)));
        }
    }
#endif
    if (out_qsum) {
        (*out_qsum) = ((int16_t)(qsum));
    }
}
static inline void ptlf_m7_pack_hmodes_simd(uint8_t * hx_u8, uint16_t * hx_scales, const uint16_t * rot_all, size_t nb, size_t nb_pow2, int k_pow2) {
    if (((!hx_u8) || ((!hx_scales) || (nb == 0)))) {
        return;
    }
    uint16_t r_max = ptlf_p16_max_r_vec_simd(rot_all, (nb * 32));
    if ((r_max == 0)) {
        memset(hx_scales, 0, (nb_pow2 * sizeof(uint16_t)));
        memset(hx_u8, 128, (nb_pow2 * 32));
        return;
    }
    const int32_t q_max_u = ((int32_t)((r_max >> 8)));
    const int32_t q_max = (q_max_u - (PTLF_BIAS16 / PTLF_RUNGS16));
    const uint16_t inv_sq = ((nb_pow2 > 1) ? p16_rsqrt(p16_of_pos_int(((int32_t)(nb_pow2)))) : PTLF_ONE16);
    int32_t hbuf_stk[8192];
    int32_t * hbuf_heap = ((nb_pow2 > 256) ? ((int32_t *)(malloc(((nb_pow2 * 32) * sizeof(int32_t))))) : NULL);
    int32_t * hbuf = ((nb_pow2 > 256) ? hbuf_heap : hbuf_stk);
#if defined(__AVX2__)
    __m128i v_qmax = _mm_set1_epi32(q_max_u);
    __m128i v_rmask = _mm_set1_epi32(PTLF_CODE_MAX16);
    __m128i v_smask = _mm_set1_epi32(PTLF_SIGN16);
    __m128i v_zero = _mm_setzero_si128();
    const size_t n_elems = (nb * 32);
    for (size_t i = 0; (i < n_elems); i += 4) {
        __m128i vc = _mm_cvtepu16_epi32(_mm_loadl_epi64(((const __m128i *)((rot_all + i)))));
        __m128i vr = _mm_and_si128(vc, v_rmask);
        __m128i mnz = _mm_cmpgt_epi32(vr, v_zero);
        __m128i vd = _mm_sub_epi32(v_qmax, _mm_srli_epi32(vr, 8));
        __m128i vk = _mm_and_si128(vr, _mm_set1_epi32(255));
        __m128i vt1 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vk, _mm_set1_epi32(87)), 8), _mm_set1_epi32(388));
        __m128i vt2 = _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(vt1, vk), 8), _mm_set1_epi32(1244));
        __m128i vm = _mm_add_epi32(_mm_set1_epi32(2048), _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(vt2, vk), _mm_set1_epi32(128)), 8));
        __m128i vsc = _mm_and_si128(mnz, ptlf_sse_scale_down_binexp(vm, vd));
        __m128i mneg = _mm_cmpeq_epi32(_mm_and_si128(vc, v_smask), v_smask);
        __m128i vout = _mm_blendv_epi8(vsc, _mm_sub_epi32(v_zero, vsc), mneg);
        _mm_storeu_si128(((__m128i *)((hbuf + i))), vout);
    }
#else
    const size_t n_elems = (nb * 32);
    for (size_t i = 0; (i < n_elems); (++i)) {
        uint16_t c = rot_all[i];
        uint16_t r = ((uint16_t)((c & PTLF_CODE_MAX16)));
        if ((r == 0)) {
            hbuf[i] = 0;
        } else {
            int32_t d = (q_max_u - ((int32_t)((r >> 8))));
            int32_t v = ptlf_scale_down_binexp_s32(ptlf_mant_poly3_s32((r & 255)), d);
            hbuf[i] = ((c & PTLF_SIGN16) ? (-v) : v);
        }
    }
#endif
    if ((nb < nb_pow2)) {
        memset((hbuf + (nb * 32)), 0, (((nb_pow2 - nb) * 32) * sizeof(int32_t)));
    }
    if ((k_pow2 > 0)) {
        for (size_t step = 1; (step < nb_pow2); step <<= 1) {
            for (size_t base = 0; (base < nb_pow2); base += (step * 2)) {
                for (size_t j = 0; (j < step); (++j)) {
                    int32_t * ra = (hbuf + ((base + j) * 32));
                    int32_t * rb = (hbuf + (((base + j) + step) * 32));
#if defined(__AVX2__)
                    for (size_t k = 0; (k < 32); k += 8) {
                        __m256i va = _mm256_loadu_si256(((const __m256i *)((ra + k))));
                        __m256i vb = _mm256_loadu_si256(((const __m256i *)((rb + k))));
                        _mm256_storeu_si256(((__m256i *)((ra + k))), _mm256_add_epi32(va, vb));
                        _mm256_storeu_si256(((__m256i *)((rb + k))), _mm256_sub_epi32(va, vb));
                    }
#else
                    for (size_t k = 0; (k < 32); (++k)) {
                        int32_t va = ra[k];
                        int32_t vb = rb[k];
                        ra[k] = (va + vb);
                        rb[k] = (va - vb);
                    }
#endif
                }
            }
        }
    }
    for (size_t m = 0; (m < nb_pow2); (++m)) {
        const int32_t * row = (hbuf + (m * 32));
        uint8_t * dst_u8 = (hx_u8 + (m * 32));
        int32_t max_abs = 0;
        for (size_t i = 0; (i < 32); (++i)) {
            int32_t a = ((row[i] < 0) ? (-row[i]) : row[i]);
            if ((a > max_abs)) {
                max_abs = a;
            }
        }
        if ((max_abs == 0)) {
            hx_scales[m] = 0;
            memset(dst_u8, 128, 32);
            continue;
        }
        int32_t s_enc = max_abs;
        int32_t q_m = q_max;
        while ((s_enc >= 1048576)) {
            s_enc = (((s_enc >> 4) * 1113) >> 7);
            (++q_m);
        }
        uint16_t sc = p16_encode_mant(0, q_m, (s_enc << 11));
        if ((k_pow2 > 0)) {
            sc = p16_mul(sc, inv_sq);
        }
        hx_scales[m] = sc;
        int sh = 0;
        int32_t m_sh = max_abs;
        while ((m_sh > 120544)) {
            m_sh = (m_sh >> 1);
            (++sh);
        }
        const int32_t rec = ((4161536 + (m_sh >> 1)) / m_sh);
#if defined(__AVX2__)
        __m256i vrec = _mm256_set1_epi32(rec);
        __m256i v16k = _mm256_set1_epi32(16384);
        __m256i v127 = _mm256_set1_epi32(127);
        __m128i vsh = _mm_cvtsi32_si128(sh);
        __m256i vx0 = _mm256_sra_epi32(_mm256_loadu_si256(((const __m256i *)(row))), vsh);
        __m256i vx1 = _mm256_sra_epi32(_mm256_loadu_si256(((const __m256i *)((row + 8)))), vsh);
        __m256i vx2 = _mm256_sra_epi32(_mm256_loadu_si256(((const __m256i *)((row + 16)))), vsh);
        __m256i vx3 = _mm256_sra_epi32(_mm256_loadu_si256(((const __m256i *)((row + 24)))), vsh);
        __m256i q0 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx0), vrec), v16k), 15)), vx0);
        __m256i q1 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx1), vrec), v16k), 15)), vx1);
        __m256i q2 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx2), vrec), v16k), 15)), vx2);
        __m256i q3 = _mm256_sign_epi32(_mm256_min_epi32(v127, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(vx3), vrec), v16k), 15)), vx3);
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 216);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 216);
        __m256i qi8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 216);
        _mm256_storeu_si256(((__m256i *)(dst_u8)), _mm256_xor_si256(qi8, _mm256_set1_epi8(((char)(128)))));
#else
        for (size_t i = 0; (i < 32); (++i)) {
            int32_t v = (row[i] >> sh);
            int32_t a = ((v < 0) ? (-v) : v);
            int32_t mg = (((a * rec) + 16384) >> 15);
            if ((mg > 127)) {
                mg = 127;
            }
            int32_t qv = ((v < 0) ? (-mg) : mg);
            dst_u8[i] = ((uint8_t)((((uint8_t)(((int8_t)(qv)))) ^ 128u)));
        }
#endif
    }
    if (hbuf_heap) {
        free(hbuf_heap);
    }
}
#if defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__linux__)
typedef struct {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} ptlf_amx_tilecfg_t;
static inline int ptlf_amx_enable_once(void) {
    static int state = 0;
    if ((state == 0)) {
        long rc = syscall(SYS_arch_prctl, 4131, 18);
        state = ((rc == 0) ? 1 : -1);
    }
    return (state == 1);
}
// Pack 16 weight rows x 32 int8 into AMX VNNI B-tile: 8 K-groups x 16 rows x 4 bytes = 512 bytes
static inline void ptlf_amx_pack_b16_k32(int8_t * dst512, const int8_t * row0, size_t row_stride) {
    for (size_t k4 = 0; (k4 < 8); (++k4)) {
        for (size_t ri = 0; (ri < 16); (++ri)) {
            const int8_t * src = ((row0 + (ri * row_stride)) + (k4 * 4));
            int8_t * dst = ((dst512 + (k4 * 64)) + (ri * 4));
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        }
    }
}
static inline void ptlf_amx_load_cfg_16x16_k32(void) {
    ptlf_amx_tilecfg_t cfg;
    memset((&cfg), 0, sizeof(cfg));
    cfg.palette_id = 1;
    cfg.rows[0] = 16;
    cfg.colsb[0] = 64;
    cfg.rows[4] = 16;
    cfg.colsb[4] = 32;
    cfg.rows[6] = 8;
    cfg.colsb[6] = 64;
    _tile_loadconfig((&cfg));
}
static inline void ptlf_amx_dpbusd_16x16_k32(int32_t * dot_16x16, const uint8_t * x_u8_t0, size_t x_stride, const int8_t * amx_b512) {
    _tile_zero(0);
    _tile_loadd(4, x_u8_t0, ((int)(x_stride)));
    _tile_loadd(6, amx_b512, 64);
    _tile_dpbusd(0, 4, 6);
    _tile_stored(0, dot_16x16, 64);
}
#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512i ptlf_avx512_scale_down_binexp(__m512i s, __m512i d) {
    const __mmask16 m_zero = _mm512_cmpge_epi32_mask(d, _mm512_set1_epi32(14));
    const __mmask16 m_b0 = _mm512_test_epi32_mask(d, _mm512_set1_epi32(1));
    const __mmask16 m_b1 = _mm512_test_epi32_mask(d, _mm512_set1_epi32(2));
    const __mmask16 m_b2 = _mm512_test_epi32_mask(d, _mm512_set1_epi32(4));
    const __mmask16 m_b3 = _mm512_test_epi32_mask(d, _mm512_set1_epi32(8));
    s = _mm512_mask_mov_epi32(s, m_zero, _mm512_setzero_si512());
    s = _mm512_mask_srai_epi32(s, m_b0, _mm512_mullo_epi32(s, _mm512_set1_epi32(1113)), 11);
    s = _mm512_mask_srai_epi32(s, m_b1, _mm512_mullo_epi32(s, _mm512_set1_epi32(605)), 11);
    s = _mm512_mask_srai_epi32(s, m_b2, _mm512_mullo_epi32(s, _mm512_set1_epi32(179)), 11);
    s = _mm512_mask_srai_epi32(s, m_b3, _mm512_mullo_epi32(s, _mm512_set1_epi32(16)), 11);
    return s;
}
static inline __m512i ptlf_avx512_mant_poly3(__m512i k) {
    __m512i t1 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_mullo_epi32(k, _mm512_set1_epi32(87)), 8), _mm512_set1_epi32(388));
    __m512i t2 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_mullo_epi32(t1, k), 8), _mm512_set1_epi32(1244));
    return _mm512_add_epi32(_mm512_set1_epi32(2048), _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(t2, k), _mm512_set1_epi32(128)), 8));
}
static inline void ptlf_avx512_acc_merge_16(__m512i * acc_sum, __m512i * acc_q, __m512i cs, __m512i cq) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __mmask16 m_cs_nz = _mm512_cmpneq_epi32_mask(cs, v_zero);
    if ((!m_cs_nz)) {
        return;
    }
    const __m512i as = (*acc_sum);
    const __m512i aq = (*acc_q);
    const __mmask16 m_as_z = _mm512_cmpeq_epi32_mask(as, v_zero);
    const __mmask16 m_both = (m_cs_nz & (~m_as_z));
    const __mmask16 m_init = (m_cs_nz & m_as_z);
    __m512i q_new = _mm512_max_epi32(aq, cq);
    __m512i s_acc = ptlf_avx512_scale_down_binexp(as, _mm512_sub_epi32(q_new, aq));
    __m512i s_c = ptlf_avx512_scale_down_binexp(cs, _mm512_sub_epi32(q_new, cq));
    __m512i sum1 = _mm512_add_epi32(s_acc, s_c);
    __m512i res_s = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(as, m_both, sum1), m_init, cs);
    __m512i res_q = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(aq, m_both, q_new), m_init, cq);
    const __m512i v_lim = _mm512_set1_epi32(1048576);
    const __m512i v_1113 = _mm512_set1_epi32(1113);
    const __m512i v_one = _mm512_set1_epi32(1);
    __mmask16 m_hi = _mm512_cmpge_epi32_mask(_mm512_abs_epi32(res_s), v_lim);
    if (m_hi) {
        res_s = _mm512_mask_srai_epi32(res_s, m_hi, _mm512_mullo_epi32(_mm512_srai_epi32(res_s, 1), v_1113), 10);
        res_q = _mm512_mask_add_epi32(res_q, m_hi, res_q, v_one);
        m_hi = _mm512_cmpge_epi32_mask(_mm512_abs_epi32(res_s), v_lim);
        if (m_hi) {
            res_s = _mm512_mask_srai_epi32(res_s, m_hi, _mm512_mullo_epi32(_mm512_srai_epi32(res_s, 1), v_1113), 10);
            res_q = _mm512_mask_add_epi32(res_q, m_hi, res_q, v_one);
        }
    }
    (*acc_sum) = res_s;
    (*acc_q) = res_q;
}
static inline void ptlf_amx_merge_16x16_k32(int32_t acc_sum[16][16], int32_t acc_q[16][16], const int32_t * dots, const uint16_t * wsc16, const int32_t * wqs16_sh7, const uint16_t * xsc16) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_bias = _mm512_set1_epi32(PTLF_BIAS16);
    const __m512i v_cmax = _mm512_set1_epi32(PTLF_CODE_MAX16);
    const __m512i v_64 = _mm512_set1_epi32((PTLF_BIAS16 / PTLF_RUNGS16));
    const __m512i v_255 = _mm512_set1_epi32(255);
    const __m512i v_wsc = _mm512_and_si512(_mm512_cvtepu16_epi32(_mm256_loadu_si256(((const __m256i *)(wsc16)))), v_cmax);
    const __m512i v_wqs7 = _mm512_loadu_si512(((const __m512i *)(wqs16_sh7)));
    const __mmask16 m_wnz = _mm512_cmpgt_epi32_mask(v_wsc, v_zero);
    for (int ti = 0; (ti < 16); (++ti)) {
        const int32_t xs = ((int32_t)((xsc16[ti] & PTLF_CODE_MAX16)));
        if ((xs == 0)) {
            continue;
        }
        const __m512i v_dot = _mm512_sub_epi32(_mm512_loadu_si512(((const __m512i *)((dots + (ti * 16))))), v_wqs7);
        const __m512i v_rs_raw = _mm512_sub_epi32(_mm512_add_epi32(v_wsc, _mm512_set1_epi32(xs)), v_bias);
        const __m512i v_rs = _mm512_maskz_mov_epi32(m_wnz, _mm512_min_epi32(v_cmax, _mm512_max_epi32(v_one, v_rs_raw)));
        const __m512i v_cq = _mm512_sub_epi32(_mm512_srli_epi32(v_rs, 8), v_64);
        const __m512i v_mant = ptlf_avx512_mant_poly3(_mm512_and_si512(v_rs, v_255));
        const __m512i v_cs = _mm512_maskz_mov_epi32(m_wnz, _mm512_srai_epi32(_mm512_mullo_epi32(v_dot, v_mant), 13));
        __m512i as = _mm512_loadu_si512(((const __m512i *)(acc_sum[ti])));
        __m512i aq = _mm512_loadu_si512(((const __m512i *)(acc_q[ti])));
        ptlf_avx512_acc_merge_16((&as), (&aq), v_cs, v_cq);
        _mm512_storeu_si512(((__m512i *)(acc_sum[ti])), as);
        _mm512_storeu_si512(((__m512i *)(acc_q[ti])), aq);
    }
}
#endif
#endif
