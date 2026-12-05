/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_extracted_simd.h -- Portable SIMD ISA kernels extracted from Rocq.
 *
 * AUTO-GENERATED via: ptlf_simd_isa.v -> Rocq Extraction -> OCaml -> ocaml_to_c.ml.
 * DO NOT EDIT BY HAND. Regenerate with: sh docs/ptlf-spec/emit_ocaml_c.sh
 * ===================================================================== */
#ifndef PTLF_EXTRACTED_SIMD_H
#define PTLF_EXTRACTED_SIMD_H

#include <stdint.h>
#include "ptlf_extracted.h"

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define PTLF_ISA_V16_LANES 32
#define PTLF_ISA_V32_LANES 16
typedef __m512i ptlf_isa_v16_t;
typedef __m512i ptlf_isa_v32_t;

PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return _mm512_loadu_si512((const void *)p); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)p)); }
PTLF_FINLINE void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { _mm512_storeu_si512((void *)p, v); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return _mm512_set1_epi16((short)(uint16_t)x); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_and_si512(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_or_si512(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_xor_si512(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_andnot_si512(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_adds_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_subs_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_min_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_max_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_add_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_sub_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_mullo_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_mulhi_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_mulhrs_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return _mm512_abs_epi16(a); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  __mmask32 z = _mm512_cmpeq_epi16_mask(b, _mm512_setzero_si512());
  __mmask32 neg = _mm512_cmplt_epi16_mask(b, _mm512_setzero_si512());
  ptlf_isa_v16_t s = _mm512_mask_sub_epi16(a, neg, _mm512_setzero_si512(), a);
  return _mm512_mask_mov_epi16(s, z, _mm512_setzero_si512());
}
#define ptlf_isa_v16_slli(a, n) _mm512_slli_epi16((a), (n))
#define ptlf_isa_v16_srli(a, n) _mm512_srli_epi16((a), (n))
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_movm_epi16(_mm512_cmpeq_epi16_mask(a, b)); }
PTLF_FINLINE uint16_t ptlf_isa_v16_hmax_u16(ptlf_isa_v16_t v) {
  __m256i v256 = _mm256_max_epu16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
  __m128i mx = _mm_max_epu16(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1));
  mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 78));
  mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 177));
  mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 177));
  return (uint16_t)_mm_extract_epi16(mx, 0);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return _mm512_loadu_si512((const void *)p); }
PTLF_FINLINE void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { _mm512_storeu_si512((void *)p, v); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return _mm512_set1_epi32(x); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_add_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_uadd(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_add_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_sub_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_mullo_epi32(a, b); }
#define ptlf_isa_v32_srai(a, n) _mm512_srai_epi32((a), (n))
#define ptlf_isa_v32_srli(a, n) _mm512_srli_epi32((a), (n))
#define ptlf_isa_v32_slli(a, n) _mm512_slli_epi32((a), (n))
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_and_si512(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_or_si512(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_xor_si512(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_min_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_max_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return _mm512_abs_epi32(a); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_movm_epi32(_mm512_cmpeq_epi32_mask(a, b)); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_movm_epi32(_mm512_cmpgt_epi32_mask(a, b)); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) {
  __mmask16 nz = _mm512_cmpneq_epi32_mask(m, _mm512_setzero_si512());
  return _mm512_mask_mov_epi32(b, nz, a);
}

#elif defined(__AVX2__)
#include <immintrin.h>
#define PTLF_ISA_V16_LANES 16
#define PTLF_ISA_V32_LANES 8
typedef __m256i ptlf_isa_v16_t;
typedef __m256i ptlf_isa_v32_t;

PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p)); }
PTLF_FINLINE void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { _mm256_storeu_si256((__m256i *)p, v); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return _mm256_set1_epi16((short)(uint16_t)x); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_and_si256(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_or_si256(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_xor_si256(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_andnot_si256(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_adds_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_subs_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_min_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_max_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_add_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_sub_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_mullo_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_mulhi_epu16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_mulhrs_epi16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return _mm256_abs_epi16(a); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_sign_epi16(a, b); }
#define ptlf_isa_v16_slli(a, n) _mm256_slli_epi16((a), (n))
#define ptlf_isa_v16_srli(a, n) _mm256_srli_epi16((a), (n))
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_cmpeq_epi16(a, b); }
PTLF_FINLINE uint16_t ptlf_isa_v16_hmax_u16(ptlf_isa_v16_t v) {
  __m128i mx = _mm_max_epu16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 78));
  mx = _mm_max_epu16(mx, _mm_shuffle_epi32(mx, 177));
  mx = _mm_max_epu16(mx, _mm_shufflelo_epi16(mx, 177));
  return (uint16_t)_mm_extract_epi16(mx, 0);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
PTLF_FINLINE void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { _mm256_storeu_si256((__m256i *)p, v); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return _mm256_set1_epi32(x); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_add_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_uadd(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_add_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_sub_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_mullo_epi32(a, b); }
#define ptlf_isa_v32_srai(a, n) _mm256_srai_epi32((a), (n))
#define ptlf_isa_v32_srli(a, n) _mm256_srli_epi32((a), (n))
#define ptlf_isa_v32_slli(a, n) _mm256_slli_epi32((a), (n))
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_and_si256(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_or_si256(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_xor_si256(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_min_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_max_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return _mm256_abs_epi32(a); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_cmpeq_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_cmpgt_epi32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) {
  __m256i eq0 = _mm256_cmpeq_epi32(m, _mm256_setzero_si256());
  return _mm256_or_si256(_mm256_and_si256(eq0, b), _mm256_andnot_si256(eq0, a));
}

#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define PTLF_ISA_V16_LANES 8
#define PTLF_ISA_V32_LANES 4
typedef uint16x8_t ptlf_isa_v16_t;
typedef int32x4_t  ptlf_isa_v32_t;

PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return vld1q_u16(p); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return vmovl_u8(vld1_u8(p)); }
PTLF_FINLINE void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { vst1q_u16(p, v); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return vdupq_n_u16((uint16_t)x); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vandq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vorrq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return veorq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vbicq_u16(b, a); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vqaddq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vqsubq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vminq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vmaxq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vaddq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vsubq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vmulq_u16(a, b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  return vcombine_u16(vshrn_n_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b)), 16),
                      vshrn_n_u32(vmull_u16(vget_high_u16(a), vget_high_u16(b)), 16));
}
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vreinterpretq_u16_s16(vqrdmulhq_s16(vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(b))); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(a))); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  int16x8_t sa = vreinterpretq_s16_u16(a), sb = vreinterpretq_s16_u16(b);
  uint16x8_t nz = vmvnq_u16(vceqq_s16(sb, vdupq_n_s16(0)));
  uint16x8_t neg = vcltq_s16(sb, vdupq_n_s16(0));
  return vandq_u16(nz, vreinterpretq_u16_s16(vbslq_s16(neg, vnegq_s16(sa), sa)));
}
#define ptlf_isa_v16_slli(a, n) vshlq_n_u16((a), (n))
#define ptlf_isa_v16_srli(a, n) vshrq_n_u16((a), (n))
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vceqq_u16(a, b); }
PTLF_FINLINE uint16_t ptlf_isa_v16_hmax_u16(ptlf_isa_v16_t v) {
#if defined(__aarch64__)
  return vmaxvq_u16(v);
#else
  uint16x4_t m4 = vmax_u16(vget_low_u16(v), vget_high_u16(v));
  m4 = vpmax_u16(m4, m4);
  m4 = vpmax_u16(m4, m4);
  return vget_lane_u16(m4, 0);
#endif
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return vld1q_s32(p); }
PTLF_FINLINE void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { vst1q_s32(p, v); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return vdupq_n_s32(x); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vaddq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_uadd(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vaddq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vsubq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vmulq_s32(a, b); }
#define ptlf_isa_v32_srai(a, n) vshrq_n_s32((a), (n))
#define ptlf_isa_v32_srli(a, n) vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(a), (n)))
#define ptlf_isa_v32_slli(a, n) vshlq_n_s32((a), (n))
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vandq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vorrq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return veorq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vminq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vmaxq_s32(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return vabsq_s32(a); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vreinterpretq_s32_u32(vceqq_s32(a, b)); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vreinterpretq_s32_u32(vcgtq_s32(a, b)); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) {
  uint32x4_t nz = vmvnq_u32(vceqq_s32(m, vdupq_n_s32(0)));
  return vbslq_s32(nz, a, b);
}

#else
#define PTLF_ISA_V16_LANES 1
#define PTLF_ISA_V32_LANES 1
typedef uint16_t ptlf_isa_v16_t;
typedef int32_t  ptlf_isa_v32_t;

PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return *p; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return (uint16_t)(*p); }
PTLF_FINLINE void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { *p = v; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return (uint16_t)x; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a & b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a | b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a ^ b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)((uint16_t)(~a) & b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { uint32_t s = (uint32_t)a + (uint32_t)b; return (uint16_t)(s > 65535u ? 65535u : s); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a > b ? (uint16_t)(a - b) : (uint16_t)0; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a < b ? a : b; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a > b ? a : b; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a + b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a - b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)((uint32_t)a * (uint32_t)b); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(((uint32_t)a * (uint32_t)b) >> 16); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)((((int32_t)(int16_t)a * (int32_t)(int16_t)b) + 16384) >> 15); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return (int16_t)a < 0 ? (uint16_t)(0u - (uint16_t)a) : a; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (b == 0) ? (uint16_t)0 : (((int16_t)b < 0) ? (uint16_t)(0u - (uint16_t)a) : a); }
#define ptlf_isa_v16_slli(a, n) ((uint16_t)(((uint32_t)(a) << (unsigned)(n)) & 0xffffu))
#define ptlf_isa_v16_srli(a, n) ((uint16_t)((uint32_t)(a) >> (unsigned)(n)))
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a == b ? (uint16_t)0xffffu : (uint16_t)0; }
PTLF_FINLINE uint16_t ptlf_isa_v16_hmax_u16(ptlf_isa_v16_t v) { return v; }

PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return *p; }
PTLF_FINLINE void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { *p = v; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return x; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return ptlf_ext_u32_add(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_uadd(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return ptlf_ext_u32_add(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return ptlf_ext_u32_sub(a, b); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return ptlf_ext_u32_mul(a, b); }
#define ptlf_isa_v32_srai(a, n) ptlf_ext_asr((a), (n))
#define ptlf_isa_v32_srli(a, n) ptlf_ext_u32_shr((a), (n))
#define ptlf_isa_v32_slli(a, n) ptlf_ext_lsl((a), (n))
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a & b; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a | b; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a ^ b; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a < b ? a : b; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a > b ? a : b; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return a < 0 ? -a : a; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a == b ? -1 : 0; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a > b ? -1 : 0; }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return m == 0 ? b : a; }
#endif

/* =====================================================================
 * 32-Element Block-SIMD ISA Backend (b8_t / b16_t / b32_t)
 * ===================================================================== */
#if defined(__AVX2__)
typedef __m256i ptlf_isa_b8_t;
typedef __m256i ptlf_isa_b16_t;
typedef __m256i ptlf_isa_b32_t;
#elif defined(__ARM_NEON)
typedef struct { int32x4_t lo; int32x4_t hi; } ptlf_isa_b8_t;
typedef struct { int16x8_t lo; int16x8_t hi; } ptlf_isa_b16_t;
typedef struct { int8x16_t lo; int8x16_t hi; } ptlf_isa_b32_t;
#else
typedef struct { int32_t v[8];  } ptlf_isa_b8_t;
typedef struct { int16_t v[16]; } ptlf_isa_b16_t;
typedef struct { int8_t  v[32]; } ptlf_isa_b32_t;
#endif

typedef struct { ptlf_isa_b16_t b32_i16_lo; ptlf_isa_b16_t b32_i16_hi; } ptlf_isa_b32_i16_t;
typedef struct { ptlf_isa_b8_t b32_i32_0; ptlf_isa_b8_t b32_i32_1; ptlf_isa_b8_t b32_i32_2; ptlf_isa_b8_t b32_i32_3; } ptlf_isa_b32_i32_t;
typedef struct { ptlf_isa_b32_t b32_p0; ptlf_isa_b32_t b32_p1; } ptlf_isa_b32_pair_t;
typedef struct { ptlf_isa_b8_t fst; ptlf_isa_b8_t snd; } ptlf_isa_b8_pair_t;

#if defined(__AVX2__)
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_i32(const int32_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_u32(const uint32_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
PTLF_FINLINE void ptlf_isa_b8_storeu_i32(int32_t * p, ptlf_isa_b8_t v) { _mm256_storeu_si256((__m256i *)p, v); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_u16_zext(const uint16_t * p) { return _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)); }
PTLF_FINLINE void ptlf_isa_b8_storeu_i16_trunc(int16_t * p, ptlf_isa_b8_t v) {
  _mm_storeu_si128((__m128i *)p, _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load_m9_tail(const uint32_t * u) {
  return _mm256_zextsi128_si256(_mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(u + 7)), 185));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load_m5(const uint32_t * u) {
  __m128i lo = _mm_loadu_si128((const __m128i *)u);
  __m128i hi = _mm_srli_si128(_mm_loadu_si128((const __m128i *)(u + 3)), 4);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load4_u32(const uint32_t * u) {
  return _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)u));
}
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_loadu_i16(const int16_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
PTLF_FINLINE void ptlf_isa_b16_storeu_i16(int16_t * p, ptlf_isa_b16_t v) { _mm256_storeu_si256((__m256i *)p, v); }
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_loadu_i8(const int8_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
PTLF_FINLINE void ptlf_isa_b32_storeu_i8(int8_t * p, ptlf_isa_b32_t v) { _mm256_storeu_si256((__m256i *)p, v); }
PTLF_FINLINE void ptlf_isa_mulhrs4(int32_t out[4], const int16_t * wrel4, int16_t xrel) {
  __m128i s = _mm_cvtepi16_epi32(_mm_mulhrs_epi16(_mm_loadl_epi64((const __m128i *)wrel4), _mm_set1_epi16(xrel)));
  _mm_storeu_si128((__m128i *)out, s);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set1(int32_t x) { return _mm256_set1_epi32(x); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_add(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_add_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_uadd(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_add_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sub(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_sub_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mullo(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_mullo_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_and(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_and_si256(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_or(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_or_si256(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_xor(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_xor_si256(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_min(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_min_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_max(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_max_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_abs(ptlf_isa_b8_t a) { return _mm256_abs_epi32(a); }
#define ptlf_isa_b8_srai(a, n) _mm256_srai_epi32((a), (n))
#define ptlf_isa_b8_srli(a, n) _mm256_srli_epi32((a), (n))
#define ptlf_isa_b8_slli(a, n) _mm256_slli_epi32((a), (n))
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sra_var(ptlf_isa_b8_t a, int32_t n) {
  return _mm256_sra_epi32(a, _mm_cvtsi32_si128(n <= 0 ? 0 : (n >= 31 ? 31 : n)));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_cmpgt(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { return _mm256_cmpgt_epi32(a, b); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_select(ptlf_isa_b8_t m, ptlf_isa_b8_t a, ptlf_isa_b8_t b) {
  __m256i eq0 = _mm256_cmpeq_epi32(m, _mm256_setzero_si256());
  return _mm256_or_si256(_mm256_and_si256(eq0, b), _mm256_andnot_si256(eq0, a));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lut_trib(ptlf_isa_b8_t idx) {
  __m256i c = _mm256_min_epi32(_mm256_max_epi32(idx, _mm256_setzero_si256()), _mm256_set1_epi32(16));
  return _mm256_i32gather_epi32((const int *)ptlf_ext_trib_seq_vals(), c, 4);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lut_mant(ptlf_isa_b8_t idx) {
  return _mm256_i32gather_epi32((const int *)ptlf_ext_p16_mant_vals(), _mm256_and_si256(idx, _mm256_set1_epi32(255)), 4);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly4(ptlf_isa_b8_t x) {
  __m256i s = _mm256_permute2x128_si256(x, x, 1);
  return _mm256_blend_epi32(_mm256_add_epi32(x, s), _mm256_sub_epi32(s, x), 240);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly2(ptlf_isa_b8_t x) {
  __m256i s = _mm256_shuffle_epi32(x, 78);
  return _mm256_blend_epi32(_mm256_add_epi32(x, s), _mm256_sub_epi32(s, x), 204);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly1(ptlf_isa_b8_t x) {
  __m256i s = _mm256_shuffle_epi32(x, 177);
  return _mm256_blend_epi32(_mm256_add_epi32(x, s), _mm256_sub_epi32(s, x), 170);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_m9_tail(ptlf_isa_b8_t td0, ptlf_isa_b8_t td1, ptlf_isa_b8_t td2) {
  __m128i d0 = _mm256_castsi256_si128(td0), d1 = _mm256_castsi256_si128(td1), d2 = _mm256_castsi256_si128(td2);
  __m128i lo = _mm_blend_epi32(d0, _mm_shuffle_epi32(d2, 0), 8);
  __m128i hi = _mm_blend_epi32(d1, d2, 8);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from0(ptlf_isa_b8_t d, ptlf_isa_b8_t s) {
  return _mm256_blend_epi32(d, _mm256_shuffle_epi32(_mm256_broadcastsi128_si256(_mm256_castsi256_si128(s)), 0x00), 128);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from1(ptlf_isa_b8_t d, ptlf_isa_b8_t s) {
  return _mm256_blend_epi32(d, _mm256_shuffle_epi32(_mm256_broadcastsi128_si256(_mm256_castsi256_si128(s)), 0x55), 128);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from2(ptlf_isa_b8_t d, ptlf_isa_b8_t s) {
  return _mm256_blend_epi32(d, _mm256_shuffle_epi32(_mm256_broadcastsi128_si256(_mm256_castsi256_si128(s)), 0xAA), 128);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from3(ptlf_isa_b8_t d, ptlf_isa_b8_t s) {
  return _mm256_blend_epi32(d, _mm256_shuffle_epi32(_mm256_broadcastsi128_si256(_mm256_castsi256_si128(s)), 0xFF), 128);
}
PTLF_FINLINE int32_t ptlf_isa_b8_hsum(ptlf_isa_b8_t a) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
  return _mm_cvtsi128_si32(s);
}
PTLF_FINLINE int32_t ptlf_isa_b8_hmax(ptlf_isa_b8_t a) {
  __m128i s = _mm_max_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
  s = _mm_max_epi32(s, _mm_srli_si128(s, 8));
  s = _mm_max_epi32(s, _mm_srli_si128(s, 4));
  return _mm_cvtsi128_si32(s);
}
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_pack_s32(ptlf_isa_b8_t lo, ptlf_isa_b8_t hi) {
  return _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 216);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lo_s16(ptlf_isa_b16_t v) { return _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v)); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_hi_s16(ptlf_isa_b16_t v) { return _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v, 1)); }
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_m9_to_i8(ptlf_isa_b16_t x) {
  __m256i ax = _mm256_abs_epi16(x);
  __m256i w  = _mm256_add_epi16(_mm256_mullo_epi16(ax, _mm256_set1_epi16(127)), _mm256_set1_epi16(255));
  __m256i m  = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(w, _mm256_srli_epi16(w, 9)), _mm256_set1_epi16(1)), 9);
  return _mm256_sign_epi16(m, x);
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_pack_s16(ptlf_isa_b16_t lo, ptlf_isa_b16_t hi) {
  return _mm256_permute4x64_epi64(_mm256_packs_epi16(lo, hi), 216);
}
PTLF_FINLINE ptlf_isa_b32_pair_t ptlf_isa_b32_pack2_m3(
    ptlf_isa_b8_t d0, ptlf_isa_b8_t d1, ptlf_isa_b8_t d2, ptlf_isa_b8_t d3,
    ptlf_isa_b8_t d4, ptlf_isa_b8_t d5, ptlf_isa_b8_t d6, ptlf_isa_b8_t d7) {
  __m256i b0 = _mm256_packs_epi16(_mm256_packs_epi32(d0, d1), _mm256_packs_epi32(d2, d3));
  __m256i b1 = _mm256_packs_epi16(_mm256_packs_epi32(d4, d5), _mm256_packs_epi32(d6, d7));
  ptlf_isa_b32_pair_t r = { _mm256_permute2x128_si256(b0, b1, 0x20), _mm256_permute2x128_si256(b0, b1, 0x31) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_i8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(vx), _mm256_sign_epi8(w, vx));
  return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16((short)sc)));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  __m256i q = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(x.b32_i16_lo, w.b32_i16_lo), _mm256_madd_epi16(x.b32_i16_hi, w.b32_i16_hi)), 1);
  return _mm256_add_epi32(acc, _mm256_mullo_epi32(q, _mm256_set1_epi32(sc)));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16_i8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
  __m256i wl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
  __m256i wh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
  return _mm256_add_epi32(_mm256_madd_epi16(x.b32_i16_lo, wl), _mm256_madd_epi16(x.b32_i16_hi, wh));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
  return _mm256_add_epi32(_mm256_madd_epi16(x.b32_i16_lo, w.b32_i16_lo), _mm256_madd_epi16(x.b32_i16_hi, w.b32_i16_hi));
}

#elif defined(__ARM_NEON)
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_i32(const int32_t * p) { ptlf_isa_b8_t r = { vld1q_s32(p), vld1q_s32(p + 4) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_u32(const uint32_t * p) {
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(vld1q_u32(p)), vreinterpretq_s32_u32(vld1q_u32(p + 4)) };
  return r;
}
PTLF_FINLINE void ptlf_isa_b8_storeu_i32(int32_t * p, ptlf_isa_b8_t v) { vst1q_s32(p, v.lo); vst1q_s32(p + 4, v.hi); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_u16_zext(const uint16_t * p) {
  uint16x8_t u = vld1q_u16(p);
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u))) };
  return r;
}
PTLF_FINLINE void ptlf_isa_b8_storeu_i16_trunc(int16_t * p, ptlf_isa_b8_t v) {
  vst1q_s16(p, vcombine_s16(vqmovn_s32(v.lo), vqmovn_s32(v.hi)));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load_m9_tail(const uint32_t * u) {
  uint32x4_t t = vld1q_u32(u + 7);
  uint32x4_t r0 = vsetq_lane_u32(vgetq_lane_u32(t, 2), vextq_u32(t, t, 1), 3);
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(r0), vdupq_n_s32(0) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load_m5(const uint32_t * u) {
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(vld1q_u32(u)), vreinterpretq_s32_u32(vextq_u32(vld1q_u32(u + 3), vdupq_n_u32(0), 1)) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load4_u32(const uint32_t * u) {
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(vld1q_u32(u)), vdupq_n_s32(0) };
  return r;
}
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_loadu_i16(const int16_t * p) { ptlf_isa_b16_t r = { vld1q_s16(p), vld1q_s16(p + 8) }; return r; }
PTLF_FINLINE void ptlf_isa_b16_storeu_i16(int16_t * p, ptlf_isa_b16_t v) { vst1q_s16(p, v.lo); vst1q_s16(p + 8, v.hi); }
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_loadu_i8(const int8_t * p) { ptlf_isa_b32_t r = { vld1q_s8(p), vld1q_s8(p + 16) }; return r; }
PTLF_FINLINE void ptlf_isa_b32_storeu_i8(int8_t * p, ptlf_isa_b32_t v) { vst1q_s8(p, v.lo); vst1q_s8(p + 16, v.hi); }
PTLF_FINLINE void ptlf_isa_mulhrs4(int32_t out[4], const int16_t * wrel4, int16_t xrel) {
  vst1q_s32(out, vmovl_s16(vqrdmulh_s16(vld1_s16(wrel4), vdup_n_s16(xrel))));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set1(int32_t x) { ptlf_isa_b8_t r = { vdupq_n_s32(x), vdupq_n_s32(x) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_add(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_uadd(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sub(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vsubq_s32(a.lo, b.lo), vsubq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mullo(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vmulq_s32(a.lo, b.lo), vmulq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_and(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vandq_s32(a.lo, b.lo), vandq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_or(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vorrq_s32(a.lo, b.lo), vorrq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_xor(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { veorq_s32(a.lo, b.lo), veorq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_min(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vminq_s32(a.lo, b.lo), vminq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_max(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r = { vmaxq_s32(a.lo, b.lo), vmaxq_s32(a.hi, b.hi) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_abs(ptlf_isa_b8_t a) { ptlf_isa_b8_t r = { vabsq_s32(a.lo), vabsq_s32(a.hi) }; return r; }
#define ptlf_isa_b8_srai(a, n) ((ptlf_isa_b8_t){ vshrq_n_s32((a).lo, (n)), vshrq_n_s32((a).hi, (n)) })
#define ptlf_isa_b8_srli(a, n) ((ptlf_isa_b8_t){ vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32((a).lo), (n))), vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32((a).hi), (n))) })
#define ptlf_isa_b8_slli(a, n) ((ptlf_isa_b8_t){ vshlq_n_s32((a).lo, (n)), vshlq_n_s32((a).hi, (n)) })
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sra_var(ptlf_isa_b8_t a, int32_t n) {
  int32x4_t vn = vdupq_n_s32(n <= 0 ? 0 : -(n >= 31 ? 31 : n));
  ptlf_isa_b8_t r = { vshlq_s32(a.lo, vn), vshlq_s32(a.hi, vn) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_cmpgt(ptlf_isa_b8_t a, ptlf_isa_b8_t b) {
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(vcgtq_s32(a.lo, b.lo)), vreinterpretq_s32_u32(vcgtq_s32(a.hi, b.hi)) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_select(ptlf_isa_b8_t m, ptlf_isa_b8_t a, ptlf_isa_b8_t b) {
  uint32x4_t nzl = vmvnq_u32(vceqq_s32(m.lo, vdupq_n_s32(0)));
  uint32x4_t nzh = vmvnq_u32(vceqq_s32(m.hi, vdupq_n_s32(0)));
  ptlf_isa_b8_t r = { vbslq_s32(nzl, a.lo, b.lo), vbslq_s32(nzh, a.hi, b.hi) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lut_trib(ptlf_isa_b8_t idx) {
  const int32_t * tbl = ptlf_ext_trib_seq_vals();
  int32_t tmp[8], out[8];
  ptlf_isa_b8_storeu_i32(tmp, ptlf_isa_b8_min(ptlf_isa_b8_max(idx, ptlf_isa_b8_set1(0)), ptlf_isa_b8_set1(16)));
  for (int i = 0; i < 8; ++i) out[i] = tbl[tmp[i]];
  return ptlf_isa_b8_loadu_i32(out);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lut_mant(ptlf_isa_b8_t idx) {
  const int32_t * tbl = ptlf_ext_p16_mant_vals();
  int32_t tmp[8], out[8];
  ptlf_isa_b8_storeu_i32(tmp, ptlf_isa_b8_and(idx, ptlf_isa_b8_set1(255)));
  for (int i = 0; i < 8; ++i) out[i] = tbl[tmp[i]];
  return ptlf_isa_b8_loadu_i32(out);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly4(ptlf_isa_b8_t x) {
  ptlf_isa_b8_t r = { vaddq_s32(x.lo, x.hi), vsubq_s32(x.lo, x.hi) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly2(ptlf_isa_b8_t x) {
  int32x2_t l0 = vget_low_s32(x.lo), l1 = vget_high_s32(x.lo);
  int32x2_t h0 = vget_low_s32(x.hi), h1 = vget_high_s32(x.hi);
  ptlf_isa_b8_t r = { vcombine_s32(vadd_s32(l0, l1), vsub_s32(l0, l1)), vcombine_s32(vadd_s32(h0, h1), vsub_s32(h0, h1)) };
  return r;
}
PTLF_FINLINE int32x4_t ptlf_neon_bfly1_4(int32x4_t v) {
  int32x4x2_t tr = vtrnq_s32(v, v);
  return vtrnq_s32(vaddq_s32(tr.val[0], tr.val[1]), vsubq_s32(tr.val[0], tr.val[1])).val[0];
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly1(ptlf_isa_b8_t x) {
  ptlf_isa_b8_t r = { ptlf_neon_bfly1_4(x.lo), ptlf_neon_bfly1_4(x.hi) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_m9_tail(ptlf_isa_b8_t td0, ptlf_isa_b8_t td1, ptlf_isa_b8_t td2) {
  ptlf_isa_b8_t r = { vsetq_lane_s32(vgetq_lane_s32(td2.lo, 0), td0.lo, 3), vsetq_lane_s32(vgetq_lane_s32(td2.lo, 3), td1.lo, 3) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from0(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { ptlf_isa_b8_t r = { d.lo, vsetq_lane_s32(vgetq_lane_s32(s.lo, 0), d.hi, 3) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from1(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { ptlf_isa_b8_t r = { d.lo, vsetq_lane_s32(vgetq_lane_s32(s.lo, 1), d.hi, 3) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from2(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { ptlf_isa_b8_t r = { d.lo, vsetq_lane_s32(vgetq_lane_s32(s.lo, 2), d.hi, 3) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from3(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { ptlf_isa_b8_t r = { d.lo, vsetq_lane_s32(vgetq_lane_s32(s.lo, 3), d.hi, 3) }; return r; }
PTLF_FINLINE int32_t ptlf_isa_b8_hsum(ptlf_isa_b8_t a) {
  int32x4_t s4 = vaddq_s32(a.lo, a.hi);
#if defined(__aarch64__)
  return vaddvq_s32(s4);
#else
  int32x2_t s2 = vadd_s32(vget_low_s32(s4), vget_high_s32(s4));
  return vget_lane_s32(vpadd_s32(s2, s2), 0);
#endif
}
PTLF_FINLINE int32_t ptlf_isa_b8_hmax(ptlf_isa_b8_t a) {
  int32x4_t m4 = vmaxq_s32(a.lo, a.hi);
#if defined(__aarch64__)
  return vmaxvq_s32(m4);
#else
  int32x2_t m2 = vmax_s32(vget_low_s32(m4), vget_high_s32(m4));
  return vget_lane_s32(vpmax_s32(m2, m2), 0);
#endif
}
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_pack_s32(ptlf_isa_b8_t lo, ptlf_isa_b8_t hi) {
  ptlf_isa_b16_t r = { vcombine_s16(vqmovn_s32(lo.lo), vqmovn_s32(lo.hi)), vcombine_s16(vqmovn_s32(hi.lo), vqmovn_s32(hi.hi)) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lo_s16(ptlf_isa_b16_t v) { ptlf_isa_b8_t r = { vmovl_s16(vget_low_s16(v.lo)), vmovl_s16(vget_high_s16(v.lo)) }; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_hi_s16(ptlf_isa_b16_t v) { ptlf_isa_b8_t r = { vmovl_s16(vget_low_s16(v.hi)), vmovl_s16(vget_high_s16(v.hi)) }; return r; }
PTLF_FINLINE int16x8_t ptlf_neon_m9_to_i8_8(int16x8_t x) {
  uint16x8_t ax = vreinterpretq_u16_s16(vabsq_s16(x));
  uint16x8_t w  = vaddq_u16(vmulq_u16(ax, vdupq_n_u16(127)), vdupq_n_u16(255));
  int16x8_t  m  = vreinterpretq_s16_u16(vshrq_n_u16(vaddq_u16(vaddq_u16(w, vshrq_n_u16(w, 9)), vdupq_n_u16(1)), 9));
  uint16x8_t nz  = vmvnq_u16(vceqq_s16(x, vdupq_n_s16(0)));
  uint16x8_t neg = vcltq_s16(x, vdupq_n_s16(0));
  return vreinterpretq_s16_u16(vandq_u16(nz, vreinterpretq_u16_s16(vbslq_s16(neg, vnegq_s16(m), m))));
}
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_m9_to_i8(ptlf_isa_b16_t x) {
  ptlf_isa_b16_t r = { ptlf_neon_m9_to_i8_8(x.lo), ptlf_neon_m9_to_i8_8(x.hi) };
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_pack_s16(ptlf_isa_b16_t lo, ptlf_isa_b16_t hi) {
  ptlf_isa_b32_t r = { vcombine_s8(vqmovn_s16(lo.lo), vqmovn_s16(lo.hi)), vcombine_s8(vqmovn_s16(hi.lo), vqmovn_s16(hi.hi)) };
  return r;
}
PTLF_FINLINE ptlf_isa_b32_pair_t ptlf_isa_b32_pack2_m3(
    ptlf_isa_b8_t d0, ptlf_isa_b8_t d1, ptlf_isa_b8_t d2, ptlf_isa_b8_t d3,
    ptlf_isa_b8_t d4, ptlf_isa_b8_t d5, ptlf_isa_b8_t d6, ptlf_isa_b8_t d7) {
  ptlf_isa_b32_t p0 = {
    vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(d0.lo), vqmovn_s32(d1.lo))), vqmovn_s16(vcombine_s16(vqmovn_s32(d2.lo), vqmovn_s32(d3.lo)))),
    vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(d4.lo), vqmovn_s32(d5.lo))), vqmovn_s16(vcombine_s16(vqmovn_s32(d6.lo), vqmovn_s32(d7.lo))))
  };
  ptlf_isa_b32_t p1 = {
    vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(d0.hi), vqmovn_s32(d1.hi))), vqmovn_s16(vcombine_s16(vqmovn_s32(d2.hi), vqmovn_s32(d3.hi)))),
    vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(d4.hi), vqmovn_s32(d5.hi))), vqmovn_s16(vcombine_s16(vqmovn_s32(d6.hi), vqmovn_s32(d7.hi))))
  };
  ptlf_isa_b32_pair_t r = { p0, p1 };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_i8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vx.lo, w.lo);
  int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vx.hi, w.hi);
#else
  int16x8_t p0 = vmull_s8(vget_low_s8(vx.lo),  vget_low_s8(w.lo));
  int16x8_t p1 = vmull_s8(vget_high_s8(vx.lo), vget_high_s8(w.lo));
  int16x8_t p2 = vmull_s8(vget_low_s8(vx.hi),  vget_low_s8(w.hi));
  int16x8_t p3 = vmull_s8(vget_high_s8(vx.hi), vget_high_s8(w.hi));
  int32x4_t d0 = vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
  int32x4_t d1 = vpaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
#endif
  ptlf_isa_b8_t r = { vmlaq_n_s32(acc.lo, d0, sc), vmlaq_n_s32(acc.hi, d1, sc) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
  int32x4_t p0 = vmlal_s16(vmull_s16(vget_low_s16(x.b32_i16_lo.lo),  vget_low_s16(w.b32_i16_lo.lo)),  vget_low_s16(x.b32_i16_hi.lo),  vget_low_s16(w.b32_i16_hi.lo));
  int32x4_t p1 = vmlal_s16(vmull_s16(vget_high_s16(x.b32_i16_lo.lo), vget_high_s16(w.b32_i16_lo.lo)), vget_high_s16(x.b32_i16_hi.lo), vget_high_s16(w.b32_i16_hi.lo));
  int32x4_t p2 = vmlal_s16(vmull_s16(vget_low_s16(x.b32_i16_lo.hi),  vget_low_s16(w.b32_i16_lo.hi)),  vget_low_s16(x.b32_i16_hi.hi),  vget_low_s16(w.b32_i16_hi.hi));
  int32x4_t p3 = vmlal_s16(vmull_s16(vget_high_s16(x.b32_i16_lo.hi), vget_high_s16(w.b32_i16_lo.hi)), vget_high_s16(x.b32_i16_hi.hi), vget_high_s16(w.b32_i16_hi.hi));
#if defined(__aarch64__)
  ptlf_isa_b8_t r = { vpaddq_s32(p0, p1), vpaddq_s32(p2, p3) };
#else
  ptlf_isa_b8_t r = {
    vcombine_s32(vpadd_s32(vget_low_s32(p0), vget_high_s32(p0)), vpadd_s32(vget_low_s32(p1), vget_high_s32(p1))),
    vcombine_s32(vpadd_s32(vget_low_s32(p2), vget_high_s32(p2)), vpadd_s32(vget_low_s32(p3), vget_high_s32(p3)))
  };
#endif
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  ptlf_isa_b8_t q = ptlf_isa_b8_dot_i16(x, w);
  ptlf_isa_b8_t r = { vmlaq_n_s32(acc.lo, vshrq_n_s32(q.lo, 1), sc), vmlaq_n_s32(acc.hi, vshrq_n_s32(q.hi, 1), sc) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16_i8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
  ptlf_isa_b32_i16_t w16 = {
    { vmovl_s8(vget_low_s8(w.lo)), vmovl_s8(vget_high_s8(w.lo)) },
    { vmovl_s8(vget_low_s8(w.hi)), vmovl_s8(vget_high_s8(w.hi)) }
  };
  return ptlf_isa_b8_dot_i16(x, w16);
}

#else
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_i32(const int32_t * p) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = p[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_u32(const uint32_t * p) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int32_t)p[i]; return r; }
PTLF_FINLINE void ptlf_isa_b8_storeu_i32(int32_t * p, ptlf_isa_b8_t v) { for (int i = 0; i < 8; ++i) p[i] = v.v[i]; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_loadu_u16_zext(const uint16_t * p) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int32_t)p[i]; return r; }
PTLF_FINLINE void ptlf_isa_b8_storeu_i16_trunc(int16_t * p, ptlf_isa_b8_t v) {
  for (int i = 0; i < 8; ++i) {
    int32_t x = v.v[i];
    p[i] = (int16_t)(x < -32768 ? -32768 : (x > 32767 ? 32767 : x));
  }
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load_m9_tail(const uint32_t * u) {
  ptlf_isa_b8_t r = {{ (int32_t)u[8], (int32_t)u[9], (int32_t)u[10], (int32_t)u[9], 0, 0, 0, 0 }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load_m5(const uint32_t * u) {
  ptlf_isa_b8_t r = {{ (int32_t)u[0], (int32_t)u[1], (int32_t)u[2], (int32_t)u[3], (int32_t)u[4], (int32_t)u[5], (int32_t)u[6], 0 }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_load4_u32(const uint32_t * u) {
  ptlf_isa_b8_t r = {{ (int32_t)u[0], (int32_t)u[1], (int32_t)u[2], (int32_t)u[3], 0, 0, 0, 0 }};
  return r;
}
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_loadu_i16(const int16_t * p) { ptlf_isa_b16_t r; for (int i = 0; i < 16; ++i) r.v[i] = p[i]; return r; }
PTLF_FINLINE void ptlf_isa_b16_storeu_i16(int16_t * p, ptlf_isa_b16_t v) { for (int i = 0; i < 16; ++i) p[i] = v.v[i]; }
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_loadu_i8(const int8_t * p) { ptlf_isa_b32_t r; for (int i = 0; i < 32; ++i) r.v[i] = p[i]; return r; }
PTLF_FINLINE void ptlf_isa_b32_storeu_i8(int8_t * p, ptlf_isa_b32_t v) { for (int i = 0; i < 32; ++i) p[i] = v.v[i]; }
PTLF_FINLINE void ptlf_isa_mulhrs4(int32_t out[4], const int16_t * wrel4, int16_t xrel) {
  for (int i = 0; i < 4; ++i) out[i] = ptlf_ext_m_mulhrs_s16((int32_t)wrel4[i], (int32_t)xrel);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set1(int32_t x) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = x; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_add(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_u32_add(a.v[i], b.v[i]); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_uadd(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_u32_add(a.v[i], b.v[i]); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sub(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_u32_sub(a.v[i], b.v[i]); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mullo(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_u32_mul(a.v[i], b.v[i]); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_and(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] & b.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_or(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] | b.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_xor(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] ^ b.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_min(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_max(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_abs(ptlf_isa_b8_t a) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] < 0 ? -a.v[i] : a.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_srai(ptlf_isa_b8_t a, int32_t n) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_asr(a.v[i], n); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_srli(ptlf_isa_b8_t a, int32_t n) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_u32_shr(a.v[i], n); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_slli(ptlf_isa_b8_t a, int32_t n) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = ptlf_ext_lsl(a.v[i], n); return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sra_var(ptlf_isa_b8_t a, int32_t n) { return ptlf_isa_b8_srai(a, n <= 0 ? 0 : n); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_cmpgt(ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] > b.v[i] ? -1 : 0; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_select(ptlf_isa_b8_t m, ptlf_isa_b8_t a, ptlf_isa_b8_t b) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = m.v[i] == 0 ? b.v[i] : a.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lut_trib(ptlf_isa_b8_t idx) {
  const int32_t * tbl = ptlf_ext_trib_seq_vals();
  ptlf_isa_b8_t r;
  for (int i = 0; i < 8; ++i) { int32_t c = idx.v[i] < 0 ? 0 : (idx.v[i] > 16 ? 16 : idx.v[i]); r.v[i] = tbl[c]; }
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lut_mant(ptlf_isa_b8_t idx) {
  const int32_t * tbl = ptlf_ext_p16_mant_vals();
  ptlf_isa_b8_t r;
  for (int i = 0; i < 8; ++i) r.v[i] = tbl[idx.v[i] & 255];
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly4(ptlf_isa_b8_t x) {
  ptlf_isa_b8_t r = {{ x.v[0]+x.v[4], x.v[1]+x.v[5], x.v[2]+x.v[6], x.v[3]+x.v[7], x.v[0]-x.v[4], x.v[1]-x.v[5], x.v[2]-x.v[6], x.v[3]-x.v[7] }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly2(ptlf_isa_b8_t x) {
  ptlf_isa_b8_t r = {{ x.v[0]+x.v[2], x.v[1]+x.v[3], x.v[0]-x.v[2], x.v[1]-x.v[3], x.v[4]+x.v[6], x.v[5]+x.v[7], x.v[4]-x.v[6], x.v[5]-x.v[7] }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_bfly1(ptlf_isa_b8_t x) {
  ptlf_isa_b8_t r = {{ x.v[0]+x.v[1], x.v[0]-x.v[1], x.v[2]+x.v[3], x.v[2]-x.v[3], x.v[4]+x.v[5], x.v[4]-x.v[5], x.v[6]+x.v[7], x.v[6]-x.v[7] }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_m9_tail(ptlf_isa_b8_t td0, ptlf_isa_b8_t td1, ptlf_isa_b8_t td2) {
  ptlf_isa_b8_t r = {{ td0.v[0], td0.v[1], td0.v[2], td2.v[0], td1.v[0], td1.v[1], td1.v[2], td2.v[3] }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from0(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { d.v[7] = s.v[0]; return d; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from1(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { d.v[7] = s.v[1]; return d; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from2(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { d.v[7] = s.v[2]; return d; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_set7_from3(ptlf_isa_b8_t d, ptlf_isa_b8_t s) { d.v[7] = s.v[3]; return d; }
PTLF_FINLINE int32_t ptlf_isa_b8_hsum(ptlf_isa_b8_t a) { int32_t s = 0; for (int i = 0; i < 8; ++i) s += a.v[i]; return s; }
PTLF_FINLINE int32_t ptlf_isa_b8_hmax(ptlf_isa_b8_t a) { int32_t m = a.v[0]; for (int i = 1; i < 8; ++i) if (a.v[i] > m) m = a.v[i]; return m; }
PTLF_FINLINE int16_t ptlf_isa_s16_sat(int32_t x) { return (int16_t)(x < -32768 ? -32768 : (x > 32767 ? 32767 : x)); }
PTLF_FINLINE int8_t  ptlf_isa_s8_sat(int32_t x)  { return (int8_t)(x < -128 ? -128 : (x > 127 ? 127 : x)); }
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_pack_s32(ptlf_isa_b8_t lo, ptlf_isa_b8_t hi) {
  ptlf_isa_b16_t r;
  for (int i = 0; i < 8; ++i) { r.v[i] = ptlf_isa_s16_sat(lo.v[i]); r.v[i + 8] = ptlf_isa_s16_sat(hi.v[i]); }
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lo_s16(ptlf_isa_b16_t v) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int32_t)v.v[i]; return r; }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_hi_s16(ptlf_isa_b16_t v) { ptlf_isa_b8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int32_t)v.v[i + 8]; return r; }
PTLF_FINLINE ptlf_isa_b16_t ptlf_isa_b16_m9_to_i8(ptlf_isa_b16_t x) {
  ptlf_isa_b16_t r;
  for (int i = 0; i < 16; ++i) {
    int32_t v = (int32_t)x.v[i];
    int32_t m = ptlf_ext_m_lin_i8_fast(ptlf_ext_abs(v));
    r.v[i] = (int16_t)(v == 0 ? 0 : (v < 0 ? -m : m));
  }
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_pack_s16(ptlf_isa_b16_t lo, ptlf_isa_b16_t hi) {
  ptlf_isa_b32_t r;
  for (int i = 0; i < 16; ++i) { r.v[i] = ptlf_isa_s8_sat((int32_t)lo.v[i]); r.v[i + 16] = ptlf_isa_s8_sat((int32_t)hi.v[i]); }
  return r;
}
PTLF_FINLINE ptlf_isa_b32_pair_t ptlf_isa_b32_pack2_m3(
    ptlf_isa_b8_t d0, ptlf_isa_b8_t d1, ptlf_isa_b8_t d2, ptlf_isa_b8_t d3,
    ptlf_isa_b8_t d4, ptlf_isa_b8_t d5, ptlf_isa_b8_t d6, ptlf_isa_b8_t d7) {
  const ptlf_isa_b8_t ds[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
  ptlf_isa_b32_pair_t r;
  for (int g = 0; g < 8; ++g) {
    for (int k = 0; k < 4; ++k) {
      r.b32_p0.v[g * 4 + k] = ptlf_isa_s8_sat(ds[g].v[k]);
      r.b32_p1.v[g * 4 + k] = ptlf_isa_s8_sat(ds[g].v[k + 4]);
    }
  }
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_i8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  for (int k = 0; k < 8; ++k) {
    int32_t q = (int32_t)vx.v[4*k+0]*w.v[4*k+0] + (int32_t)vx.v[4*k+1]*w.v[4*k+1]
              + (int32_t)vx.v[4*k+2]*w.v[4*k+2] + (int32_t)vx.v[4*k+3]*w.v[4*k+3];
    acc.v[k] += q * sc;
  }
  return acc;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
  ptlf_isa_b8_t r;
  for (int k = 0; k < 8; ++k) {
    r.v[k] = (int32_t)x.b32_i16_lo.v[2*k+0]*w.b32_i16_lo.v[2*k+0] + (int32_t)x.b32_i16_lo.v[2*k+1]*w.b32_i16_lo.v[2*k+1]
           + (int32_t)x.b32_i16_hi.v[2*k+0]*w.b32_i16_hi.v[2*k+0] + (int32_t)x.b32_i16_hi.v[2*k+1]*w.b32_i16_hi.v[2*k+1];
  }
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  ptlf_isa_b8_t q = ptlf_isa_b8_dot_i16(x, w);
  for (int k = 0; k < 8; ++k) acc.v[k] += ptlf_ext_asr(q.v[k], 1) * sc;
  return acc;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16_i8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
  ptlf_isa_b32_i16_t w16;
  for (int i = 0; i < 16; ++i) { w16.b32_i16_lo.v[i] = (int16_t)w.v[i]; w16.b32_i16_hi.v[i] = (int16_t)w.v[i + 16]; }
  return ptlf_isa_b8_dot_i16(x, w16);
}
#endif

PTLF_FINLINE ptlf_isa_b32_i16_t ptlf_isa_b32_i16_loadu(const int16_t * p) {
  ptlf_isa_b32_i16_t r = { ptlf_isa_b16_loadu_i16(p), ptlf_isa_b16_loadu_i16(p + 16) };
  return r;
}
PTLF_FINLINE void ptlf_isa_b32_i16_storeu(int16_t * p, ptlf_isa_b32_i16_t v) {
  ptlf_isa_b16_storeu_i16(p, v.b32_i16_lo);
  ptlf_isa_b16_storeu_i16(p + 16, v.b32_i16_hi);
}
PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_isa_b32_i32_loadu(const int32_t * p) {
  ptlf_isa_b32_i32_t r = { ptlf_isa_b8_loadu_i32(p), ptlf_isa_b8_loadu_i32(p + 8), ptlf_isa_b8_loadu_i32(p + 16), ptlf_isa_b8_loadu_i32(p + 24) };
  return r;
}
PTLF_FINLINE void ptlf_isa_b32_i32_storeu(int32_t * p, ptlf_isa_b32_i32_t v) {
  ptlf_isa_b8_storeu_i32(p,      v.b32_i32_0);
  ptlf_isa_b8_storeu_i32(p +  8, v.b32_i32_1);
  ptlf_isa_b8_storeu_i32(p + 16, v.b32_i32_2);
  ptlf_isa_b8_storeu_i32(p + 24, v.b32_i32_3);
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_neg_v16(ptlf_isa_v16_t c) {
  const ptlf_isa_v16_t r = ptlf_isa_v16_and(c, ptlf_isa_v16_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_v16_t zmask = ptlf_isa_v16_cmpeq(r, ptlf_isa_v16_set1(INT32_C(0)));
  return ptlf_isa_v16_andnot(zmask, ptlf_isa_v16_xor(c, ptlf_isa_v16_set1(ptlf_ext_p16_SIGN())));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_relu_v16(ptlf_isa_v16_t c) {
  const ptlf_isa_v16_t pos_mask = ptlf_isa_v16_cmpeq(ptlf_isa_v16_and(c, ptlf_isa_v16_set1(ptlf_ext_p16_SIGN())), ptlf_isa_v16_set1(INT32_C(0)));
  return ptlf_isa_v16_and(c, pos_mask);
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_mul_v16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  const ptlf_isa_v16_t cmax = ptlf_isa_v16_set1(ptlf_ext_p16_CMAX());
  const ptlf_isa_v16_t sign = ptlf_isa_v16_set1(ptlf_ext_p16_SIGN());
  const ptlf_isa_v16_t bias = ptlf_isa_v16_set1(ptlf_ext_p16_BIAS());
  const ptlf_isa_v16_t one = ptlf_isa_v16_set1(INT32_C(1));
  const ptlf_isa_v16_t zero = ptlf_isa_v16_set1(INT32_C(0));
  const ptlf_isa_v16_t ra = ptlf_isa_v16_and(a, cmax);
  const ptlf_isa_v16_t rb = ptlf_isa_v16_and(b, cmax);
  const ptlf_isa_v16_t r = ptlf_isa_v16_min_u16(cmax, ptlf_isa_v16_max_u16(one, ptlf_isa_v16_subs_u16(ptlf_isa_v16_adds_u16(ra, rb), bias)));
  const ptlf_isa_v16_t s = ptlf_isa_v16_and(ptlf_isa_v16_xor(a, b), sign);
  const ptlf_isa_v16_t zmask = ptlf_isa_v16_or(ptlf_isa_v16_cmpeq(ra, zero), ptlf_isa_v16_cmpeq(rb, zero));
  return ptlf_isa_v16_andnot(zmask, ptlf_isa_v16_or(s, r));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_div_v16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  const ptlf_isa_v16_t cmax = ptlf_isa_v16_set1(ptlf_ext_p16_CMAX());
  const ptlf_isa_v16_t sign = ptlf_isa_v16_set1(ptlf_ext_p16_SIGN());
  const ptlf_isa_v16_t bias = ptlf_isa_v16_set1(ptlf_ext_p16_BIAS());
  const ptlf_isa_v16_t one = ptlf_isa_v16_set1(INT32_C(1));
  const ptlf_isa_v16_t zero = ptlf_isa_v16_set1(INT32_C(0));
  const ptlf_isa_v16_t ra = ptlf_isa_v16_and(a, cmax);
  const ptlf_isa_v16_t rb = ptlf_isa_v16_and(b, cmax);
  const ptlf_isa_v16_t r = ptlf_isa_v16_min_u16(cmax, ptlf_isa_v16_max_u16(one, ptlf_isa_v16_subs_u16(ptlf_isa_v16_adds_u16(ra, bias), rb)));
  const ptlf_isa_v16_t s = ptlf_isa_v16_and(ptlf_isa_v16_xor(a, b), sign);
  const ptlf_isa_v16_t zmask = ptlf_isa_v16_or(ptlf_isa_v16_cmpeq(ra, zero), ptlf_isa_v16_cmpeq(rb, zero));
  return ptlf_isa_v16_andnot(zmask, ptlf_isa_v16_or(s, r));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_m32_mixed_rel_prod_v16(ptlf_isa_v16_t lvls_w, ptlf_isa_v16_t stride_w, ptlf_isa_v16_t lvls_a, ptlf_isa_v16_t stride_a, ptlf_isa_v16_t qw, ptlf_isa_v16_t qa) {
  const ptlf_isa_v16_t m127 = ptlf_isa_v16_set1(INT32_C(127));
  const ptlf_isa_v16_t m128 = ptlf_isa_v16_set1(INT32_C(128));
  const ptlf_isa_v16_t bias = ptlf_isa_v16_set1(ptlf_ext_p16_BIAS());
  const ptlf_isa_v16_t one = ptlf_isa_v16_set1(INT32_C(1));
  const ptlf_isa_v16_t zero = ptlf_isa_v16_set1(INT32_C(0));
  const ptlf_isa_v16_t jw = ptlf_isa_v16_and(qw, m127);
  const ptlf_isa_v16_t ja = ptlf_isa_v16_and(qa, m127);
  const ptlf_isa_v16_t dw = ptlf_isa_v16_mullo(ptlf_isa_v16_subs_u16(lvls_w, jw), stride_w);
  const ptlf_isa_v16_t da = ptlf_isa_v16_mullo(ptlf_isa_v16_subs_u16(lvls_a, ja), stride_a);
  const ptlf_isa_v16_t r = ptlf_isa_v16_max_u16(one, ptlf_isa_v16_subs_u16(bias, ptlf_isa_v16_adds_u16(dw, da)));
  const ptlf_isa_v16_t s = ptlf_isa_v16_slli(ptlf_isa_v16_and(ptlf_isa_v16_xor(qw, qa), m128), 8);
  const ptlf_isa_v16_t zmask = ptlf_isa_v16_or(ptlf_isa_v16_cmpeq(jw, zero), ptlf_isa_v16_cmpeq(ja, zero));
  return ptlf_isa_v16_andnot(zmask, ptlf_isa_v16_or(s, r));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mant_poly3_v32(ptlf_isa_v32_t k) {
  const ptlf_isa_v32_t t1 = ptlf_isa_v32_add(ptlf_isa_v32_srai(ptlf_isa_v32_mullo(ptlf_isa_v32_set1(INT32_C(87)), k), 8), ptlf_isa_v32_set1(INT32_C(388)));
  const ptlf_isa_v32_t t2 = ptlf_isa_v32_add(ptlf_isa_v32_srai(ptlf_isa_v32_mullo(t1, k), 8), ptlf_isa_v32_set1(INT32_C(1244)));
  return ptlf_isa_v32_add(ptlf_isa_v32_set1(INT32_C(2048)), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(t2, k), ptlf_isa_v32_set1(INT32_C(128))), 8));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_scale_down_binexp_v32(ptlf_isa_v32_t s, ptlf_isa_v32_t d) {
  const ptlf_isa_v32_t z0 = ptlf_isa_v32_set1(INT32_C(0));
  const ptlf_isa_v32_t m1 = ptlf_isa_v32_set1(INT32_C(1));
  const ptlf_isa_v32_t m2 = ptlf_isa_v32_set1(INT32_C(2));
  const ptlf_isa_v32_t m4 = ptlf_isa_v32_set1(INT32_C(4));
  const ptlf_isa_v32_t m8 = ptlf_isa_v32_set1(INT32_C(8));
  const ptlf_isa_v32_t s1 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, m1), ptlf_isa_v32_srai(ptlf_isa_v32_mullo(s, ptlf_isa_v32_set1(INT32_C(1113))), 11), s);
  const ptlf_isa_v32_t s2 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, m2), ptlf_isa_v32_srai(ptlf_isa_v32_mullo(s1, ptlf_isa_v32_set1(INT32_C(605))), 11), s1);
  const ptlf_isa_v32_t s3 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, m4), ptlf_isa_v32_srai(ptlf_isa_v32_mullo(s2, ptlf_isa_v32_set1(INT32_C(179))), 11), s2);
  const ptlf_isa_v32_t s4 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, m8), ptlf_isa_v32_srai(ptlf_isa_v32_mullo(s3, ptlf_isa_v32_set1(INT32_C(16))), 11), s3);
  const ptlf_isa_v32_t s_cut = ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(d, ptlf_isa_v32_set1(INT32_C(13))), z0, s4);
  return ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(z0, d), s, s_cut);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_rot32_quant_mag_v32(ptlf_isa_v32_t abs_x, ptlf_isa_v32_t rec0) {
  return ptlf_isa_v32_min(ptlf_isa_v32_set1(INT32_C(127)), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(abs_x, rec0), ptlf_isa_v32_set1(INT32_C(16384))), 15));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_m_quant_lin_mag_v32(ptlf_isa_v32_t lvls, ptlf_isa_v32_t abs_x, ptlf_isa_v32_t rec0) {
  return ptlf_isa_v32_min(lvls, ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(abs_x, rec0), ptlf_isa_v32_set1(INT32_C(131072))), 18));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_acc_norm1_sum_v32(ptlf_isa_v32_t sum) {
  const ptlf_isa_v32_t m_hi = ptlf_isa_v32_cmpgt(ptlf_isa_v32_abs(sum), ptlf_isa_v32_set1(INT32_C(1048575)));
  return ptlf_isa_v32_select(m_hi, ptlf_isa_v32_srai(ptlf_isa_v32_mullo(ptlf_isa_v32_srai(sum, 1), ptlf_isa_v32_set1(INT32_C(1113))), 10), sum);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_acc_norm1_q_v32(ptlf_isa_v32_t sum, ptlf_isa_v32_t q) {
  const ptlf_isa_v32_t m_hi = ptlf_isa_v32_cmpgt(ptlf_isa_v32_abs(sum), ptlf_isa_v32_set1(INT32_C(1048575)));
  return ptlf_isa_v32_select(m_hi, ptlf_isa_v32_add(q, ptlf_isa_v32_set1(INT32_C(1))), q);
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_m_comb_scale_v16(ptlf_isa_v16_t w_rel, ptlf_isa_v16_t x_rel) {
  return ptlf_isa_v16_and(ptlf_isa_v16_mulhrs_s16(w_rel, x_rel), ptlf_isa_v16_set1(ptlf_ext_u16_MAX()));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_m9_to_i8_v16(ptlf_isa_v16_t x) {
  const ptlf_isa_v16_t ax = ptlf_isa_v16_abs_s16(x);
  const ptlf_isa_v16_t w = ptlf_isa_v16_add(ptlf_isa_v16_mullo(ax, ptlf_isa_v16_set1(INT32_C(127))), ptlf_isa_v16_set1(INT32_C(255)));
  const ptlf_isa_v16_t m = ptlf_isa_v16_srli(ptlf_isa_v16_add(ptlf_isa_v16_add(w, ptlf_isa_v16_srli(w, 9)), ptlf_isa_v16_set1(INT32_C(1))), 9);
  return ptlf_isa_v16_sign_s16(m, x);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_m_rel_scale_v32(ptlf_isa_v32_t q_max_u, ptlf_isa_v32_t c) {
  const ptlf_isa_v32_t r = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_v32_t k = ptlf_isa_v32_and(r, ptlf_isa_v32_set1(INT32_C(255)));
  const ptlf_isa_v32_t d = ptlf_isa_v32_sub(q_max_u, ptlf_isa_v32_srai(r, 8));
  const ptlf_isa_v32_t m = ptlf_ext_isa_mant_poly3_v32(k);
  const ptlf_isa_v32_t sc = ptlf_isa_v32_slli(ptlf_ext_isa_scale_down_binexp_v32(m, d), 1);
  return ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(r, ptlf_isa_v32_set1(INT32_C(0))), sc, ptlf_isa_v32_set1(INT32_C(0)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_rot_fx_v32(ptlf_isa_v32_t q_max_u, ptlf_isa_v32_t c) {
  const ptlf_isa_v32_t r = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_v32_t k = ptlf_isa_v32_and(r, ptlf_isa_v32_set1(INT32_C(255)));
  const ptlf_isa_v32_t d = ptlf_isa_v32_sub(q_max_u, ptlf_isa_v32_srai(r, 8));
  const ptlf_isa_v32_t m = ptlf_ext_isa_mant_poly3_v32(k);
  const ptlf_isa_v32_t v = ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(r, ptlf_isa_v32_set1(INT32_C(0))), ptlf_ext_isa_scale_down_binexp_v32(m, d), ptlf_isa_v32_set1(INT32_C(0)));
  const ptlf_isa_v32_t neg = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(ptlf_ext_p16_SIGN()));
  return ptlf_isa_v32_select(neg, ptlf_isa_v32_sub(ptlf_isa_v32_set1(INT32_C(0)), v), v);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_m_quant_signed_v32(ptlf_isa_v32_t lvls, ptlf_isa_v32_t x, ptlf_isa_v32_t rec0) {
  const ptlf_isa_v32_t mag = ptlf_ext_isa_m_quant_lin_mag_v32(lvls, ptlf_isa_v32_abs(x), rec0);
  return ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(ptlf_isa_v32_set1(INT32_C(0)), x), ptlf_isa_v32_sub(ptlf_isa_v32_set1(INT32_C(0)), mag), mag);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_m_q8_mac_lane_v32(ptlf_isa_v32_t acc, ptlf_isa_v32_t dot4, ptlf_isa_v32_t sc) {
  return ptlf_isa_v32_add(acc, ptlf_isa_v32_mullo(dot4, sc));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv1023_d2_v32(ptlf_isa_v32_t w) {
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 10)), ptlf_isa_v32_set1(INT32_C(1))), 10);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv1023_d3_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 10)), ptlf_isa_v32_set1(INT32_C(1))), 10);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 10);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mrem1023_s_v32(ptlf_isa_v32_t w, ptlf_isa_v32_t q) {
  return ptlf_isa_v32_sub(ptlf_isa_v32_and(ptlf_isa_v32_uadd(w, q), ptlf_isa_v32_set1(INT32_C(1023))), ptlf_isa_v32_set1(INT32_C(511)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv255_d2_v32(ptlf_isa_v32_t w) {
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 8)), ptlf_isa_v32_set1(INT32_C(1))), 8);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv255_d3_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 8)), ptlf_isa_v32_set1(INT32_C(1))), 8);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 8);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv255_d4_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t s = ptlf_isa_v32_uadd(ptlf_isa_v32_srli(w, 8), ptlf_isa_v32_srli(w, 16));
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, s), ptlf_isa_v32_set1(INT32_C(1))), 8);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 8);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mrem255_s_v32(ptlf_isa_v32_t w, ptlf_isa_v32_t q) {
  return ptlf_isa_v32_sub(ptlf_isa_v32_and(ptlf_isa_v32_uadd(w, q), ptlf_isa_v32_set1(INT32_C(255))), ptlf_isa_v32_set1(INT32_C(127)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv63_d2_v32(ptlf_isa_v32_t w) {
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 6)), ptlf_isa_v32_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv63_d3_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 6)), ptlf_isa_v32_set1(INT32_C(1))), 6);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv63_d4_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t s = ptlf_isa_v32_uadd(ptlf_isa_v32_srli(w, 6), ptlf_isa_v32_srli(w, 12));
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, s), ptlf_isa_v32_set1(INT32_C(1))), 6);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv63_d6_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t s0 = ptlf_isa_v32_uadd(ptlf_isa_v32_srli(w, 6), ptlf_isa_v32_srli(w, 12));
  const ptlf_isa_v32_t s = ptlf_isa_v32_uadd(s0, ptlf_isa_v32_srli(s0, 12));
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, s), ptlf_isa_v32_set1(INT32_C(1))), 6);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mrem63_s_v32(ptlf_isa_v32_t w, ptlf_isa_v32_t q) {
  return ptlf_isa_v32_sub(ptlf_isa_v32_and(ptlf_isa_v32_uadd(w, q), ptlf_isa_v32_set1(INT32_C(63))), ptlf_isa_v32_set1(INT32_C(31)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv15_d2_v32(ptlf_isa_v32_t w) {
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 4)), ptlf_isa_v32_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv15_d3_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, ptlf_isa_v32_srli(w, 4)), ptlf_isa_v32_set1(INT32_C(1))), 4);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv15_d4_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t s = ptlf_isa_v32_uadd(ptlf_isa_v32_srli(w, 4), ptlf_isa_v32_srli(w, 8));
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, s), ptlf_isa_v32_set1(INT32_C(1))), 4);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv15_d6_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t s0 = ptlf_isa_v32_uadd(ptlf_isa_v32_srli(w, 4), ptlf_isa_v32_srli(w, 8));
  const ptlf_isa_v32_t s = ptlf_isa_v32_uadd(s0, ptlf_isa_v32_srli(s0, 8));
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, s), ptlf_isa_v32_set1(INT32_C(1))), 4);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mdiv15_d8_v32(ptlf_isa_v32_t w) {
  const ptlf_isa_v32_t s0 = ptlf_isa_v32_uadd(ptlf_isa_v32_srli(w, 4), ptlf_isa_v32_srli(w, 8));
  const ptlf_isa_v32_t s1 = ptlf_isa_v32_uadd(s0, ptlf_isa_v32_srli(s0, 8));
  const ptlf_isa_v32_t s = ptlf_isa_v32_uadd(s1, ptlf_isa_v32_srli(s1, 16));
  const ptlf_isa_v32_t q1 = ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, s), ptlf_isa_v32_set1(INT32_C(1))), 4);
  return ptlf_isa_v32_srli(ptlf_isa_v32_uadd(ptlf_isa_v32_uadd(w, q1), ptlf_isa_v32_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_mrem15_s_v32(ptlf_isa_v32_t w, ptlf_isa_v32_t q) {
  return ptlf_isa_v32_sub(ptlf_isa_v32_and(ptlf_isa_v32_uadd(w, q), ptlf_isa_v32_set1(INT32_C(15))), ptlf_isa_v32_set1(INT32_C(7)));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_code_r_v16(ptlf_isa_v16_t c) {
  return ptlf_isa_v16_and(c, ptlf_isa_v16_set1(ptlf_ext_p16_CMAX()));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv1023_d2(ptlf_isa_b8_t w) {
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 10)), ptlf_isa_b8_set1(INT32_C(1))), 10);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv1023_d3(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 10)), ptlf_isa_b8_set1(INT32_C(1))), 10);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 10);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mrem1023_s(ptlf_isa_b8_t w, ptlf_isa_b8_t q) {
  return ptlf_isa_b8_sub(ptlf_isa_b8_and(ptlf_isa_b8_uadd(w, q), ptlf_isa_b8_set1(INT32_C(1023))), ptlf_isa_b8_set1(INT32_C(511)));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv255_d2(ptlf_isa_b8_t w) {
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 8)), ptlf_isa_b8_set1(INT32_C(1))), 8);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv255_d3(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 8)), ptlf_isa_b8_set1(INT32_C(1))), 8);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 8);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv255_d4(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t s = ptlf_isa_b8_uadd(ptlf_isa_b8_srli(w, 8), ptlf_isa_b8_srli(w, 16));
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, s), ptlf_isa_b8_set1(INT32_C(1))), 8);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 8);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mrem255_s(ptlf_isa_b8_t w, ptlf_isa_b8_t q) {
  return ptlf_isa_b8_sub(ptlf_isa_b8_and(ptlf_isa_b8_uadd(w, q), ptlf_isa_b8_set1(INT32_C(255))), ptlf_isa_b8_set1(INT32_C(127)));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv63_d2(ptlf_isa_b8_t w) {
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 6)), ptlf_isa_b8_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv63_d3(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 6)), ptlf_isa_b8_set1(INT32_C(1))), 6);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv63_d4(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t s = ptlf_isa_b8_uadd(ptlf_isa_b8_srli(w, 6), ptlf_isa_b8_srli(w, 12));
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, s), ptlf_isa_b8_set1(INT32_C(1))), 6);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv63_d6(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t s0 = ptlf_isa_b8_uadd(ptlf_isa_b8_srli(w, 6), ptlf_isa_b8_srli(w, 12));
  const ptlf_isa_b8_t s = ptlf_isa_b8_uadd(s0, ptlf_isa_b8_srli(s0, 12));
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, s), ptlf_isa_b8_set1(INT32_C(1))), 6);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 6);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mrem63_s(ptlf_isa_b8_t w, ptlf_isa_b8_t q) {
  return ptlf_isa_b8_sub(ptlf_isa_b8_and(ptlf_isa_b8_uadd(w, q), ptlf_isa_b8_set1(INT32_C(63))), ptlf_isa_b8_set1(INT32_C(31)));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv15_d2(ptlf_isa_b8_t w) {
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 4)), ptlf_isa_b8_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv15_d3(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, ptlf_isa_b8_srli(w, 4)), ptlf_isa_b8_set1(INT32_C(1))), 4);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv15_d4(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t s = ptlf_isa_b8_uadd(ptlf_isa_b8_srli(w, 4), ptlf_isa_b8_srli(w, 8));
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, s), ptlf_isa_b8_set1(INT32_C(1))), 4);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv15_d6(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t s0 = ptlf_isa_b8_uadd(ptlf_isa_b8_srli(w, 4), ptlf_isa_b8_srli(w, 8));
  const ptlf_isa_b8_t s = ptlf_isa_b8_uadd(s0, ptlf_isa_b8_srli(s0, 8));
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, s), ptlf_isa_b8_set1(INT32_C(1))), 4);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mdiv15_d8(ptlf_isa_b8_t w) {
  const ptlf_isa_b8_t s0 = ptlf_isa_b8_uadd(ptlf_isa_b8_srli(w, 4), ptlf_isa_b8_srli(w, 8));
  const ptlf_isa_b8_t s1 = ptlf_isa_b8_uadd(s0, ptlf_isa_b8_srli(s0, 8));
  const ptlf_isa_b8_t s = ptlf_isa_b8_uadd(s1, ptlf_isa_b8_srli(s1, 16));
  const ptlf_isa_b8_t q1 = ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, s), ptlf_isa_b8_set1(INT32_C(1))), 4);
  return ptlf_isa_b8_srli(ptlf_isa_b8_uadd(ptlf_isa_b8_uadd(w, q1), ptlf_isa_b8_set1(INT32_C(1))), 4);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_b8_mrem15_s(ptlf_isa_b8_t w, ptlf_isa_b8_t q) {
  return ptlf_isa_b8_sub(ptlf_isa_b8_and(ptlf_isa_b8_uadd(w, q), ptlf_isa_b8_set1(INT32_C(15))), ptlf_isa_b8_set1(INT32_C(7)));
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_unpack_m9_i32_b32(ptlf_isa_b8_t u07, ptlf_isa_b8_t u_tail) {
  const ptlf_isa_b8_t q1 = ptlf_ext_isa_b8_mdiv1023_d3(u07);
  const ptlf_isa_b8_t g0 = ptlf_ext_isa_b8_mrem1023_s(u07, q1);
  const ptlf_isa_b8_t q2 = ptlf_ext_isa_b8_mdiv1023_d2(q1);
  const ptlf_isa_b8_t g1 = ptlf_ext_isa_b8_mrem1023_s(q1, q2);
  const ptlf_isa_b8_t g2 = ptlf_isa_b8_sub(q2, ptlf_isa_b8_set1(INT32_C(511)));
  const ptlf_isa_b8_t tq1 = ptlf_ext_isa_b8_mdiv1023_d3(u_tail);
  const ptlf_isa_b8_t td0 = ptlf_ext_isa_b8_mrem1023_s(u_tail, tq1);
  const ptlf_isa_b8_t tq2 = ptlf_ext_isa_b8_mdiv1023_d2(tq1);
  const ptlf_isa_b8_t td1 = ptlf_ext_isa_b8_mrem1023_s(tq1, tq2);
  const ptlf_isa_b8_t td2 = ptlf_isa_b8_sub(tq2, ptlf_isa_b8_set1(INT32_C(511)));
  const ptlf_isa_b8_t g3 = ptlf_isa_b8_m9_tail(td0, td1, td2);
  ptlf_isa_b32_i32_t _t0 = { g0, g1, g2, g3 };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_i16_t ptlf_ext_isa_unpack_m9_b32(ptlf_isa_b8_t u07, ptlf_isa_b8_t u_tail) {
  const ptlf_isa_b32_i32_t g = ptlf_ext_isa_unpack_m9_i32_b32(u07, u_tail);
  ptlf_isa_b32_i16_t _t0 = { ptlf_isa_b16_pack_s32(g.b32_i32_0, g.b32_i32_1), ptlf_isa_b16_pack_s32(g.b32_i32_2, g.b32_i32_3) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_t ptlf_ext_isa_unpack_m7_b32(ptlf_isa_b8_t u07) {
  const ptlf_isa_b8_t q1 = ptlf_ext_isa_b8_mdiv255_d4(u07);
  const ptlf_isa_b8_t g0 = ptlf_ext_isa_b8_mrem255_s(u07, q1);
  const ptlf_isa_b8_t q2 = ptlf_ext_isa_b8_mdiv255_d3(q1);
  const ptlf_isa_b8_t g1 = ptlf_ext_isa_b8_mrem255_s(q1, q2);
  const ptlf_isa_b8_t q3 = ptlf_ext_isa_b8_mdiv255_d2(q2);
  const ptlf_isa_b8_t g2 = ptlf_ext_isa_b8_mrem255_s(q2, q3);
  const ptlf_isa_b8_t g3 = ptlf_isa_b8_sub(q3, ptlf_isa_b8_set1(INT32_C(127)));
  return ptlf_isa_b32_pack_s16(ptlf_isa_b16_pack_s32(g0, g1), ptlf_isa_b16_pack_s32(g2, g3));
}

PTLF_FINLINE ptlf_isa_b32_t ptlf_ext_isa_unpack_m5_b32(ptlf_isa_b8_t u06) {
  const ptlf_isa_b8_t q1 = ptlf_ext_isa_b8_mdiv63_d6(u06);
  const ptlf_isa_b8_t d0 = ptlf_ext_isa_b8_mrem63_s(u06, q1);
  const ptlf_isa_b8_t q2 = ptlf_ext_isa_b8_mdiv63_d4(q1);
  const ptlf_isa_b8_t d1 = ptlf_ext_isa_b8_mrem63_s(q1, q2);
  const ptlf_isa_b8_t q3 = ptlf_ext_isa_b8_mdiv63_d3(q2);
  const ptlf_isa_b8_t d2 = ptlf_ext_isa_b8_mrem63_s(q2, q3);
  const ptlf_isa_b8_t q4 = ptlf_ext_isa_b8_mdiv63_d2(q3);
  const ptlf_isa_b8_t d3 = ptlf_ext_isa_b8_mrem63_s(q3, q4);
  const ptlf_isa_b8_t d4 = ptlf_isa_b8_sub(q4, ptlf_isa_b8_set1(INT32_C(31)));
  const ptlf_isa_b8_t g0 = ptlf_isa_b8_set7_from0(d0, d4);
  const ptlf_isa_b8_t g1 = ptlf_isa_b8_set7_from1(d1, d4);
  const ptlf_isa_b8_t g2 = ptlf_isa_b8_set7_from2(d2, d4);
  const ptlf_isa_b8_t g3 = ptlf_isa_b8_set7_from3(d3, d4);
  return ptlf_isa_b32_pack_s16(ptlf_isa_b16_pack_s32(g0, g1), ptlf_isa_b16_pack_s32(g2, g3));
}

PTLF_FINLINE ptlf_isa_b32_pair_t ptlf_ext_isa_unpack2_m3_b32(ptlf_isa_b8_t u_pair) {
  const ptlf_isa_b8_t q1 = ptlf_ext_isa_b8_mdiv15_d8(u_pair);
  const ptlf_isa_b8_t d0 = ptlf_ext_isa_b8_mrem15_s(u_pair, q1);
  const ptlf_isa_b8_t q2 = ptlf_ext_isa_b8_mdiv15_d8(q1);
  const ptlf_isa_b8_t d1 = ptlf_ext_isa_b8_mrem15_s(q1, q2);
  const ptlf_isa_b8_t q3 = ptlf_ext_isa_b8_mdiv15_d6(q2);
  const ptlf_isa_b8_t d2 = ptlf_ext_isa_b8_mrem15_s(q2, q3);
  const ptlf_isa_b8_t q4 = ptlf_ext_isa_b8_mdiv15_d6(q3);
  const ptlf_isa_b8_t d3 = ptlf_ext_isa_b8_mrem15_s(q3, q4);
  const ptlf_isa_b8_t q5 = ptlf_ext_isa_b8_mdiv15_d4(q4);
  const ptlf_isa_b8_t d4 = ptlf_ext_isa_b8_mrem15_s(q4, q5);
  const ptlf_isa_b8_t q6 = ptlf_ext_isa_b8_mdiv15_d3(q5);
  const ptlf_isa_b8_t d5 = ptlf_ext_isa_b8_mrem15_s(q5, q6);
  const ptlf_isa_b8_t q7 = ptlf_ext_isa_b8_mdiv15_d2(q6);
  const ptlf_isa_b8_t d6 = ptlf_ext_isa_b8_mrem15_s(q6, q7);
  const ptlf_isa_b8_t d7 = ptlf_isa_b8_sub(q7, ptlf_isa_b8_set1(INT32_C(7)));
  return ptlf_isa_b32_pack2_m3(d0, d1, d2, d3, d4, d5, d6, d7);
}

PTLF_FINLINE ptlf_isa_b32_t ptlf_ext_isa_unpack_m3_b32(ptlf_isa_b8_t u03) {
  return ptlf_ext_isa_unpack2_m3_b32(u03).b32_p0;
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_fwht32_b32(ptlf_isa_b32_i32_t x) {
  const ptlf_isa_b8_t r0 = x.b32_i32_0;
  const ptlf_isa_b8_t r1 = x.b32_i32_1;
  const ptlf_isa_b8_t r2 = x.b32_i32_2;
  const ptlf_isa_b8_t r3 = x.b32_i32_3;
  const ptlf_isa_b8_t t0 = ptlf_isa_b8_add(r0, r2);
  const ptlf_isa_b8_t t2 = ptlf_isa_b8_sub(r0, r2);
  const ptlf_isa_b8_t t1 = ptlf_isa_b8_add(r1, r3);
  const ptlf_isa_b8_t t3 = ptlf_isa_b8_sub(r1, r3);
  const ptlf_isa_b8_t u0 = ptlf_isa_b8_bfly1(ptlf_isa_b8_bfly2(ptlf_isa_b8_bfly4(ptlf_isa_b8_add(t0, t1))));
  const ptlf_isa_b8_t u1 = ptlf_isa_b8_bfly1(ptlf_isa_b8_bfly2(ptlf_isa_b8_bfly4(ptlf_isa_b8_sub(t0, t1))));
  const ptlf_isa_b8_t u2 = ptlf_isa_b8_bfly1(ptlf_isa_b8_bfly2(ptlf_isa_b8_bfly4(ptlf_isa_b8_add(t2, t3))));
  const ptlf_isa_b8_t u3 = ptlf_isa_b8_bfly1(ptlf_isa_b8_bfly2(ptlf_isa_b8_bfly4(ptlf_isa_b8_sub(t2, t3))));
  ptlf_isa_b32_i32_t _t0 = { u0, u1, u2, u3 };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_rot_fx_exact_b8(ptlf_isa_b8_t q_max_u, ptlf_isa_b8_t c) {
  const ptlf_isa_b8_t r = ptlf_isa_b8_and(c, ptlf_isa_b8_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_b8_t d = ptlf_isa_b8_sub(q_max_u, ptlf_isa_b8_srai(r, 8));
  const ptlf_isa_b8_t tr = ptlf_isa_b8_lut_trib(ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(16)), d));
  const ptlf_isa_b8_t mn = ptlf_isa_b8_lut_mant(r);
  const ptlf_isa_b8_t mag = ptlf_isa_b8_mullo(tr, mn);
  const ptlf_isa_b8_t ok1 = ptlf_isa_b8_cmpgt(r, ptlf_isa_b8_set1(INT32_C(0)));
  const ptlf_isa_b8_t ok2 = ptlf_isa_b8_cmpgt(d, ptlf_isa_b8_set1(INT32_C(-1)));
  const ptlf_isa_b8_t ok3 = ptlf_isa_b8_cmpgt(ptlf_isa_b8_set1(INT32_C(15)), d);
  const ptlf_isa_b8_t ok = ptlf_isa_b8_and(ok1, ptlf_isa_b8_and(ok2, ok3));
  const ptlf_isa_b8_t v = ptlf_isa_b8_select(ok, mag, ptlf_isa_b8_set1(INT32_C(0)));
  const ptlf_isa_b8_t neg = ptlf_isa_b8_and(c, ptlf_isa_b8_set1(ptlf_ext_p16_SIGN()));
  return ptlf_isa_b8_select(neg, ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(0)), v), v);
}

PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_ext_isa_horner_step_b8(ptlf_isa_b8_t a, ptlf_isa_b8_t m, ptlf_isa_b8_t two_m, ptlf_isa_b8_t m1, ptlf_isa_b8_t m2_1, ptlf_isa_b8_pair_t _pc) {
  const ptlf_isa_b8_t q = _pc.fst;
  const ptlf_isa_b8_t r = _pc.snd;
  const ptlf_isa_b8_t s = ptlf_isa_b8_add(ptlf_isa_b8_add(r, r), a);
  const ptlf_isa_b8_t q2 = ptlf_isa_b8_add(q, q);
  const ptlf_isa_b8_t ge2 = ptlf_isa_b8_cmpgt(s, m2_1);
  const ptlf_isa_b8_t ge1 = ptlf_isa_b8_cmpgt(s, m1);
  const ptlf_isa_b8_t q_p = ptlf_isa_b8_select(ge2, ptlf_isa_b8_add(q2, ptlf_isa_b8_set1(INT32_C(2))), ptlf_isa_b8_select(ge1, ptlf_isa_b8_add(q2, ptlf_isa_b8_set1(INT32_C(1))), q2));
  const ptlf_isa_b8_t r_p = ptlf_isa_b8_select(ge2, ptlf_isa_b8_sub(s, two_m), ptlf_isa_b8_select(ge1, ptlf_isa_b8_sub(s, m), s));
  ptlf_isa_b8_pair_t _t0 = { q_p, r_p };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_quant_exact_finish_b8(int32_t lvls, ptlf_isa_b8_t fx, ptlf_isa_b8_t abs_x, ptlf_isa_b8_t m, ptlf_isa_b8_t m1, ptlf_isa_b8_pair_t _pc) {
  const ptlf_isa_b8_t q = _pc.fst;
  const ptlf_isa_b8_t r = _pc.snd;
  const ptlf_isa_b8_t vlv = ptlf_isa_b8_set1(lvls);
  const ptlf_isa_b8_t q_rnd = ptlf_isa_b8_select(ptlf_isa_b8_cmpgt(ptlf_isa_b8_add(r, r), m1), ptlf_isa_b8_add(q, ptlf_isa_b8_set1(INT32_C(1))), q);
  const ptlf_isa_b8_t mag0 = ptlf_isa_b8_min(vlv, ptlf_isa_b8_select(ptlf_isa_b8_cmpgt(abs_x, m1), vlv, q_rnd));
  const ptlf_isa_b8_t mag = ptlf_isa_b8_select(ptlf_isa_b8_cmpgt(m, ptlf_isa_b8_set1(INT32_C(0))), mag0, ptlf_isa_b8_set1(INT32_C(0)));
  return ptlf_isa_b8_select(ptlf_isa_b8_cmpgt(ptlf_isa_b8_set1(INT32_C(0)), fx), ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(0)), mag), mag);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_quant_exact_b3_b8(ptlf_isa_b8_t fx, int32_t max_abs) {
  const ptlf_isa_b8_t m = ptlf_isa_b8_set1(max_abs);
  const ptlf_isa_b8_t two_m = ptlf_isa_b8_add(m, m);
  const ptlf_isa_b8_t m1 = ptlf_isa_b8_sub(m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t m2_1 = ptlf_isa_b8_sub(two_m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t abs_x = ptlf_isa_b8_abs(fx);
  const ptlf_isa_b8_t a = ptlf_isa_b8_max(ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_min(abs_x, m1));
  ptlf_isa_b8_pair_t _t0 = { ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_set1(INT32_C(0)) };
  const ptlf_isa_b8_pair_t qr0 = _t0;
  const ptlf_isa_b8_pair_t qr1 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr0);
  const ptlf_isa_b8_pair_t qr2 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr1);
  const ptlf_isa_b8_pair_t qr3 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr2);
  return ptlf_ext_isa_quant_exact_finish_b8(INT32_C(7), fx, abs_x, m, m1, qr3);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_quant_exact_b5_b8(ptlf_isa_b8_t fx, int32_t max_abs) {
  const ptlf_isa_b8_t m = ptlf_isa_b8_set1(max_abs);
  const ptlf_isa_b8_t two_m = ptlf_isa_b8_add(m, m);
  const ptlf_isa_b8_t m1 = ptlf_isa_b8_sub(m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t m2_1 = ptlf_isa_b8_sub(two_m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t abs_x = ptlf_isa_b8_abs(fx);
  const ptlf_isa_b8_t a = ptlf_isa_b8_max(ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_min(abs_x, m1));
  ptlf_isa_b8_pair_t _t0 = { ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_set1(INT32_C(0)) };
  const ptlf_isa_b8_pair_t qr0 = _t0;
  const ptlf_isa_b8_pair_t qr1 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr0);
  const ptlf_isa_b8_pair_t qr2 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr1);
  const ptlf_isa_b8_pair_t qr3 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr2);
  const ptlf_isa_b8_pair_t qr4 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr3);
  const ptlf_isa_b8_pair_t qr5 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr4);
  return ptlf_ext_isa_quant_exact_finish_b8(INT32_C(31), fx, abs_x, m, m1, qr5);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_quant_exact_b7_b8(ptlf_isa_b8_t fx, int32_t max_abs) {
  const ptlf_isa_b8_t m = ptlf_isa_b8_set1(max_abs);
  const ptlf_isa_b8_t two_m = ptlf_isa_b8_add(m, m);
  const ptlf_isa_b8_t m1 = ptlf_isa_b8_sub(m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t m2_1 = ptlf_isa_b8_sub(two_m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t abs_x = ptlf_isa_b8_abs(fx);
  const ptlf_isa_b8_t a = ptlf_isa_b8_max(ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_min(abs_x, m1));
  ptlf_isa_b8_pair_t _t0 = { ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_set1(INT32_C(0)) };
  const ptlf_isa_b8_pair_t qr0 = _t0;
  const ptlf_isa_b8_pair_t qr1 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr0);
  const ptlf_isa_b8_pair_t qr2 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr1);
  const ptlf_isa_b8_pair_t qr3 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr2);
  const ptlf_isa_b8_pair_t qr4 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr3);
  const ptlf_isa_b8_pair_t qr5 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr4);
  const ptlf_isa_b8_pair_t qr6 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr5);
  const ptlf_isa_b8_pair_t qr7 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr6);
  return ptlf_ext_isa_quant_exact_finish_b8(INT32_C(127), fx, abs_x, m, m1, qr7);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_quant_exact_b9_b8(ptlf_isa_b8_t fx, int32_t max_abs) {
  const ptlf_isa_b8_t m = ptlf_isa_b8_set1(max_abs);
  const ptlf_isa_b8_t two_m = ptlf_isa_b8_add(m, m);
  const ptlf_isa_b8_t m1 = ptlf_isa_b8_sub(m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t m2_1 = ptlf_isa_b8_sub(two_m, ptlf_isa_b8_set1(INT32_C(1)));
  const ptlf_isa_b8_t abs_x = ptlf_isa_b8_abs(fx);
  const ptlf_isa_b8_t a = ptlf_isa_b8_max(ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_min(abs_x, m1));
  ptlf_isa_b8_pair_t _t0 = { ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_set1(INT32_C(0)) };
  const ptlf_isa_b8_pair_t qr0 = _t0;
  const ptlf_isa_b8_pair_t qr1 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr0);
  const ptlf_isa_b8_pair_t qr2 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr1);
  const ptlf_isa_b8_pair_t qr3 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr2);
  const ptlf_isa_b8_pair_t qr4 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr3);
  const ptlf_isa_b8_pair_t qr5 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr4);
  const ptlf_isa_b8_pair_t qr6 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr5);
  const ptlf_isa_b8_pair_t qr7 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr6);
  const ptlf_isa_b8_pair_t qr8 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr7);
  const ptlf_isa_b8_pair_t qr9 = ptlf_ext_isa_horner_step_b8(a, m, two_m, m1, m2_1, qr8);
  return ptlf_ext_isa_quant_exact_finish_b8(INT32_C(511), fx, abs_x, m, m1, qr9);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_quant_signed_b8(int32_t lvls, int32_t rec0, ptlf_isa_b8_t x) {
  const ptlf_isa_b8_t vlv = ptlf_isa_b8_set1(lvls);
  const ptlf_isa_b8_t vrec = ptlf_isa_b8_set1(rec0);
  const ptlf_isa_b8_t mag = ptlf_isa_b8_min(vlv, ptlf_isa_b8_srai(ptlf_isa_b8_add(ptlf_isa_b8_mullo(ptlf_isa_b8_abs(x), vrec), ptlf_isa_b8_set1(INT32_C(131072))), 18));
  return ptlf_isa_b8_select(ptlf_isa_b8_cmpgt(ptlf_isa_b8_set1(INT32_C(0)), x), ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(0)), mag), mag);
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_quant32_signed_b32(ptlf_isa_b32_i32_t fx, int32_t lvls, int32_t rec0, int32_t sh) {
  ptlf_isa_b32_i32_t _t0 = { ptlf_ext_isa_quant_signed_b8(lvls, rec0, ptlf_isa_b8_sra_var(fx.b32_i32_0, sh)), ptlf_ext_isa_quant_signed_b8(lvls, rec0, ptlf_isa_b8_sra_var(fx.b32_i32_1, sh)), ptlf_ext_isa_quant_signed_b8(lvls, rec0, ptlf_isa_b8_sra_var(fx.b32_i32_2, sh)), ptlf_ext_isa_quant_signed_b8(lvls, rec0, ptlf_isa_b8_sra_var(fx.b32_i32_3, sh)) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_i16_t ptlf_ext_isa_pack_i32_to_i16_b32(ptlf_isa_b32_i32_t q) {
  ptlf_isa_b32_i16_t _t0 = { ptlf_isa_b16_pack_s32(q.b32_i32_0, q.b32_i32_1), ptlf_isa_b16_pack_s32(q.b32_i32_2, q.b32_i32_3) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_t ptlf_ext_isa_m9_to_i8_b32(ptlf_isa_b32_i16_t x) {
  return ptlf_isa_b32_pack_s16(ptlf_isa_b16_m9_to_i8(x.b32_i16_lo), ptlf_isa_b16_m9_to_i8(x.b32_i16_hi));
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_m9_add_scaled_b32(ptlf_isa_b32_i16_t ax, ptlf_isa_b32_i16_t bx, int32_t wa, int32_t wb) {
  const ptlf_isa_b8_t vwa = ptlf_isa_b8_set1(wa);
  const ptlf_isa_b8_t vwb = ptlf_isa_b8_set1(wb);
  ptlf_isa_b8_t _t0;
  {
    const ptlf_isa_b8_t a = ptlf_isa_b8_lo_s16(ax.b32_i16_lo);
    const ptlf_isa_b8_t b = ptlf_isa_b8_lo_s16(bx.b32_i16_lo);
    _t0 = ptlf_isa_b8_add(ptlf_isa_b8_mullo(a, vwa), ptlf_isa_b8_mullo(b, vwb));
  }
  ptlf_isa_b8_t _t1;
  {
    const ptlf_isa_b8_t a = ptlf_isa_b8_hi_s16(ax.b32_i16_lo);
    const ptlf_isa_b8_t b = ptlf_isa_b8_hi_s16(bx.b32_i16_lo);
    _t1 = ptlf_isa_b8_add(ptlf_isa_b8_mullo(a, vwa), ptlf_isa_b8_mullo(b, vwb));
  }
  ptlf_isa_b8_t _t2;
  {
    const ptlf_isa_b8_t a = ptlf_isa_b8_lo_s16(ax.b32_i16_hi);
    const ptlf_isa_b8_t b = ptlf_isa_b8_lo_s16(bx.b32_i16_hi);
    _t2 = ptlf_isa_b8_add(ptlf_isa_b8_mullo(a, vwa), ptlf_isa_b8_mullo(b, vwb));
  }
  ptlf_isa_b8_t _t3;
  {
    const ptlf_isa_b8_t a = ptlf_isa_b8_hi_s16(ax.b32_i16_hi);
    const ptlf_isa_b8_t b = ptlf_isa_b8_hi_s16(bx.b32_i16_hi);
    _t3 = ptlf_isa_b8_add(ptlf_isa_b8_mullo(a, vwa), ptlf_isa_b8_mullo(b, vwb));
  }
  ptlf_isa_b32_i32_t _t4 = { _t0, _t1, _t2, _t3 };
  return _t4;
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_scale_i16_b32(ptlf_isa_b32_i16_t x, int32_t wb) {
  const ptlf_isa_b8_t vwb = ptlf_isa_b8_set1(wb);
  ptlf_isa_b32_i32_t _t0 = { ptlf_isa_b8_mullo(ptlf_isa_b8_lo_s16(x.b32_i16_lo), vwb), ptlf_isa_b8_mullo(ptlf_isa_b8_hi_s16(x.b32_i16_lo), vwb), ptlf_isa_b8_mullo(ptlf_isa_b8_lo_s16(x.b32_i16_hi), vwb), ptlf_isa_b8_mullo(ptlf_isa_b8_hi_s16(x.b32_i16_hi), vwb) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_add_i32_b32(ptlf_isa_b32_i32_t a, ptlf_isa_b32_i32_t b) {
  ptlf_isa_b32_i32_t _t0 = { ptlf_isa_b8_add(a.b32_i32_0, b.b32_i32_0), ptlf_isa_b8_add(a.b32_i32_1, b.b32_i32_1), ptlf_isa_b8_add(a.b32_i32_2, b.b32_i32_2), ptlf_isa_b8_add(a.b32_i32_3, b.b32_i32_3) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_sub_i32_b32(ptlf_isa_b32_i32_t a, ptlf_isa_b32_i32_t b) {
  ptlf_isa_b32_i32_t _t0 = { ptlf_isa_b8_sub(a.b32_i32_0, b.b32_i32_0), ptlf_isa_b8_sub(a.b32_i32_1, b.b32_i32_1), ptlf_isa_b8_sub(a.b32_i32_2, b.b32_i32_2), ptlf_isa_b8_sub(a.b32_i32_3, b.b32_i32_3) };
  return _t0;
}

PTLF_FINLINE int32_t ptlf_ext_isa_max_abs_b32(ptlf_isa_b32_i32_t x) {
  return ptlf_isa_b8_hmax(ptlf_isa_b8_max(ptlf_isa_b8_max(ptlf_isa_b8_abs(x.b32_i32_0), ptlf_isa_b8_abs(x.b32_i32_1)), ptlf_isa_b8_max(ptlf_isa_b8_abs(x.b32_i32_2), ptlf_isa_b8_abs(x.b32_i32_3))));
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_wsum_v_m9_mac_b32(ptlf_isa_b32_i32_t acc, ptlf_isa_b8_t u07, ptlf_isa_b8_t u_tail, int32_t pr) {
  const ptlf_isa_b32_i32_t v = ptlf_ext_isa_unpack_m9_i32_b32(u07, u_tail);
  const ptlf_isa_b8_t vpr = ptlf_isa_b8_set1(pr);
  ptlf_isa_b32_i32_t _t0 = { ptlf_isa_b8_add(acc.b32_i32_0, ptlf_isa_b8_mullo(v.b32_i32_0, vpr)), ptlf_isa_b8_add(acc.b32_i32_1, ptlf_isa_b8_mullo(v.b32_i32_1, vpr)), ptlf_isa_b8_add(acc.b32_i32_2, ptlf_isa_b8_mullo(v.b32_i32_2, vpr)), ptlf_isa_b8_add(acc.b32_i32_3, ptlf_isa_b8_mullo(v.b32_i32_3, vpr)) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_sra_add_b32(ptlf_isa_b32_i32_t tot, ptlf_isa_b32_i32_t acc, int32_t sh) {
  ptlf_isa_b32_i32_t _t0 = { ptlf_isa_b8_add(tot.b32_i32_0, ptlf_isa_b8_sra_var(acc.b32_i32_0, sh)), ptlf_isa_b8_add(tot.b32_i32_1, ptlf_isa_b8_sra_var(acc.b32_i32_1, sh)), ptlf_isa_b8_add(tot.b32_i32_2, ptlf_isa_b8_sra_var(acc.b32_i32_2, sh)), ptlf_isa_b8_add(tot.b32_i32_3, ptlf_isa_b8_sra_var(acc.b32_i32_3, sh)) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_mac_i8_b8(ptlf_isa_b8_t _eta0, ptlf_isa_b32_t _eta1, ptlf_isa_b32_t _eta2, int32_t _eta3) {
  return ptlf_isa_b8_mac_i8(_eta0, _eta1, _eta2, _eta3);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_mac_m9_b8(ptlf_isa_b8_t _eta0, ptlf_isa_b32_i16_t _eta1, ptlf_isa_b32_i16_t _eta2, int32_t _eta3) {
  return ptlf_isa_b8_mac_m9(_eta0, _eta1, _eta2, _eta3);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_chunk_acc_b8(ptlf_isa_b8_t tot, ptlf_isa_b8_t c, int32_t sh) {
  return ptlf_isa_b8_add(tot, ptlf_isa_b8_sra_var(c, sh));
}

PTLF_FINLINE int32_t ptlf_ext_isa_hsum8_shr3_b8(ptlf_isa_b8_t tot) {
  return ptlf_isa_b8_hsum(ptlf_isa_b8_srai(tot, 3));
}

PTLF_FINLINE int32_t ptlf_ext_isa_dot32_i16_i8_b32(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
  return ptlf_isa_b8_hsum(ptlf_isa_b8_dot_i16_i8(x, w));
}

PTLF_FINLINE int32_t ptlf_ext_isa_dot32_i16_b32(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
  return ptlf_isa_b8_hsum(ptlf_isa_b8_dot_i16(x, w));
}

#endif /* PTLF_EXTRACTED_SIMD_H */
