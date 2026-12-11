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

#include <stddef.h>
#include <stdint.h>
#if !defined(__STDC_HOSTED__) || (__STDC_HOSTED__ == 1)
#include <string.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#define ptlf_isa_memset __builtin_memset
#define ptlf_isa_memcpy __builtin_memcpy
#else
#define ptlf_isa_memset memset
#define ptlf_isa_memcpy memcpy
#endif
#include "ptlf_extracted.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2)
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
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_tbl(ptlf_isa_v16_t diff, const int32_t * tbl) {
  ptlf_isa_v16_t cl = _mm512_min_epu16(diff, _mm512_set1_epi16(2825));
  __m512i idx_lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(cl));
  __m512i idx_hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(cl, 1));
  __m256i v_lo = _mm512_cvtepi32_epi16(_mm512_i32gather_epi32(idx_lo, tbl, 4));
  __m256i v_hi = _mm512_cvtepi32_epi16(_mm512_i32gather_epi32(idx_hi, tbl, 4));
  return _mm512_inserti64x4(_mm512_castsi256_si512(v_lo), v_hi, 1);
}
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1p(ptlf_isa_v16_t diff) { return ptlf_isa_v16_lut_tbl(diff, ptlf_ext_tbl_p16_log1p_lut_vals); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1m(ptlf_isa_v16_t diff) { return ptlf_isa_v16_lut_tbl(diff, ptlf_ext_tbl_p16_log1m_lut_vals); }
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
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_maskz_set1_epi32(_mm512_cmpeq_epi32_mask(a, b), -1); }
PTLF_FINLINE ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_maskz_set1_epi32(_mm512_cmpgt_epi32_mask(a, b), -1); }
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
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_tbl(ptlf_isa_v16_t diff, const int32_t * tbl) {
  ptlf_isa_v16_t cl = _mm256_min_epu16(diff, _mm256_set1_epi16(2825));
  __m256i idx_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(cl));
  __m256i idx_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(cl, 1));
  __m256i v_lo = _mm256_i32gather_epi32(tbl, idx_lo, 4);
  __m256i v_hi = _mm256_i32gather_epi32(tbl, idx_hi, 4);
  return _mm256_permute4x64_epi64(_mm256_packus_epi32(v_lo, v_hi), 216);
}
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1p(ptlf_isa_v16_t diff) { return ptlf_isa_v16_lut_tbl(diff, ptlf_ext_tbl_p16_log1p_lut_vals); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1m(ptlf_isa_v16_t diff) { return ptlf_isa_v16_lut_tbl(diff, ptlf_ext_tbl_p16_log1m_lut_vals); }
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
#if defined(__aarch64__)
  return vcombine_u16(vshrn_n_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b)), 16),
                      vshrn_n_u32(vmull_high_u16(a, b), 16));
#else
  return vcombine_u16(vshrn_n_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b)), 16),
                      vshrn_n_u32(vmull_u16(vget_high_u16(a), vget_high_u16(b)), 16));
#endif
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
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_tbl(ptlf_isa_v16_t diff, const int32_t * tbl) {
  uint16_t idx[8], out[8];
  vst1q_u16(idx, vminq_u16(diff, vdupq_n_u16(2825)));
  for (int i = 0; i < 8; ++i) out[i] = (uint16_t)tbl[idx[i]];
  return vld1q_u16(out);
}
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1p(ptlf_isa_v16_t diff) { return ptlf_isa_v16_lut_tbl(diff, ptlf_ext_tbl_p16_log1p_lut_vals); }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1m(ptlf_isa_v16_t diff) { return ptlf_isa_v16_lut_tbl(diff, ptlf_ext_tbl_p16_log1m_lut_vals); }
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
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1p(ptlf_isa_v16_t diff) { return (uint16_t)ptlf_ext_tbl_p16_log1p_lut_vals[diff < 2825u ? diff : 2825u]; }
PTLF_FINLINE ptlf_isa_v16_t ptlf_isa_v16_lut_log1m(ptlf_isa_v16_t diff) { return (uint16_t)ptlf_ext_tbl_p16_log1m_lut_vals[diff < 2825u ? diff : 2825u]; }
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

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_add_v16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  const ptlf_isa_v16_t cmax = ptlf_isa_v16_set1(ptlf_ext_p16_CMAX());
  const ptlf_isa_v16_t sign = ptlf_isa_v16_set1(ptlf_ext_p16_SIGN());
  const ptlf_isa_v16_t zero = ptlf_isa_v16_set1(INT32_C(0));
  const ptlf_isa_v16_t ra = ptlf_isa_v16_and(a, cmax);
  const ptlf_isa_v16_t rb = ptlf_isa_v16_and(b, cmax);
  const ptlf_isa_v16_t rmax = ptlf_isa_v16_max_u16(ra, rb);
  const ptlf_isa_v16_t rmin = ptlf_isa_v16_min_u16(ra, rb);
  const ptlf_isa_v16_t diff = ptlf_isa_v16_sub(rmax, rmin);
  const ptlf_isa_v16_t sa = ptlf_isa_v16_and(a, sign);
  const ptlf_isa_v16_t sb = ptlf_isa_v16_and(b, sign);
  const ptlf_isa_v16_t same_mask = ptlf_isa_v16_cmpeq(sa, sb);
  const ptlf_isa_v16_t a_ge_b = ptlf_isa_v16_cmpeq(rmax, ra);
  const ptlf_isa_v16_t smax = ptlf_isa_v16_or(ptlf_isa_v16_and(a_ge_b, sa), ptlf_isa_v16_andnot(a_ge_b, sb));
  const ptlf_isa_v16_t dr_p = ptlf_isa_v16_lut_log1p(diff);
  const ptlf_isa_v16_t dr_m = ptlf_isa_v16_lut_log1m(diff);
  const ptlf_isa_v16_t r_add = ptlf_isa_v16_min_u16(cmax, ptlf_isa_v16_adds_u16(rmax, dr_p));
  const ptlf_isa_v16_t r_sub = ptlf_isa_v16_subs_u16(rmax, dr_m);
  const ptlf_isa_v16_t r_out = ptlf_isa_v16_or(ptlf_isa_v16_and(same_mask, r_add), ptlf_isa_v16_andnot(same_mask, r_sub));
  const ptlf_isa_v16_t r_zero = ptlf_isa_v16_cmpeq(r_out, zero);
  const ptlf_isa_v16_t comb = ptlf_isa_v16_andnot(r_zero, ptlf_isa_v16_or(smax, r_out));
  const ptlf_isa_v16_t za = ptlf_isa_v16_cmpeq(ra, zero);
  const ptlf_isa_v16_t zb = ptlf_isa_v16_cmpeq(rb, zero);
  const ptlf_isa_v16_t b_clean = ptlf_isa_v16_andnot(zb, b);
  const ptlf_isa_v16_t res_nz_a = ptlf_isa_v16_or(ptlf_isa_v16_and(zb, a), ptlf_isa_v16_andnot(zb, comb));
  return ptlf_isa_v16_or(ptlf_isa_v16_and(za, b_clean), ptlf_isa_v16_andnot(za, res_nz_a));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_sub_v16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  return ptlf_ext_isa_p16_add_v16(a, ptlf_ext_isa_p16_neg_v16(b));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_ptlf_rung_step_v16(ptlf_isa_v16_t w, ptlf_isa_v16_t g, ptlf_isa_v16_t dr) {
  const ptlf_isa_v16_t cmax = ptlf_isa_v16_set1(ptlf_ext_p16_CMAX());
  const ptlf_isa_v16_t sign = ptlf_isa_v16_set1(ptlf_ext_p16_SIGN());
  const ptlf_isa_v16_t zero = ptlf_isa_v16_set1(INT32_C(0));
  const ptlf_isa_v16_t rinit = ptlf_isa_v16_set1(INT32_C(14336));
  const ptlf_isa_v16_t rw = ptlf_isa_v16_and(w, cmax);
  const ptlf_isa_v16_t rg = ptlf_isa_v16_and(g, cmax);
  const ptlf_isa_v16_t sw = ptlf_isa_v16_and(w, sign);
  const ptlf_isa_v16_t sg = ptlf_isa_v16_and(g, sign);
  const ptlf_isa_v16_t zg = ptlf_isa_v16_cmpeq(rg, zero);
  const ptlf_isa_v16_t zdr = ptlf_isa_v16_cmpeq(dr, zero);
  const ptlf_isa_v16_t noop = ptlf_isa_v16_or(zg, zdr);
  const ptlf_isa_v16_t zw = ptlf_isa_v16_cmpeq(rw, zero);
  const ptlf_isa_v16_t same_mask = ptlf_isa_v16_cmpeq(sw, sg);
  const ptlf_isa_v16_t r_dec = ptlf_isa_v16_subs_u16(rw, dr);
  const ptlf_isa_v16_t r_inc = ptlf_isa_v16_min_u16(cmax, ptlf_isa_v16_adds_u16(rw, dr));
  const ptlf_isa_v16_t r_nz = ptlf_isa_v16_or(ptlf_isa_v16_and(same_mask, r_dec), ptlf_isa_v16_andnot(same_mask, r_inc));
  const ptlf_isa_v16_t r_nz_zero = ptlf_isa_v16_cmpeq(r_nz, zero);
  const ptlf_isa_v16_t res_nz = ptlf_isa_v16_andnot(r_nz_zero, ptlf_isa_v16_or(sw, r_nz));
  const ptlf_isa_v16_t res_zw = ptlf_isa_v16_or(ptlf_isa_v16_xor(sg, sign), rinit);
  const ptlf_isa_v16_t upd = ptlf_isa_v16_or(ptlf_isa_v16_and(zw, res_zw), ptlf_isa_v16_andnot(zw, res_nz));
  return ptlf_isa_v16_or(ptlf_isa_v16_and(noop, w), ptlf_isa_v16_andnot(noop, upd));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_p16_sig_from_exp_v16(ptlf_isa_v16_t c, ptlf_isa_v16_t e_neg) {
  const ptlf_isa_v16_t cmax = ptlf_isa_v16_set1(ptlf_ext_p16_CMAX());
  const ptlf_isa_v16_t sign = ptlf_isa_v16_set1(ptlf_ext_p16_SIGN());
  const ptlf_isa_v16_t bias = ptlf_isa_v16_set1(ptlf_ext_p16_BIAS());
  const ptlf_isa_v16_t one = ptlf_isa_v16_set1(INT32_C(1));
  const ptlf_isa_v16_t zero = ptlf_isa_v16_set1(INT32_C(0));
  const ptlf_isa_v16_t half_code = ptlf_isa_v16_set1(INT32_C(16093));
  const ptlf_isa_v16_t r = ptlf_isa_v16_and(c, cmax);
  const ptlf_isa_v16_t re = ptlf_isa_v16_and(e_neg, cmax);
  const ptlf_isa_v16_t rc_zero = ptlf_isa_v16_cmpeq(r, zero);
  const ptlf_isa_v16_t c_neg = ptlf_isa_v16_cmpeq(ptlf_isa_v16_and(c, sign), sign);
  const ptlf_isa_v16_t d_pos = ptlf_isa_v16_subs_u16(bias, re);
  const ptlf_isa_v16_t d_neg = ptlf_isa_v16_subs_u16(re, bias);
  const ptlf_isa_v16_t diff = ptlf_isa_v16_or(ptlf_isa_v16_and(c_neg, d_neg), ptlf_isa_v16_andnot(c_neg, d_pos));
  const ptlf_isa_v16_t lp = ptlf_isa_v16_lut_log1p(diff);
  const ptlf_isa_v16_t r_pos = ptlf_isa_v16_max_u16(one, ptlf_isa_v16_subs_u16(bias, lp));
  const ptlf_isa_v16_t r_neg = ptlf_isa_v16_max_u16(one, ptlf_isa_v16_subs_u16(ptlf_isa_v16_subs_u16(sign, re), lp));
  const ptlf_isa_v16_t r_nz = ptlf_isa_v16_or(ptlf_isa_v16_and(c_neg, r_neg), ptlf_isa_v16_andnot(c_neg, r_pos));
  return ptlf_isa_v16_or(ptlf_isa_v16_and(rc_zero, half_code), ptlf_isa_v16_andnot(rc_zero, r_nz));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_p16_exp_v32(ptlf_isa_v32_t c) {
  const ptlf_isa_v32_t r = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(INT32_C(32767)));
  const ptlf_isa_v32_t neg = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(INT32_C(32768)));
  const ptlf_isa_v32_t et = ptlf_isa_v32_sub(r, ptlf_isa_v32_set1(INT32_C(16176)));
  const ptlf_isa_v32_t qt = ptlf_isa_v32_srai(et, 8);
  const ptlf_isa_v32_t kt = ptlf_isa_v32_and(et, ptlf_isa_v32_set1(INT32_C(255)));
  const ptlf_isa_v32_t t1 = ptlf_isa_v32_add(ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(ptlf_isa_v32_set1(INT32_C(842)), kt), ptlf_isa_v32_set1(INT32_C(128))), 8), ptlf_isa_v32_set1(INT32_C(2892)));
  const ptlf_isa_v32_t t2 = ptlf_isa_v32_add(ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(t1, kt), ptlf_isa_v32_set1(INT32_C(128))), 8), ptlf_isa_v32_set1(INT32_C(10020)));
  const ptlf_isa_v32_t s0 = ptlf_isa_v32_add(ptlf_isa_v32_set1(INT32_C(16386)), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(t2, kt), ptlf_isa_v32_set1(INT32_C(128))), 8));
  const ptlf_isa_v32_t u1 = ptlf_isa_v32_select(ptlf_isa_v32_and(qt, ptlf_isa_v32_set1(INT32_C(1))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(s0, ptlf_isa_v32_set1(INT32_C(15067))), ptlf_isa_v32_set1(INT32_C(4096))), 13), s0);
  const ptlf_isa_v32_t u2 = ptlf_isa_v32_select(ptlf_isa_v32_and(qt, ptlf_isa_v32_set1(INT32_C(2))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(u1, ptlf_isa_v32_set1(INT32_C(13857))), ptlf_isa_v32_set1(INT32_C(2048))), 12), u1);
  const ptlf_isa_v32_t u4 = ptlf_isa_v32_select(ptlf_isa_v32_and(qt, ptlf_isa_v32_set1(INT32_C(4))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(ptlf_isa_v32_srai(u2, 2), ptlf_isa_v32_set1(INT32_C(11719))), ptlf_isa_v32_set1(INT32_C(128))), 8), u2);
  const ptlf_isa_v32_t d = ptlf_isa_v32_sub(ptlf_isa_v32_set1(INT32_C(0)), qt);
  const ptlf_isa_v32_t d1 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, ptlf_isa_v32_set1(INT32_C(1))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(s0, ptlf_isa_v32_set1(INT32_C(8908))), ptlf_isa_v32_set1(INT32_C(8192))), 14), s0);
  const ptlf_isa_v32_t d2 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, ptlf_isa_v32_set1(INT32_C(2))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(d1, ptlf_isa_v32_set1(INT32_C(4843))), ptlf_isa_v32_set1(INT32_C(8192))), 14), d1);
  const ptlf_isa_v32_t d4 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, ptlf_isa_v32_set1(INT32_C(4))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(d2, ptlf_isa_v32_set1(INT32_C(1432))), ptlf_isa_v32_set1(INT32_C(8192))), 14), d2);
  const ptlf_isa_v32_t d8 = ptlf_isa_v32_select(ptlf_isa_v32_and(d, ptlf_isa_v32_set1(INT32_C(8))), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(d4, ptlf_isa_v32_set1(INT32_C(125))), ptlf_isa_v32_set1(INT32_C(8192))), 14), d4);
  const ptlf_isa_v32_t s_fin = ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(ptlf_isa_v32_set1(INT32_C(0)), qt), d8, u4);
  const ptlf_isa_v32_t de = ptlf_isa_v32_srai(ptlf_isa_v32_add(s_fin, ptlf_isa_v32_set1(INT32_C(32))), 6);
  const ptlf_isa_v32_t rp_raw = ptlf_isa_v32_select(neg, ptlf_isa_v32_sub(ptlf_isa_v32_set1(INT32_C(16384)), de), ptlf_isa_v32_add(ptlf_isa_v32_set1(INT32_C(16384)), de));
  const ptlf_isa_v32_t rp = ptlf_isa_v32_min(ptlf_isa_v32_set1(INT32_C(32767)), ptlf_isa_v32_max(ptlf_isa_v32_set1(INT32_C(1)), rp_raw));
  const ptlf_isa_v32_t sat_v = ptlf_isa_v32_select(neg, ptlf_isa_v32_set1(INT32_C(1)), ptlf_isa_v32_set1(INT32_C(32767)));
  const ptlf_isa_v32_t rp1 = ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(et, ptlf_isa_v32_set1(INT32_C(1747))), sat_v, rp);
  const ptlf_isa_v32_t rp2 = ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(ptlf_isa_v32_set1(INT32_C(-2621)), et), ptlf_isa_v32_set1(INT32_C(16384)), rp1);
  return ptlf_isa_v32_select(ptlf_isa_v32_cmpeq(r, ptlf_isa_v32_set1(INT32_C(0))), ptlf_isa_v32_set1(INT32_C(16384)), rp2);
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

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_amx_epilogue_v32(ptlf_isa_v32_t acc, ptlf_isa_v32_t dot_u8, ptlf_isa_v32_t wsum128, ptlf_isa_v32_t sc) {
  return ptlf_isa_v32_add(acc, ptlf_isa_v32_srai(ptlf_isa_v32_mullo(ptlf_isa_v32_sub(dot_u8, wsum128), sc), 3));
}

PTLF_FINLINE ptlf_isa_v16_t ptlf_ext_isa_neon_trib_bidx_v16(ptlf_isa_v16_t u) {
  return ptlf_isa_v16_add(ptlf_isa_v16_or(ptlf_isa_v16_slli(u, 1), ptlf_isa_v16_slli(u, 9)), ptlf_isa_v16_set1(INT32_C(256)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_swar2_pack8_v32(ptlf_isa_v32_t a0, ptlf_isa_v32_t a1) {
  return ptlf_isa_v32_or(a0, ptlf_isa_v32_slli(a1, 8));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_swar2_dot8_v32(ptlf_isa_v32_t w_rev, ptlf_isa_v32_t x_pack) {
  return ptlf_isa_v32_and(ptlf_isa_v32_srli(ptlf_isa_v32_mullo(w_rev, x_pack), 8), ptlf_isa_v32_set1(INT32_C(255)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_swar2_signed_dot8_m2_m3_v32(ptlf_isa_v32_t w0, ptlf_isa_v32_t w1, ptlf_isa_v32_t x0, ptlf_isa_v32_t x1) {
  const ptlf_isa_v32_t mw = ptlf_isa_v32_set1(INT32_C(3));
  const ptlf_isa_v32_t mx = ptlf_isa_v32_set1(INT32_C(7));
  const ptlf_isa_v32_t u0 = ptlf_isa_v32_add(w0, mw);
  const ptlf_isa_v32_t u1 = ptlf_isa_v32_add(w1, mw);
  const ptlf_isa_v32_t v0 = ptlf_isa_v32_add(x0, mx);
  const ptlf_isa_v32_t v1 = ptlf_isa_v32_add(x1, mx);
  const ptlf_isa_v32_t wp = ptlf_ext_isa_swar2_pack8_v32(u1, u0);
  const ptlf_isa_v32_t xp = ptlf_ext_isa_swar2_pack8_v32(v0, v1);
  const ptlf_isa_v32_t raw = ptlf_ext_isa_swar2_dot8_v32(wp, xp);
  const ptlf_isa_v32_t cu = ptlf_isa_v32_mullo(mx, ptlf_isa_v32_add(u0, u1));
  const ptlf_isa_v32_t cv = ptlf_isa_v32_mullo(mw, ptlf_isa_v32_add(v0, v1));
  return ptlf_isa_v32_add(ptlf_isa_v32_sub(ptlf_isa_v32_sub(raw, cu), cv), ptlf_isa_v32_set1(INT32_C(42)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_swar_byte_pack4_v32(ptlf_isa_v32_t ua, ptlf_isa_v32_t ub) {
  return ptlf_isa_v32_or(ua, ptlf_isa_v32_slli(ub, 4));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_swar_byte_lo4_v32(ptlf_isa_v32_t acc) {
  return ptlf_isa_v32_and(acc, ptlf_isa_v32_set1(INT32_C(15)));
}

PTLF_FINLINE ptlf_isa_v32_t ptlf_ext_isa_swar_byte_hi4_v32(ptlf_isa_v32_t acc) {
  return ptlf_isa_v32_srli(acc, 4);
}

/* =====================================================================
 * Runtime ISA Capability Probes & 32-Element Block-SIMD Leaf Primitives
 * ===================================================================== */
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>

PTLF_FINLINE int ptlf_isa_x86_caps(void) {
#if !defined(__AVX2__) && !defined(__AMX_INT8__)
  return 0;
#else
  static int g_caps = -1;
  int caps = __atomic_load_n(&g_caps, __ATOMIC_ACQUIRE);
  if (caps >= 0) return caps;
  caps = 0;
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) && ((ecx & 0x18000000u) == 0x18000000u)) {
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ ("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    ((void)xcr0_hi);
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf >= 7 && (xcr0_lo & 0x6u) == 0x6u) {
      unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
      __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
      if (eax7 >= 1) {
        unsigned int eax71 = 0, ebx71 = 0, ecx71 = 0, edx71 = 0;
        __cpuid_count(7, 1, eax71, ebx71, ecx71, edx71);
        if ((ebx7 & (1u << 5)) && (eax71 & (1u << 4))) caps |= 1;
      }
      if ((xcr0_lo & 0xe6u) == 0xe6u &&
          (ebx7 & (1u << 16)) && (ebx7 & (1u << 30)) && (ebx7 & (1u << 31)) && (ecx7 & (1u << 11))) {
        caps |= 2;
#if defined(__linux__)
        if ((xcr0_lo & 0x60000u) == 0x60000u && (edx7 & (1u << 24)) && (edx7 & (1u << 25))) {
          long sys_ret = -1;
          __asm__ volatile ("syscall" : "=a"(sys_ret) : "a"(158), "D"(0x1023), "S"(18) : "rcx", "r11", "memory");
          if (sys_ret == 0) caps |= 4;
        }
#endif
      }
    }
  }
  __atomic_store_n(&g_caps, caps, __ATOMIC_RELEASE);
  return caps;
#endif
}
#else
PTLF_FINLINE int ptlf_isa_x86_caps(void) { return 0; }
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__linux__) && defined(__STDC_HOSTED__) && (__STDC_HOSTED__ == 1) && defined(__has_include)
#if __has_include(<sys/auxv.h>)
#include <sys/auxv.h>
#define PTLF_HAS_ARM64_AUXV 1
#endif
#endif

PTLF_FINLINE int ptlf_isa_arm64_caps(void) {
  static int g_caps = -1;
  int caps = __atomic_load_n(&g_caps, __ATOMIC_ACQUIRE);
  if (caps >= 0) return caps;
  caps = 0;
#if defined(__ARM_FEATURE_DOTPROD)
  caps |= 1;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
  caps |= 2;
#endif
#if defined(PTLF_HAS_ARM64_AUXV)
  {
    unsigned long hw1 = getauxval(16);
    unsigned long hw2 = getauxval(26);
    if (hw1 & (1UL << 20)) caps |= 1;
    if (hw2 & (1UL << 13)) caps |= 2;
  }
#endif
  __atomic_store_n(&g_caps, caps, __ATOMIC_RELEASE);
  return caps;
}
#else
PTLF_FINLINE int ptlf_isa_arm64_caps(void) { return 0; }
#endif

PTLF_FINLINE int ptlf_isa_has_i8mm_compile(void) {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__aarch64__)
  return 1;
#else
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_has_i8mm(void) {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__aarch64__)
  return 1;
#elif defined(__aarch64__) && defined(__ARM_NEON)
  return (ptlf_isa_arm64_caps() & 2) != 0;
#else
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_has_sdot(void) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
  return 1;
#elif defined(__aarch64__) && defined(__ARM_NEON)
  return (ptlf_isa_arm64_caps() & 1) != 0;
#else
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_has_vnni(void) {
#if defined(__AVX2__) && ((defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__))
  return 1;
#elif defined(__AVX2__) && defined(__x86_64__)
  return (ptlf_isa_x86_caps() & 3) != 0;
#else
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_amx_available(void) {
  return (ptlf_isa_x86_caps() & 4) != 0;
}

/* Active ISA ID matching Coq ISA_* constants:
 * 0=Scalar, 1=AVX2, 2=AVX512, 3=VNNI, 4=AMX, 5=NEON, 6=i8mm */
PTLF_FINLINE int32_t ptlf_isa_active_id(void) {
  if (ptlf_isa_amx_available()) return 4;
  if (ptlf_isa_has_vnni()) return 3;
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2)
  return 2;
#elif defined(__AVX2__)
  return 1;
#elif defined(__aarch64__) && defined(__ARM_NEON)
  return ptlf_isa_has_i8mm() ? 6 : 5;
#elif defined(__ARM_NEON)
  return 5;
#else
  return 0;
#endif
}

PTLF_FINLINE int32_t ptlf_isa_dot8_bytes(const int8_t * a, const int8_t * b) {
  int32_t s = 0;
  for (int k = 0; k < 8; ++k) s += (int32_t)a[k] * (int32_t)b[k];
  return s;
}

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
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_mulhrs4_b8(const int16_t * wrel4, int16_t xrel) {
  __m128i s = _mm_cvtepi16_epi32(_mm_mulhrs_epi16(_mm_loadl_epi64((const __m128i *)wrel4), _mm_set1_epi16(xrel)));
  return _mm256_zextsi128_si256(s);
}
PTLF_FINLINE void ptlf_isa_b8_store2x4_i32(int32_t out0[4], int32_t out1[4], ptlf_isa_b8_t v) {
  _mm_storeu_si128((__m128i *)out0, _mm256_castsi256_si128(v));
  _mm_storeu_si128((__m128i *)out1, _mm256_extracti128_si256(v, 1));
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
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  __m256i q = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(vx), _mm256_sign_epi8(w, vx));
  return _mm256_add_epi32(acc, _mm256_mullo_epi32(q, _mm256_set1_epi32(sc)));
#elif defined(__AVXVNNI__)
  __m256i q = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(vx), _mm256_sign_epi8(w, vx));
  return _mm256_add_epi32(acc, _mm256_mullo_epi32(q, _mm256_set1_epi32(sc)));
#else
  __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(vx), _mm256_sign_epi8(w, vx));
  return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16((short)sc)));
#endif
}
PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_isa_b8_mac2x2_i8(
    ptlf_isa_b32_i32_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1,
    ptlf_isa_b32_t wa, ptlf_isa_b32_t wb, int32_t sc0a, int32_t sc0b, int32_t sc1a, int32_t sc1b) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2) && defined(__AVX512VNNI__)
  __m512i w_ab = _mm512_inserti64x4(_mm512_castsi256_si512(wa), wb, 1);
  __m512i v128 = _mm512_set1_epi8((char)0x80);
  __m512i nwb  = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_dpbusd_epi32(_mm512_setzero_si512(), v128, w_ab));
  __m512i u0   = _mm512_xor_si512(_mm512_broadcast_i64x4(vx0), v128);
  __m512i u1   = _mm512_xor_si512(_mm512_broadcast_i64x4(vx1), v128);
  __m512i q0   = _mm512_dpbusd_epi32(nwb, u0, w_ab);
  __m512i q1   = _mm512_dpbusd_epi32(nwb, u1, w_ab);
  __m512i vsc0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0a)), _mm256_set1_epi32(sc0b), 1);
  __m512i vsc1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc1a)), _mm256_set1_epi32(sc1b), 1);
  __m512i a0   = _mm512_add_epi32(_mm512_inserti64x4(_mm512_castsi256_si512(acc.b32_i32_0), acc.b32_i32_1, 1), _mm512_mullo_epi32(q0, vsc0));
  __m512i a1   = _mm512_add_epi32(_mm512_inserti64x4(_mm512_castsi256_si512(acc.b32_i32_2), acc.b32_i32_3, 1), _mm512_mullo_epi32(q1, vsc1));
  ptlf_isa_b32_i32_t r = { _mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1), _mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1) };
  return r;
#elif defined(__AVXVNNI__)
  __m256i u0 = _mm256_abs_epi8(vx0), u1 = _mm256_abs_epi8(vx1), z = _mm256_setzero_si256();
  ptlf_isa_b32_i32_t r = {
    _mm256_add_epi32(acc.b32_i32_0, _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(z, u0, _mm256_sign_epi8(wa, vx0)), _mm256_set1_epi32(sc0a))),
    _mm256_add_epi32(acc.b32_i32_1, _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(z, u0, _mm256_sign_epi8(wb, vx0)), _mm256_set1_epi32(sc0b))),
    _mm256_add_epi32(acc.b32_i32_2, _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(z, u1, _mm256_sign_epi8(wa, vx1)), _mm256_set1_epi32(sc1a))),
    _mm256_add_epi32(acc.b32_i32_3, _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(z, u1, _mm256_sign_epi8(wb, vx1)), _mm256_set1_epi32(sc1b)))
  };
  return r;
#else
  __m256i u0 = _mm256_abs_epi8(vx0), u1 = _mm256_abs_epi8(vx1);
  ptlf_isa_b32_i32_t r = {
    _mm256_add_epi32(acc.b32_i32_0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(wa, vx0)), _mm256_set1_epi16((short)sc0a))),
    _mm256_add_epi32(acc.b32_i32_1, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(wb, vx0)), _mm256_set1_epi16((short)sc0b))),
    _mm256_add_epi32(acc.b32_i32_2, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(wa, vx1)), _mm256_set1_epi16((short)sc1a))),
    _mm256_add_epi32(acc.b32_i32_3, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(wb, vx1)), _mm256_set1_epi16((short)sc1b)))
  };
  return r;
#endif
}
PTLF_FINLINE int32_t ptlf_avx2_dot32_i8(ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
  __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vx), _mm256_sign_epi8(w, vx)), _mm256_set1_epi16(1));
  return ptlf_isa_b8_hsum(q);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac4x2_dot32(
    ptlf_isa_b8_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1,
    ptlf_isa_b32_t w0, ptlf_isa_b32_t w1, ptlf_isa_b32_t w2, ptlf_isa_b32_t w3,
    ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  __m128i d0 = _mm_setr_epi32(ptlf_avx2_dot32_i8(vx0, w0), ptlf_avx2_dot32_i8(vx0, w1), ptlf_avx2_dot32_i8(vx0, w2), ptlf_avx2_dot32_i8(vx0, w3));
  __m128i d1 = _mm_setr_epi32(ptlf_avx2_dot32_i8(vx1, w0), ptlf_avx2_dot32_i8(vx1, w1), ptlf_avx2_dot32_i8(vx1, w2), ptlf_avx2_dot32_i8(vx1, w3));
  __m256i d  = _mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1);
  __m256i sc = _mm256_inserti128_si256(sc0, _mm256_castsi256_si128(sc1), 1);
  return _mm256_add_epi32(acc, _mm256_srai_epi32(_mm256_mullo_epi32(d, sc), 3));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return _mm256_dpwssd_epi32(_mm256_madd_epi16(x.b32_i16_lo, w.b32_i16_lo), x.b32_i16_hi, w.b32_i16_hi);
#elif defined(__AVXVNNI__)
  return _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(x.b32_i16_lo, w.b32_i16_lo), x.b32_i16_hi, w.b32_i16_hi);
#else
  return _mm256_add_epi32(_mm256_madd_epi16(x.b32_i16_lo, w.b32_i16_lo), _mm256_madd_epi16(x.b32_i16_hi, w.b32_i16_hi));
#endif
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  __m256i q = _mm256_srai_epi32(ptlf_isa_b8_dot_i16(x, w), 1);
  return _mm256_add_epi32(acc, _mm256_mullo_epi32(q, _mm256_set1_epi32(sc)));
}
/* Guarded SWAR2 4-pair dot (8 elements -> 4 int32 pair dots) via vpmuludq (ptlf_swar_guard.v) */
PTLF_FINLINE __m128i ptlf_isa_swar2_pair4_m7_avx2(__m128i x8, __m128i w8) {
  __m256i m   = _mm256_set1_epi32(127);
  __m256i u32 = _mm256_add_epi32(_mm256_cvtepi16_epi32(w8), m);
  __m256i v32 = _mm256_add_epi32(_mm256_cvtepi16_epi32(x8), m);
  __m256i uo  = _mm256_srli_epi64(u32, 32);
  __m256i vo  = _mm256_srli_epi64(v32, 32);
  __m256i wp  = _mm256_or_si256(uo, _mm256_slli_epi32(u32, 17));
  __m256i xp  = _mm256_or_si256(v32, _mm256_slli_epi32(vo, 17));
  __m256i raw = _mm256_and_si256(_mm256_srli_epi64(_mm256_mul_epu32(wp, xp), 17), _mm256_set1_epi32(131071));
  __m256i suv = _mm256_add_epi32(_mm256_add_epi32(u32, uo), _mm256_add_epi32(v32, vo));
  __m256i dot = _mm256_add_epi32(_mm256_sub_epi32(raw, _mm256_mullo_epi32(m, suv)), _mm256_set1_epi32(32258));
  __m128i lo  = _mm_shuffle_epi32(_mm256_castsi256_si128(dot), 0x08);
  __m128i hi  = _mm_shuffle_epi32(_mm256_extracti128_si256(dot, 1), 0x08);
  return _mm_unpacklo_epi64(lo, hi);
}
PTLF_FINLINE __m128i ptlf_isa_swar2_pair4_m9_avx2(__m128i x8, __m128i w8) {
  __m256i m   = _mm256_set1_epi32(511);
  __m256i u32 = _mm256_add_epi32(_mm256_cvtepi16_epi32(w8), m);
  __m256i v32 = _mm256_add_epi32(_mm256_cvtepi16_epi32(x8), m);
  __m256i uo  = _mm256_srli_epi64(u32, 32);
  __m256i vo  = _mm256_srli_epi64(v32, 32);
  __m256i wp  = _mm256_or_si256(uo, _mm256_slli_epi32(u32, 21));
  __m256i xp  = _mm256_or_si256(v32, _mm256_slli_epi32(vo, 21));
  __m256i raw = _mm256_and_si256(_mm256_srli_epi64(_mm256_mul_epu32(wp, xp), 21), _mm256_set1_epi32(2097151));
  __m256i suv = _mm256_add_epi32(_mm256_add_epi32(u32, uo), _mm256_add_epi32(v32, vo));
  __m256i dot = _mm256_add_epi32(_mm256_sub_epi32(raw, _mm256_mullo_epi32(m, suv)), _mm256_set1_epi32(522242));
  __m128i lo  = _mm_shuffle_epi32(_mm256_castsi256_si128(dot), 0x08);
  __m128i hi  = _mm_shuffle_epi32(_mm256_extracti128_si256(dot, 1), 0x08);
  return _mm_unpacklo_epi64(lo, hi);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_swar2_mac_m7(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  __m256i xl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vx));
  __m256i xh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vx, 1));
  __m256i wl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
  __m256i wh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
  __m128i p0 = ptlf_isa_swar2_pair4_m7_avx2(_mm256_castsi256_si128(xl), _mm256_castsi256_si128(wl));
  __m128i p1 = ptlf_isa_swar2_pair4_m7_avx2(_mm256_extracti128_si256(xl, 1), _mm256_extracti128_si256(wl, 1));
  __m128i p2 = ptlf_isa_swar2_pair4_m7_avx2(_mm256_castsi256_si128(xh), _mm256_castsi256_si128(wh));
  __m128i p3 = ptlf_isa_swar2_pair4_m7_avx2(_mm256_extracti128_si256(xh, 1), _mm256_extracti128_si256(wh, 1));
  __m128i qlo = _mm_hadd_epi32(p0, p1);
  __m128i qhi = _mm_hadd_epi32(p2, p3);
  __m256i q   = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
  return _mm256_add_epi32(acc, _mm256_mullo_epi32(q, _mm256_set1_epi32(sc)));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_swar2_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  __m128i pl0 = ptlf_isa_swar2_pair4_m9_avx2(_mm256_castsi256_si128(x.b32_i16_lo), _mm256_castsi256_si128(w.b32_i16_lo));
  __m128i ph0 = ptlf_isa_swar2_pair4_m9_avx2(_mm256_castsi256_si128(x.b32_i16_hi), _mm256_castsi256_si128(w.b32_i16_hi));
  __m128i pl1 = ptlf_isa_swar2_pair4_m9_avx2(_mm256_extracti128_si256(x.b32_i16_lo, 1), _mm256_extracti128_si256(w.b32_i16_lo, 1));
  __m128i ph1 = ptlf_isa_swar2_pair4_m9_avx2(_mm256_extracti128_si256(x.b32_i16_hi, 1), _mm256_extracti128_si256(w.b32_i16_hi, 1));
  __m256i q   = _mm256_srai_epi32(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_add_epi32(pl0, ph0)), _mm_add_epi32(pl1, ph1), 1), 1);
  return _mm256_add_epi32(acc, _mm256_mullo_epi32(q, _mm256_set1_epi32(sc)));
}
PTLF_FINLINE ptlf_isa_b32_i16_t ptlf_isa_b32_i16_from_i8(const int8_t * p) {
  ptlf_isa_b32_i16_t r = {
    _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p + 0))),
    _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p + 16)))
  };
  return r;
}
/* Signed 2-row guarded SWAR MAC via vpmaddwd (m2 g=11, m3 g=12) and vpmulld (m5 g=14) */
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m2(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int32_t sca, int32_t scb) {
  __m256i pl   = _mm256_madd_epi16(x.b32_i16_lo, w_ab.b32_i16_lo);
  __m256i ph   = _mm256_madd_epi16(x.b32_i16_hi, w_ab.b32_i16_hi);
  __m256i bias = _mm256_set1_epi32(1024);
  __m256i bl   = _mm256_srai_epi32(_mm256_add_epi32(pl, bias), 11);
  __m256i al   = _mm256_sub_epi32(pl, _mm256_slli_epi32(bl, 11));
  __m256i bh   = _mm256_srai_epi32(_mm256_add_epi32(ph, bias), 11);
  __m256i ah   = _mm256_sub_epi32(ph, _mm256_slli_epi32(bh, 11));
  ptlf_isa_b8_pair_t r = {
    _mm256_add_epi32(acc.fst, _mm256_mullo_epi32(_mm256_add_epi32(al, ah), _mm256_set1_epi32(sca))),
    _mm256_add_epi32(acc.snd, _mm256_mullo_epi32(_mm256_add_epi32(bl, bh), _mm256_set1_epi32(scb)))
  };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m3(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int32_t sca, int32_t scb) {
  __m256i pl   = _mm256_madd_epi16(x.b32_i16_lo, w_ab.b32_i16_lo);
  __m256i ph   = _mm256_madd_epi16(x.b32_i16_hi, w_ab.b32_i16_hi);
  __m256i bias = _mm256_set1_epi32(2048);
  __m256i bl   = _mm256_srai_epi32(_mm256_add_epi32(pl, bias), 12);
  __m256i al   = _mm256_sub_epi32(pl, _mm256_slli_epi32(bl, 12));
  __m256i bh   = _mm256_srai_epi32(_mm256_add_epi32(ph, bias), 12);
  __m256i ah   = _mm256_sub_epi32(ph, _mm256_slli_epi32(bh, 12));
  ptlf_isa_b8_pair_t r = {
    _mm256_add_epi32(acc.fst, _mm256_mullo_epi32(_mm256_add_epi32(al, ah), _mm256_set1_epi32(sca))),
    _mm256_add_epi32(acc.snd, _mm256_mullo_epi32(_mm256_add_epi32(bl, bh), _mm256_set1_epi32(scb)))
  };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m5(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i32_t w_ab, int32_t sca, int32_t scb) {
  __m256i p0 = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(x.b32_i16_lo)), w_ab.b32_i32_0);
  __m256i p1 = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(x.b32_i16_lo, 1)), w_ab.b32_i32_1);
  __m256i p2 = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(x.b32_i16_hi)), w_ab.b32_i32_2);
  __m256i p3 = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(x.b32_i16_hi, 1)), w_ab.b32_i32_3);
  __m256i pl = _mm256_permute4x64_epi64(_mm256_hadd_epi32(p0, p1), 0xD8);
  __m256i ph = _mm256_permute4x64_epi64(_mm256_hadd_epi32(p2, p3), 0xD8);
  __m256i bias = _mm256_set1_epi32(8192);
  __m256i bl   = _mm256_srai_epi32(_mm256_add_epi32(pl, bias), 14);
  __m256i al   = _mm256_sub_epi32(pl, _mm256_slli_epi32(bl, 14));
  __m256i bh   = _mm256_srai_epi32(_mm256_add_epi32(ph, bias), 14);
  __m256i ah   = _mm256_sub_epi32(ph, _mm256_slli_epi32(bh, 14));
  ptlf_isa_b8_pair_t r = {
    _mm256_add_epi32(acc.fst, _mm256_mullo_epi32(_mm256_add_epi32(al, ah), _mm256_set1_epi32(sca))),
    _mm256_add_epi32(acc.snd, _mm256_mullo_epi32(_mm256_add_epi32(bl, bh), _mm256_set1_epi32(scb)))
  };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16_i8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
  __m256i wl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
  __m256i wh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return _mm256_dpwssd_epi32(_mm256_madd_epi16(x.b32_i16_lo, wl), x.b32_i16_hi, wh);
#elif defined(__AVXVNNI__)
  return _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(x.b32_i16_lo, wl), x.b32_i16_hi, wh);
#else
  return _mm256_add_epi32(_mm256_madd_epi16(x.b32_i16_lo, wl), _mm256_madd_epi16(x.b32_i16_hi, wh));
#endif
}
PTLF_FINLINE void ptlf_isa_mulhrs16_b8x2(ptlf_isa_b8_t * lo, ptlf_isa_b8_t * hi, const int16_t * wrel16, int16_t xrel) {
  __m256i s = _mm256_mulhrs_epi16(_mm256_loadu_si256((const __m256i *)wrel16), _mm256_set1_epi16(xrel));
  *lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s));
  *hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s, 1));
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_set1_i8(int32_t v) { return _mm256_set1_epi8((char)(uint8_t)v); }
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_u8_bias128(ptlf_isa_b32_t x) { return _mm256_xor_si256(x, _mm256_set1_epi8((char)0x80)); }
PTLF_FINLINE int32_t ptlf_isa_b32_sad_u8(ptlf_isa_b32_t u) {
  __m256i sad = _mm256_sad_epu8(u, _mm256_setzero_si256());
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
  return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 8)));
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__AVXVNNI__) && !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
static __attribute__((unused, target("avx512vl,avx512vnni")))
ptlf_isa_b8_t ptlf_isa_b8_dpbusd_avx512_hw(ptlf_isa_b8_t acc, ptlf_isa_b32_t u, ptlf_isa_b32_t w) { return _mm256_dpbusd_epi32(acc, u, w); }
static __attribute__((unused, target("avx2,avxvnni")))
ptlf_isa_b8_t ptlf_isa_b8_dpbusd_avx_hw(ptlf_isa_b8_t acc, ptlf_isa_b32_t u, ptlf_isa_b32_t w) { return _mm256_dpbusd_avx_epi32(acc, u, w); }
static __attribute__((unused, target("avx512vl,avx512vnni")))
ptlf_isa_b8_t ptlf_isa_b8_dpwssd_avx512_hw(ptlf_isa_b8_t acc, ptlf_isa_b16_t x, ptlf_isa_b16_t w) { return _mm256_dpwssd_epi32(acc, x, w); }
static __attribute__((unused, target("avx2,avxvnni")))
ptlf_isa_b8_t ptlf_isa_b8_dpwssd_avx_hw(ptlf_isa_b8_t acc, ptlf_isa_b16_t x, ptlf_isa_b16_t w) { return _mm256_dpwssd_avx_epi32(acc, x, w); }
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__))
static __attribute__((unused, target("avx512f,avx512bw,avx512vl,avx512vnni")))
ptlf_isa_b8_pair_t ptlf_isa_b8_dpbusd_pair_avx512_hw(ptlf_isa_b8_t acc0, ptlf_isa_b8_t acc1, ptlf_isa_b32_t u, ptlf_isa_b32_t wa, ptlf_isa_b32_t wb) {
  __m512i a512 = _mm512_inserti64x4(_mm512_castsi256_si512(acc0), acc1, 1);
  __m512i w512 = _mm512_inserti64x4(_mm512_castsi256_si512(wa), wb, 1);
  __m512i u512 = _mm512_broadcast_i64x4(u);
  __m512i r512 = _mm512_dpbusd_epi32(a512, u512, w512);
  ptlf_isa_b8_pair_t r = { _mm512_castsi512_si256(r512), _mm512_extracti64x4_epi64(r512, 1) };
  return r;
}
#endif
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dpbusd(ptlf_isa_b8_t acc, ptlf_isa_b32_t u, ptlf_isa_b32_t w) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return _mm256_dpbusd_epi32(acc, u, w);
#elif defined(__AVXVNNI__)
  return _mm256_dpbusd_avx_epi32(acc, u, w);
#else
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  int caps = ptlf_isa_x86_caps();
  if (caps & 2) return ptlf_isa_b8_dpbusd_avx512_hw(acc, u, w);
  if (caps & 1) return ptlf_isa_b8_dpbusd_avx_hw(acc, u, w);
#endif
  __m256i ulo = _mm256_and_si256(u, _mm256_set1_epi8(0x7f));
  __m256i uhi = _mm256_and_si256(_mm256_srli_epi16(u, 7), _mm256_set1_epi8(1));
  __m256i dlo = _mm256_madd_epi16(_mm256_maddubs_epi16(ulo, w), _mm256_set1_epi16(1));
  __m256i dhi = _mm256_madd_epi16(_mm256_maddubs_epi16(uhi, w), _mm256_set1_epi16(128));
  return _mm256_add_epi32(acc, _mm256_add_epi32(dlo, dhi));
#endif
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_dpbusd_pair(ptlf_isa_b8_t acc0, ptlf_isa_b8_t acc1, ptlf_isa_b32_t u, ptlf_isa_b32_t wa, ptlf_isa_b32_t wb) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2) && defined(__AVX512VNNI__)
  __m512i a512 = _mm512_inserti64x4(_mm512_castsi256_si512(acc0), acc1, 1);
  __m512i w512 = _mm512_inserti64x4(_mm512_castsi256_si512(wa), wb, 1);
  __m512i u512 = _mm512_broadcast_i64x4(u);
  __m512i r512 = _mm512_dpbusd_epi32(a512, u512, w512);
  ptlf_isa_b8_pair_t r = { _mm512_castsi512_si256(r512), _mm512_extracti64x4_epi64(r512, 1) };
  return r;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (ptlf_isa_x86_caps() & 2) return ptlf_isa_b8_dpbusd_pair_avx512_hw(acc0, acc1, u, wa, wb);
  ptlf_isa_b8_pair_t r = { ptlf_isa_b8_dpbusd(acc0, u, wa), ptlf_isa_b8_dpbusd(acc1, u, wb) };
  return r;
#else
  ptlf_isa_b8_pair_t r = { ptlf_isa_b8_dpbusd(acc0, u, wa), ptlf_isa_b8_dpbusd(acc1, u, wb) };
  return r;
#endif
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dpwssd(ptlf_isa_b8_t acc, ptlf_isa_b16_t x, ptlf_isa_b16_t w) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  return _mm256_dpwssd_epi32(acc, x, w);
#elif defined(__AVXVNNI__)
  return _mm256_dpwssd_avx_epi32(acc, x, w);
#else
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  int caps = ptlf_isa_x86_caps();
  if (caps & 2) return ptlf_isa_b8_dpwssd_avx512_hw(acc, x, w);
  if (caps & 1) return ptlf_isa_b8_dpwssd_avx_hw(acc, x, w);
#endif
  return _mm256_add_epi32(acc, _mm256_madd_epi16(x, w));
#endif
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_zip_lo_i8(ptlf_isa_b32_t a, ptlf_isa_b32_t b) {
  return _mm256_permute2x128_si256(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b), 0x20);
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_zip_hi_i8(ptlf_isa_b32_t a, ptlf_isa_b32_t b) {
  return _mm256_permute2x128_si256(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b), 0x31);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_smmla2(ptlf_isa_b8_t acc, ptlf_isa_b32_t xp, ptlf_isa_b32_t wap, ptlf_isa_b32_t wbp) {
  int8_t xb[32], wab[32], wbb[32];
  int32_t out[8];
  ptlf_isa_b32_storeu_i8(xb, xp); ptlf_isa_b32_storeu_i8(wab, wap); ptlf_isa_b32_storeu_i8(wbb, wbp);
  ptlf_isa_b8_storeu_i32(out, acc);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      out[2 * i + j]     += ptlf_isa_dot8_bytes(xb + 8 * i, wab + 8 * j) + ptlf_isa_dot8_bytes(xb + 16 + 8 * i, wab + 16 + 8 * j);
      out[4 + 2 * i + j] += ptlf_isa_dot8_bytes(xb + 8 * i, wbb + 8 * j) + ptlf_isa_dot8_bytes(xb + 16 + 8 * i, wbb + 16 + 8 * j);
    }
  }
  return ptlf_isa_b8_loadu_i32(out);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_zip64_2x2(ptlf_isa_b8_t m) { return _mm256_permute4x64_epi64(m, 0xD8); }
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_combine_lo4(ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  return _mm256_inserti128_si256(sc0, _mm256_castsi256_si128(sc1), 1);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sdot_i8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
  return ptlf_isa_b8_mac_i8(acc, vx, w, 1);
}
PTLF_FINLINE int32_t ptlf_isa_b32_oracle_dot_i8(int32_t sign, int32_t keep, ptlf_isa_b32_t a) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2)
  __m512i a16  = _mm512_cvtepi8_epi16(a);
  __m512i neg  = _mm512_sub_epi16(_mm512_setzero_si512(), a16);
  __m512i sgn  = _mm512_mask_mov_epi16(a16, (__mmask32)(uint32_t)sign, neg);
  __m512i kept = _mm512_maskz_mov_epi16((__mmask32)(uint32_t)keep, sgn);
  __m512i d16  = _mm512_madd_epi16(kept, _mm512_set1_epi16(1));
  __m256i d8   = _mm256_add_epi32(_mm512_castsi512_si256(d16), _mm512_extracti64x4_epi64(d16, 1));
  return ptlf_isa_b8_hsum(d8);
#else
  const __m256i shuf = _mm256_setr_epi8(
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i bitm = _mm256_setr_epi8(
    1, 2, 4, 8, 16, 32, 64, (char)0x80, 1, 2, 4, 8, 16, 32, 64, (char)0x80,
    1, 2, 4, 8, 16, 32, 64, (char)0x80, 1, 2, 4, 8, 16, 32, 64, (char)0x80);
  __m256i kb = _mm256_shuffle_epi8(_mm256_set1_epi32(keep), shuf);
  __m256i km = _mm256_cmpeq_epi8(_mm256_and_si256(kb, bitm), bitm);
  __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(sign), shuf);
  __m256i sm = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bitm), bitm);
  __m256i w  = _mm256_and_si256(km, _mm256_or_si256(sm, _mm256_set1_epi8(1)));
  __m256i s  = _mm256_sign_epi8(a, w);
  __m256i p  = _mm256_maddubs_epi16(_mm256_set1_epi8(1), s);
  __m256i d8 = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
  return ptlf_isa_b8_hsum(d8);
#endif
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
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_mulhrs4_b8(const int16_t * wrel4, int16_t xrel) {
  ptlf_isa_b8_t r = { vmovl_s16(vqrdmulh_s16(vld1_s16(wrel4), vdup_n_s16(xrel))), vdupq_n_s32(0) };
  return r;
}
PTLF_FINLINE void ptlf_isa_b8_store2x4_i32(int32_t out0[4], int32_t out1[4], ptlf_isa_b8_t v) {
  vst1q_s32(out0, v.lo);
  vst1q_s32(out1, v.hi);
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
#if defined(__aarch64__) && !defined(__AARCH64EB__)
  static const uint16_t tbl16[24] = {
    0, 0, 1, 1, 2, 4, 7, 13, 24, 44, 81, 149, 274, 504, 927, 1705, 3136, 0, 0, 0, 0, 0, 0, 0
  };
  ptlf_isa_b8_t c = ptlf_isa_b8_min(ptlf_isa_b8_max(idx, ptlf_isa_b8_set1(0)), ptlf_isa_b8_set1(16));
  uint16x8_t u16  = vcombine_u16(vqmovun_s32(c.lo), vqmovun_s32(c.hi));
  uint8x16_t bidx = vreinterpretq_u8_u16(ptlf_ext_isa_neon_trib_bidx_v16(u16));
  uint8x16x3_t qt = {{ vld1q_u8((const uint8_t *)(tbl16 + 0)),
                       vld1q_u8((const uint8_t *)(tbl16 + 8)),
                       vld1q_u8((const uint8_t *)(tbl16 + 16)) }};
  uint16x8_t res16 = vreinterpretq_u16_u8(vqtbl3q_u8(qt, bidx));
  ptlf_isa_b8_t r = { vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(res16))),
                      vreinterpretq_s32_u32(vmovl_high_u16(res16)) };
  return r;
#else
  const int32_t * tbl = ptlf_ext_trib_seq_vals();
  int32_t tmp[8], out[8];
  ptlf_isa_b8_storeu_i32(tmp, ptlf_isa_b8_min(ptlf_isa_b8_max(idx, ptlf_isa_b8_set1(0)), ptlf_isa_b8_set1(16)));
  for (int i = 0; i < 8; ++i) out[i] = tbl[tmp[i]];
  return ptlf_isa_b8_loadu_i32(out);
#endif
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
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_lo_s16(ptlf_isa_b16_t v) {
#if defined(__aarch64__)
  ptlf_isa_b8_t r = { vmovl_s16(vget_low_s16(v.lo)), vmovl_high_s16(v.lo) };
#else
  ptlf_isa_b8_t r = { vmovl_s16(vget_low_s16(v.lo)), vmovl_s16(vget_high_s16(v.lo)) };
#endif
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_hi_s16(ptlf_isa_b16_t v) {
#if defined(__aarch64__)
  ptlf_isa_b8_t r = { vmovl_s16(vget_low_s16(v.hi)), vmovl_high_s16(v.hi) };
#else
  ptlf_isa_b8_t r = { vmovl_s16(vget_low_s16(v.hi)), vmovl_s16(vget_high_s16(v.hi)) };
#endif
  return r;
}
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
#elif defined(__aarch64__)
  int16x8_t p0 = vmull_s8(vget_low_s8(vx.lo), vget_low_s8(w.lo));
  int16x8_t p1 = vmull_high_s8(vx.lo, w.lo);
  int16x8_t p2 = vmull_s8(vget_low_s8(vx.hi), vget_low_s8(w.hi));
  int16x8_t p3 = vmull_high_s8(vx.hi, w.hi);
  int32x4_t d0 = vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
  int32x4_t d1 = vpaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
#else
  int16x8_t p0 = vmull_s8(vget_low_s8(vx.lo),  vget_low_s8(w.lo));
  int16x8_t p1 = vmull_s8(vget_high_s8(vx.lo), vget_high_s8(w.lo));
  int16x8_t p2 = vmull_s8(vget_low_s8(vx.hi),  vget_low_s8(w.hi));
  int16x8_t p3 = vmull_s8(vget_high_s8(vx.hi), vget_high_s8(w.hi));
  int32x4_t d0 = vcombine_s32(vpadd_s32(vget_low_s32(vpaddlq_s16(p0)), vget_high_s32(vpaddlq_s16(p0))),
                              vpadd_s32(vget_low_s32(vpaddlq_s16(p1)), vget_high_s32(vpaddlq_s16(p1))));
  int32x4_t d1 = vcombine_s32(vpadd_s32(vget_low_s32(vpaddlq_s16(p2)), vget_high_s32(vpaddlq_s16(p2))),
                              vpadd_s32(vget_low_s32(vpaddlq_s16(p3)), vget_high_s32(vpaddlq_s16(p3))));
#endif
  ptlf_isa_b8_t r = { vmlaq_n_s32(acc.lo, d0, sc), vmlaq_n_s32(acc.hi, d1, sc) };
  return r;
}
PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_isa_b8_mac2x2_i8(
    ptlf_isa_b32_i32_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1,
    ptlf_isa_b32_t wa, ptlf_isa_b32_t wb, int32_t sc0a, int32_t sc0b, int32_t sc1a, int32_t sc1b) {
  ptlf_isa_b32_i32_t r = {
    ptlf_isa_b8_mac_i8(acc.b32_i32_0, vx0, wa, sc0a),
    ptlf_isa_b8_mac_i8(acc.b32_i32_1, vx0, wb, sc0b),
    ptlf_isa_b8_mac_i8(acc.b32_i32_2, vx1, wa, sc1a),
    ptlf_isa_b8_mac_i8(acc.b32_i32_3, vx1, wb, sc1b)
  };
  return r;
}
PTLF_FINLINE int32_t ptlf_neon_dot32_i8(ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__)
  return vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vx.lo, w.lo), vx.hi, w.hi));
#else
  ptlf_isa_b8_t z = ptlf_isa_b8_set1(0);
  return ptlf_isa_b8_hsum(ptlf_isa_b8_mac_i8(z, vx, w, 1));
#endif
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac4x2_dot32(
    ptlf_isa_b8_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1,
    ptlf_isa_b32_t w0, ptlf_isa_b32_t w1, ptlf_isa_b32_t w2, ptlf_isa_b32_t w3,
    ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  int32_t d0[4] = { ptlf_neon_dot32_i8(vx0, w0), ptlf_neon_dot32_i8(vx0, w1), ptlf_neon_dot32_i8(vx0, w2), ptlf_neon_dot32_i8(vx0, w3) };
  int32_t d1[4] = { ptlf_neon_dot32_i8(vx1, w0), ptlf_neon_dot32_i8(vx1, w1), ptlf_neon_dot32_i8(vx1, w2), ptlf_neon_dot32_i8(vx1, w3) };
  ptlf_isa_b8_t r = {
    vaddq_s32(acc.lo, vshrq_n_s32(vmulq_s32(vld1q_s32(d0), sc0.lo), 3)),
    vaddq_s32(acc.hi, vshrq_n_s32(vmulq_s32(vld1q_s32(d1), sc1.lo), 3))
  };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
#if defined(__aarch64__)
  int32x4_t p0 = vmlal_s16(vmull_s16(vget_low_s16(x.b32_i16_lo.lo), vget_low_s16(w.b32_i16_lo.lo)), vget_low_s16(x.b32_i16_hi.lo), vget_low_s16(w.b32_i16_hi.lo));
  int32x4_t p1 = vmlal_high_s16(vmull_high_s16(x.b32_i16_lo.lo, w.b32_i16_lo.lo), x.b32_i16_hi.lo, w.b32_i16_hi.lo);
  int32x4_t p2 = vmlal_s16(vmull_s16(vget_low_s16(x.b32_i16_lo.hi), vget_low_s16(w.b32_i16_lo.hi)), vget_low_s16(x.b32_i16_hi.hi), vget_low_s16(w.b32_i16_hi.hi));
  int32x4_t p3 = vmlal_high_s16(vmull_high_s16(x.b32_i16_lo.hi, w.b32_i16_lo.hi), x.b32_i16_hi.hi, w.b32_i16_hi.hi);
  ptlf_isa_b8_t r = { vpaddq_s32(p0, p1), vpaddq_s32(p2, p3) };
#else
  int32x4_t p0 = vmlal_s16(vmull_s16(vget_low_s16(x.b32_i16_lo.lo),  vget_low_s16(w.b32_i16_lo.lo)),  vget_low_s16(x.b32_i16_hi.lo),  vget_low_s16(w.b32_i16_hi.lo));
  int32x4_t p1 = vmlal_s16(vmull_s16(vget_high_s16(x.b32_i16_lo.lo), vget_high_s16(w.b32_i16_lo.lo)), vget_high_s16(x.b32_i16_hi.lo), vget_high_s16(w.b32_i16_hi.lo));
  int32x4_t p2 = vmlal_s16(vmull_s16(vget_low_s16(x.b32_i16_lo.hi),  vget_low_s16(w.b32_i16_lo.hi)),  vget_low_s16(x.b32_i16_hi.hi),  vget_low_s16(w.b32_i16_hi.hi));
  int32x4_t p3 = vmlal_s16(vmull_s16(vget_high_s16(x.b32_i16_lo.hi), vget_high_s16(w.b32_i16_lo.hi)), vget_high_s16(x.b32_i16_hi.hi), vget_high_s16(w.b32_i16_hi.hi));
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
/* Guarded SWAR2 4-pair dot on ARM NEON via vmull_u32 (ptlf_swar_guard.v) */
PTLF_FINLINE int32x4_t ptlf_isa_swar2_pair4_m7_neon(int16x8_t x8, int16x8_t w8) {
  int16x8_t m16 = vdupq_n_s16(127);
  uint16x8_t u16 = vreinterpretq_u16_s16(vaddq_s16(w8, m16));
  uint16x8_t v16 = vreinterpretq_u16_s16(vaddq_s16(x8, m16));
  uint16x4x2_t uz_u = vuzp_u16(vget_low_u16(u16), vget_high_u16(u16));
  uint16x4x2_t uz_v = vuzp_u16(vget_low_u16(v16), vget_high_u16(v16));
  uint32x4_t ue = vmovl_u16(uz_u.val[0]), uo = vmovl_u16(uz_u.val[1]);
  uint32x4_t ve = vmovl_u16(uz_v.val[0]), vo = vmovl_u16(uz_v.val[1]);
  uint32x4_t wp = vorrq_u32(uo, vshlq_n_u32(ue, 17));
  uint32x4_t xp = vorrq_u32(ve, vshlq_n_u32(vo, 17));
  uint32x2_t rlo = vand_u32(vshrn_n_u64(vmull_u32(vget_low_u32(wp), vget_low_u32(xp)), 17), vdup_n_u32(131071u));
  uint32x2_t rhi = vand_u32(vshrn_n_u64(vmull_u32(vget_high_u32(wp), vget_high_u32(xp)), 17), vdup_n_u32(131071u));
  int32x4_t raw = vreinterpretq_s32_u32(vcombine_u32(rlo, rhi));
  int32x4_t suv = vreinterpretq_s32_u32(vaddq_u32(vaddq_u32(ue, uo), vaddq_u32(ve, vo)));
  return vaddq_s32(vmlsq_n_s32(raw, suv, 127), vdupq_n_s32(32258));
}
PTLF_FINLINE int32x4_t ptlf_isa_swar2_pair4_m9_neon(int16x8_t x8, int16x8_t w8) {
  int16x8_t m16 = vdupq_n_s16(511);
  uint16x8_t u16 = vreinterpretq_u16_s16(vaddq_s16(w8, m16));
  uint16x8_t v16 = vreinterpretq_u16_s16(vaddq_s16(x8, m16));
  uint16x4x2_t uz_u = vuzp_u16(vget_low_u16(u16), vget_high_u16(u16));
  uint16x4x2_t uz_v = vuzp_u16(vget_low_u16(v16), vget_high_u16(v16));
  uint32x4_t ue = vmovl_u16(uz_u.val[0]), uo = vmovl_u16(uz_u.val[1]);
  uint32x4_t ve = vmovl_u16(uz_v.val[0]), vo = vmovl_u16(uz_v.val[1]);
  uint32x4_t wp = vorrq_u32(uo, vshlq_n_u32(ue, 21));
  uint32x4_t xp = vorrq_u32(ve, vshlq_n_u32(vo, 21));
  uint32x2_t rlo = vand_u32(vshrn_n_u64(vmull_u32(vget_low_u32(wp), vget_low_u32(xp)), 21), vdup_n_u32(2097151u));
  uint32x2_t rhi = vand_u32(vshrn_n_u64(vmull_u32(vget_high_u32(wp), vget_high_u32(xp)), 21), vdup_n_u32(2097151u));
  int32x4_t raw = vreinterpretq_s32_u32(vcombine_u32(rlo, rhi));
  int32x4_t suv = vreinterpretq_s32_u32(vaddq_u32(vaddq_u32(ue, uo), vaddq_u32(ve, vo)));
  return vaddq_s32(vmlsq_n_s32(raw, suv, 511), vdupq_n_s32(522242));
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_swar2_mac_m7(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  int32x4_t p0 = ptlf_isa_swar2_pair4_m7_neon(vmovl_s8(vget_low_s8(vx.lo)), vmovl_s8(vget_low_s8(w.lo)));
  int32x4_t p1 = ptlf_isa_swar2_pair4_m7_neon(vmovl_s8(vget_high_s8(vx.lo)), vmovl_s8(vget_high_s8(w.lo)));
  int32x4_t p2 = ptlf_isa_swar2_pair4_m7_neon(vmovl_s8(vget_low_s8(vx.hi)), vmovl_s8(vget_low_s8(w.hi)));
  int32x4_t p3 = ptlf_isa_swar2_pair4_m7_neon(vmovl_s8(vget_high_s8(vx.hi)), vmovl_s8(vget_high_s8(w.hi)));
  int32x4_t qlo = vcombine_s32(vpadd_s32(vget_low_s32(p0), vget_high_s32(p0)), vpadd_s32(vget_low_s32(p1), vget_high_s32(p1)));
  int32x4_t qhi = vcombine_s32(vpadd_s32(vget_low_s32(p2), vget_high_s32(p2)), vpadd_s32(vget_low_s32(p3), vget_high_s32(p3)));
  ptlf_isa_b8_t r = { vmlaq_n_s32(acc.lo, qlo, sc), vmlaq_n_s32(acc.hi, qhi, sc) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_swar2_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  int32x4_t qlo = vaddq_s32(ptlf_isa_swar2_pair4_m9_neon(x.b32_i16_lo.lo, w.b32_i16_lo.lo),
                            ptlf_isa_swar2_pair4_m9_neon(x.b32_i16_hi.lo, w.b32_i16_hi.lo));
  int32x4_t qhi = vaddq_s32(ptlf_isa_swar2_pair4_m9_neon(x.b32_i16_lo.hi, w.b32_i16_lo.hi),
                            ptlf_isa_swar2_pair4_m9_neon(x.b32_i16_hi.hi, w.b32_i16_hi.hi));
  ptlf_isa_b8_t r = { vmlaq_n_s32(acc.lo, vshrq_n_s32(qlo, 1), sc), vmlaq_n_s32(acc.hi, vshrq_n_s32(qhi, 1), sc) };
  return r;
}
PTLF_FINLINE ptlf_isa_b32_i16_t ptlf_isa_b32_i16_from_i8(const int8_t * p) {
  int8x16_t v0 = vld1q_s8(p + 0), v1 = vld1q_s8(p + 16);
  ptlf_isa_b32_i16_t r = {
    { vmovl_s8(vget_low_s8(v0)), vmovl_s8(vget_high_s8(v0)) },
    { vmovl_s8(vget_low_s8(v1)), vmovl_s8(vget_high_s8(v1)) }
  };
  return r;
}
PTLF_FINLINE int32x4_t ptlf_isa_neon_pair4_i16(int16x8_t a, int16x8_t b) {
  int32x4_t p0 = vmull_s16(vget_low_s16(a), vget_low_s16(b));
  int32x4_t p1 = vmull_s16(vget_high_s16(a), vget_high_s16(b));
  return vcombine_s32(vpadd_s32(vget_low_s32(p0), vget_high_s32(p0)), vpadd_s32(vget_low_s32(p1), vget_high_s32(p1)));
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m2(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int32_t sca, int32_t scb) {
  int32x4_t bias = vdupq_n_s32(1024);
  int32x4_t pl0 = ptlf_isa_neon_pair4_i16(x.b32_i16_lo.lo, w_ab.b32_i16_lo.lo);
  int32x4_t ph0 = ptlf_isa_neon_pair4_i16(x.b32_i16_hi.lo, w_ab.b32_i16_hi.lo);
  int32x4_t pl1 = ptlf_isa_neon_pair4_i16(x.b32_i16_lo.hi, w_ab.b32_i16_lo.hi);
  int32x4_t ph1 = ptlf_isa_neon_pair4_i16(x.b32_i16_hi.hi, w_ab.b32_i16_hi.hi);
  int32x4_t bl0 = vshrq_n_s32(vaddq_s32(pl0, bias), 11), al0 = vsubq_s32(pl0, vshlq_n_s32(bl0, 11));
  int32x4_t bh0 = vshrq_n_s32(vaddq_s32(ph0, bias), 11), ah0 = vsubq_s32(ph0, vshlq_n_s32(bh0, 11));
  int32x4_t bl1 = vshrq_n_s32(vaddq_s32(pl1, bias), 11), al1 = vsubq_s32(pl1, vshlq_n_s32(bl1, 11));
  int32x4_t bh1 = vshrq_n_s32(vaddq_s32(ph1, bias), 11), ah1 = vsubq_s32(ph1, vshlq_n_s32(bh1, 11));
  ptlf_isa_b8_pair_t r = {
    { vmlaq_n_s32(acc.fst.lo, vaddq_s32(al0, ah0), sca), vmlaq_n_s32(acc.fst.hi, vaddq_s32(al1, ah1), sca) },
    { vmlaq_n_s32(acc.snd.lo, vaddq_s32(bl0, bh0), scb), vmlaq_n_s32(acc.snd.hi, vaddq_s32(bl1, bh1), scb) }
  };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m3(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int32_t sca, int32_t scb) {
  int32x4_t bias = vdupq_n_s32(2048);
  int32x4_t pl0 = ptlf_isa_neon_pair4_i16(x.b32_i16_lo.lo, w_ab.b32_i16_lo.lo);
  int32x4_t ph0 = ptlf_isa_neon_pair4_i16(x.b32_i16_hi.lo, w_ab.b32_i16_hi.lo);
  int32x4_t pl1 = ptlf_isa_neon_pair4_i16(x.b32_i16_lo.hi, w_ab.b32_i16_lo.hi);
  int32x4_t ph1 = ptlf_isa_neon_pair4_i16(x.b32_i16_hi.hi, w_ab.b32_i16_hi.hi);
  int32x4_t bl0 = vshrq_n_s32(vaddq_s32(pl0, bias), 12), al0 = vsubq_s32(pl0, vshlq_n_s32(bl0, 12));
  int32x4_t bh0 = vshrq_n_s32(vaddq_s32(ph0, bias), 12), ah0 = vsubq_s32(ph0, vshlq_n_s32(bh0, 12));
  int32x4_t bl1 = vshrq_n_s32(vaddq_s32(pl1, bias), 12), al1 = vsubq_s32(pl1, vshlq_n_s32(bl1, 12));
  int32x4_t bh1 = vshrq_n_s32(vaddq_s32(ph1, bias), 12), ah1 = vsubq_s32(ph1, vshlq_n_s32(bh1, 12));
  ptlf_isa_b8_pair_t r = {
    { vmlaq_n_s32(acc.fst.lo, vaddq_s32(al0, ah0), sca), vmlaq_n_s32(acc.fst.hi, vaddq_s32(al1, ah1), sca) },
    { vmlaq_n_s32(acc.snd.lo, vaddq_s32(bl0, bh0), scb), vmlaq_n_s32(acc.snd.hi, vaddq_s32(bl1, bh1), scb) }
  };
  return r;
}
PTLF_FINLINE int32x4_t ptlf_isa_neon_pair4_i32(int16x8_t a, ptlf_isa_b8_t b) {
  int32x4_t p0 = vmulq_s32(vmovl_s16(vget_low_s16(a)), b.lo);
  int32x4_t p1 = vmulq_s32(vmovl_s16(vget_high_s16(a)), b.hi);
  return vcombine_s32(vpadd_s32(vget_low_s32(p0), vget_high_s32(p0)), vpadd_s32(vget_low_s32(p1), vget_high_s32(p1)));
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m5(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i32_t w_ab, int32_t sca, int32_t scb) {
  int32x4_t bias = vdupq_n_s32(8192);
  int32x4_t pl0 = ptlf_isa_neon_pair4_i32(x.b32_i16_lo.lo, w_ab.b32_i32_0);
  int32x4_t pl1 = ptlf_isa_neon_pair4_i32(x.b32_i16_lo.hi, w_ab.b32_i32_1);
  int32x4_t ph0 = ptlf_isa_neon_pair4_i32(x.b32_i16_hi.lo, w_ab.b32_i32_2);
  int32x4_t ph1 = ptlf_isa_neon_pair4_i32(x.b32_i16_hi.hi, w_ab.b32_i32_3);
  int32x4_t bl0 = vshrq_n_s32(vaddq_s32(pl0, bias), 14), al0 = vsubq_s32(pl0, vshlq_n_s32(bl0, 14));
  int32x4_t bh0 = vshrq_n_s32(vaddq_s32(ph0, bias), 14), ah0 = vsubq_s32(ph0, vshlq_n_s32(bh0, 14));
  int32x4_t bl1 = vshrq_n_s32(vaddq_s32(pl1, bias), 14), al1 = vsubq_s32(pl1, vshlq_n_s32(bl1, 14));
  int32x4_t bh1 = vshrq_n_s32(vaddq_s32(ph1, bias), 14), ah1 = vsubq_s32(ph1, vshlq_n_s32(bh1, 14));
  ptlf_isa_b8_pair_t r = {
    { vmlaq_n_s32(acc.fst.lo, vaddq_s32(al0, ah0), sca), vmlaq_n_s32(acc.fst.hi, vaddq_s32(al1, ah1), sca) },
    { vmlaq_n_s32(acc.snd.lo, vaddq_s32(bl0, bh0), scb), vmlaq_n_s32(acc.snd.hi, vaddq_s32(bl1, bh1), scb) }
  };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16_i8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
#if defined(__aarch64__)
  ptlf_isa_b32_i16_t w16 = {
    { vmovl_s8(vget_low_s8(w.lo)), vmovl_high_s8(w.lo) },
    { vmovl_s8(vget_low_s8(w.hi)), vmovl_high_s8(w.hi) }
  };
#else
  ptlf_isa_b32_i16_t w16 = {
    { vmovl_s8(vget_low_s8(w.lo)), vmovl_s8(vget_high_s8(w.lo)) },
    { vmovl_s8(vget_low_s8(w.hi)), vmovl_s8(vget_high_s8(w.hi)) }
  };
#endif
  return ptlf_isa_b8_dot_i16(x, w16);
}
PTLF_FINLINE void ptlf_isa_mulhrs16_b8x2(ptlf_isa_b8_t * lo, ptlf_isa_b8_t * hi, const int16_t * wrel16, int16_t xrel) {
  int16x8_t vx = vdupq_n_s16(xrel);
  int16x8_t s0 = vqrdmulhq_s16(vld1q_s16(wrel16), vx);
  int16x8_t s1 = vqrdmulhq_s16(vld1q_s16(wrel16 + 8), vx);
  ptlf_isa_b8_t r0 = { vmovl_s16(vget_low_s16(s0)), vmovl_s16(vget_high_s16(s0)) };
  ptlf_isa_b8_t r1 = { vmovl_s16(vget_low_s16(s1)), vmovl_s16(vget_high_s16(s1)) };
  *lo = r0; *hi = r1;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_set1_i8(int32_t v) {
  ptlf_isa_b32_t r = { vdupq_n_s8((int8_t)(uint8_t)v), vdupq_n_s8((int8_t)(uint8_t)v) };
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_u8_bias128(ptlf_isa_b32_t x) {
  uint8x16_t b = vdupq_n_u8(0x80u);
  ptlf_isa_b32_t r = { vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_s8(x.lo), b)),
                       vreinterpretq_s8_u8(veorq_u8(vreinterpretq_u8_s8(x.hi), b)) };
  return r;
}
PTLF_FINLINE int32_t ptlf_isa_b32_sad_u8(ptlf_isa_b32_t u) {
#if defined(__aarch64__)
  return (int32_t)(vaddlvq_u8(vreinterpretq_u8_s8(u.lo)) + vaddlvq_u8(vreinterpretq_u8_s8(u.hi)));
#else
  uint16x8_t s = vaddq_u16(vpaddlq_u8(vreinterpretq_u8_s8(u.lo)), vpaddlq_u8(vreinterpretq_u8_s8(u.hi)));
  uint32x4_t s4 = vpaddlq_u16(s);
  uint32x2_t s2 = vadd_u32(vget_low_u32(s4), vget_high_u32(s4));
  return (int32_t)vget_lane_u32(vpadd_u32(s2, s2), 0);
#endif
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dpbusd(ptlf_isa_b8_t acc, ptlf_isa_b32_t u, ptlf_isa_b32_t w) {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__aarch64__)
  ptlf_isa_b8_t r = { vusdotq_s32(acc.lo, vreinterpretq_u8_s8(u.lo), w.lo),
                      vusdotq_s32(acc.hi, vreinterpretq_u8_s8(u.hi), w.hi) };
  return r;
#else
  int16x8_t ul0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vreinterpretq_u8_s8(u.lo))));
  int16x8_t ul1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vreinterpretq_u8_s8(u.lo))));
  int16x8_t uh0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vreinterpretq_u8_s8(u.hi))));
  int16x8_t uh1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vreinterpretq_u8_s8(u.hi))));
  int16x8_t wl0 = vmovl_s8(vget_low_s8(w.lo)),  wl1 = vmovl_s8(vget_high_s8(w.lo));
  int16x8_t wh0 = vmovl_s8(vget_low_s8(w.hi)),  wh1 = vmovl_s8(vget_high_s8(w.hi));
  int32x4_t a0 = vmull_s16(vget_low_s16(ul0), vget_low_s16(wl0)), a1 = vmull_s16(vget_high_s16(ul0), vget_high_s16(wl0));
  int32x4_t a2 = vmull_s16(vget_low_s16(ul1), vget_low_s16(wl1)), a3 = vmull_s16(vget_high_s16(ul1), vget_high_s16(wl1));
  int32x4_t b0 = vmull_s16(vget_low_s16(uh0), vget_low_s16(wh0)), b1 = vmull_s16(vget_high_s16(uh0), vget_high_s16(wh0));
  int32x4_t b2 = vmull_s16(vget_low_s16(uh1), vget_low_s16(wh1)), b3 = vmull_s16(vget_high_s16(uh1), vget_high_s16(wh1));
  int32x2_t r00 = vpadd_s32(vpadd_s32(vget_low_s32(a0), vget_high_s32(a0)), vpadd_s32(vget_low_s32(a1), vget_high_s32(a1)));
  int32x2_t r01 = vpadd_s32(vpadd_s32(vget_low_s32(a2), vget_high_s32(a2)), vpadd_s32(vget_low_s32(a3), vget_high_s32(a3)));
  int32x2_t r10 = vpadd_s32(vpadd_s32(vget_low_s32(b0), vget_high_s32(b0)), vpadd_s32(vget_low_s32(b1), vget_high_s32(b1)));
  int32x2_t r11 = vpadd_s32(vpadd_s32(vget_low_s32(b2), vget_high_s32(b2)), vpadd_s32(vget_low_s32(b3), vget_high_s32(b3)));
  ptlf_isa_b8_t r = { vaddq_s32(acc.lo, vcombine_s32(r00, r01)), vaddq_s32(acc.hi, vcombine_s32(r10, r11)) };
  return r;
#endif
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_dpbusd_pair(ptlf_isa_b8_t acc0, ptlf_isa_b8_t acc1, ptlf_isa_b32_t u, ptlf_isa_b32_t wa, ptlf_isa_b32_t wb) {
  ptlf_isa_b8_pair_t r = { ptlf_isa_b8_dpbusd(acc0, u, wa), ptlf_isa_b8_dpbusd(acc1, u, wb) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dpwssd(ptlf_isa_b8_t acc, ptlf_isa_b16_t x, ptlf_isa_b16_t w) {
  int32x4_t p0 = vmull_s16(vget_low_s16(x.lo),  vget_low_s16(w.lo));
  int32x4_t p1 = vmull_s16(vget_high_s16(x.lo), vget_high_s16(w.lo));
  int32x4_t p2 = vmull_s16(vget_low_s16(x.hi),  vget_low_s16(w.hi));
  int32x4_t p3 = vmull_s16(vget_high_s16(x.hi), vget_high_s16(w.hi));
  int32x4_t d0 = vcombine_s32(vpadd_s32(vget_low_s32(p0), vget_high_s32(p0)), vpadd_s32(vget_low_s32(p1), vget_high_s32(p1)));
  int32x4_t d1 = vcombine_s32(vpadd_s32(vget_low_s32(p2), vget_high_s32(p2)), vpadd_s32(vget_low_s32(p3), vget_high_s32(p3)));
  ptlf_isa_b8_t r = { vaddq_s32(acc.lo, d0), vaddq_s32(acc.hi, d1) };
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_zip_lo_i8(ptlf_isa_b32_t a, ptlf_isa_b32_t b) {
#if defined(__aarch64__)
  ptlf_isa_b32_t r = {
    vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a.lo), vreinterpretq_s64_s8(b.lo))),
    vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a.lo), vreinterpretq_s64_s8(b.lo)))
  };
#else
  ptlf_isa_b32_t r = { vcombine_s8(vget_low_s8(a.lo), vget_low_s8(b.lo)), vcombine_s8(vget_high_s8(a.lo), vget_high_s8(b.lo)) };
#endif
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_zip_hi_i8(ptlf_isa_b32_t a, ptlf_isa_b32_t b) {
#if defined(__aarch64__)
  ptlf_isa_b32_t r = {
    vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a.hi), vreinterpretq_s64_s8(b.hi))),
    vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a.hi), vreinterpretq_s64_s8(b.hi)))
  };
#else
  ptlf_isa_b32_t r = { vcombine_s8(vget_low_s8(a.hi), vget_low_s8(b.hi)), vcombine_s8(vget_high_s8(a.hi), vget_high_s8(b.hi)) };
#endif
  return r;
}
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__ARM_FEATURE_MATMUL_INT8)
static __attribute__((unused, target("+i8mm")))
ptlf_isa_b8_t ptlf_isa_b8_smmla2_hw(ptlf_isa_b8_t acc, ptlf_isa_b32_t xp, ptlf_isa_b32_t wap, ptlf_isa_b32_t wbp) {
  ptlf_isa_b8_t r = {
    vmmlaq_s32(vmmlaq_s32(acc.lo, xp.lo, wap.lo), xp.hi, wap.hi),
    vmmlaq_s32(vmmlaq_s32(acc.hi, xp.lo, wbp.lo), xp.hi, wbp.hi)
  };
  return r;
}
#endif
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_smmla2(ptlf_isa_b8_t acc, ptlf_isa_b32_t xp, ptlf_isa_b32_t wap, ptlf_isa_b32_t wbp) {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__aarch64__)
  ptlf_isa_b8_t r = {
    vmmlaq_s32(vmmlaq_s32(acc.lo, xp.lo, wap.lo), xp.hi, wap.hi),
    vmmlaq_s32(vmmlaq_s32(acc.hi, xp.lo, wbp.lo), xp.hi, wbp.hi)
  };
  return r;
#else
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  if (ptlf_isa_arm64_caps() & 2) return ptlf_isa_b8_smmla2_hw(acc, xp, wap, wbp);
#endif
  int8_t xb[32], wab[32], wbb[32];
  int32_t out[8];
  ptlf_isa_b32_storeu_i8(xb, xp); ptlf_isa_b32_storeu_i8(wab, wap); ptlf_isa_b32_storeu_i8(wbb, wbp);
  ptlf_isa_b8_storeu_i32(out, acc);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      out[2 * i + j]     += ptlf_isa_dot8_bytes(xb + 8 * i, wab + 8 * j) + ptlf_isa_dot8_bytes(xb + 16 + 8 * i, wab + 16 + 8 * j);
      out[4 + 2 * i + j] += ptlf_isa_dot8_bytes(xb + 8 * i, wbb + 8 * j) + ptlf_isa_dot8_bytes(xb + 16 + 8 * i, wbb + 16 + 8 * j);
    }
  }
  return ptlf_isa_b8_loadu_i32(out);
#endif
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_zip64_2x2(ptlf_isa_b8_t m) {
#if defined(__aarch64__)
  ptlf_isa_b8_t r = {
    vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(m.lo), vreinterpretq_s64_s32(m.hi))),
    vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(m.lo), vreinterpretq_s64_s32(m.hi)))
  };
#else
  ptlf_isa_b8_t r = { vcombine_s32(vget_low_s32(m.lo), vget_low_s32(m.hi)), vcombine_s32(vget_high_s32(m.lo), vget_high_s32(m.hi)) };
#endif
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_combine_lo4(ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  ptlf_isa_b8_t r = { sc0.lo, sc1.lo };
  return r;
}
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__ARM_FEATURE_DOTPROD)
static __attribute__((unused, target("+dotprod")))
ptlf_isa_b8_t ptlf_isa_b8_sdot_i8_hw(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
  ptlf_isa_b8_t r = { vdotq_s32(acc.lo, vx.lo, w.lo), vdotq_s32(acc.hi, vx.hi, w.hi) };
  return r;
}
#endif
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sdot_i8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
#if defined(__ARM_FEATURE_DOTPROD)
  ptlf_isa_b8_t r = { vdotq_s32(acc.lo, vx.lo, w.lo), vdotq_s32(acc.hi, vx.hi, w.hi) };
  return r;
#else
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  if (ptlf_isa_arm64_caps() & 1) return ptlf_isa_b8_sdot_i8_hw(acc, vx, w);
#endif
  return ptlf_isa_b8_mac_i8(acc, vx, w, 1);
#endif
}
PTLF_FINLINE int32_t ptlf_isa_b32_oracle_dot_i8(int32_t sign, int32_t keep, ptlf_isa_b32_t a) {
  static const uint8_t bitm_arr[16] = {
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
  };
  const uint8x16_t bitm = vld1q_u8(bitm_arr);
  const uint32_t ku = (uint32_t)keep;
  const uint32_t su = (uint32_t)sign;
  const uint8x16_t klo = vcombine_u8(vdup_n_u8((uint8_t)(ku & 0xffu)), vdup_n_u8((uint8_t)((ku >> 8) & 0xffu)));
  const uint8x16_t khi = vcombine_u8(vdup_n_u8((uint8_t)((ku >> 16) & 0xffu)), vdup_n_u8((uint8_t)((ku >> 24) & 0xffu)));
  const uint8x16_t slo = vcombine_u8(vdup_n_u8((uint8_t)(su & 0xffu)), vdup_n_u8((uint8_t)((su >> 8) & 0xffu)));
  const uint8x16_t shi = vcombine_u8(vdup_n_u8((uint8_t)((su >> 16) & 0xffu)), vdup_n_u8((uint8_t)((su >> 24) & 0xffu)));
  const uint8x16_t km_lo = vtstq_u8(klo, bitm);
  const uint8x16_t km_hi = vtstq_u8(khi, bitm);
  const uint8x16_t sm_lo = vtstq_u8(slo, bitm);
  const uint8x16_t sm_hi = vtstq_u8(shi, bitm);
  const int8x16_t v_lo = vreinterpretq_s8_u8(vandq_u8(km_lo, vreinterpretq_u8_s8(vbslq_s8(sm_lo, vnegq_s8(a.lo), a.lo))));
  const int8x16_t v_hi = vreinterpretq_s8_u8(vandq_u8(km_hi, vreinterpretq_u8_s8(vbslq_s8(sm_hi, vnegq_s8(a.hi), a.hi))));
  const int16x8_t s16 = vaddq_s16(vpaddlq_s8(v_lo), vpaddlq_s8(v_hi));
  const int32x4_t s32 = vpaddlq_s16(s16);
#if defined(__aarch64__)
  return vaddvq_s32(s32);
#else
  int32x2_t s2 = vadd_s32(vget_low_s32(s32), vget_high_s32(s32));
  return vget_lane_s32(vpadd_s32(s2, s2), 0);
#endif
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
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_mulhrs4_b8(const int16_t * wrel4, int16_t xrel) {
  ptlf_isa_b8_t r = {{ 0, 0, 0, 0, 0, 0, 0, 0 }};
  for (int i = 0; i < 4; ++i) r.v[i] = ptlf_ext_m_mulhrs_s16((int32_t)wrel4[i], (int32_t)xrel);
  return r;
}
PTLF_FINLINE void ptlf_isa_b8_store2x4_i32(int32_t out0[4], int32_t out1[4], ptlf_isa_b8_t v) {
  for (int i = 0; i < 4; ++i) { out0[i] = v.v[i]; out1[i] = v.v[i + 4]; }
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
PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_isa_b8_mac2x2_i8(
    ptlf_isa_b32_i32_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1,
    ptlf_isa_b32_t wa, ptlf_isa_b32_t wb, int32_t sc0a, int32_t sc0b, int32_t sc1a, int32_t sc1b) {
  ptlf_isa_b32_i32_t r = {
    ptlf_isa_b8_mac_i8(acc.b32_i32_0, vx0, wa, sc0a),
    ptlf_isa_b8_mac_i8(acc.b32_i32_1, vx0, wb, sc0b),
    ptlf_isa_b8_mac_i8(acc.b32_i32_2, vx1, wa, sc1a),
    ptlf_isa_b8_mac_i8(acc.b32_i32_3, vx1, wb, sc1b)
  };
  return r;
}
PTLF_FINLINE int32_t ptlf_scalar_dot32_i8(ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
  int32_t s = 0;
  for (int i = 0; i < 32; ++i) s += (int32_t)vx.v[i] * (int32_t)w.v[i];
  return s;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_mac4x2_dot32(
    ptlf_isa_b8_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1,
    ptlf_isa_b32_t w0, ptlf_isa_b32_t w1, ptlf_isa_b32_t w2, ptlf_isa_b32_t w3,
    ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  const ptlf_isa_b32_t ws[4] = { w0, w1, w2, w3 };
  for (int r = 0; r < 4; ++r) {
    acc.v[r]     += ptlf_ext_asr(ptlf_scalar_dot32_i8(vx0, ws[r]) * sc0.v[r], 3);
    acc.v[r + 4] += ptlf_ext_asr(ptlf_scalar_dot32_i8(vx1, ws[r]) * sc1.v[r], 3);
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
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_swar2_mac_m7(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  return ptlf_isa_b8_mac_i8(acc, vx, w, sc);
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_swar2_mac_m9(ptlf_isa_b8_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w, int32_t sc) {
  return ptlf_isa_b8_mac_m9(acc, x, w, sc);
}
PTLF_FINLINE ptlf_isa_b32_i16_t ptlf_isa_b32_i16_from_i8(const int8_t * p) {
  ptlf_isa_b32_i16_t r;
  for (int i = 0; i < 16; ++i) { r.b32_i16_lo.v[i] = (int16_t)p[i]; r.b32_i16_hi.v[i] = (int16_t)p[i + 16]; }
  return r;
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_i16_g(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int g, int32_t sca, int32_t scb) {
  int32_t bias = 1 << (g - 1);
  for (int k = 0; k < 8; ++k) {
    int32_t pl = (int32_t)x.b32_i16_lo.v[2*k+0] * (int32_t)w_ab.b32_i16_lo.v[2*k+0] + (int32_t)x.b32_i16_lo.v[2*k+1] * (int32_t)w_ab.b32_i16_lo.v[2*k+1];
    int32_t ph = (int32_t)x.b32_i16_hi.v[2*k+0] * (int32_t)w_ab.b32_i16_hi.v[2*k+0] + (int32_t)x.b32_i16_hi.v[2*k+1] * (int32_t)w_ab.b32_i16_hi.v[2*k+1];
    int32_t bl = ptlf_ext_asr(pl + bias, g), al = pl - (int32_t)((uint32_t)bl << g);
    int32_t bh = ptlf_ext_asr(ph + bias, g), ah = ph - (int32_t)((uint32_t)bh << g);
    acc.fst.v[k] += (al + ah) * sca;
    acc.snd.v[k] += (bl + bh) * scb;
  }
  return acc;
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m2(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int32_t sca, int32_t scb) {
  return ptlf_isa_b8_swar2_mac2_i16_g(acc, x, w_ab, 11, sca, scb);
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m3(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w_ab, int32_t sca, int32_t scb) {
  return ptlf_isa_b8_swar2_mac2_i16_g(acc, x, w_ab, 12, sca, scb);
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_swar2_mac2_m5(ptlf_isa_b8_pair_t acc, ptlf_isa_b32_i16_t x, ptlf_isa_b32_i32_t w_ab, int32_t sca, int32_t scb) {
  const int32_t * wl0 = w_ab.b32_i32_0.v;
  const int32_t * wl1 = w_ab.b32_i32_1.v;
  const int32_t * wh0 = w_ab.b32_i32_2.v;
  const int32_t * wh1 = w_ab.b32_i32_3.v;
  for (int k = 0; k < 8; ++k) {
    const int32_t * wl = (k < 4) ? (wl0 + 2*k) : (wl1 + 2*(k-4));
    const int32_t * wh = (k < 4) ? (wh0 + 2*k) : (wh1 + 2*(k-4));
    int32_t pl = (int32_t)x.b32_i16_lo.v[2*k+0] * wl[0] + (int32_t)x.b32_i16_lo.v[2*k+1] * wl[1];
    int32_t ph = (int32_t)x.b32_i16_hi.v[2*k+0] * wh[0] + (int32_t)x.b32_i16_hi.v[2*k+1] * wh[1];
    int32_t bl = ptlf_ext_asr(pl + 8192, 14), al = pl - (int32_t)((uint32_t)bl << 14);
    int32_t bh = ptlf_ext_asr(ph + 8192, 14), ah = ph - (int32_t)((uint32_t)bh << 14);
    acc.fst.v[k] += (al + ah) * sca;
    acc.snd.v[k] += (bl + bh) * scb;
  }
  return acc;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dot_i16_i8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_t w) {
  ptlf_isa_b32_i16_t w16;
  for (int i = 0; i < 16; ++i) { w16.b32_i16_lo.v[i] = (int16_t)w.v[i]; w16.b32_i16_hi.v[i] = (int16_t)w.v[i + 16]; }
  return ptlf_isa_b8_dot_i16(x, w16);
}
PTLF_FINLINE void ptlf_isa_mulhrs16_b8x2(ptlf_isa_b8_t * lo, ptlf_isa_b8_t * hi, const int16_t * wrel16, int16_t xrel) {
  for (int i = 0; i < 8; ++i) {
    lo->v[i] = ptlf_ext_m_mulhrs_s16((int32_t)wrel16[i], (int32_t)xrel);
    hi->v[i] = ptlf_ext_m_mulhrs_s16((int32_t)wrel16[i + 8], (int32_t)xrel);
  }
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_set1_i8(int32_t v) {
  ptlf_isa_b32_t r;
  for (int i = 0; i < 32; ++i) r.v[i] = (int8_t)(uint8_t)v;
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_u8_bias128(ptlf_isa_b32_t x) {
  ptlf_isa_b32_t r;
  for (int i = 0; i < 32; ++i) r.v[i] = (int8_t)((uint8_t)x.v[i] ^ 0x80u);
  return r;
}
PTLF_FINLINE int32_t ptlf_isa_b32_sad_u8(ptlf_isa_b32_t u) {
  int32_t s = 0;
  for (int i = 0; i < 32; ++i) s += (int32_t)(uint8_t)u.v[i];
  return s;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dpbusd(ptlf_isa_b8_t acc, ptlf_isa_b32_t u, ptlf_isa_b32_t w) {
  for (int k = 0; k < 8; ++k) {
    acc.v[k] += (int32_t)(uint8_t)u.v[4*k+0]*w.v[4*k+0] + (int32_t)(uint8_t)u.v[4*k+1]*w.v[4*k+1]
              + (int32_t)(uint8_t)u.v[4*k+2]*w.v[4*k+2] + (int32_t)(uint8_t)u.v[4*k+3]*w.v[4*k+3];
  }
  return acc;
}
PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_isa_b8_dpbusd_pair(ptlf_isa_b8_t acc0, ptlf_isa_b8_t acc1, ptlf_isa_b32_t u, ptlf_isa_b32_t wa, ptlf_isa_b32_t wb) {
  ptlf_isa_b8_pair_t r = { ptlf_isa_b8_dpbusd(acc0, u, wa), ptlf_isa_b8_dpbusd(acc1, u, wb) };
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_dpwssd(ptlf_isa_b8_t acc, ptlf_isa_b16_t x, ptlf_isa_b16_t w) {
  for (int k = 0; k < 8; ++k) {
    acc.v[k] += (int32_t)x.v[2*k+0]*w.v[2*k+0] + (int32_t)x.v[2*k+1]*w.v[2*k+1];
  }
  return acc;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_zip_lo_i8(ptlf_isa_b32_t a, ptlf_isa_b32_t b) {
  ptlf_isa_b32_t r;
  ptlf_isa_memcpy(r.v +  0, a.v + 0, 8); ptlf_isa_memcpy(r.v +  8, b.v + 0, 8);
  ptlf_isa_memcpy(r.v + 16, a.v + 8, 8); ptlf_isa_memcpy(r.v + 24, b.v + 8, 8);
  return r;
}
PTLF_FINLINE ptlf_isa_b32_t ptlf_isa_b32_zip_hi_i8(ptlf_isa_b32_t a, ptlf_isa_b32_t b) {
  ptlf_isa_b32_t r;
  ptlf_isa_memcpy(r.v +  0, a.v + 16, 8); ptlf_isa_memcpy(r.v +  8, b.v + 16, 8);
  ptlf_isa_memcpy(r.v + 16, a.v + 24, 8); ptlf_isa_memcpy(r.v + 24, b.v + 24, 8);
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_smmla2(ptlf_isa_b8_t acc, ptlf_isa_b32_t xp, ptlf_isa_b32_t wap, ptlf_isa_b32_t wbp) {
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      acc.v[2 * i + j]     += ptlf_isa_dot8_bytes(xp.v + 8 * i, wap.v + 8 * j) + ptlf_isa_dot8_bytes(xp.v + 16 + 8 * i, wap.v + 16 + 8 * j);
      acc.v[4 + 2 * i + j] += ptlf_isa_dot8_bytes(xp.v + 8 * i, wbp.v + 8 * j) + ptlf_isa_dot8_bytes(xp.v + 16 + 8 * i, wbp.v + 16 + 8 * j);
    }
  }
  return acc;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_zip64_2x2(ptlf_isa_b8_t m) {
  ptlf_isa_b8_t r = {{ m.v[0], m.v[1], m.v[4], m.v[5], m.v[2], m.v[3], m.v[6], m.v[7] }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_combine_lo4(ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  ptlf_isa_b8_t r = {{ sc0.v[0], sc0.v[1], sc0.v[2], sc0.v[3], sc1.v[0], sc1.v[1], sc1.v[2], sc1.v[3] }};
  return r;
}
PTLF_FINLINE ptlf_isa_b8_t ptlf_isa_b8_sdot_i8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w) {
  return ptlf_isa_b8_mac_i8(acc, vx, w, 1);
}
PTLF_FINLINE int32_t ptlf_isa_b32_oracle_dot_i8(int32_t sign, int32_t keep, ptlf_isa_b32_t a) {
  uint32_t km = (uint32_t)keep;
  uint32_t sm = (uint32_t)sign;
  int32_t acc = 0;
  for (int p = 0; p < 32; ++p) {
    if ((km >> p) & 1u) {
      acc += ((sm >> p) & 1u) ? -(int32_t)a.v[p] : (int32_t)a.v[p];
    }
  }
  return acc;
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

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_wsum_v_i16_mac_b32(ptlf_isa_b32_i32_t acc, ptlf_isa_b32_i16_t v, int32_t pr) {
  const ptlf_isa_b8_t vpr = ptlf_isa_b8_set1(pr);
  ptlf_isa_b32_i32_t _t0 = { ptlf_isa_b8_add(acc.b32_i32_0, ptlf_isa_b8_mullo(ptlf_isa_b8_lo_s16(v.b32_i16_lo), vpr)), ptlf_isa_b8_add(acc.b32_i32_1, ptlf_isa_b8_mullo(ptlf_isa_b8_hi_s16(v.b32_i16_lo), vpr)), ptlf_isa_b8_add(acc.b32_i32_2, ptlf_isa_b8_mullo(ptlf_isa_b8_lo_s16(v.b32_i16_hi), vpr)), ptlf_isa_b8_add(acc.b32_i32_3, ptlf_isa_b8_mullo(ptlf_isa_b8_hi_s16(v.b32_i16_hi), vpr)) };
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

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_mac2x2_i8_b8(ptlf_isa_b32_i32_t _eta0, ptlf_isa_b32_t _eta1, ptlf_isa_b32_t _eta2, ptlf_isa_b32_t _eta3, ptlf_isa_b32_t _eta4, int32_t _eta5, int32_t _eta6, int32_t _eta7, int32_t _eta8) {
  return ptlf_isa_b8_mac2x2_i8(_eta0, _eta1, _eta2, _eta3, _eta4, _eta5, _eta6, _eta7, _eta8);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_mac4x2_dot32_b8(ptlf_isa_b8_t _eta0, ptlf_isa_b32_t _eta1, ptlf_isa_b32_t _eta2, ptlf_isa_b32_t _eta3, ptlf_isa_b32_t _eta4, ptlf_isa_b32_t _eta5, ptlf_isa_b32_t _eta6, ptlf_isa_b8_t _eta7, ptlf_isa_b8_t _eta8) {
  return ptlf_isa_b8_mac4x2_dot32(_eta0, _eta1, _eta2, _eta3, _eta4, _eta5, _eta6, _eta7, _eta8);
}

PTLF_FINLINE ptlf_isa_b32_t ptlf_ext_isa_amx_u8_bias_b32(ptlf_isa_b32_t _eta0) {
  return ptlf_isa_b32_u8_bias128(_eta0);
}

PTLF_FINLINE int32_t ptlf_ext_isa_amx_wsum128_b32(ptlf_isa_b32_t w) {
  return ptlf_ext_amx_wsum128_from_sad(ptlf_isa_b32_sad_u8(ptlf_isa_b32_u8_bias128(w)));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_amx_epilogue_b8(ptlf_isa_b8_t acc, ptlf_isa_b8_t dot_u8, ptlf_isa_b8_t wsum128, ptlf_isa_b8_t sc) {
  return ptlf_isa_b8_add(acc, ptlf_isa_b8_srai(ptlf_isa_b8_mullo(ptlf_isa_b8_sub(dot_u8, wsum128), sc), 3));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_vnni_mac_i8_b8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  const ptlf_isa_b32_t v128 = ptlf_isa_b32_set1_i8(INT32_C(128));
  const ptlf_isa_b8_t nw = ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_dpbusd(ptlf_isa_b8_set1(INT32_C(0)), v128, w));
  const ptlf_isa_b8_t q = ptlf_isa_b8_dpbusd(nw, ptlf_isa_b32_u8_bias128(vx), w);
  return ptlf_isa_b8_add(acc, ptlf_isa_b8_mullo(q, ptlf_isa_b8_set1(sc)));
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_vnni_mac2x2_i8_b8(ptlf_isa_b32_i32_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1, ptlf_isa_b32_t wa, ptlf_isa_b32_t wb, int32_t sc0a, int32_t sc0b, int32_t sc1a, int32_t sc1b) {
  const ptlf_isa_b32_t v128 = ptlf_isa_b32_set1_i8(INT32_C(128));
  const ptlf_isa_b32_t u0 = ptlf_isa_b32_u8_bias128(vx0);
  const ptlf_isa_b32_t u1 = ptlf_isa_b32_u8_bias128(vx1);
  const ptlf_isa_b8_pair_t _t0 = ptlf_isa_b8_dpbusd_pair(ptlf_isa_b8_set1(INT32_C(0)), ptlf_isa_b8_set1(INT32_C(0)), v128, wa, wb);
  const ptlf_isa_b8_t swa = _t0.fst;
  const ptlf_isa_b8_t swb = _t0.snd;
  const ptlf_isa_b8_t nwa = ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(0)), swa);
  const ptlf_isa_b8_t nwb = ptlf_isa_b8_sub(ptlf_isa_b8_set1(INT32_C(0)), swb);
  const ptlf_isa_b8_pair_t _t1 = ptlf_isa_b8_dpbusd_pair(nwa, nwb, u0, wa, wb);
  const ptlf_isa_b8_t d0a = _t1.fst;
  const ptlf_isa_b8_t d0b = _t1.snd;
  const ptlf_isa_b8_pair_t _t2 = ptlf_isa_b8_dpbusd_pair(nwa, nwb, u1, wa, wb);
  const ptlf_isa_b8_t d1a = _t2.fst;
  const ptlf_isa_b8_t d1b = _t2.snd;
  ptlf_isa_b32_i32_t _t3 = { ptlf_isa_b8_add(acc.b32_i32_0, ptlf_isa_b8_mullo(d0a, ptlf_isa_b8_set1(sc0a))), ptlf_isa_b8_add(acc.b32_i32_1, ptlf_isa_b8_mullo(d0b, ptlf_isa_b8_set1(sc0b))), ptlf_isa_b8_add(acc.b32_i32_2, ptlf_isa_b8_mullo(d1a, ptlf_isa_b8_set1(sc1a))), ptlf_isa_b8_add(acc.b32_i32_3, ptlf_isa_b8_mullo(d1b, ptlf_isa_b8_set1(sc1b))) };
  return _t3;
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_vnni_dot_i16_b8(ptlf_isa_b32_i16_t x, ptlf_isa_b32_i16_t w) {
  return ptlf_isa_b8_dpwssd(ptlf_isa_b8_dpwssd(ptlf_isa_b8_set1(INT32_C(0)), x.b32_i16_lo, w.b32_i16_lo), x.b32_i16_hi, w.b32_i16_hi);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_neon_i8mm_mac4x2_b8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1, ptlf_isa_b32_t w0, ptlf_isa_b32_t w1, ptlf_isa_b32_t w2, ptlf_isa_b32_t w3, ptlf_isa_b8_t sc0, ptlf_isa_b8_t sc1) {
  const ptlf_isa_b32_t x_lo = ptlf_isa_b32_zip_lo_i8(vx0, vx1);
  const ptlf_isa_b32_t x_hi = ptlf_isa_b32_zip_hi_i8(vx0, vx1);
  const ptlf_isa_b32_t wa_lo = ptlf_isa_b32_zip_lo_i8(w0, w1);
  const ptlf_isa_b32_t wa_hi = ptlf_isa_b32_zip_hi_i8(w0, w1);
  const ptlf_isa_b32_t wb_lo = ptlf_isa_b32_zip_lo_i8(w2, w3);
  const ptlf_isa_b32_t wb_hi = ptlf_isa_b32_zip_hi_i8(w2, w3);
  const ptlf_isa_b8_t m = ptlf_isa_b8_smmla2(ptlf_isa_b8_smmla2(ptlf_isa_b8_set1(INT32_C(0)), x_lo, wa_lo, wb_lo), x_hi, wa_hi, wb_hi);
  const ptlf_isa_b8_t dt = ptlf_isa_b8_zip64_2x2(m);
  return ptlf_isa_b8_add(acc, ptlf_isa_b8_srai(ptlf_isa_b8_mullo(dt, ptlf_isa_b8_combine_lo4(sc0, sc1)), 3));
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_neon_sdot_mac_i8_b8(ptlf_isa_b8_t acc, ptlf_isa_b32_t vx, ptlf_isa_b32_t w, int32_t sc) {
  return ptlf_isa_b8_add(acc, ptlf_isa_b8_mullo(ptlf_isa_b8_sdot_i8(ptlf_isa_b8_set1(INT32_C(0)), vx, w), ptlf_isa_b8_set1(sc)));
}

PTLF_FINLINE ptlf_isa_b32_i32_t ptlf_ext_isa_neon_sdot_mac2x2_i8_b8(ptlf_isa_b32_i32_t acc, ptlf_isa_b32_t vx0, ptlf_isa_b32_t vx1, ptlf_isa_b32_t wa, ptlf_isa_b32_t wb, int32_t sc0a, int32_t sc0b, int32_t sc1a, int32_t sc1b) {
  ptlf_isa_b32_i32_t _t0 = { ptlf_ext_isa_neon_sdot_mac_i8_b8(acc.b32_i32_0, vx0, wa, sc0a), ptlf_ext_isa_neon_sdot_mac_i8_b8(acc.b32_i32_1, vx0, wb, sc0b), ptlf_ext_isa_neon_sdot_mac_i8_b8(acc.b32_i32_2, vx1, wa, sc1a), ptlf_ext_isa_neon_sdot_mac_i8_b8(acc.b32_i32_3, vx1, wb, sc1b) };
  return _t0;
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_swar2_mac_m7_b8(ptlf_isa_b8_t _eta0, ptlf_isa_b32_t _eta1, ptlf_isa_b32_t _eta2, int32_t _eta3) {
  return ptlf_isa_b8_swar2_mac_m7(_eta0, _eta1, _eta2, _eta3);
}

PTLF_FINLINE ptlf_isa_b8_t ptlf_ext_isa_swar2_mac_m9_b8(ptlf_isa_b8_t _eta0, ptlf_isa_b32_i16_t _eta1, ptlf_isa_b32_i16_t _eta2, int32_t _eta3) {
  return ptlf_isa_b8_swar2_mac_m9(_eta0, _eta1, _eta2, _eta3);
}

PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_ext_isa_swar2_mac2_m2_b8(ptlf_isa_b8_pair_t _eta0, ptlf_isa_b32_i16_t _eta1, ptlf_isa_b32_i16_t _eta2, int32_t _eta3, int32_t _eta4) {
  return ptlf_isa_b8_swar2_mac2_m2(_eta0, _eta1, _eta2, _eta3, _eta4);
}

PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_ext_isa_swar2_mac2_m3_b8(ptlf_isa_b8_pair_t _eta0, ptlf_isa_b32_i16_t _eta1, ptlf_isa_b32_i16_t _eta2, int32_t _eta3, int32_t _eta4) {
  return ptlf_isa_b8_swar2_mac2_m3(_eta0, _eta1, _eta2, _eta3, _eta4);
}

PTLF_FINLINE ptlf_isa_b8_pair_t ptlf_ext_isa_swar2_mac2_m5_b8(ptlf_isa_b8_pair_t _eta0, ptlf_isa_b32_i16_t _eta1, ptlf_isa_b32_i32_t _eta2, int32_t _eta3, int32_t _eta4) {
  return ptlf_isa_b8_swar2_mac2_m5(_eta0, _eta1, _eta2, _eta3, _eta4);
}

PTLF_FINLINE int32_t ptlf_ext_isa_oracle_m7_step_b32(int32_t total, int32_t sign, int32_t keep, int32_t sc_blk, ptlf_isa_b32_t a) {
  return ptlf_ext_oracle_block_accum(total, ptlf_isa_b32_oracle_dot_i8(sign, keep, a), sc_blk);
}

/* =====================================================================
 * Hardware AMX-INT8 16x16x32 Tile-Multiply Leaf (_tile_dpbusd)
 * ===================================================================== */
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
typedef struct {
  uint8_t  palette_id;
  uint8_t  start_row;
  uint8_t  reserved_0[14];
  uint16_t colsb[16];
  uint8_t  rows[16];
} ptlf_amx_tilecfg_t;

static __attribute__((unused, target("amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx512vnni")))
void ptlf_isa_amx_gemm_16x16_hw(
    int32_t out_hsum[16][16],
    const uint8_t * a_u8_panel, const int16_t * a_rel_panel,
    const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel,
    size_t nb, int sh_chunk) {
  __attribute__((aligned(64))) ptlf_amx_tilecfg_t cfg;
  ptlf_isa_memset(&cfg, 0, sizeof(cfg));
  cfg.palette_id = 1;
  cfg.rows[0] = 16; cfg.colsb[0] = 64;
  cfg.rows[4] = 16; cfg.colsb[4] = 32;
  cfg.rows[6] = 8;  cfg.colsb[6] = 64;
  _tile_loadconfig(&cfg);
  __m512i tot[16];
  for (int m = 0; m < 16; ++m) tot[m] = _mm512_setzero_si512();
  const __m128i vsh = _mm_cvtsi32_si128(sh_chunk <= 0 ? 0 : (sh_chunk >= 31 ? 31 : sh_chunk));
  for (size_t b0 = 0; b0 < nb; b0 += 16) {
    const size_t bend = (b0 + 16 < nb) ? (b0 + 16) : nb;
    __m512i c[16];
    for (int m = 0; m < 16; ++m) c[m] = _mm512_setzero_si512();
    for (size_t b = b0; b < bend; ++b) {
      __attribute__((aligned(64))) int32_t dot_tile[16][16];
      _tile_zero(0);
      _tile_loadd(4, a_u8_panel  + b * 512, 32);
      _tile_loadd(6, b_amx_panel + b * 512, 64);
      _tile_dpbusd(0, 4, 6);
      _tile_stored(0, dot_tile, 64);
      const __m512i vwsum = _mm512_loadu_si512((const void *)(b_wsum128_panel + b * 16));
      const __m256i vwrel = _mm256_loadu_si256((const __m256i *)(b_rel_panel + b * 16));
      const int16_t * arel = a_rel_panel + b * 16;
      for (int m = 0; m < 16; ++m) {
        const __m512i vdot = _mm512_load_si512((const void *)dot_tile[m]);
        const __m512i vsc  = _mm512_cvtepi16_epi32(_mm256_mulhrs_epi16(vwrel, _mm256_set1_epi16(arel[m])));
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2)
        c[m] = ptlf_ext_isa_amx_epilogue_v32(c[m], vdot, vwsum, vsc);
#else
        c[m] = _mm512_add_epi32(c[m], _mm512_srai_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(vdot, vwsum), vsc), 3));
#endif
      }
    }
    for (int m = 0; m < 16; ++m) tot[m] = _mm512_add_epi32(tot[m], _mm512_sra_epi32(c[m], vsh));
  }
  _tile_release();
  for (int m = 0; m < 16; ++m) _mm512_storeu_si512((void *)out_hsum[m], tot[m]);
}
#endif

PTLF_FINLINE int ptlf_isa_amx_gemm_16x16_fast(
    int32_t out_hsum[16][16],
    const uint8_t * a_u8_panel, const int16_t * a_rel_panel,
    const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel,
    size_t nb, int sh_chunk) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (ptlf_isa_amx_available()) {
    ptlf_isa_amx_gemm_16x16_hw(out_hsum, a_u8_panel, a_rel_panel, b_amx_panel, b_wsum128_panel, b_rel_panel, nb, sh_chunk);
    return 1;
  }
#endif
  ((void)out_hsum); ((void)a_u8_panel); ((void)a_rel_panel);
  ((void)b_amx_panel); ((void)b_wsum128_panel); ((void)b_rel_panel);
  ((void)nb); ((void)sh_chunk);
  return 0;
}

#if defined(__x86_64__) && defined(__AVX2__)
#ifdef __cplusplus
extern "C" {
#endif
extern void ptlf_mc_q8_tile4x1_raw_i8(
    int32_t out_hsum[4], const int8_t * wi8_tile, const int16_t * wrel_tile,
    const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_mc_q8_tile4x2_raw_i8(
    int32_t out_hsum[2][4], const int8_t * wi8_tile, const int16_t * wrel_tile,
    const int8_t * xi8_0, const int16_t * xrel_0,
    const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
extern void ptlf_mc_q8_tile4x1_raw_i16(
    int32_t out_hsum[4], const int16_t * wi16_tile, const int16_t * wrel_tile,
    const int16_t * xi16, const int16_t * xrel, size_t nb, int sh_chunk);
extern void ptlf_mc_q8_tile4x2_raw_i16(
    int32_t out_hsum[2][4], const int16_t * wi16_tile, const int16_t * wrel_tile,
    const int16_t * xi16_0, const int16_t * xrel_0,
    const int16_t * xi16_1, const int16_t * xrel_1, size_t nb, int sh_chunk);
#ifdef __cplusplus
}
#endif
#endif

PTLF_FINLINE int ptlf_isa_tile4x1_raw_i8_fast(
    int32_t out_hsum[4], const int8_t * wi8_tile, const int16_t * wrel_tile,
    const int8_t * xi8, const int16_t * xrel, size_t nb, int sh_chunk) {
#if defined(__x86_64__) && defined(__AVX2__)
  ptlf_mc_q8_tile4x1_raw_i8(out_hsum, wi8_tile, wrel_tile, xi8, xrel, nb, sh_chunk);
  return 1;
#else
  ((void)out_hsum); ((void)wi8_tile); ((void)wrel_tile);
  ((void)xi8); ((void)xrel); ((void)nb); ((void)sh_chunk);
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_tile4x2_raw_i8_fast(
    int32_t out_hsum[2][4], const int8_t * wi8_tile, const int16_t * wrel_tile,
    const int8_t * xi8_0, const int16_t * xrel_0,
    const int8_t * xi8_1, const int16_t * xrel_1, size_t nb, int sh_chunk) {
#if defined(__x86_64__) && defined(__AVX2__)
  ptlf_mc_q8_tile4x2_raw_i8(out_hsum, wi8_tile, wrel_tile, xi8_0, xrel_0, xi8_1, xrel_1, nb, sh_chunk);
  return 1;
#else
  ((void)out_hsum); ((void)wi8_tile); ((void)wrel_tile);
  ((void)xi8_0); ((void)xrel_0); ((void)xi8_1); ((void)xrel_1);
  ((void)nb); ((void)sh_chunk);
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_tile4x1_raw_i16_fast(
    int32_t out_hsum[4], const int16_t * wi16_tile, const int16_t * wrel_tile,
    const int16_t * xi16, const int16_t * xrel, size_t nb, int sh_chunk) {
#if defined(__x86_64__) && defined(__AVX2__)
  ptlf_mc_q8_tile4x1_raw_i16(out_hsum, wi16_tile, wrel_tile, xi16, xrel, nb, sh_chunk);
  return 1;
#else
  ((void)out_hsum); ((void)wi16_tile); ((void)wrel_tile);
  ((void)xi16); ((void)xrel); ((void)nb); ((void)sh_chunk);
  return 0;
#endif
}

PTLF_FINLINE int ptlf_isa_tile4x2_raw_i16_fast(
    int32_t out_hsum[2][4], const int16_t * wi16_tile, const int16_t * wrel_tile,
    const int16_t * xi16_0, const int16_t * xrel_0,
    const int16_t * xi16_1, const int16_t * xrel_1, size_t nb, int sh_chunk) {
#if defined(__x86_64__) && defined(__AVX2__)
  ptlf_mc_q8_tile4x2_raw_i16(out_hsum, wi16_tile, wrel_tile, xi16_0, xrel_0, xi16_1, xrel_1, nb, sh_chunk);
  return 1;
#else
  ((void)out_hsum); ((void)wi16_tile); ((void)wrel_tile);
  ((void)xi16_0); ((void)xrel_0); ((void)xi16_1); ((void)xrel_1);
  ((void)nb); ((void)sh_chunk);
  return 0;
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static __attribute__((unused, target("avx512f,avx512bw,avx512vl,avx512vnni")))
void ptlf_isa_amx_gemv_16x1_hw(
    int32_t out_hsum[16],
    const uint8_t * a_u8, const int16_t * a_rel,
    const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel,
    size_t nb, int sh_chunk) {
  __m512i tot = _mm512_setzero_si512();
  const __m128i vsh = _mm_cvtsi32_si128(sh_chunk <= 0 ? 0 : (sh_chunk >= 31 ? 31 : sh_chunk));
  for (size_t b0 = 0; b0 < nb; b0 += 16) {
    const size_t bend = (b0 + 16 < nb) ? (b0 + 16) : nb;
    __m512i c = _mm512_setzero_si512();
    for (size_t b = b0; b < bend; ++b) {
      const uint8_t * ablk = a_u8 + b * 32;
      const int8_t  * bblk = b_amx_panel + b * 512;
      __m512i vdot = _mm512_setzero_si512();
      for (int kd = 0; kd < 8; ++kd) {
        int32_t a4;
        ptlf_isa_memcpy(&a4, ablk + kd * 4, 4);
        vdot = _mm512_dpbusd_epi32(vdot, _mm512_set1_epi32(a4), _mm512_loadu_si512((const void *)(bblk + kd * 64)));
      }
      const __m512i vwsum = _mm512_loadu_si512((const void *)(b_wsum128_panel + b * 16));
      const __m256i vwrel = _mm256_loadu_si256((const __m256i *)(b_rel_panel + b * 16));
      const __m512i vsc   = _mm512_cvtepi16_epi32(_mm256_mulhrs_epi16(vwrel, _mm256_set1_epi16(a_rel[b])));
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(PTLF_MC_FORCE_AVX2)
      c = ptlf_ext_isa_amx_epilogue_v32(c, vdot, vwsum, vsc);
#else
      c = _mm512_add_epi32(c, _mm512_srai_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(vdot, vwsum), vsc), 3));
#endif
    }
    tot = _mm512_add_epi32(tot, _mm512_sra_epi32(c, vsh));
  }
  _mm512_storeu_si512((void *)out_hsum, tot);
}
#endif

PTLF_FINLINE int ptlf_isa_amx_gemv_16x1_fast(
    int32_t out_hsum[16],
    const uint8_t * a_u8, const int16_t * a_rel,
    const int8_t * b_amx_panel, const int32_t * b_wsum128_panel, const int16_t * b_rel_panel,
    size_t nb, int sh_chunk) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (ptlf_isa_x86_caps() & 2) {
    ptlf_isa_amx_gemv_16x1_hw(out_hsum, a_u8, a_rel, b_amx_panel, b_wsum128_panel, b_rel_panel, nb, sh_chunk);
    return 1;
  }
#endif
  ((void)out_hsum); ((void)a_u8); ((void)a_rel);
  ((void)b_amx_panel); ((void)b_wsum128_panel); ((void)b_rel_panel);
  ((void)nb); ((void)sh_chunk);
  return 0;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static __attribute__((unused, target("avx512f,avx512bw,avx512vl")))
void ptlf_isa_m2_bitnet_gemv_4x1_hw(
    int32_t out_hsum[4],
    const uint32_t * bp_tile, const int16_t * wrel_tile,
    const int8_t * xi8, const int16_t * xrel,
    size_t nb, int sh_chunk) {
  int32_t tot[4] = { 0, 0, 0, 0 };
  const int sh = (sh_chunk <= 0) ? 0 : (sh_chunk >= 31 ? 31 : sh_chunk);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i vones = _mm512_set1_epi16(1);
  for (size_t b0 = 0; b0 < nb; b0 += 16) {
    const size_t bend = (b0 + 16 < nb) ? (b0 + 16) : nb;
    int32_t c[4] = { 0, 0, 0, 0 };
    for (size_t b = b0; b < bend; ++b) {
      const __m256i vx8   = _mm256_loadu_si256((const __m256i *)(xi8 + b * 32));
      const __m512i vx16  = _mm512_cvtepi8_epi16(vx8);
      const __m512i vneg  = _mm512_sub_epi16(vzero, vx16);
      const uint32_t * bp = bp_tile + b * 12;
      const int16_t * wr  = wrel_tile + b * 4;
      const int16_t xr    = xrel[b];
      for (int ri = 0; ri < 4; ++ri) {
        const __mmask32 ms = (__mmask32)bp[ri * 3 + 0];
        const __mmask32 m1 = (__mmask32)bp[ri * 3 + 1];
        const __mmask32 m0 = (__mmask32)bp[ri * 3 + 2];
        const __m512i sx  = _mm512_mask_mov_epi16(vx16, ms, vneg);
        const __m512i v1  = _mm512_maskz_mov_epi16(m1, sx);
        const __m512i v0  = _mm512_maskz_mov_epi16(m0, sx);
        const __m512i s16 = _mm512_add_epi16(_mm512_add_epi16(v1, v1), v0);
        const __m512i d16 = _mm512_madd_epi16(s16, vones);
        const __m256i d8  = _mm256_add_epi32(_mm512_castsi512_si256(d16), _mm512_extracti64x4_epi64(d16, 1));
        const __m128i d4  = _mm_add_epi32(_mm256_castsi256_si128(d8), _mm256_extracti128_si256(d8, 1));
        const __m128i d2  = _mm_add_epi32(d4, _mm_srli_si128(d4, 8));
        const int32_t dot = _mm_cvtsi128_si32(_mm_add_epi32(d2, _mm_srli_si128(d2, 4)));
        const int32_t sc  = ptlf_ext_m_mulhrs_s16((int32_t)wr[ri], (int32_t)xr);
        c[ri] = ptlf_ext_m2_bitnet_epilogue(c[ri], dot, sc);
      }
    }
    for (int ri = 0; ri < 4; ++ri) tot[ri] += (c[ri] >> sh);
  }
  for (int ri = 0; ri < 4; ++ri) out_hsum[ri] = tot[ri];
}
#endif

PTLF_FINLINE int ptlf_isa_m2_bitnet_gemv_4x1_fast(
    int32_t out_hsum[4],
    const uint32_t * bp_tile, const int16_t * wrel_tile,
    const int8_t * xi8, const int16_t * xrel,
    size_t nb, int sh_chunk) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (ptlf_isa_x86_caps() & 2) {
    ptlf_isa_m2_bitnet_gemv_4x1_hw(out_hsum, bp_tile, wrel_tile, xi8, xrel, nb, sh_chunk);
    return 1;
  }
#endif
  ((void)out_hsum); ((void)bp_tile); ((void)wrel_tile);
  ((void)xi8); ((void)xrel); ((void)nb); ((void)sh_chunk);
  return 0;
}

PTLF_FINLINE void ptlf_isa_amx_tdpbusd_chunk(int32_t dot_tiles[][16][16], const uint8_t * a_u8, const int8_t * b_amx, size_t cnt) {
  for (size_t k = 0; k < cnt; ++k) {
    const uint8_t * ablk = a_u8  + k * 512;
    const int8_t  * bblk = b_amx + k * 512;
    for (int m = 0; m < 16; ++m) {
      const uint8_t * am = ablk + m * 32;
      for (int n = 0; n < 16; ++n) {
        int32_t ud = 0;
        for (int kd = 0; kd < 8; ++kd) {
          for (int j = 0; j < 4; ++j) {
            ud += (int32_t)am[kd * 4 + j] * (int32_t)bblk[ptlf_ext_amx_vnni_off(kd, n, j)];
          }
        }
        dot_tiles[k][m][n] = ud;
      }
    }
  }
}

#endif /* PTLF_EXTRACTED_SIMD_H */
