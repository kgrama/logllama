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

static inline ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return _mm512_loadu_si512((const void *)p); }
static inline ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)p)); }
static inline void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { _mm512_storeu_si512((void *)p, v); }
static inline ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return _mm512_set1_epi16((short)(uint16_t)x); }
static inline ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_and_si512(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_or_si512(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_xor_si512(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_andnot_si512(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_adds_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_subs_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_min_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_max_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_add_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_sub_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_mullo_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_mulhi_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_mulhrs_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return _mm512_abs_epi16(a); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  __mmask32 z = _mm512_cmpeq_epi16_mask(b, _mm512_setzero_si512());
  __mmask32 neg = _mm512_cmplt_epi16_mask(b, _mm512_setzero_si512());
  ptlf_isa_v16_t s = _mm512_mask_sub_epi16(a, neg, _mm512_setzero_si512(), a);
  return _mm512_mask_mov_epi16(s, z, _mm512_setzero_si512());
}
#define ptlf_isa_v16_slli(a, n) _mm512_slli_epi16((a), (n))
#define ptlf_isa_v16_srli(a, n) _mm512_srli_epi16((a), (n))
static inline ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm512_movm_epi16(_mm512_cmpeq_epi16_mask(a, b)); }

static inline ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return _mm512_loadu_si512((const void *)p); }
static inline void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { _mm512_storeu_si512((void *)p, v); }
static inline ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return _mm512_set1_epi32(x); }
static inline ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_add_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_sub_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_mullo_epi32(a, b); }
#define ptlf_isa_v32_srai(a, n) _mm512_srai_epi32((a), (n))
#define ptlf_isa_v32_slli(a, n) _mm512_slli_epi32((a), (n))
static inline ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_and_si512(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_or_si512(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_xor_si512(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_min_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_max_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return _mm512_abs_epi32(a); }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_movm_epi32(_mm512_cmpeq_epi32_mask(a, b)); }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm512_movm_epi32(_mm512_cmpgt_epi32_mask(a, b)); }
static inline ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) {
  __mmask16 nz = _mm512_cmpneq_epi32_mask(m, _mm512_setzero_si512());
  return _mm512_mask_mov_epi32(b, nz, a);
}

#elif defined(__AVX2__)
#include <immintrin.h>
#define PTLF_ISA_V16_LANES 16
#define PTLF_ISA_V32_LANES 8
typedef __m256i ptlf_isa_v16_t;
typedef __m256i ptlf_isa_v32_t;

static inline ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p)); }
static inline void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { _mm256_storeu_si256((__m256i *)p, v); }
static inline ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return _mm256_set1_epi16((short)(uint16_t)x); }
static inline ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_and_si256(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_or_si256(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_xor_si256(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_andnot_si256(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_adds_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_subs_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_min_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_max_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_add_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_sub_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_mullo_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_mulhi_epu16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_mulhrs_epi16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return _mm256_abs_epi16(a); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_sign_epi16(a, b); }
#define ptlf_isa_v16_slli(a, n) _mm256_slli_epi16((a), (n))
#define ptlf_isa_v16_srli(a, n) _mm256_srli_epi16((a), (n))
static inline ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return _mm256_cmpeq_epi16(a, b); }

static inline ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { _mm256_storeu_si256((__m256i *)p, v); }
static inline ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return _mm256_set1_epi32(x); }
static inline ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_add_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_sub_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_mullo_epi32(a, b); }
#define ptlf_isa_v32_srai(a, n) _mm256_srai_epi32((a), (n))
#define ptlf_isa_v32_slli(a, n) _mm256_slli_epi32((a), (n))
static inline ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_and_si256(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_or_si256(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_xor_si256(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_min_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_max_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return _mm256_abs_epi32(a); }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_cmpeq_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return _mm256_cmpgt_epi32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) {
  __m256i eq0 = _mm256_cmpeq_epi32(m, _mm256_setzero_si256());
  return _mm256_or_si256(_mm256_and_si256(eq0, b), _mm256_andnot_si256(eq0, a));
}

#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define PTLF_ISA_V16_LANES 8
#define PTLF_ISA_V32_LANES 4
typedef uint16x8_t ptlf_isa_v16_t;
typedef int32x4_t  ptlf_isa_v32_t;

static inline ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return vld1q_u16(p); }
static inline ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return vmovl_u8(vld1_u8(p)); }
static inline void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { vst1q_u16(p, v); }
static inline ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return vdupq_n_u16((uint16_t)x); }
static inline ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vandq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vorrq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return veorq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vbicq_u16(b, a); }
static inline ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vqaddq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vqsubq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vminq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vmaxq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vaddq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vsubq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vmulq_u16(a, b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  return vcombine_u16(vshrn_n_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b)), 16),
                      vshrn_n_u32(vmull_u16(vget_high_u16(a), vget_high_u16(b)), 16));
}
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vreinterpretq_u16_s16(vqrdmulhq_s16(vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(b))); }
static inline ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(a))); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
  int16x8_t sa = vreinterpretq_s16_u16(a), sb = vreinterpretq_s16_u16(b);
  uint16x8_t nz = vmvnq_u16(vceqq_s16(sb, vdupq_n_s16(0)));
  uint16x8_t neg = vcltq_s16(sb, vdupq_n_s16(0));
  return vandq_u16(nz, vreinterpretq_u16_s16(vbslq_s16(neg, vnegq_s16(sa), sa)));
}
#define ptlf_isa_v16_slli(a, n) vshlq_n_u16((a), (n))
#define ptlf_isa_v16_srli(a, n) vshrq_n_u16((a), (n))
static inline ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return vceqq_u16(a, b); }

static inline ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return vld1q_s32(p); }
static inline void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { vst1q_s32(p, v); }
static inline ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return vdupq_n_s32(x); }
static inline ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vaddq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vsubq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vmulq_s32(a, b); }
#define ptlf_isa_v32_srai(a, n) vshrq_n_s32((a), (n))
#define ptlf_isa_v32_slli(a, n) vshlq_n_s32((a), (n))
static inline ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vandq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vorrq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return veorq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vminq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vmaxq_s32(a, b); }
static inline ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return vabsq_s32(a); }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vreinterpretq_s32_u32(vceqq_s32(a, b)); }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return vreinterpretq_s32_u32(vcgtq_s32(a, b)); }
static inline ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) {
  uint32x4_t nz = vmvnq_u32(vceqq_s32(m, vdupq_n_s32(0)));
  return vbslq_s32(nz, a, b);
}

#else
#define PTLF_ISA_V16_LANES 1
#define PTLF_ISA_V32_LANES 1
typedef uint16_t ptlf_isa_v16_t;
typedef int32_t  ptlf_isa_v32_t;

static inline ptlf_isa_v16_t ptlf_isa_v16_loadu(const uint16_t * p) { return *p; }
static inline ptlf_isa_v16_t ptlf_isa_v16_loadu_u8(const uint8_t * p) { return (uint16_t)(*p); }
static inline void ptlf_isa_v16_storeu(uint16_t * p, ptlf_isa_v16_t v) { *p = v; }
static inline ptlf_isa_v16_t ptlf_isa_v16_set1(int32_t x) { return (uint16_t)x; }
static inline ptlf_isa_v16_t ptlf_isa_v16_and(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a & b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_or(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a | b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_xor(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a ^ b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_andnot(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)((uint16_t)(~a) & b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_adds_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { uint32_t s = (uint32_t)a + (uint32_t)b; return (uint16_t)(s > 65535u ? 65535u : s); }
static inline ptlf_isa_v16_t ptlf_isa_v16_subs_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a > b ? (uint16_t)(a - b) : (uint16_t)0; }
static inline ptlf_isa_v16_t ptlf_isa_v16_min_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a < b ? a : b; }
static inline ptlf_isa_v16_t ptlf_isa_v16_max_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a > b ? a : b; }
static inline ptlf_isa_v16_t ptlf_isa_v16_add(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a + b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_sub(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(a - b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mullo(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)((uint32_t)a * (uint32_t)b); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)(((uint32_t)a * (uint32_t)b) >> 16); }
static inline ptlf_isa_v16_t ptlf_isa_v16_mulhrs_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (uint16_t)((((int32_t)(int16_t)a * (int32_t)(int16_t)b) + 16384) >> 15); }
static inline ptlf_isa_v16_t ptlf_isa_v16_abs_s16(ptlf_isa_v16_t a) { return (int16_t)a < 0 ? (uint16_t)(0u - (uint16_t)a) : a; }
static inline ptlf_isa_v16_t ptlf_isa_v16_sign_s16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return (b == 0) ? (uint16_t)0 : (((int16_t)b < 0) ? (uint16_t)(0u - (uint16_t)a) : a); }
#define ptlf_isa_v16_slli(a, n) ((uint16_t)(((uint32_t)(a) << (unsigned)(n)) & 0xffffu))
#define ptlf_isa_v16_srli(a, n) ((uint16_t)((uint32_t)(a) >> (unsigned)(n)))
static inline ptlf_isa_v16_t ptlf_isa_v16_cmpeq(ptlf_isa_v16_t a, ptlf_isa_v16_t b) { return a == b ? (uint16_t)0xffffu : (uint16_t)0; }

static inline ptlf_isa_v32_t ptlf_isa_v32_loadu(const int32_t * p) { return *p; }
static inline void ptlf_isa_v32_storeu(int32_t * p, ptlf_isa_v32_t v) { *p = v; }
static inline ptlf_isa_v32_t ptlf_isa_v32_set1(int32_t x) { return x; }
static inline ptlf_isa_v32_t ptlf_isa_v32_add(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a + b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_sub(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a - b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_mullo(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a * b; }
#define ptlf_isa_v32_srai(a, n) ptlf_ext_asr((a), (n))
#define ptlf_isa_v32_slli(a, n) ptlf_ext_lsl((a), (n))
static inline ptlf_isa_v32_t ptlf_isa_v32_and(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a & b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_or(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a | b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_xor(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a ^ b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_min(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a < b ? a : b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_max(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a > b ? a : b; }
static inline ptlf_isa_v32_t ptlf_isa_v32_abs(ptlf_isa_v32_t a) { return a < 0 ? -a : a; }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpeq(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a == b ? -1 : 0; }
static inline ptlf_isa_v32_t ptlf_isa_v32_cmpgt(ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return a > b ? -1 : 0; }
static inline ptlf_isa_v32_t ptlf_isa_v32_select(ptlf_isa_v32_t m, ptlf_isa_v32_t a, ptlf_isa_v32_t b) { return m == 0 ? b : a; }
#endif

static inline ptlf_isa_v16_t ptlf_ext_isa_p16_neg_v16(ptlf_isa_v16_t c) {
  const ptlf_isa_v16_t r = ptlf_isa_v16_and(c, ptlf_isa_v16_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_v16_t zmask = ptlf_isa_v16_cmpeq(r, ptlf_isa_v16_set1(INT32_C(0)));
  return ptlf_isa_v16_andnot(zmask, ptlf_isa_v16_xor(c, ptlf_isa_v16_set1(ptlf_ext_p16_SIGN())));
}

static inline ptlf_isa_v16_t ptlf_ext_isa_p16_relu_v16(ptlf_isa_v16_t c) {
  const ptlf_isa_v16_t pos_mask = ptlf_isa_v16_cmpeq(ptlf_isa_v16_and(c, ptlf_isa_v16_set1(ptlf_ext_p16_SIGN())), ptlf_isa_v16_set1(INT32_C(0)));
  return ptlf_isa_v16_and(c, pos_mask);
}

static inline ptlf_isa_v16_t ptlf_ext_isa_p16_mul_v16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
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

static inline ptlf_isa_v16_t ptlf_ext_isa_p16_div_v16(ptlf_isa_v16_t a, ptlf_isa_v16_t b) {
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

static inline ptlf_isa_v16_t ptlf_ext_isa_m32_mixed_rel_prod_v16(ptlf_isa_v16_t lvls_w, ptlf_isa_v16_t stride_w, ptlf_isa_v16_t lvls_a, ptlf_isa_v16_t stride_a, ptlf_isa_v16_t qw, ptlf_isa_v16_t qa) {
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

static inline ptlf_isa_v32_t ptlf_ext_isa_mant_poly3_v32(ptlf_isa_v32_t k) {
  const ptlf_isa_v32_t t1 = ptlf_isa_v32_add(ptlf_isa_v32_srai(ptlf_isa_v32_mullo(ptlf_isa_v32_set1(INT32_C(87)), k), 8), ptlf_isa_v32_set1(INT32_C(388)));
  const ptlf_isa_v32_t t2 = ptlf_isa_v32_add(ptlf_isa_v32_srai(ptlf_isa_v32_mullo(t1, k), 8), ptlf_isa_v32_set1(INT32_C(1244)));
  return ptlf_isa_v32_add(ptlf_isa_v32_set1(INT32_C(2048)), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(t2, k), ptlf_isa_v32_set1(INT32_C(128))), 8));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_scale_down_binexp_v32(ptlf_isa_v32_t s, ptlf_isa_v32_t d) {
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

static inline ptlf_isa_v32_t ptlf_ext_isa_rot32_quant_mag_v32(ptlf_isa_v32_t abs_x, ptlf_isa_v32_t rec0) {
  return ptlf_isa_v32_min(ptlf_isa_v32_set1(INT32_C(127)), ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(abs_x, rec0), ptlf_isa_v32_set1(INT32_C(16384))), 15));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m_quant_lin_mag_v32(ptlf_isa_v32_t lvls, ptlf_isa_v32_t abs_x, ptlf_isa_v32_t rec0) {
  return ptlf_isa_v32_min(lvls, ptlf_isa_v32_srai(ptlf_isa_v32_add(ptlf_isa_v32_mullo(abs_x, rec0), ptlf_isa_v32_set1(INT32_C(131072))), 18));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_acc_norm1_sum_v32(ptlf_isa_v32_t sum) {
  const ptlf_isa_v32_t m_hi = ptlf_isa_v32_cmpgt(ptlf_isa_v32_abs(sum), ptlf_isa_v32_set1(INT32_C(1048575)));
  return ptlf_isa_v32_select(m_hi, ptlf_isa_v32_srai(ptlf_isa_v32_mullo(ptlf_isa_v32_srai(sum, 1), ptlf_isa_v32_set1(INT32_C(1113))), 10), sum);
}

static inline ptlf_isa_v32_t ptlf_ext_isa_acc_norm1_q_v32(ptlf_isa_v32_t sum, ptlf_isa_v32_t q) {
  const ptlf_isa_v32_t m_hi = ptlf_isa_v32_cmpgt(ptlf_isa_v32_abs(sum), ptlf_isa_v32_set1(INT32_C(1048575)));
  return ptlf_isa_v32_select(m_hi, ptlf_isa_v32_add(q, ptlf_isa_v32_set1(INT32_C(1))), q);
}

static inline ptlf_isa_v16_t ptlf_ext_isa_m_comb_scale_v16(ptlf_isa_v16_t w_rel, ptlf_isa_v16_t x_rel) {
  return ptlf_isa_v16_and(ptlf_isa_v16_mulhrs_s16(w_rel, x_rel), ptlf_isa_v16_set1(ptlf_ext_u16_MAX()));
}

static inline ptlf_isa_v16_t ptlf_ext_isa_m8_to_i8_v16(ptlf_isa_v16_t x) {
  const ptlf_isa_v16_t ax = ptlf_isa_v16_abs_s16(x);
  const ptlf_isa_v16_t m = ptlf_isa_v16_mulhi_u16(ptlf_isa_v16_add(ptlf_isa_v16_mullo(ax, ptlf_isa_v16_set1(INT32_C(127))), ptlf_isa_v16_set1(INT32_C(128))), ptlf_isa_v16_set1(INT32_C(257)));
  return ptlf_isa_v16_sign_s16(m, x);
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m_rel_scale_v32(ptlf_isa_v32_t q_max_u, ptlf_isa_v32_t c) {
  const ptlf_isa_v32_t r = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_v32_t k = ptlf_isa_v32_and(r, ptlf_isa_v32_set1(INT32_C(255)));
  const ptlf_isa_v32_t d = ptlf_isa_v32_sub(q_max_u, ptlf_isa_v32_srai(r, 8));
  const ptlf_isa_v32_t m = ptlf_ext_isa_mant_poly3_v32(k);
  const ptlf_isa_v32_t sc = ptlf_isa_v32_slli(ptlf_ext_isa_scale_down_binexp_v32(m, d), 1);
  return ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(r, ptlf_isa_v32_set1(INT32_C(0))), sc, ptlf_isa_v32_set1(INT32_C(0)));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_rot_fx_v32(ptlf_isa_v32_t q_max_u, ptlf_isa_v32_t c) {
  const ptlf_isa_v32_t r = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(ptlf_ext_p16_CMAX()));
  const ptlf_isa_v32_t k = ptlf_isa_v32_and(r, ptlf_isa_v32_set1(INT32_C(255)));
  const ptlf_isa_v32_t d = ptlf_isa_v32_sub(q_max_u, ptlf_isa_v32_srai(r, 8));
  const ptlf_isa_v32_t m = ptlf_ext_isa_mant_poly3_v32(k);
  const ptlf_isa_v32_t v = ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(r, ptlf_isa_v32_set1(INT32_C(0))), ptlf_ext_isa_scale_down_binexp_v32(m, d), ptlf_isa_v32_set1(INT32_C(0)));
  const ptlf_isa_v32_t neg = ptlf_isa_v32_and(c, ptlf_isa_v32_set1(ptlf_ext_p16_SIGN()));
  return ptlf_isa_v32_select(neg, ptlf_isa_v32_sub(ptlf_isa_v32_set1(INT32_C(0)), v), v);
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m_quant_signed_v32(ptlf_isa_v32_t lvls, ptlf_isa_v32_t x, ptlf_isa_v32_t rec0) {
  const ptlf_isa_v32_t mag = ptlf_ext_isa_m_quant_lin_mag_v32(lvls, ptlf_isa_v32_abs(x), rec0);
  return ptlf_isa_v32_select(ptlf_isa_v32_cmpgt(ptlf_isa_v32_set1(INT32_C(0)), x), ptlf_isa_v32_sub(ptlf_isa_v32_set1(INT32_C(0)), mag), mag);
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m_q8_mac_lane_v32(ptlf_isa_v32_t acc, ptlf_isa_v32_t dot4, ptlf_isa_v32_t sc) {
  return ptlf_isa_v32_add(acc, ptlf_isa_v32_mullo(dot4, sc));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m10_u0_v32(ptlf_isa_v32_t w) {
  return ptlf_isa_v32_sub(ptlf_isa_v32_xor(ptlf_isa_v32_and(w, ptlf_isa_v32_set1(INT32_C(1023))), ptlf_isa_v32_set1(INT32_C(512))), ptlf_isa_v32_set1(INT32_C(512)));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m10_u1_v32(ptlf_isa_v32_t w) {
  return ptlf_ext_isa_m10_u0_v32(ptlf_isa_v32_srai(w, 10));
}

static inline ptlf_isa_v32_t ptlf_ext_isa_m10_u2_v32(ptlf_isa_v32_t w) {
  return ptlf_ext_isa_m10_u0_v32(ptlf_isa_v32_srai(w, 20));
}

#endif /* PTLF_EXTRACTED_SIMD_H */
