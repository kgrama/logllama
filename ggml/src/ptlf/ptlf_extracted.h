/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_extracted.h -- Pure-integer C99 kernels extracted from Rocq.
 *
 * AUTO-GENERATED via: Rocq Extraction -> OCaml -> ocaml_to_c.ml -> C99.
 * DO NOT EDIT BY HAND. Regenerate with: sh docs/ptlf-spec/emit_ocaml_c.sh
 * ===================================================================== */
#ifndef PTLF_EXTRACTED_H
#define PTLF_EXTRACTED_H

#include <stdint.h>

typedef struct { int32_t fst; int32_t snd; } ptlf_ext_pair2_t;
typedef struct { ptlf_ext_pair2_t fst; int32_t snd; } ptlf_ext_pair3_t;
typedef struct { ptlf_ext_pair3_t fst; int32_t snd; } ptlf_ext_pair4_t;

static inline int32_t ptlf_ext_abs(int32_t a) {
  return a < 0 ? -a : a;
}

static inline int32_t ptlf_ext_min(int32_t a, int32_t b) {
  return a < b ? a : b;
}

static inline int32_t ptlf_ext_max(int32_t a, int32_t b) {
  return a > b ? a : b;
}

static inline int32_t ptlf_ext_z_to_nat(int32_t z) {
  return z <= 0 ? 0 : z;
}

/* Floor division matching Coq Z.div (returns 0 when b == 0). */
static inline int32_t ptlf_ext_zdiv(int32_t a, int32_t b) {
  if (b == 0) return 0;
  int32_t q = a / b;
  int32_t r = a % b;
  if (r != 0 && ((a < 0) != (b < 0))) q -= 1;
  return q;
}

/* Floor modulo matching Coq Z.modulo (returns 0 when b == 0). */
static inline int32_t ptlf_ext_zmod(int32_t a, int32_t b) {
  if (b == 0) return 0;
  int32_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

/* Integer power matching Coq Z.pow (returns 0 when e < 0). */
static inline int32_t ptlf_ext_zpow(int32_t b, int32_t e) {
  if (e < 0) return 0;
  int32_t acc = 1;
  int32_t x = b;
  uint32_t n = (uint32_t)e;
  while (n != 0) {
    if (n & 1u) acc *= x;
    x *= x;
    n >>= 1u;
  }
  return acc;
}

/* Arithmetic right shift matching Coq Z.shiftr (UB-free in C99). */
static inline int32_t ptlf_ext_asr(int32_t a, int32_t n) {
  if (n <= 0) return a;
  if (n >= 31) return a < 0 ? -1 : 0;
  uint32_t s = (uint32_t)n;
  return a >= 0 ? (int32_t)((uint32_t)a >> s)
                : (int32_t)(~((~(uint32_t)a) >> s));
}

static inline int32_t ptlf_ext_lsl(int32_t a, int32_t n) {
  if (n <= 0) return a;
  if (n >= 32) return 0;
  return (int32_t)((uint32_t)a << (uint32_t)n);
}

static inline int ptlf_ext_testbit(int32_t a, int32_t n) {
  if (n < 0) return 0;
  return (ptlf_ext_asr(a, n) & 1) != 0;
}

static inline int32_t ptlf_ext_pTLF_BIAS16_Z(void) {
  return INT32_C(16384);
}

static inline int32_t ptlf_ext_pTLF_CMAX16_Z(void) {
  return INT32_C(32767);
}

static inline int32_t ptlf_ext_pTLF_CUTOFF_Z(void) {
  return INT32_C(14);
}

static inline int32_t ptlf_ext_p16_mul_r_z(int32_t r1, int32_t r2) {
  if (((r1 == INT32_C(0)) || (r2 == INT32_C(0)))) {
    return INT32_C(0);
  } else {
    return ptlf_ext_min(ptlf_ext_pTLF_CMAX16_Z(), ptlf_ext_max(INT32_C(1), ((r1 + r2) - ptlf_ext_pTLF_BIAS16_Z())));
  }
}

static inline int32_t ptlf_ext_mant_poly3(int32_t k) {
  const int32_t t1 = (ptlf_ext_zdiv((INT32_C(87) * k), INT32_C(256)) + INT32_C(388));
  const int32_t t2 = (ptlf_ext_zdiv((t1 * k), INT32_C(256)) + INT32_C(1244));
  return (INT32_C(2048) + ptlf_ext_zdiv(((t2 * k) + INT32_C(128)), INT32_C(256)));
}

static inline int32_t ptlf_ext_scale_down_binexp(int32_t s, int32_t d) {
  if ((d < INT32_C(0))) {
    return s;
  } else {
    if ((ptlf_ext_pTLF_CUTOFF_Z() <= d)) {
      return INT32_C(0);
    } else {
      const int32_t s1 = ((ptlf_ext_testbit(d, INT32_C(0))) ? (ptlf_ext_asr((s * INT32_C(1113)), INT32_C(11))) : (s));
      const int32_t s2 = ((ptlf_ext_testbit(d, INT32_C(1))) ? (ptlf_ext_asr((s1 * INT32_C(605)), INT32_C(11))) : (s1));
      const int32_t s3 = ((ptlf_ext_testbit(d, INT32_C(2))) ? (ptlf_ext_asr((s2 * INT32_C(179)), INT32_C(11))) : (s2));
      if (ptlf_ext_testbit(d, INT32_C(3))) {
        return ptlf_ext_asr((s3 * INT32_C(16)), INT32_C(11));
      } else {
        return s3;
      }
    }
  }
}

static inline int32_t ptlf_ext_inv_q_binexp(int32_t d) {
  return ptlf_ext_scale_down_binexp(INT32_C(2048), d);
}

static inline ptlf_ext_pair2_t ptlf_ext_acc_norm1(int32_t sum, int32_t q) {
  if ((INT32_C(1048576) <= ptlf_ext_abs(sum))) {
    ptlf_ext_pair2_t _t0 = { ptlf_ext_asr((ptlf_ext_asr(sum, INT32_C(1)) * INT32_C(1113)), INT32_C(10)), (q + INT32_C(1)) };
    return _t0;
  } else {
    ptlf_ext_pair2_t _t1 = { sum, q };
    return _t1;
  }
}

static inline ptlf_ext_pair2_t ptlf_ext_acc_merge_vec_step(int32_t acc_sum, int32_t acc_q, int32_t cs, int32_t cq) {
  if ((cs == INT32_C(0))) {
    ptlf_ext_pair2_t _t0 = { acc_sum, acc_q };
    return _t0;
  } else {
    if ((acc_sum == INT32_C(0))) {
      return ptlf_ext_acc_norm1(cs, cq);
    } else {
      const int32_t q_new = ptlf_ext_max(acc_q, cq);
      const int32_t s_acc = ptlf_ext_scale_down_binexp(acc_sum, (q_new - acc_q));
      const int32_t s_c = ptlf_ext_scale_down_binexp(cs, (q_new - cq));
      const int32_t sum1 = (s_acc + s_c);
      const ptlf_ext_pair2_t _t1 = ptlf_ext_acc_norm1(sum1, q_new);
      const int32_t sum2 = _t1.fst;
      const int32_t q2 = _t1.snd;
      return ptlf_ext_acc_norm1(sum2, q2);
    }
  }
}

static inline ptlf_ext_pair4_t ptlf_ext_transpose4x4_hsum(int32_t a0, int32_t a1, int32_t a2, int32_t a3, int32_t b0, int32_t b1, int32_t b2, int32_t b3, int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
  ptlf_ext_pair2_t _t0 = { a0, b0 };
  ptlf_ext_pair3_t _t1 = { _t0, c0 };
  ptlf_ext_pair4_t _t2 = { _t1, d0 };
  const ptlf_ext_pair4_t col0 = _t2;
  ptlf_ext_pair2_t _t3 = { a1, b1 };
  ptlf_ext_pair3_t _t4 = { _t3, c1 };
  ptlf_ext_pair4_t _t5 = { _t4, d1 };
  const ptlf_ext_pair4_t col1 = _t5;
  ptlf_ext_pair2_t _t6 = { a2, b2 };
  ptlf_ext_pair3_t _t7 = { _t6, c2 };
  ptlf_ext_pair4_t _t8 = { _t7, d2 };
  const ptlf_ext_pair4_t col2 = _t8;
  ptlf_ext_pair2_t _t9 = { a3, b3 };
  ptlf_ext_pair3_t _t10 = { _t9, c3 };
  ptlf_ext_pair4_t _t11 = { _t10, d3 };
  const ptlf_ext_pair4_t col3 = _t11;
  const ptlf_ext_pair3_t p = col0.fst;
  const int32_t x3 = col0.snd;
  const ptlf_ext_pair2_t p0 = p.fst;
  const int32_t x2 = p.snd;
  const int32_t x0 = p0.fst;
  const int32_t x1 = p0.snd;
  const ptlf_ext_pair3_t p1 = col1.fst;
  const int32_t y3 = col1.snd;
  const ptlf_ext_pair2_t p2 = p1.fst;
  const int32_t y2 = p1.snd;
  const int32_t y0 = p2.fst;
  const int32_t y1 = p2.snd;
  const ptlf_ext_pair3_t p3 = col2.fst;
  const int32_t z3 = col2.snd;
  const ptlf_ext_pair2_t p4 = p3.fst;
  const int32_t z2 = p3.snd;
  const int32_t z0 = p4.fst;
  const int32_t z1 = p4.snd;
  const ptlf_ext_pair3_t p5 = col3.fst;
  const int32_t w3 = col3.snd;
  const ptlf_ext_pair2_t p6 = p5.fst;
  const int32_t w2 = p5.snd;
  const int32_t w0 = p6.fst;
  const int32_t w1 = p6.snd;
  ptlf_ext_pair2_t _t12 = { ((x0 + y0) + (z0 + w0)), ((x1 + y1) + (z1 + w1)) };
  ptlf_ext_pair3_t _t13 = { _t12, ((x2 + y2) + (z2 + w2)) };
  ptlf_ext_pair4_t _t14 = { _t13, ((x3 + y3) + (z3 + w3)) };
  return _t14;
}

static inline int32_t ptlf_ext_rot32_quant_rec(int32_t max_abs) {
  return ptlf_ext_zdiv(((INT32_C(127) * INT32_C(32768)) + ptlf_ext_asr(max_abs, INT32_C(1))), max_abs);
}

static inline int32_t ptlf_ext_rot32_quant_mag(int32_t abs_x, int32_t rec0) {
  return ptlf_ext_min(INT32_C(127), ptlf_ext_asr(((abs_x * rec0) + INT32_C(16384)), INT32_C(15)));
}

static inline int32_t ptlf_ext_hmodes_corr_k(int32_t b) {
  if ((b <= INT32_C(3))) {
    return INT32_C(4);
  } else {
    return INT32_C(0);
  }
}

static inline int32_t ptlf_ext_rUNGS16(void) {
  return INT32_C(256);
}

static inline int32_t ptlf_ext_bIAS16(void) {
  return INT32_C(16384);
}

static inline int32_t ptlf_ext_sIGN16(void) {
  return INT32_C(32768);
}

static inline int32_t ptlf_ext_cODE_MAX16(void) {
  return INT32_C(32767);
}

static inline int32_t ptlf_ext_p16_q(int32_t e) {
  return (ptlf_ext_zdiv((e + ptlf_ext_bIAS16()), ptlf_ext_rUNGS16()) - ptlf_ext_zdiv(ptlf_ext_bIAS16(), ptlf_ext_rUNGS16()));
}

static inline int32_t ptlf_ext_p16_k(int32_t e) {
  return (e - (ptlf_ext_p16_q(e) * ptlf_ext_rUNGS16()));
}

static inline int32_t ptlf_ext_code_r(int32_t c) {
  return (c & ptlf_ext_cODE_MAX16());
}

static inline int ptlf_ext_code_neg(int32_t c) {
  return (!(((c & ptlf_ext_sIGN16()) == INT32_C(0))));
}

static inline int32_t ptlf_ext_div_rnd(int32_t num, int32_t den) {
  return ptlf_ext_zdiv(((INT32_C(2) * num) + den), (INT32_C(2) * den));
}

static inline int32_t ptlf_ext_p16_neg(int32_t c) {
  if ((ptlf_ext_code_r(c) == INT32_C(0))) {
    return INT32_C(0);
  } else {
    return ((c & INT32_C(65535)) ^ ptlf_ext_sIGN16());
  }
}

static inline int32_t ptlf_ext_aDD_CUTOFF(void) {
  return INT32_C(14);
}

static inline ptlf_ext_pair3_t ptlf_ext_trib_int_triple(int32_t n0) {
  if (n0 == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { INT32_C(0), INT32_C(0) };
    ptlf_ext_pair3_t _t1 = { _t0, INT32_C(1) };
    return _t1;
  } else {
    const int32_t n_p = (n0 - INT32_C(1));
    const ptlf_ext_pair3_t _t2 = ptlf_ext_trib_int_triple(n_p);
    const ptlf_ext_pair2_t p = _t2.fst;
    const int32_t c = _t2.snd;
    const int32_t a = p.fst;
    const int32_t b = p.snd;
    ptlf_ext_pair2_t _t3 = { b, c };
    ptlf_ext_pair3_t _t4 = { _t3, ((a + b) + c) };
    return _t4;
  }
}

static inline int32_t ptlf_ext_trib_int(int32_t n0) {
  if ((n0 < INT32_C(2))) {
    return INT32_C(0);
  } else {
    const ptlf_ext_pair3_t _t0 = ptlf_ext_trib_int_triple(ptlf_ext_z_to_nat((n0 - INT32_C(2))));
    const ptlf_ext_pair2_t p = _t0.fst;
    const int32_t a = p.fst;
    return a;
  }
}

static inline int32_t ptlf_ext_tRIB_BASE_M(void) {
  return INT32_C(18);
}

static inline int32_t ptlf_ext_trib_mant_val(int32_t d, int32_t k) {
  const int32_t tm = ptlf_ext_trib_int((ptlf_ext_tRIB_BASE_M() - d));
  const int32_t tm1 = ptlf_ext_trib_int(((ptlf_ext_tRIB_BASE_M() + INT32_C(1)) - d));
  return ((ptlf_ext_rUNGS16() * tm) + (k * (tm1 - tm)));
}

static inline ptlf_ext_pair2_t ptlf_ext_trib_norm_hi(int32_t fuel, int32_t m, int32_t q, int32_t s) {
  if (fuel == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { m, q };
    return _t0;
  } else {
    const int32_t f_p = (fuel - INT32_C(1));
    if (((ptlf_ext_rUNGS16() * ptlf_ext_trib_int((m + INT32_C(1)))) <= s)) {
      return ptlf_ext_trib_norm_hi(f_p, (m + INT32_C(1)), (q + INT32_C(1)), s);
    } else {
      ptlf_ext_pair2_t _t1 = { m, q };
      return _t1;
    }
  }
}

static inline ptlf_ext_pair2_t ptlf_ext_trib_norm_lo(int32_t fuel, int32_t m, int32_t q, int32_t s) {
  if (fuel == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { m, q };
    return _t0;
  } else {
    const int32_t f_p = (fuel - INT32_C(1));
    if ((s < (ptlf_ext_rUNGS16() * ptlf_ext_trib_int(m)))) {
      return ptlf_ext_trib_norm_lo(f_p, (m - INT32_C(1)), (q - INT32_C(1)), s);
    } else {
      ptlf_ext_pair2_t _t1 = { m, q };
      return _t1;
    }
  }
}

static inline int32_t ptlf_ext_trib_pack(int neg, int32_t q1, int32_t s) {
  const ptlf_ext_pair2_t _t0 = ptlf_ext_trib_norm_hi(INT32_C(2), ptlf_ext_tRIB_BASE_M(), q1, s);
  const int32_t m1 = _t0.fst;
  const int32_t q_hi = _t0.snd;
  const ptlf_ext_pair2_t _t1 = ptlf_ext_trib_norm_lo(INT32_C(14), m1, q_hi, s);
  const int32_t mn = _t1.fst;
  const int32_t qn = _t1.snd;
  const int32_t tm = ptlf_ext_trib_int(mn);
  const int32_t step = (ptlf_ext_trib_int((mn + INT32_C(1))) - tm);
  const int32_t k_raw = (((step <= INT32_C(0))) ? (INT32_C(0)) : (ptlf_ext_div_rnd((s - (ptlf_ext_rUNGS16() * tm)), step)));
  const int32_t k = (((k_raw < INT32_C(0))) ? (INT32_C(0)) : ((((ptlf_ext_rUNGS16() < k_raw)) ? (ptlf_ext_rUNGS16()) : (k_raw))));
  const int32_t r_raw = (((qn * ptlf_ext_rUNGS16()) + k) + ptlf_ext_bIAS16());
  const int32_t r = (((r_raw < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_raw)) ? (ptlf_ext_cODE_MAX16()) : (r_raw))));
  if (neg) {
    return (ptlf_ext_sIGN16() | r);
  } else {
    return r;
  }
}

static inline int32_t ptlf_ext_p16_combine_ge(int neg1, int32_t r1, int same_sign, int32_t r2) {
  if (((!(same_sign)) && (r1 == r2))) {
    return INT32_C(0);
  } else {
    const int32_t e1 = (r1 - ptlf_ext_bIAS16());
    const int32_t e2 = (r2 - ptlf_ext_bIAS16());
    const int32_t q1 = ptlf_ext_p16_q(e1);
    const int32_t k1 = ptlf_ext_p16_k(e1);
    const int32_t q2 = ptlf_ext_p16_q(e2);
    const int32_t k2 = ptlf_ext_p16_k(e2);
    const int32_t d = (q1 - q2);
    if ((ptlf_ext_aDD_CUTOFF() <= d)) {
      if (neg1) {
        return (ptlf_ext_sIGN16() | r1);
      } else {
        return r1;
      }
    } else {
      const int32_t v1 = ptlf_ext_trib_mant_val(INT32_C(0), k1);
      const int32_t v2 = ptlf_ext_trib_mant_val(d, k2);
      const int32_t s = ((same_sign) ? ((v1 + v2)) : ((v1 - v2)));
      return ptlf_ext_trib_pack(neg1, q1, s);
    }
  }
}

static inline int32_t ptlf_ext_p16_add(int32_t c1, int32_t c2) {
  const int32_t r1 = ptlf_ext_code_r(c1);
  const int32_t r2 = ptlf_ext_code_r(c2);
  if ((r1 == INT32_C(0))) {
    if ((r2 == INT32_C(0))) {
      return INT32_C(0);
    } else {
      return (c2 & INT32_C(65535));
    }
  } else {
    if ((r2 == INT32_C(0))) {
      return (c1 & INT32_C(65535));
    } else {
      const int n1 = ptlf_ext_code_neg(c1);
      const int n2 = ptlf_ext_code_neg(c2);
      const int same = (n1 == n2);
      if ((r2 <= r1)) {
        return ptlf_ext_p16_combine_ge(n1, r1, same, r2);
      } else {
        return ptlf_ext_p16_combine_ge(n2, r2, same, r1);
      }
    }
  }
}

static inline int32_t ptlf_ext_p16_sub(int32_t c1, int32_t c2) {
  return ptlf_ext_p16_add(c1, ptlf_ext_p16_neg(c2));
}

static inline int32_t ptlf_ext_p16_shift_rung(int32_t dq, int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if ((r == INT32_C(0))) {
    return INT32_C(0);
  } else {
    const int32_t r_p = (r + (dq * ptlf_ext_rUNGS16()));
    const int32_t rc = (((r_p < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_p)) ? (ptlf_ext_cODE_MAX16()) : (r_p))));
    if (ptlf_ext_code_neg(c)) {
      return (ptlf_ext_sIGN16() | rc);
    } else {
      return rc;
    }
  }
}

static inline int32_t ptlf_ext_had_trib_exp(int32_t k) {
  if (k == INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t n0 = (k - INT32_C(1));
    if (n0 == INT32_C(0)) {
      return INT32_C(1);
    } else {
      const int32_t n1 = (n0 - INT32_C(1));
      if (n1 == INT32_C(0)) {
        return INT32_C(1);
      } else {
        const int32_t n2 = (n1 - INT32_C(1));
        if (n2 == INT32_C(0)) {
          return INT32_C(2);
        } else {
          const int32_t n3 = (n2 - INT32_C(1));
          if (n3 == INT32_C(0)) {
            return INT32_C(2);
          } else {
            return INT32_C(3);
          }
        }
      }
    }
  }
}

static inline int32_t ptlf_ext_had_trib_corr_code(int32_t k) {
  if (k == INT32_C(0)) {
    return INT32_C(16384);
  } else {
    const int32_t n0 = (k - INT32_C(1));
    if (n0 == INT32_C(0)) {
      return INT32_C(16595);
    } else {
      const int32_t n1 = (n0 - INT32_C(1));
      if (n1 == INT32_C(0)) {
        return INT32_C(16297);
      } else {
        const int32_t n2 = (n1 - INT32_C(1));
        if (n2 == INT32_C(0)) {
          return INT32_C(16515);
        } else {
          const int32_t n3 = (n2 - INT32_C(1));
          if (n3 == INT32_C(0)) {
            return INT32_C(16224);
          } else {
            return INT32_C(16448);
          }
        }
      }
    }
  }
}

static inline int32_t ptlf_ext_m32_T2_STEP(void) {
  return INT32_C(16);
}

static inline int32_t ptlf_ext_m32_levels(int32_t b) {
  return (ptlf_ext_zpow(INT32_C(2), b) - INT32_C(1));
}

static inline int32_t ptlf_ext_m32_stride(int32_t b) {
  return (ptlf_ext_m32_T2_STEP() * ptlf_ext_zpow(INT32_C(2), (INT32_C(7) - b)));
}

static inline int32_t ptlf_ext_m32_t2_pow(int32_t b, int32_t j) {
  return ((ptlf_ext_m32_levels(b) - j) * ptlf_ext_zpow(INT32_C(2), (INT32_C(7) - b)));
}

typedef struct { int m32_neg; int32_t m32_mag; } ptlf_ext_m32_elem_t;

static inline ptlf_ext_m32_elem_t ptlf_ext_m32_quant_elem(int32_t b, int32_t s_B, int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if (((s_B <= INT32_C(0)) || (r == INT32_C(0)))) {
    ptlf_ext_m32_elem_t _t0 = { 0, INT32_C(0) };
    return _t0;
  } else {
    const int32_t delta = (((s_B <= r)) ? (INT32_C(0)) : ((s_B - r)));
    const int32_t idx = ptlf_ext_div_rnd(delta, ptlf_ext_m32_stride(b));
    const int32_t lvls = ptlf_ext_m32_levels(b);
    if ((lvls <= idx)) {
      ptlf_ext_m32_elem_t _t1 = { 0, INT32_C(0) };
      return _t1;
    } else {
      ptlf_ext_m32_elem_t _t2 = { ptlf_ext_code_neg(c), (lvls - idx) };
      return _t2;
    }
  }
}

static inline int32_t ptlf_ext_m32_dequant_elem(int32_t b, int32_t s_B, ptlf_ext_m32_elem_t q) {
  if (((s_B <= INT32_C(0)) || (q.m32_mag <= INT32_C(0)))) {
    return INT32_C(0);
  } else {
    const int32_t lvls = ptlf_ext_m32_levels(b);
    const int32_t j = (((lvls < q.m32_mag)) ? (lvls) : (q.m32_mag));
    const int32_t r_p = (s_B - ((lvls - j) * ptlf_ext_m32_stride(b)));
    const int32_t rc = (((r_p < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_p)) ? (ptlf_ext_cODE_MAX16()) : (r_p))));
    if (q.m32_neg) {
      return (ptlf_ext_sIGN16() | rc);
    } else {
      return rc;
    }
  }
}

static inline int32_t ptlf_ext_p16_relu(int32_t c) {
  if (ptlf_ext_code_neg(c)) {
    return INT32_C(0);
  } else {
    return (c & INT32_C(65535));
  }
}

static inline int ptlf_ext_p16_le_signed(int32_t a, int32_t b) {
  const int32_t ra = ptlf_ext_code_r(a);
  const int32_t rb = ptlf_ext_code_r(b);
  if ((ra == INT32_C(0))) {
    return ((!(ptlf_ext_code_neg(b))) || (rb == INT32_C(0)));
  } else {
    if ((rb == INT32_C(0))) {
      return ptlf_ext_code_neg(a);
    } else {
      if (ptlf_ext_code_neg(a)) {
        if (ptlf_ext_code_neg(b)) {
          return (rb <= ra);
        } else {
          return 1;
        }
      } else {
        if (ptlf_ext_code_neg(b)) {
          return 0;
        } else {
          return (ra <= rb);
        }
      }
    }
  }
}

static inline int32_t ptlf_ext_p16_max_signed(int32_t a, int32_t b) {
  if (ptlf_ext_p16_le_signed(a, b)) {
    return b;
  } else {
    return a;
  }
}

static inline int32_t ptlf_ext_mask_pos(int32_t x) {
  return (((INT32_C(0) < x)) ? INT32_C(1) : INT32_C(0));
}

static inline int32_t ptlf_ext_bselect(int32_t m, int32_t a, int32_t b) {
  return ((m * a) + ((INT32_C(1) - m) * b));
}

static inline int32_t ptlf_ext_m32_mixed_rel_prod(int32_t b_w, int32_t b_a, ptlf_ext_m32_elem_t qw, ptlf_ext_m32_elem_t qa) {
  const int32_t jw = qw.m32_mag;
  const int32_t ja = qa.m32_mag;
  const int32_t nz = (ptlf_ext_mask_pos(jw) * ptlf_ext_mask_pos(ja));
  const int32_t dw = ((ptlf_ext_m32_levels(b_w) - jw) * ptlf_ext_m32_stride(b_w));
  const int32_t da = ((ptlf_ext_m32_levels(b_a) - ja) * ptlf_ext_m32_stride(b_a));
  const int32_t r_raw = (ptlf_ext_bIAS16() - (dw + da));
  const int32_t r = ptlf_ext_bselect((((INT32_C(1) <= r_raw)) ? INT32_C(1) : INT32_C(0)), r_raw, INT32_C(1));
  const int32_t signed_v = ptlf_ext_bselect((((qw.m32_neg != qa.m32_neg)) ? INT32_C(1) : INT32_C(0)), (ptlf_ext_sIGN16() | r), r);
  return (nz * signed_v);
}

#endif /* PTLF_EXTRACTED_H */
