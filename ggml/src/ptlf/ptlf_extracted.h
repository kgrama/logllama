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

static inline int32_t ptlf_ext_nth(int32_t idx, const int32_t * tbl, int32_t len, int32_t def) {
  return (idx >= 0 && idx < len) ? tbl[idx] : def;
}

/* UB-free 32-bit unsigned modular lane primitives matching u32_* in ptlf_pure_log.v */
static inline int32_t ptlf_ext_u32_add(int32_t a, int32_t b) {
  return (int32_t)((uint32_t)a + (uint32_t)b);
}

static inline int32_t ptlf_ext_u32_sub(int32_t a, int32_t b) {
  return (int32_t)((uint32_t)a - (uint32_t)b);
}

static inline int32_t ptlf_ext_u32_mul(int32_t a, int32_t b) {
  return (int32_t)((uint32_t)a * (uint32_t)b);
}

static inline int32_t ptlf_ext_u32_shr(int32_t a, int32_t n) {
  if (n <= 0) return a;
  if (n >= 32) return 0;
  return (int32_t)((uint32_t)a >> (uint32_t)n);
}

static inline int32_t ptlf_ext_u32_div(int32_t a, int32_t b) {
  if (b <= 0) return 0;
  return (int32_t)((uint32_t)a / (uint32_t)b);
}

static inline int32_t ptlf_ext_u32_mod(int32_t a, int32_t b) {
  if (b <= 0) return 0;
  return (int32_t)((uint32_t)a % (uint32_t)b);
}

#ifndef PTLF_FINLINE
#if defined(__GNUC__) || defined(__clang__)
#define PTLF_FINLINE static inline __attribute__((always_inline, unused))
#elif defined(_MSC_VER)
#define PTLF_FINLINE static __forceinline
#else
#define PTLF_FINLINE static inline
#endif
#endif

PTLF_FINLINE int32_t ptlf_ext_pTLF_BIAS16_Z(void) {
  return INT32_C(16384);
}

PTLF_FINLINE int32_t ptlf_ext_pTLF_CMAX16_Z(void) {
  return INT32_C(32767);
}

PTLF_FINLINE int32_t ptlf_ext_pTLF_CUTOFF_Z(void) {
  return INT32_C(14);
}

PTLF_FINLINE int32_t ptlf_ext_p16_mul_r_z(int32_t r1, int32_t r2) {
  if ((r1 == INT32_C(0)) || (r2 == INT32_C(0))) {
    return INT32_C(0);
  } else {
    return ptlf_ext_min(ptlf_ext_pTLF_CMAX16_Z(), ptlf_ext_max(INT32_C(1), ((r1 + r2) - ptlf_ext_pTLF_BIAS16_Z())));
  }
}

PTLF_FINLINE int32_t ptlf_ext_mant_poly3(int32_t k) {
  const int32_t t1 = (ptlf_ext_zdiv((INT32_C(87) * k), INT32_C(256)) + INT32_C(388));
  const int32_t t2 = (ptlf_ext_zdiv((t1 * k), INT32_C(256)) + INT32_C(1244));
  return (INT32_C(2048) + ptlf_ext_zdiv(((t2 * k) + INT32_C(128)), INT32_C(256)));
}

PTLF_FINLINE int32_t ptlf_ext_scale_down_binexp(int32_t s, int32_t d) {
  if (d < INT32_C(0)) {
    return s;
  } else {
    if (ptlf_ext_pTLF_CUTOFF_Z() <= d) {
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

PTLF_FINLINE int32_t ptlf_ext_inv_q_binexp(int32_t d) {
  return ptlf_ext_scale_down_binexp(INT32_C(2048), d);
}

PTLF_FINLINE ptlf_ext_pair2_t ptlf_ext_acc_norm1(int32_t sum, int32_t q) {
  if (INT32_C(1048576) <= ptlf_ext_abs(sum)) {
    ptlf_ext_pair2_t _t0 = { ptlf_ext_asr((ptlf_ext_asr(sum, INT32_C(1)) * INT32_C(1113)), INT32_C(10)), (q + INT32_C(1)) };
    return _t0;
  } else {
    ptlf_ext_pair2_t _t1 = { sum, q };
    return _t1;
  }
}

PTLF_FINLINE ptlf_ext_pair2_t ptlf_ext_acc_merge_vec_step(int32_t acc_sum, int32_t acc_q, int32_t cs, int32_t cq) {
  if (cs == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { acc_sum, acc_q };
    return _t0;
  } else {
    if (acc_sum == INT32_C(0)) {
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

PTLF_FINLINE ptlf_ext_pair4_t ptlf_ext_transpose4x4_hsum(int32_t a0, int32_t a1, int32_t a2, int32_t a3, int32_t b0, int32_t b1, int32_t b2, int32_t b3, int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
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

PTLF_FINLINE int32_t ptlf_ext_rot32_quant_rec(int32_t max_abs) {
  return ptlf_ext_zdiv(((INT32_C(127) * INT32_C(32768)) + ptlf_ext_asr(max_abs, INT32_C(1))), max_abs);
}

PTLF_FINLINE int32_t ptlf_ext_rot32_quant_mag(int32_t abs_x, int32_t rec0) {
  return ptlf_ext_min(INT32_C(127), ptlf_ext_asr(((abs_x * rec0) + INT32_C(16384)), INT32_C(15)));
}

PTLF_FINLINE int32_t ptlf_ext_hmodes_corr_k(int32_t b) {
  if (b <= INT32_C(3)) {
    return INT32_C(4);
  } else {
    if (b <= INT32_C(5)) {
      return INT32_C(2);
    } else {
      return INT32_C(0);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_rUNGS16(void) {
  return INT32_C(256);
}

PTLF_FINLINE int32_t ptlf_ext_bIAS16(void) {
  return INT32_C(16384);
}

PTLF_FINLINE int32_t ptlf_ext_sIGN16(void) {
  return INT32_C(32768);
}

PTLF_FINLINE int32_t ptlf_ext_cODE_MAX16(void) {
  return INT32_C(32767);
}

PTLF_FINLINE int32_t ptlf_ext_p16_q(int32_t e) {
  return (ptlf_ext_zdiv((e + ptlf_ext_bIAS16()), ptlf_ext_rUNGS16()) - ptlf_ext_zdiv(ptlf_ext_bIAS16(), ptlf_ext_rUNGS16()));
}

PTLF_FINLINE int32_t ptlf_ext_p16_k(int32_t e) {
  return (e - (ptlf_ext_p16_q(e) * ptlf_ext_rUNGS16()));
}

PTLF_FINLINE int32_t ptlf_ext_code_r(int32_t c) {
  return (c & ptlf_ext_cODE_MAX16());
}

PTLF_FINLINE int ptlf_ext_code_neg(int32_t c) {
  return (!(((c & ptlf_ext_sIGN16()) == INT32_C(0))));
}

PTLF_FINLINE int32_t ptlf_ext_div_rnd(int32_t num, int32_t den) {
  return ptlf_ext_zdiv(((INT32_C(2) * num) + den), (INT32_C(2) * den));
}

PTLF_FINLINE int32_t ptlf_ext_p16_neg(int32_t c) {
  if (ptlf_ext_code_r(c) == INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ((c & INT32_C(65535)) ^ ptlf_ext_sIGN16());
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_shift_rung(int32_t dq, int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if (r == INT32_C(0)) {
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

PTLF_FINLINE int32_t ptlf_ext_had_trib_exp(int32_t k) {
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

PTLF_FINLINE int32_t ptlf_ext_m32_T2_STEP(void) {
  return INT32_C(16);
}

PTLF_FINLINE int32_t ptlf_ext_m32_levels(int32_t b) {
  return (ptlf_ext_zpow(INT32_C(2), b) - INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_m32_stride(int32_t b) {
  return (ptlf_ext_m32_T2_STEP() * ptlf_ext_zpow(INT32_C(2), (INT32_C(7) - b)));
}

PTLF_FINLINE int32_t ptlf_ext_m32_t2_pow(int32_t b, int32_t j) {
  return ((ptlf_ext_m32_levels(b) - j) * ptlf_ext_zpow(INT32_C(2), (INT32_C(7) - b)));
}

typedef struct { int m32_neg; int32_t m32_mag; } ptlf_ext_m32_elem_t;

PTLF_FINLINE ptlf_ext_m32_elem_t ptlf_ext_m32_quant_elem(int32_t b, int32_t s_B, int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if ((s_B <= INT32_C(0)) || (r == INT32_C(0))) {
    ptlf_ext_m32_elem_t _t0 = { 0, INT32_C(0) };
    return _t0;
  } else {
    const int32_t delta = (((s_B <= r)) ? (INT32_C(0)) : ((s_B - r)));
    const int32_t idx = ptlf_ext_div_rnd(delta, ptlf_ext_m32_stride(b));
    const int32_t lvls = ptlf_ext_m32_levels(b);
    if (lvls <= idx) {
      ptlf_ext_m32_elem_t _t1 = { 0, INT32_C(0) };
      return _t1;
    } else {
      ptlf_ext_m32_elem_t _t2 = { ptlf_ext_code_neg(c), (lvls - idx) };
      return _t2;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m32_dequant_elem(int32_t b, int32_t s_B, ptlf_ext_m32_elem_t q) {
  if ((s_B <= INT32_C(0)) || (q.m32_mag <= INT32_C(0))) {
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

PTLF_FINLINE int32_t ptlf_ext_oNE16(void) {
  return ptlf_ext_bIAS16();
}

PTLF_FINLINE int32_t ptlf_ext_p16_relu(int32_t c) {
  if (ptlf_ext_code_neg(c)) {
    return INT32_C(0);
  } else {
    return (c & INT32_C(65535));
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_sqrt(int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if ((r == INT32_C(0)) || ptlf_ext_code_neg(c)) {
    return INT32_C(0);
  } else {
    const int32_t e_p = ptlf_ext_zdiv((r - ptlf_ext_bIAS16()), INT32_C(2));
    const int32_t r_p = (ptlf_ext_bIAS16() + e_p);
    if (r_p < INT32_C(1)) {
      return INT32_C(1);
    } else {
      if (ptlf_ext_cODE_MAX16() < r_p) {
        return ptlf_ext_cODE_MAX16();
      } else {
        return r_p;
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_rsqrt(int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if ((r == INT32_C(0)) || ptlf_ext_code_neg(c)) {
    return INT32_C(0);
  } else {
    const int32_t e_p = (-(ptlf_ext_zdiv((r - ptlf_ext_bIAS16()), INT32_C(2))));
    const int32_t r_p = (ptlf_ext_bIAS16() + e_p);
    if (r_p < INT32_C(1)) {
      return INT32_C(1);
    } else {
      if (ptlf_ext_cODE_MAX16() < r_p) {
        return ptlf_ext_cODE_MAX16();
      } else {
        return r_p;
      }
    }
  }
}

PTLF_FINLINE int ptlf_ext_p16_le_signed(int32_t a, int32_t b) {
  const int32_t ra = ptlf_ext_code_r(a);
  const int32_t rb = ptlf_ext_code_r(b);
  if (ra == INT32_C(0)) {
    return ((!(ptlf_ext_code_neg(b))) || (rb == INT32_C(0)));
  } else {
    if (rb == INT32_C(0)) {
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

PTLF_FINLINE int32_t ptlf_ext_p16_max_signed(int32_t a, int32_t b) {
  if (ptlf_ext_p16_le_signed(a, b)) {
    return b;
  } else {
    return a;
  }
}

PTLF_FINLINE int32_t ptlf_ext_mask_pos(int32_t x) {
  return (((INT32_C(0) < x)) ? INT32_C(1) : INT32_C(0));
}

PTLF_FINLINE int32_t ptlf_ext_bselect(int32_t m, int32_t a, int32_t b) {
  return ((m * a) + ((INT32_C(1) - m) * b));
}

PTLF_FINLINE int32_t ptlf_ext_m32_mixed_rel_prod(int32_t b_w, int32_t b_a, ptlf_ext_m32_elem_t qw, ptlf_ext_m32_elem_t qa) {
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

PTLF_FINLINE int32_t ptlf_ext_p16_LOG1P_LUT_N(void) {
  return INT32_C(2826);
}

static const int32_t ptlf_ext_tbl_p16_log1p_lut_vals[2826] = {
  INT32_C(291), INT32_C(291), INT32_C(290), INT32_C(290), INT32_C(289), INT32_C(289), INT32_C(288), INT32_C(288), INT32_C(287), INT32_C(287), INT32_C(286), INT32_C(286), INT32_C(285), INT32_C(285), INT32_C(284), INT32_C(284),
  INT32_C(283), INT32_C(283), INT32_C(282), INT32_C(282), INT32_C(281), INT32_C(281), INT32_C(280), INT32_C(280), INT32_C(279), INT32_C(279), INT32_C(278), INT32_C(278), INT32_C(277), INT32_C(277), INT32_C(276), INT32_C(276),
  INT32_C(275), INT32_C(275), INT32_C(275), INT32_C(274), INT32_C(274), INT32_C(273), INT32_C(273), INT32_C(272), INT32_C(272), INT32_C(271), INT32_C(271), INT32_C(270), INT32_C(270), INT32_C(269), INT32_C(269), INT32_C(268),
  INT32_C(268), INT32_C(267), INT32_C(267), INT32_C(266), INT32_C(266), INT32_C(266), INT32_C(265), INT32_C(265), INT32_C(264), INT32_C(264), INT32_C(263), INT32_C(263), INT32_C(262), INT32_C(262), INT32_C(261), INT32_C(261),
  INT32_C(260), INT32_C(260), INT32_C(259), INT32_C(259), INT32_C(259), INT32_C(258), INT32_C(258), INT32_C(257), INT32_C(257), INT32_C(256), INT32_C(256), INT32_C(255), INT32_C(255), INT32_C(254), INT32_C(254), INT32_C(254),
  INT32_C(253), INT32_C(253), INT32_C(252), INT32_C(252), INT32_C(251), INT32_C(251), INT32_C(250), INT32_C(250), INT32_C(249), INT32_C(249), INT32_C(249), INT32_C(248), INT32_C(248), INT32_C(247), INT32_C(247), INT32_C(246),
  INT32_C(246), INT32_C(245), INT32_C(245), INT32_C(245), INT32_C(244), INT32_C(244), INT32_C(243), INT32_C(243), INT32_C(242), INT32_C(242), INT32_C(242), INT32_C(241), INT32_C(241), INT32_C(240), INT32_C(240), INT32_C(239),
  INT32_C(239), INT32_C(238), INT32_C(238), INT32_C(238), INT32_C(237), INT32_C(237), INT32_C(236), INT32_C(236), INT32_C(235), INT32_C(235), INT32_C(235), INT32_C(234), INT32_C(234), INT32_C(233), INT32_C(233), INT32_C(232),
  INT32_C(232), INT32_C(232), INT32_C(231), INT32_C(231), INT32_C(230), INT32_C(230), INT32_C(230), INT32_C(229), INT32_C(229), INT32_C(228), INT32_C(228), INT32_C(227), INT32_C(227), INT32_C(227), INT32_C(226), INT32_C(226),
  INT32_C(225), INT32_C(225), INT32_C(225), INT32_C(224), INT32_C(224), INT32_C(223), INT32_C(223), INT32_C(222), INT32_C(222), INT32_C(222), INT32_C(221), INT32_C(221), INT32_C(220), INT32_C(220), INT32_C(220), INT32_C(219),
  INT32_C(219), INT32_C(218), INT32_C(218), INT32_C(218), INT32_C(217), INT32_C(217), INT32_C(216), INT32_C(216), INT32_C(216), INT32_C(215), INT32_C(215), INT32_C(214), INT32_C(214), INT32_C(214), INT32_C(213), INT32_C(213),
  INT32_C(212), INT32_C(212), INT32_C(212), INT32_C(211), INT32_C(211), INT32_C(210), INT32_C(210), INT32_C(210), INT32_C(209), INT32_C(209), INT32_C(208), INT32_C(208), INT32_C(208), INT32_C(207), INT32_C(207), INT32_C(206),
  INT32_C(206), INT32_C(206), INT32_C(205), INT32_C(205), INT32_C(205), INT32_C(204), INT32_C(204), INT32_C(203), INT32_C(203), INT32_C(203), INT32_C(202), INT32_C(202), INT32_C(201), INT32_C(201), INT32_C(201), INT32_C(200),
  INT32_C(200), INT32_C(200), INT32_C(199), INT32_C(199), INT32_C(198), INT32_C(198), INT32_C(198), INT32_C(197), INT32_C(197), INT32_C(197), INT32_C(196), INT32_C(196), INT32_C(195), INT32_C(195), INT32_C(195), INT32_C(194),
  INT32_C(194), INT32_C(194), INT32_C(193), INT32_C(193), INT32_C(192), INT32_C(192), INT32_C(192), INT32_C(191), INT32_C(191), INT32_C(191), INT32_C(190), INT32_C(190), INT32_C(190), INT32_C(189), INT32_C(189), INT32_C(188),
  INT32_C(188), INT32_C(188), INT32_C(187), INT32_C(187), INT32_C(187), INT32_C(186), INT32_C(186), INT32_C(186), INT32_C(185), INT32_C(185), INT32_C(185), INT32_C(184), INT32_C(184), INT32_C(183), INT32_C(183), INT32_C(183),
  INT32_C(182), INT32_C(182), INT32_C(182), INT32_C(181), INT32_C(181), INT32_C(181), INT32_C(180), INT32_C(180), INT32_C(180), INT32_C(179), INT32_C(179), INT32_C(179), INT32_C(178), INT32_C(178), INT32_C(178), INT32_C(177),
  INT32_C(177), INT32_C(176), INT32_C(176), INT32_C(176), INT32_C(175), INT32_C(175), INT32_C(175), INT32_C(174), INT32_C(174), INT32_C(174), INT32_C(173), INT32_C(173), INT32_C(173), INT32_C(172), INT32_C(172), INT32_C(172),
  INT32_C(171), INT32_C(171), INT32_C(171), INT32_C(170), INT32_C(170), INT32_C(170), INT32_C(169), INT32_C(169), INT32_C(169), INT32_C(168), INT32_C(168), INT32_C(168), INT32_C(167), INT32_C(167), INT32_C(167), INT32_C(166),
  INT32_C(166), INT32_C(166), INT32_C(165), INT32_C(165), INT32_C(165), INT32_C(164), INT32_C(164), INT32_C(164), INT32_C(164), INT32_C(163), INT32_C(163), INT32_C(163), INT32_C(162), INT32_C(162), INT32_C(162), INT32_C(161),
  INT32_C(161), INT32_C(161), INT32_C(160), INT32_C(160), INT32_C(160), INT32_C(159), INT32_C(159), INT32_C(159), INT32_C(158), INT32_C(158), INT32_C(158), INT32_C(157), INT32_C(157), INT32_C(157), INT32_C(157), INT32_C(156),
  INT32_C(156), INT32_C(156), INT32_C(155), INT32_C(155), INT32_C(155), INT32_C(154), INT32_C(154), INT32_C(154), INT32_C(153), INT32_C(153), INT32_C(153), INT32_C(153), INT32_C(152), INT32_C(152), INT32_C(152), INT32_C(151),
  INT32_C(151), INT32_C(151), INT32_C(150), INT32_C(150), INT32_C(150), INT32_C(150), INT32_C(149), INT32_C(149), INT32_C(149), INT32_C(148), INT32_C(148), INT32_C(148), INT32_C(147), INT32_C(147), INT32_C(147), INT32_C(147),
  INT32_C(146), INT32_C(146), INT32_C(146), INT32_C(145), INT32_C(145), INT32_C(145), INT32_C(145), INT32_C(144), INT32_C(144), INT32_C(144), INT32_C(143), INT32_C(143), INT32_C(143), INT32_C(142), INT32_C(142), INT32_C(142),
  INT32_C(142), INT32_C(141), INT32_C(141), INT32_C(141), INT32_C(140), INT32_C(140), INT32_C(140), INT32_C(140), INT32_C(139), INT32_C(139), INT32_C(139), INT32_C(139), INT32_C(138), INT32_C(138), INT32_C(138), INT32_C(137),
  INT32_C(137), INT32_C(137), INT32_C(137), INT32_C(136), INT32_C(136), INT32_C(136), INT32_C(135), INT32_C(135), INT32_C(135), INT32_C(135), INT32_C(134), INT32_C(134), INT32_C(134), INT32_C(134), INT32_C(133), INT32_C(133),
  INT32_C(133), INT32_C(132), INT32_C(132), INT32_C(132), INT32_C(132), INT32_C(131), INT32_C(131), INT32_C(131), INT32_C(131), INT32_C(130), INT32_C(130), INT32_C(130), INT32_C(129), INT32_C(129), INT32_C(129), INT32_C(129),
  INT32_C(128), INT32_C(128), INT32_C(128), INT32_C(128), INT32_C(127), INT32_C(127), INT32_C(127), INT32_C(127), INT32_C(126), INT32_C(126), INT32_C(126), INT32_C(126), INT32_C(125), INT32_C(125), INT32_C(125), INT32_C(125),
  INT32_C(124), INT32_C(124), INT32_C(124), INT32_C(124), INT32_C(123), INT32_C(123), INT32_C(123), INT32_C(122), INT32_C(122), INT32_C(122), INT32_C(122), INT32_C(121), INT32_C(121), INT32_C(121), INT32_C(121), INT32_C(120),
  INT32_C(120), INT32_C(120), INT32_C(120), INT32_C(119), INT32_C(119), INT32_C(119), INT32_C(119), INT32_C(119), INT32_C(118), INT32_C(118), INT32_C(118), INT32_C(118), INT32_C(117), INT32_C(117), INT32_C(117), INT32_C(117),
  INT32_C(116), INT32_C(116), INT32_C(116), INT32_C(116), INT32_C(115), INT32_C(115), INT32_C(115), INT32_C(115), INT32_C(114), INT32_C(114), INT32_C(114), INT32_C(114), INT32_C(113), INT32_C(113), INT32_C(113), INT32_C(113),
  INT32_C(112), INT32_C(112), INT32_C(112), INT32_C(112), INT32_C(112), INT32_C(111), INT32_C(111), INT32_C(111), INT32_C(111), INT32_C(110), INT32_C(110), INT32_C(110), INT32_C(110), INT32_C(109), INT32_C(109), INT32_C(109),
  INT32_C(109), INT32_C(109), INT32_C(108), INT32_C(108), INT32_C(108), INT32_C(108), INT32_C(107), INT32_C(107), INT32_C(107), INT32_C(107), INT32_C(107), INT32_C(106), INT32_C(106), INT32_C(106), INT32_C(106), INT32_C(105),
  INT32_C(105), INT32_C(105), INT32_C(105), INT32_C(105), INT32_C(104), INT32_C(104), INT32_C(104), INT32_C(104), INT32_C(103), INT32_C(103), INT32_C(103), INT32_C(103), INT32_C(103), INT32_C(102), INT32_C(102), INT32_C(102),
  INT32_C(102), INT32_C(101), INT32_C(101), INT32_C(101), INT32_C(101), INT32_C(101), INT32_C(100), INT32_C(100), INT32_C(100), INT32_C(100), INT32_C(100), INT32_C(99), INT32_C(99), INT32_C(99), INT32_C(99), INT32_C(99),
  INT32_C(98), INT32_C(98), INT32_C(98), INT32_C(98), INT32_C(97), INT32_C(97), INT32_C(97), INT32_C(97), INT32_C(97), INT32_C(96), INT32_C(96), INT32_C(96), INT32_C(96), INT32_C(96), INT32_C(95), INT32_C(95),
  INT32_C(95), INT32_C(95), INT32_C(95), INT32_C(94), INT32_C(94), INT32_C(94), INT32_C(94), INT32_C(94), INT32_C(93), INT32_C(93), INT32_C(93), INT32_C(93), INT32_C(93), INT32_C(92), INT32_C(92), INT32_C(92),
  INT32_C(92), INT32_C(92), INT32_C(91), INT32_C(91), INT32_C(91), INT32_C(91), INT32_C(91), INT32_C(90), INT32_C(90), INT32_C(90), INT32_C(90), INT32_C(90), INT32_C(90), INT32_C(89), INT32_C(89), INT32_C(89),
  INT32_C(89), INT32_C(89), INT32_C(88), INT32_C(88), INT32_C(88), INT32_C(88), INT32_C(88), INT32_C(87), INT32_C(87), INT32_C(87), INT32_C(87), INT32_C(87), INT32_C(86), INT32_C(86), INT32_C(86), INT32_C(86),
  INT32_C(86), INT32_C(86), INT32_C(85), INT32_C(85), INT32_C(85), INT32_C(85), INT32_C(85), INT32_C(84), INT32_C(84), INT32_C(84), INT32_C(84), INT32_C(84), INT32_C(84), INT32_C(83), INT32_C(83), INT32_C(83),
  INT32_C(83), INT32_C(83), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(81), INT32_C(81), INT32_C(81), INT32_C(81), INT32_C(81), INT32_C(81), INT32_C(80), INT32_C(80),
  INT32_C(80), INT32_C(80), INT32_C(80), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(77),
  INT32_C(77), INT32_C(77), INT32_C(77), INT32_C(77), INT32_C(77), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(75), INT32_C(75), INT32_C(75), INT32_C(75), INT32_C(75),
  INT32_C(75), INT32_C(74), INT32_C(74), INT32_C(74), INT32_C(74), INT32_C(74), INT32_C(74), INT32_C(74), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(72), INT32_C(72),
  INT32_C(72), INT32_C(72), INT32_C(72), INT32_C(72), INT32_C(71), INT32_C(71), INT32_C(71), INT32_C(71), INT32_C(71), INT32_C(71), INT32_C(71), INT32_C(70), INT32_C(70), INT32_C(70), INT32_C(70), INT32_C(70),
  INT32_C(70), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(68), INT32_C(68), INT32_C(68), INT32_C(68), INT32_C(68), INT32_C(68), INT32_C(67), INT32_C(67),
  INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(65), INT32_C(65), INT32_C(65), INT32_C(65),
  INT32_C(65), INT32_C(65), INT32_C(65), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(63), INT32_C(63), INT32_C(63), INT32_C(63), INT32_C(63), INT32_C(63),
  INT32_C(63), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61),
  INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(58),
  INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(56),
  INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(54),
  INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53),
  INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(51),
  INT32_C(51), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(49),
  INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(47),
  INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(45),
  INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44),
  INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(42), INT32_C(42),
  INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41),
  INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(39), INT32_C(39),
  INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38),
  INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37),
  INT32_C(37), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(35), INT32_C(35), INT32_C(35),
  INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34),
  INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33),
  INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32),
  INT32_C(32), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(30),
  INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(29), INT32_C(29), INT32_C(29),
  INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28),
  INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27),
  INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26),
  INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(25), INT32_C(25), INT32_C(25),
  INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(24), INT32_C(24),
  INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24),
  INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23),
  INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22),
  INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21),
  INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20),
  INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20),
  INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19),
  INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18),
  INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(17),
  INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17),
  INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16),
  INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16),
  INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15),
  INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(14),
  INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14),
  INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(13), INT32_C(13),
  INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13),
  INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(12),
  INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12),
  INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12),
  INT32_C(12), INT32_C(12), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11),
  INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11),
  INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10),
  INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10),
  INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10),
  INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9),
  INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9),
  INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9),
  INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8),
  INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8),
  INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8),
  INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(0)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_log1p_lut_vals(void) {
  return ptlf_ext_tbl_p16_log1p_lut_vals;
}

PTLF_FINLINE int32_t ptlf_ext_p16_LOG1M_LUT_N(void) {
  return INT32_C(2826);
}

static const int32_t ptlf_ext_tbl_p16_log1m_lut_vals[2826] = {
  INT32_C(32767), INT32_C(2538), INT32_C(2247), INT32_C(2078), INT32_C(1957), INT32_C(1864), INT32_C(1788), INT32_C(1724), INT32_C(1668), INT32_C(1619), INT32_C(1575), INT32_C(1536), INT32_C(1500), INT32_C(1467), INT32_C(1436), INT32_C(1407),
  INT32_C(1381), INT32_C(1356), INT32_C(1332), INT32_C(1310), INT32_C(1289), INT32_C(1269), INT32_C(1250), INT32_C(1232), INT32_C(1214), INT32_C(1198), INT32_C(1182), INT32_C(1166), INT32_C(1152), INT32_C(1137), INT32_C(1124), INT32_C(1110),
  INT32_C(1098), INT32_C(1085), INT32_C(1073), INT32_C(1061), INT32_C(1050), INT32_C(1039), INT32_C(1028), INT32_C(1018), INT32_C(1008), INT32_C(998), INT32_C(988), INT32_C(979), INT32_C(970), INT32_C(961), INT32_C(952), INT32_C(943),
  INT32_C(935), INT32_C(927), INT32_C(919), INT32_C(911), INT32_C(903), INT32_C(896), INT32_C(889), INT32_C(881), INT32_C(874), INT32_C(867), INT32_C(860), INT32_C(854), INT32_C(847), INT32_C(841), INT32_C(834), INT32_C(828),
  INT32_C(822), INT32_C(816), INT32_C(810), INT32_C(804), INT32_C(799), INT32_C(793), INT32_C(787), INT32_C(782), INT32_C(776), INT32_C(771), INT32_C(766), INT32_C(761), INT32_C(756), INT32_C(751), INT32_C(746), INT32_C(741),
  INT32_C(736), INT32_C(731), INT32_C(727), INT32_C(722), INT32_C(718), INT32_C(713), INT32_C(709), INT32_C(704), INT32_C(700), INT32_C(696), INT32_C(691), INT32_C(687), INT32_C(683), INT32_C(679), INT32_C(675), INT32_C(671),
  INT32_C(667), INT32_C(663), INT32_C(660), INT32_C(656), INT32_C(652), INT32_C(648), INT32_C(645), INT32_C(641), INT32_C(637), INT32_C(634), INT32_C(630), INT32_C(627), INT32_C(623), INT32_C(620), INT32_C(617), INT32_C(613),
  INT32_C(610), INT32_C(607), INT32_C(604), INT32_C(600), INT32_C(597), INT32_C(594), INT32_C(591), INT32_C(588), INT32_C(585), INT32_C(582), INT32_C(579), INT32_C(576), INT32_C(573), INT32_C(570), INT32_C(567), INT32_C(564),
  INT32_C(562), INT32_C(559), INT32_C(556), INT32_C(553), INT32_C(551), INT32_C(548), INT32_C(545), INT32_C(543), INT32_C(540), INT32_C(537), INT32_C(535), INT32_C(532), INT32_C(530), INT32_C(527), INT32_C(525), INT32_C(522),
  INT32_C(520), INT32_C(517), INT32_C(515), INT32_C(512), INT32_C(510), INT32_C(508), INT32_C(505), INT32_C(503), INT32_C(501), INT32_C(499), INT32_C(496), INT32_C(494), INT32_C(492), INT32_C(490), INT32_C(487), INT32_C(485),
  INT32_C(483), INT32_C(481), INT32_C(479), INT32_C(477), INT32_C(474), INT32_C(472), INT32_C(470), INT32_C(468), INT32_C(466), INT32_C(464), INT32_C(462), INT32_C(460), INT32_C(458), INT32_C(456), INT32_C(454), INT32_C(452),
  INT32_C(450), INT32_C(449), INT32_C(447), INT32_C(445), INT32_C(443), INT32_C(441), INT32_C(439), INT32_C(437), INT32_C(435), INT32_C(434), INT32_C(432), INT32_C(430), INT32_C(428), INT32_C(427), INT32_C(425), INT32_C(423),
  INT32_C(421), INT32_C(420), INT32_C(418), INT32_C(416), INT32_C(414), INT32_C(413), INT32_C(411), INT32_C(409), INT32_C(408), INT32_C(406), INT32_C(405), INT32_C(403), INT32_C(401), INT32_C(400), INT32_C(398), INT32_C(397),
  INT32_C(395), INT32_C(393), INT32_C(392), INT32_C(390), INT32_C(389), INT32_C(387), INT32_C(386), INT32_C(384), INT32_C(383), INT32_C(381), INT32_C(380), INT32_C(378), INT32_C(377), INT32_C(376), INT32_C(374), INT32_C(373),
  INT32_C(371), INT32_C(370), INT32_C(368), INT32_C(367), INT32_C(366), INT32_C(364), INT32_C(363), INT32_C(361), INT32_C(360), INT32_C(359), INT32_C(357), INT32_C(356), INT32_C(355), INT32_C(353), INT32_C(352), INT32_C(351),
  INT32_C(349), INT32_C(348), INT32_C(347), INT32_C(346), INT32_C(344), INT32_C(343), INT32_C(342), INT32_C(341), INT32_C(339), INT32_C(338), INT32_C(337), INT32_C(336), INT32_C(334), INT32_C(333), INT32_C(332), INT32_C(331),
  INT32_C(330), INT32_C(328), INT32_C(327), INT32_C(326), INT32_C(325), INT32_C(324), INT32_C(323), INT32_C(321), INT32_C(320), INT32_C(319), INT32_C(318), INT32_C(317), INT32_C(316), INT32_C(315), INT32_C(314), INT32_C(312),
  INT32_C(311), INT32_C(310), INT32_C(309), INT32_C(308), INT32_C(307), INT32_C(306), INT32_C(305), INT32_C(304), INT32_C(303), INT32_C(302), INT32_C(301), INT32_C(300), INT32_C(299), INT32_C(297), INT32_C(296), INT32_C(295),
  INT32_C(294), INT32_C(293), INT32_C(292), INT32_C(291), INT32_C(290), INT32_C(289), INT32_C(288), INT32_C(287), INT32_C(286), INT32_C(285), INT32_C(284), INT32_C(284), INT32_C(283), INT32_C(282), INT32_C(281), INT32_C(280),
  INT32_C(279), INT32_C(278), INT32_C(277), INT32_C(276), INT32_C(275), INT32_C(274), INT32_C(273), INT32_C(272), INT32_C(271), INT32_C(270), INT32_C(270), INT32_C(269), INT32_C(268), INT32_C(267), INT32_C(266), INT32_C(265),
  INT32_C(264), INT32_C(263), INT32_C(262), INT32_C(262), INT32_C(261), INT32_C(260), INT32_C(259), INT32_C(258), INT32_C(257), INT32_C(257), INT32_C(256), INT32_C(255), INT32_C(254), INT32_C(253), INT32_C(252), INT32_C(252),
  INT32_C(251), INT32_C(250), INT32_C(249), INT32_C(248), INT32_C(247), INT32_C(247), INT32_C(246), INT32_C(245), INT32_C(244), INT32_C(243), INT32_C(243), INT32_C(242), INT32_C(241), INT32_C(240), INT32_C(240), INT32_C(239),
  INT32_C(238), INT32_C(237), INT32_C(237), INT32_C(236), INT32_C(235), INT32_C(234), INT32_C(234), INT32_C(233), INT32_C(232), INT32_C(231), INT32_C(231), INT32_C(230), INT32_C(229), INT32_C(228), INT32_C(228), INT32_C(227),
  INT32_C(226), INT32_C(226), INT32_C(225), INT32_C(224), INT32_C(223), INT32_C(223), INT32_C(222), INT32_C(221), INT32_C(221), INT32_C(220), INT32_C(219), INT32_C(219), INT32_C(218), INT32_C(217), INT32_C(217), INT32_C(216),
  INT32_C(215), INT32_C(215), INT32_C(214), INT32_C(213), INT32_C(213), INT32_C(212), INT32_C(211), INT32_C(211), INT32_C(210), INT32_C(209), INT32_C(209), INT32_C(208), INT32_C(207), INT32_C(207), INT32_C(206), INT32_C(205),
  INT32_C(205), INT32_C(204), INT32_C(204), INT32_C(203), INT32_C(202), INT32_C(202), INT32_C(201), INT32_C(201), INT32_C(200), INT32_C(199), INT32_C(199), INT32_C(198), INT32_C(197), INT32_C(197), INT32_C(196), INT32_C(196),
  INT32_C(195), INT32_C(195), INT32_C(194), INT32_C(193), INT32_C(193), INT32_C(192), INT32_C(192), INT32_C(191), INT32_C(190), INT32_C(190), INT32_C(189), INT32_C(189), INT32_C(188), INT32_C(188), INT32_C(187), INT32_C(186),
  INT32_C(186), INT32_C(185), INT32_C(185), INT32_C(184), INT32_C(184), INT32_C(183), INT32_C(183), INT32_C(182), INT32_C(182), INT32_C(181), INT32_C(180), INT32_C(180), INT32_C(179), INT32_C(179), INT32_C(178), INT32_C(178),
  INT32_C(177), INT32_C(177), INT32_C(176), INT32_C(176), INT32_C(175), INT32_C(175), INT32_C(174), INT32_C(174), INT32_C(173), INT32_C(173), INT32_C(172), INT32_C(172), INT32_C(171), INT32_C(171), INT32_C(170), INT32_C(170),
  INT32_C(169), INT32_C(169), INT32_C(168), INT32_C(168), INT32_C(167), INT32_C(167), INT32_C(166), INT32_C(166), INT32_C(165), INT32_C(165), INT32_C(164), INT32_C(164), INT32_C(163), INT32_C(163), INT32_C(162), INT32_C(162),
  INT32_C(161), INT32_C(161), INT32_C(160), INT32_C(160), INT32_C(160), INT32_C(159), INT32_C(159), INT32_C(158), INT32_C(158), INT32_C(157), INT32_C(157), INT32_C(156), INT32_C(156), INT32_C(155), INT32_C(155), INT32_C(155),
  INT32_C(154), INT32_C(154), INT32_C(153), INT32_C(153), INT32_C(152), INT32_C(152), INT32_C(151), INT32_C(151), INT32_C(151), INT32_C(150), INT32_C(150), INT32_C(149), INT32_C(149), INT32_C(148), INT32_C(148), INT32_C(148),
  INT32_C(147), INT32_C(147), INT32_C(146), INT32_C(146), INT32_C(146), INT32_C(145), INT32_C(145), INT32_C(144), INT32_C(144), INT32_C(143), INT32_C(143), INT32_C(143), INT32_C(142), INT32_C(142), INT32_C(141), INT32_C(141),
  INT32_C(141), INT32_C(140), INT32_C(140), INT32_C(139), INT32_C(139), INT32_C(139), INT32_C(138), INT32_C(138), INT32_C(138), INT32_C(137), INT32_C(137), INT32_C(136), INT32_C(136), INT32_C(136), INT32_C(135), INT32_C(135),
  INT32_C(134), INT32_C(134), INT32_C(134), INT32_C(133), INT32_C(133), INT32_C(133), INT32_C(132), INT32_C(132), INT32_C(131), INT32_C(131), INT32_C(131), INT32_C(130), INT32_C(130), INT32_C(130), INT32_C(129), INT32_C(129),
  INT32_C(129), INT32_C(128), INT32_C(128), INT32_C(128), INT32_C(127), INT32_C(127), INT32_C(126), INT32_C(126), INT32_C(126), INT32_C(125), INT32_C(125), INT32_C(125), INT32_C(124), INT32_C(124), INT32_C(124), INT32_C(123),
  INT32_C(123), INT32_C(123), INT32_C(122), INT32_C(122), INT32_C(122), INT32_C(121), INT32_C(121), INT32_C(121), INT32_C(120), INT32_C(120), INT32_C(120), INT32_C(119), INT32_C(119), INT32_C(119), INT32_C(118), INT32_C(118),
  INT32_C(118), INT32_C(117), INT32_C(117), INT32_C(117), INT32_C(116), INT32_C(116), INT32_C(116), INT32_C(115), INT32_C(115), INT32_C(115), INT32_C(115), INT32_C(114), INT32_C(114), INT32_C(114), INT32_C(113), INT32_C(113),
  INT32_C(113), INT32_C(112), INT32_C(112), INT32_C(112), INT32_C(111), INT32_C(111), INT32_C(111), INT32_C(111), INT32_C(110), INT32_C(110), INT32_C(110), INT32_C(109), INT32_C(109), INT32_C(109), INT32_C(108), INT32_C(108),
  INT32_C(108), INT32_C(108), INT32_C(107), INT32_C(107), INT32_C(107), INT32_C(106), INT32_C(106), INT32_C(106), INT32_C(106), INT32_C(105), INT32_C(105), INT32_C(105), INT32_C(104), INT32_C(104), INT32_C(104), INT32_C(104),
  INT32_C(103), INT32_C(103), INT32_C(103), INT32_C(102), INT32_C(102), INT32_C(102), INT32_C(102), INT32_C(101), INT32_C(101), INT32_C(101), INT32_C(101), INT32_C(100), INT32_C(100), INT32_C(100), INT32_C(99), INT32_C(99),
  INT32_C(99), INT32_C(99), INT32_C(98), INT32_C(98), INT32_C(98), INT32_C(98), INT32_C(97), INT32_C(97), INT32_C(97), INT32_C(97), INT32_C(96), INT32_C(96), INT32_C(96), INT32_C(96), INT32_C(95), INT32_C(95),
  INT32_C(95), INT32_C(95), INT32_C(94), INT32_C(94), INT32_C(94), INT32_C(94), INT32_C(93), INT32_C(93), INT32_C(93), INT32_C(93), INT32_C(92), INT32_C(92), INT32_C(92), INT32_C(92), INT32_C(91), INT32_C(91),
  INT32_C(91), INT32_C(91), INT32_C(90), INT32_C(90), INT32_C(90), INT32_C(90), INT32_C(89), INT32_C(89), INT32_C(89), INT32_C(89), INT32_C(88), INT32_C(88), INT32_C(88), INT32_C(88), INT32_C(88), INT32_C(87),
  INT32_C(87), INT32_C(87), INT32_C(87), INT32_C(86), INT32_C(86), INT32_C(86), INT32_C(86), INT32_C(85), INT32_C(85), INT32_C(85), INT32_C(85), INT32_C(85), INT32_C(84), INT32_C(84), INT32_C(84), INT32_C(84),
  INT32_C(83), INT32_C(83), INT32_C(83), INT32_C(83), INT32_C(83), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(82), INT32_C(81), INT32_C(81), INT32_C(81), INT32_C(81), INT32_C(80), INT32_C(80),
  INT32_C(80), INT32_C(80), INT32_C(80), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(79), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(78), INT32_C(77), INT32_C(77), INT32_C(77),
  INT32_C(77), INT32_C(77), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(76), INT32_C(75), INT32_C(75), INT32_C(75), INT32_C(75), INT32_C(75), INT32_C(74), INT32_C(74), INT32_C(74), INT32_C(74),
  INT32_C(74), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(73), INT32_C(72), INT32_C(72), INT32_C(72), INT32_C(72), INT32_C(72), INT32_C(72), INT32_C(71), INT32_C(71), INT32_C(71), INT32_C(71),
  INT32_C(71), INT32_C(70), INT32_C(70), INT32_C(70), INT32_C(70), INT32_C(70), INT32_C(70), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(69), INT32_C(68), INT32_C(68), INT32_C(68), INT32_C(68),
  INT32_C(68), INT32_C(68), INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(67), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(66), INT32_C(65), INT32_C(65),
  INT32_C(65), INT32_C(65), INT32_C(65), INT32_C(65), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(64), INT32_C(63), INT32_C(63), INT32_C(63), INT32_C(63), INT32_C(63), INT32_C(63),
  INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(62), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(61), INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(60),
  INT32_C(60), INT32_C(60), INT32_C(60), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(59), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58), INT32_C(58),
  INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(57), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(56), INT32_C(55), INT32_C(55),
  INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(55), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(54), INT32_C(53), INT32_C(53), INT32_C(53),
  INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(53), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(52), INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(51),
  INT32_C(51), INT32_C(51), INT32_C(51), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(50), INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(49),
  INT32_C(49), INT32_C(49), INT32_C(49), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(48), INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(47),
  INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(47), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(46), INT32_C(45), INT32_C(45), INT32_C(45),
  INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(45), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(44), INT32_C(43),
  INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(43), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42), INT32_C(42),
  INT32_C(42), INT32_C(42), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(41), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40),
  INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(40), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39), INT32_C(39),
  INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(38), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37),
  INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(37), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36), INT32_C(36),
  INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(35), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34),
  INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(34), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33),
  INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(33), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32), INT32_C(32),
  INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(31), INT32_C(30), INT32_C(30), INT32_C(30),
  INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(30), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29),
  INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(29), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28),
  INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(28), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27),
  INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(27), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26),
  INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(26), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25),
  INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(25), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24),
  INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(24), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23),
  INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(23), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22),
  INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(22), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21),
  INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(21), INT32_C(20),
  INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20),
  INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(20), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19),
  INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(19), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18),
  INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18), INT32_C(18),
  INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17),
  INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(17), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16),
  INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16), INT32_C(16),
  INT32_C(16), INT32_C(16), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15),
  INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(15), INT32_C(14), INT32_C(14),
  INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14),
  INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(14), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13),
  INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13),
  INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(13), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12),
  INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12),
  INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(12), INT32_C(11), INT32_C(11),
  INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11),
  INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11),
  INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(11), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10),
  INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10),
  INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(10), INT32_C(9), INT32_C(9), INT32_C(9),
  INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9),
  INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9),
  INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(9), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8),
  INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8),
  INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8),
  INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(8), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7),
  INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(7), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6), INT32_C(6),
  INT32_C(6), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5),
  INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(5), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4),
  INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(4), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3),
  INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(3), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2), INT32_C(2),
  INT32_C(2), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1),
  INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(1), INT32_C(0)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_log1m_lut_vals(void) {
  return ptlf_ext_tbl_p16_log1m_lut_vals;
}

static const int32_t ptlf_ext_tbl_p16_mant_vals[256] = {
  INT32_C(2048), INT32_C(2053), INT32_C(2058), INT32_C(2063), INT32_C(2068), INT32_C(2073), INT32_C(2077), INT32_C(2082), INT32_C(2087), INT32_C(2092), INT32_C(2097), INT32_C(2102), INT32_C(2107), INT32_C(2112), INT32_C(2117), INT32_C(2122),
  INT32_C(2128), INT32_C(2133), INT32_C(2138), INT32_C(2143), INT32_C(2148), INT32_C(2153), INT32_C(2158), INT32_C(2163), INT32_C(2168), INT32_C(2174), INT32_C(2179), INT32_C(2184), INT32_C(2189), INT32_C(2194), INT32_C(2200), INT32_C(2205),
  INT32_C(2210), INT32_C(2215), INT32_C(2221), INT32_C(2226), INT32_C(2231), INT32_C(2237), INT32_C(2242), INT32_C(2247), INT32_C(2253), INT32_C(2258), INT32_C(2263), INT32_C(2269), INT32_C(2274), INT32_C(2280), INT32_C(2285), INT32_C(2290),
  INT32_C(2296), INT32_C(2301), INT32_C(2307), INT32_C(2312), INT32_C(2318), INT32_C(2323), INT32_C(2329), INT32_C(2334), INT32_C(2340), INT32_C(2346), INT32_C(2351), INT32_C(2357), INT32_C(2362), INT32_C(2368), INT32_C(2374), INT32_C(2379),
  INT32_C(2385), INT32_C(2391), INT32_C(2396), INT32_C(2402), INT32_C(2408), INT32_C(2414), INT32_C(2419), INT32_C(2425), INT32_C(2431), INT32_C(2437), INT32_C(2442), INT32_C(2448), INT32_C(2454), INT32_C(2460), INT32_C(2466), INT32_C(2472),
  INT32_C(2478), INT32_C(2484), INT32_C(2489), INT32_C(2495), INT32_C(2501), INT32_C(2507), INT32_C(2513), INT32_C(2519), INT32_C(2525), INT32_C(2531), INT32_C(2537), INT32_C(2543), INT32_C(2549), INT32_C(2555), INT32_C(2562), INT32_C(2568),
  INT32_C(2574), INT32_C(2580), INT32_C(2586), INT32_C(2592), INT32_C(2598), INT32_C(2605), INT32_C(2611), INT32_C(2617), INT32_C(2623), INT32_C(2630), INT32_C(2636), INT32_C(2642), INT32_C(2648), INT32_C(2655), INT32_C(2661), INT32_C(2667),
  INT32_C(2674), INT32_C(2680), INT32_C(2686), INT32_C(2693), INT32_C(2699), INT32_C(2706), INT32_C(2712), INT32_C(2719), INT32_C(2725), INT32_C(2732), INT32_C(2738), INT32_C(2745), INT32_C(2751), INT32_C(2758), INT32_C(2764), INT32_C(2771),
  INT32_C(2778), INT32_C(2784), INT32_C(2791), INT32_C(2797), INT32_C(2804), INT32_C(2811), INT32_C(2817), INT32_C(2824), INT32_C(2831), INT32_C(2838), INT32_C(2844), INT32_C(2851), INT32_C(2858), INT32_C(2865), INT32_C(2872), INT32_C(2878),
  INT32_C(2885), INT32_C(2892), INT32_C(2899), INT32_C(2906), INT32_C(2913), INT32_C(2920), INT32_C(2927), INT32_C(2934), INT32_C(2941), INT32_C(2948), INT32_C(2955), INT32_C(2962), INT32_C(2969), INT32_C(2976), INT32_C(2983), INT32_C(2990),
  INT32_C(2997), INT32_C(3004), INT32_C(3012), INT32_C(3019), INT32_C(3026), INT32_C(3033), INT32_C(3040), INT32_C(3048), INT32_C(3055), INT32_C(3062), INT32_C(3070), INT32_C(3077), INT32_C(3084), INT32_C(3092), INT32_C(3099), INT32_C(3106),
  INT32_C(3114), INT32_C(3121), INT32_C(3129), INT32_C(3136), INT32_C(3143), INT32_C(3151), INT32_C(3158), INT32_C(3166), INT32_C(3174), INT32_C(3181), INT32_C(3189), INT32_C(3196), INT32_C(3204), INT32_C(3212), INT32_C(3219), INT32_C(3227),
  INT32_C(3235), INT32_C(3242), INT32_C(3250), INT32_C(3258), INT32_C(3266), INT32_C(3273), INT32_C(3281), INT32_C(3289), INT32_C(3297), INT32_C(3305), INT32_C(3312), INT32_C(3320), INT32_C(3328), INT32_C(3336), INT32_C(3344), INT32_C(3352),
  INT32_C(3360), INT32_C(3368), INT32_C(3376), INT32_C(3384), INT32_C(3392), INT32_C(3400), INT32_C(3408), INT32_C(3417), INT32_C(3425), INT32_C(3433), INT32_C(3441), INT32_C(3449), INT32_C(3458), INT32_C(3466), INT32_C(3474), INT32_C(3482),
  INT32_C(3491), INT32_C(3499), INT32_C(3507), INT32_C(3516), INT32_C(3524), INT32_C(3532), INT32_C(3541), INT32_C(3549), INT32_C(3558), INT32_C(3566), INT32_C(3575), INT32_C(3583), INT32_C(3592), INT32_C(3600), INT32_C(3609), INT32_C(3617),
  INT32_C(3626), INT32_C(3635), INT32_C(3643), INT32_C(3652), INT32_C(3661), INT32_C(3670), INT32_C(3678), INT32_C(3687), INT32_C(3696), INT32_C(3705), INT32_C(3713), INT32_C(3722), INT32_C(3731), INT32_C(3740), INT32_C(3749), INT32_C(3758)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_mant_vals(void) {
  return ptlf_ext_tbl_p16_mant_vals;
}

static const int32_t ptlf_ext_tbl_p16_inv_q_vals[14] = {
  INT32_C(2048), INT32_C(1113), INT32_C(605), INT32_C(329), INT32_C(179), INT32_C(97), INT32_C(53), INT32_C(29), INT32_C(16), INT32_C(9), INT32_C(5), INT32_C(3), INT32_C(1), INT32_C(1)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_inv_q_vals(void) {
  return ptlf_ext_tbl_p16_inv_q_vals;
}

static const int32_t ptlf_ext_tbl_p16_mant_q14_vals[256] = {
  INT32_C(16384), INT32_C(16423), INT32_C(16462), INT32_C(16501), INT32_C(16541), INT32_C(16580), INT32_C(16620), INT32_C(16659), INT32_C(16699), INT32_C(16739), INT32_C(16779), INT32_C(16819), INT32_C(16859), INT32_C(16899), INT32_C(16939), INT32_C(16980),
  INT32_C(17020), INT32_C(17061), INT32_C(17101), INT32_C(17142), INT32_C(17183), INT32_C(17224), INT32_C(17265), INT32_C(17306), INT32_C(17347), INT32_C(17389), INT32_C(17430), INT32_C(17472), INT32_C(17513), INT32_C(17555), INT32_C(17597), INT32_C(17639),
  INT32_C(17681), INT32_C(17723), INT32_C(17765), INT32_C(17807), INT32_C(17850), INT32_C(17892), INT32_C(17935), INT32_C(17978), INT32_C(18021), INT32_C(18064), INT32_C(18107), INT32_C(18150), INT32_C(18193), INT32_C(18236), INT32_C(18280), INT32_C(18323),
  INT32_C(18367), INT32_C(18411), INT32_C(18455), INT32_C(18499), INT32_C(18543), INT32_C(18587), INT32_C(18631), INT32_C(18676), INT32_C(18720), INT32_C(18765), INT32_C(18810), INT32_C(18854), INT32_C(18899), INT32_C(18944), INT32_C(18990), INT32_C(19035),
  INT32_C(19080), INT32_C(19126), INT32_C(19171), INT32_C(19217), INT32_C(19263), INT32_C(19309), INT32_C(19355), INT32_C(19401), INT32_C(19447), INT32_C(19493), INT32_C(19540), INT32_C(19586), INT32_C(19633), INT32_C(19680), INT32_C(19727), INT32_C(19774),
  INT32_C(19821), INT32_C(19868), INT32_C(19915), INT32_C(19963), INT32_C(20011), INT32_C(20058), INT32_C(20106), INT32_C(20154), INT32_C(20202), INT32_C(20250), INT32_C(20298), INT32_C(20347), INT32_C(20395), INT32_C(20444), INT32_C(20493), INT32_C(20541),
  INT32_C(20590), INT32_C(20639), INT32_C(20689), INT32_C(20738), INT32_C(20787), INT32_C(20837), INT32_C(20887), INT32_C(20936), INT32_C(20986), INT32_C(21036), INT32_C(21086), INT32_C(21137), INT32_C(21187), INT32_C(21237), INT32_C(21288), INT32_C(21339),
  INT32_C(21390), INT32_C(21441), INT32_C(21492), INT32_C(21543), INT32_C(21594), INT32_C(21646), INT32_C(21697), INT32_C(21749), INT32_C(21801), INT32_C(21853), INT32_C(21905), INT32_C(21957), INT32_C(22009), INT32_C(22062), INT32_C(22114), INT32_C(22167),
  INT32_C(22220), INT32_C(22273), INT32_C(22326), INT32_C(22379), INT32_C(22433), INT32_C(22486), INT32_C(22540), INT32_C(22593), INT32_C(22647), INT32_C(22701), INT32_C(22755), INT32_C(22810), INT32_C(22864), INT32_C(22918), INT32_C(22973), INT32_C(23028),
  INT32_C(23083), INT32_C(23138), INT32_C(23193), INT32_C(23248), INT32_C(23303), INT32_C(23359), INT32_C(23415), INT32_C(23470), INT32_C(23526), INT32_C(23582), INT32_C(23639), INT32_C(23695), INT32_C(23751), INT32_C(23808), INT32_C(23865), INT32_C(23922),
  INT32_C(23979), INT32_C(24036), INT32_C(24093), INT32_C(24151), INT32_C(24208), INT32_C(24266), INT32_C(24324), INT32_C(24382), INT32_C(24440), INT32_C(24498), INT32_C(24556), INT32_C(24615), INT32_C(24674), INT32_C(24732), INT32_C(24791), INT32_C(24850),
  INT32_C(24910), INT32_C(24969), INT32_C(25028), INT32_C(25088), INT32_C(25148), INT32_C(25208), INT32_C(25268), INT32_C(25328), INT32_C(25388), INT32_C(25449), INT32_C(25510), INT32_C(25570), INT32_C(25631), INT32_C(25692), INT32_C(25754), INT32_C(25815),
  INT32_C(25877), INT32_C(25938), INT32_C(26000), INT32_C(26062), INT32_C(26124), INT32_C(26186), INT32_C(26249), INT32_C(26311), INT32_C(26374), INT32_C(26437), INT32_C(26500), INT32_C(26563), INT32_C(26626), INT32_C(26690), INT32_C(26753), INT32_C(26817),
  INT32_C(26881), INT32_C(26945), INT32_C(27009), INT32_C(27074), INT32_C(27138), INT32_C(27203), INT32_C(27268), INT32_C(27333), INT32_C(27398), INT32_C(27463), INT32_C(27529), INT32_C(27594), INT32_C(27660), INT32_C(27726), INT32_C(27792), INT32_C(27858),
  INT32_C(27925), INT32_C(27991), INT32_C(28058), INT32_C(28125), INT32_C(28192), INT32_C(28259), INT32_C(28326), INT32_C(28394), INT32_C(28462), INT32_C(28529), INT32_C(28597), INT32_C(28666), INT32_C(28734), INT32_C(28802), INT32_C(28871), INT32_C(28940),
  INT32_C(29009), INT32_C(29078), INT32_C(29147), INT32_C(29217), INT32_C(29286), INT32_C(29356), INT32_C(29426), INT32_C(29496), INT32_C(29566), INT32_C(29637), INT32_C(29708), INT32_C(29778), INT32_C(29849), INT32_C(29920), INT32_C(29992), INT32_C(30063)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_mant_q14_vals(void) {
  return ptlf_ext_tbl_p16_mant_q14_vals;
}

static const int32_t ptlf_ext_tbl_p16_exp_scale_q10_vals[18] = {
  INT32_C(1), INT32_C(2), INT32_C(4), INT32_C(8), INT32_C(14), INT32_C(26), INT32_C(49), INT32_C(89), INT32_C(165), INT32_C(303), INT32_C(557), INT32_C(1024), INT32_C(1884), INT32_C(3465), INT32_C(6373), INT32_C(11722),
  INT32_C(21559), INT32_C(39654)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_exp_scale_q10_vals(void) {
  return ptlf_ext_tbl_p16_exp_scale_q10_vals;
}

static const int32_t ptlf_ext_tbl_p16_k_lut_vals[430] = {
  INT32_C(0), INT32_C(1), INT32_C(2), INT32_C(3), INT32_C(4), INT32_C(4), INT32_C(5), INT32_C(6), INT32_C(7), INT32_C(8), INT32_C(9), INT32_C(9), INT32_C(10), INT32_C(11), INT32_C(12), INT32_C(13),
  INT32_C(13), INT32_C(14), INT32_C(15), INT32_C(16), INT32_C(16), INT32_C(17), INT32_C(18), INT32_C(19), INT32_C(20), INT32_C(20), INT32_C(21), INT32_C(22), INT32_C(23), INT32_C(24), INT32_C(24), INT32_C(25),
  INT32_C(26), INT32_C(27), INT32_C(27), INT32_C(28), INT32_C(29), INT32_C(30), INT32_C(30), INT32_C(31), INT32_C(32), INT32_C(33), INT32_C(33), INT32_C(34), INT32_C(35), INT32_C(36), INT32_C(37), INT32_C(37),
  INT32_C(38), INT32_C(39), INT32_C(40), INT32_C(40), INT32_C(41), INT32_C(42), INT32_C(42), INT32_C(43), INT32_C(44), INT32_C(45), INT32_C(45), INT32_C(46), INT32_C(47), INT32_C(48), INT32_C(48), INT32_C(49),
  INT32_C(50), INT32_C(51), INT32_C(51), INT32_C(52), INT32_C(53), INT32_C(53), INT32_C(54), INT32_C(55), INT32_C(56), INT32_C(56), INT32_C(57), INT32_C(58), INT32_C(58), INT32_C(59), INT32_C(60), INT32_C(61),
  INT32_C(61), INT32_C(62), INT32_C(63), INT32_C(63), INT32_C(64), INT32_C(65), INT32_C(66), INT32_C(66), INT32_C(67), INT32_C(68), INT32_C(68), INT32_C(69), INT32_C(70), INT32_C(70), INT32_C(71), INT32_C(72),
  INT32_C(73), INT32_C(73), INT32_C(74), INT32_C(75), INT32_C(75), INT32_C(76), INT32_C(77), INT32_C(77), INT32_C(78), INT32_C(79), INT32_C(79), INT32_C(80), INT32_C(81), INT32_C(81), INT32_C(82), INT32_C(83),
  INT32_C(83), INT32_C(84), INT32_C(85), INT32_C(85), INT32_C(86), INT32_C(87), INT32_C(87), INT32_C(88), INT32_C(89), INT32_C(89), INT32_C(90), INT32_C(91), INT32_C(91), INT32_C(92), INT32_C(93), INT32_C(93),
  INT32_C(94), INT32_C(95), INT32_C(95), INT32_C(96), INT32_C(97), INT32_C(97), INT32_C(98), INT32_C(99), INT32_C(99), INT32_C(100), INT32_C(101), INT32_C(101), INT32_C(102), INT32_C(103), INT32_C(103), INT32_C(104),
  INT32_C(104), INT32_C(105), INT32_C(106), INT32_C(106), INT32_C(107), INT32_C(108), INT32_C(108), INT32_C(109), INT32_C(110), INT32_C(110), INT32_C(111), INT32_C(111), INT32_C(112), INT32_C(113), INT32_C(113), INT32_C(114),
  INT32_C(115), INT32_C(115), INT32_C(116), INT32_C(116), INT32_C(117), INT32_C(118), INT32_C(118), INT32_C(119), INT32_C(120), INT32_C(120), INT32_C(121), INT32_C(121), INT32_C(122), INT32_C(123), INT32_C(123), INT32_C(124),
  INT32_C(124), INT32_C(125), INT32_C(126), INT32_C(126), INT32_C(127), INT32_C(127), INT32_C(128), INT32_C(129), INT32_C(129), INT32_C(130), INT32_C(130), INT32_C(131), INT32_C(132), INT32_C(132), INT32_C(133), INT32_C(133),
  INT32_C(134), INT32_C(135), INT32_C(135), INT32_C(136), INT32_C(136), INT32_C(137), INT32_C(138), INT32_C(138), INT32_C(139), INT32_C(139), INT32_C(140), INT32_C(141), INT32_C(141), INT32_C(142), INT32_C(142), INT32_C(143),
  INT32_C(144), INT32_C(144), INT32_C(145), INT32_C(145), INT32_C(146), INT32_C(146), INT32_C(147), INT32_C(148), INT32_C(148), INT32_C(149), INT32_C(149), INT32_C(150), INT32_C(150), INT32_C(151), INT32_C(152), INT32_C(152),
  INT32_C(153), INT32_C(153), INT32_C(154), INT32_C(154), INT32_C(155), INT32_C(156), INT32_C(156), INT32_C(157), INT32_C(157), INT32_C(158), INT32_C(158), INT32_C(159), INT32_C(160), INT32_C(160), INT32_C(161), INT32_C(161),
  INT32_C(162), INT32_C(162), INT32_C(163), INT32_C(163), INT32_C(164), INT32_C(165), INT32_C(165), INT32_C(166), INT32_C(166), INT32_C(167), INT32_C(167), INT32_C(168), INT32_C(168), INT32_C(169), INT32_C(170), INT32_C(170),
  INT32_C(171), INT32_C(171), INT32_C(172), INT32_C(172), INT32_C(173), INT32_C(173), INT32_C(174), INT32_C(174), INT32_C(175), INT32_C(176), INT32_C(176), INT32_C(177), INT32_C(177), INT32_C(178), INT32_C(178), INT32_C(179),
  INT32_C(179), INT32_C(180), INT32_C(180), INT32_C(181), INT32_C(181), INT32_C(182), INT32_C(182), INT32_C(183), INT32_C(184), INT32_C(184), INT32_C(185), INT32_C(185), INT32_C(186), INT32_C(186), INT32_C(187), INT32_C(187),
  INT32_C(188), INT32_C(188), INT32_C(189), INT32_C(189), INT32_C(190), INT32_C(190), INT32_C(191), INT32_C(191), INT32_C(192), INT32_C(192), INT32_C(193), INT32_C(193), INT32_C(194), INT32_C(195), INT32_C(195), INT32_C(196),
  INT32_C(196), INT32_C(197), INT32_C(197), INT32_C(198), INT32_C(198), INT32_C(199), INT32_C(199), INT32_C(200), INT32_C(200), INT32_C(201), INT32_C(201), INT32_C(202), INT32_C(202), INT32_C(203), INT32_C(203), INT32_C(204),
  INT32_C(204), INT32_C(205), INT32_C(205), INT32_C(206), INT32_C(206), INT32_C(207), INT32_C(207), INT32_C(208), INT32_C(208), INT32_C(209), INT32_C(209), INT32_C(210), INT32_C(210), INT32_C(211), INT32_C(211), INT32_C(212),
  INT32_C(212), INT32_C(213), INT32_C(213), INT32_C(214), INT32_C(214), INT32_C(215), INT32_C(215), INT32_C(216), INT32_C(216), INT32_C(217), INT32_C(217), INT32_C(218), INT32_C(218), INT32_C(219), INT32_C(219), INT32_C(220),
  INT32_C(220), INT32_C(221), INT32_C(221), INT32_C(222), INT32_C(222), INT32_C(222), INT32_C(223), INT32_C(223), INT32_C(224), INT32_C(224), INT32_C(225), INT32_C(225), INT32_C(226), INT32_C(226), INT32_C(227), INT32_C(227),
  INT32_C(228), INT32_C(228), INT32_C(229), INT32_C(229), INT32_C(230), INT32_C(230), INT32_C(231), INT32_C(231), INT32_C(232), INT32_C(232), INT32_C(233), INT32_C(233), INT32_C(233), INT32_C(234), INT32_C(234), INT32_C(235),
  INT32_C(235), INT32_C(236), INT32_C(236), INT32_C(237), INT32_C(237), INT32_C(238), INT32_C(238), INT32_C(239), INT32_C(239), INT32_C(240), INT32_C(240), INT32_C(240), INT32_C(241), INT32_C(241), INT32_C(242), INT32_C(242),
  INT32_C(243), INT32_C(243), INT32_C(244), INT32_C(244), INT32_C(245), INT32_C(245), INT32_C(246), INT32_C(246), INT32_C(246), INT32_C(247), INT32_C(247), INT32_C(248), INT32_C(248), INT32_C(249), INT32_C(249), INT32_C(250),
  INT32_C(250), INT32_C(251), INT32_C(251), INT32_C(251), INT32_C(252), INT32_C(252), INT32_C(253), INT32_C(253), INT32_C(254), INT32_C(254), INT32_C(255), INT32_C(255), INT32_C(255), INT32_C(255)
};

PTLF_FINLINE const int32_t * ptlf_ext_p16_k_lut_vals(void) {
  return ptlf_ext_tbl_p16_k_lut_vals;
}

PTLF_FINLINE int32_t ptlf_ext_mant_at(int32_t k) {
  return ptlf_ext_nth(ptlf_ext_z_to_nat(k), ptlf_ext_tbl_p16_mant_vals, INT32_C(256), INT32_C(2048));
}

PTLF_FINLINE int32_t ptlf_ext_mant_q14_at(int32_t k) {
  return ptlf_ext_nth(ptlf_ext_z_to_nat(k), ptlf_ext_tbl_p16_mant_q14_vals, INT32_C(256), INT32_C(16384));
}

PTLF_FINLINE int32_t ptlf_ext_exp_scale_q10_at(int32_t qt) {
  return ptlf_ext_nth(ptlf_ext_z_to_nat((qt + INT32_C(11))), ptlf_ext_tbl_p16_exp_scale_q10_vals, INT32_C(18), INT32_C(0));
}

PTLF_FINLINE int32_t ptlf_ext_k_lut_at(int32_t i) {
  return ptlf_ext_nth(ptlf_ext_z_to_nat(i), ptlf_ext_tbl_p16_k_lut_vals, INT32_C(430), INT32_C(0));
}

static const int32_t ptlf_ext_tbl_trib_seq_vals[20] = {
  INT32_C(0), INT32_C(0), INT32_C(1), INT32_C(1), INT32_C(2), INT32_C(4), INT32_C(7), INT32_C(13), INT32_C(24), INT32_C(44), INT32_C(81), INT32_C(149), INT32_C(274), INT32_C(504), INT32_C(927), INT32_C(1705),
  INT32_C(3136), INT32_C(5768), INT32_C(10609), INT32_C(19513)
};

PTLF_FINLINE const int32_t * ptlf_ext_trib_seq_vals(void) {
  return ptlf_ext_tbl_trib_seq_vals;
}

static const int32_t ptlf_ext_tbl_trib_sub_q2_vals[33] = {
  INT32_C(42436), INT32_C(43252), INT32_C(44083), INT32_C(44931), INT32_C(45795), INT32_C(46675), INT32_C(47573), INT32_C(48487), INT32_C(49419), INT32_C(50369), INT32_C(51338), INT32_C(52325), INT32_C(53331), INT32_C(54356), INT32_C(55401), INT32_C(56466),
  INT32_C(57552), INT32_C(58658), INT32_C(59786), INT32_C(60935), INT32_C(62107), INT32_C(63301), INT32_C(64518), INT32_C(65758), INT32_C(67023), INT32_C(68311), INT32_C(69625), INT32_C(70963), INT32_C(72327), INT32_C(73718), INT32_C(75135), INT32_C(76580),
  INT32_C(78052)
};

PTLF_FINLINE const int32_t * ptlf_ext_trib_sub_q2_vals(void) {
  return ptlf_ext_tbl_trib_sub_q2_vals;
}

PTLF_FINLINE int32_t ptlf_ext_trib_at(int32_t idx) {
  if (idx < INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_nth(ptlf_ext_z_to_nat(idx), ptlf_ext_tbl_trib_seq_vals, INT32_C(20), INT32_C(0));
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_log1p_part(int32_t diff) {
  if (ptlf_ext_p16_LOG1P_LUT_N() <= diff) {
    return INT32_C(0);
  } else {
    return ptlf_ext_nth(ptlf_ext_z_to_nat(diff), ptlf_ext_tbl_p16_log1p_lut_vals, INT32_C(2826), INT32_C(0));
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_log1m_part(int32_t diff) {
  if (diff <= INT32_C(0)) {
    return ptlf_ext_cODE_MAX16();
  } else {
    if (ptlf_ext_p16_LOG1M_LUT_N() <= diff) {
      return INT32_C(0);
    } else {
      return ptlf_ext_nth(ptlf_ext_z_to_nat(diff), ptlf_ext_tbl_p16_log1m_lut_vals, INT32_C(2826), INT32_C(0));
    }
  }
}

PTLF_FINLINE ptlf_ext_pair2_t ptlf_ext_enc_hi_loop(int32_t fuel, int32_t q_out, int32_t s) {
  if (fuel == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { q_out, s };
    return _t0;
  } else {
    const int32_t fuel_p = (fuel - INT32_C(1));
    if (s < INT32_C(7714527)) {
      ptlf_ext_pair2_t _t1 = { q_out, s };
      return _t1;
    } else {
      const int32_t s_p = (((INT32_C(60000000) <= s)) ? ((ptlf_ext_asr((s + INT32_C(2048)), INT32_C(12)) * INT32_C(2227))) : (ptlf_ext_asr(((ptlf_ext_asr((s + INT32_C(32)), INT32_C(6)) * INT32_C(2227)) + INT32_C(32)), INT32_C(6))));
      return ptlf_ext_enc_hi_loop(fuel_p, (q_out + INT32_C(1)), s_p);
    }
  }
}

PTLF_FINLINE ptlf_ext_pair2_t ptlf_ext_enc_lo_loop(int32_t fuel, int32_t q_out, int32_t s) {
  if (fuel == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { q_out, s };
    return _t0;
  } else {
    const int32_t fuel_p = (fuel - INT32_C(1));
    if (INT32_C(4194304) <= s) {
      ptlf_ext_pair2_t _t1 = { q_out, s };
      return _t1;
    } else {
      const int32_t s_p = ptlf_ext_asr(((ptlf_ext_asr((s + INT32_C(16)), INT32_C(5)) * INT32_C(3767)) + INT32_C(32)), INT32_C(6));
      if (s_p <= INT32_C(0)) {
        ptlf_ext_pair2_t _t2 = { (q_out - INT32_C(1)), INT32_C(0) };
        return _t2;
      } else {
        return ptlf_ext_enc_lo_loop(fuel_p, (q_out - INT32_C(1)), s_p);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_encode_mant_z(int neg, int32_t q_out, int32_t s) {
  if (s <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    const ptlf_ext_pair2_t _t0 = ptlf_ext_enc_hi_loop(INT32_C(64), q_out, s);
    const int32_t q1 = _t0.fst;
    const int32_t s1 = _t0.snd;
    const ptlf_ext_pair2_t _t1 = ptlf_ext_enc_lo_loop(INT32_C(64), q1, s1);
    const int32_t q2 = _t1.fst;
    const int32_t s2 = _t1.snd;
    if (s2 <= INT32_C(0)) {
      return INT32_C(0);
    } else {
      const int32_t idx0 = ptlf_ext_asr(((ptlf_ext_asr((s2 + INT32_C(1024)), INT32_C(11)) - INT32_C(2048)) + INT32_C(2)), INT32_C(2));
      const int32_t idx = (((idx0 < INT32_C(0))) ? (INT32_C(0)) : ((((INT32_C(429) < idx0)) ? (INT32_C(429)) : (idx0))));
      const int32_t k = ptlf_ext_k_lut_at(idx);
      const int32_t r_raw = (((q2 * ptlf_ext_rUNGS16()) + k) + ptlf_ext_bIAS16());
      const int32_t r_out = (((r_raw < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_raw)) ? (ptlf_ext_cODE_MAX16()) : (r_raw))));
      if (neg) {
        return (ptlf_ext_sIGN16() | r_out);
      } else {
        return r_out;
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_combine_ge_z(int neg1, int32_t r1, int same, int32_t r2) {
  const int32_t diff = (r1 - r2);
  if ((!(same)) && (diff == INT32_C(0))) {
    return INT32_C(0);
  } else {
    if (INT32_C(2848) <= diff) {
      if (neg1) {
        return (ptlf_ext_sIGN16() | r1);
      } else {
        return r1;
      }
    } else {
      if (same) {
        const int32_t delta = ptlf_ext_p16_log1p_part(diff);
        const int32_t r_out = (((ptlf_ext_cODE_MAX16() < (r1 + delta))) ? (ptlf_ext_cODE_MAX16()) : ((r1 + delta)));
        if (neg1) {
          return (ptlf_ext_sIGN16() | r_out);
        } else {
          return r_out;
        }
      } else {
        const int32_t delta = ptlf_ext_p16_log1m_part(diff);
        const int32_t r_out = (r1 - delta);
        if (r_out <= INT32_C(0)) {
          return INT32_C(0);
        } else {
          if (neg1) {
            return (ptlf_ext_sIGN16() | r_out);
          } else {
            return r_out;
          }
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_add_z(int32_t c1, int32_t c2) {
  const int32_t r1 = ptlf_ext_code_r(c1);
  const int32_t r2 = ptlf_ext_code_r(c2);
  if (r1 == INT32_C(0)) {
    if (r2 == INT32_C(0)) {
      return INT32_C(0);
    } else {
      return c2;
    }
  } else {
    if (r2 == INT32_C(0)) {
      return c1;
    } else {
      const int n1 = ptlf_ext_code_neg(c1);
      const int n2 = ptlf_ext_code_neg(c2);
      const int same = (n1 == n2);
      if (r2 <= r1) {
        return ptlf_ext_p16_combine_ge_z(n1, r1, same, r2);
      } else {
        return ptlf_ext_p16_combine_ge_z(n2, r2, same, r1);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_sub_z(int32_t c1, int32_t c2) {
  return ptlf_ext_p16_add_z(c1, ptlf_ext_p16_neg(c2));
}

PTLF_FINLINE int32_t ptlf_ext_p16_mul_z(int32_t c1, int32_t c2) {
  const int32_t r1 = ptlf_ext_code_r(c1);
  const int32_t r2 = ptlf_ext_code_r(c2);
  if ((r1 == INT32_C(0)) || (r2 == INT32_C(0))) {
    return INT32_C(0);
  } else {
    const int neg = (ptlf_ext_code_neg(c1) != ptlf_ext_code_neg(c2));
    const int32_t r_raw = ((r1 + r2) - ptlf_ext_bIAS16());
    const int32_t r = (((r_raw < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_raw)) ? (ptlf_ext_cODE_MAX16()) : (r_raw))));
    if (neg) {
      return (ptlf_ext_sIGN16() | r);
    } else {
      return r;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_div_z(int32_t c1, int32_t c2) {
  const int32_t r1 = ptlf_ext_code_r(c1);
  const int32_t r2 = ptlf_ext_code_r(c2);
  if ((r1 == INT32_C(0)) || (r2 == INT32_C(0))) {
    return INT32_C(0);
  } else {
    const int neg = (ptlf_ext_code_neg(c1) != ptlf_ext_code_neg(c2));
    const int32_t r_raw = ((r1 - r2) + ptlf_ext_bIAS16());
    const int32_t r = (((r_raw < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_raw)) ? (ptlf_ext_cODE_MAX16()) : (r_raw))));
    if (neg) {
      return (ptlf_ext_sIGN16() | r);
    } else {
      return r;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_exp_z(int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if (r == INT32_C(0)) {
    return ptlf_ext_oNE16();
  } else {
    const int neg = ptlf_ext_code_neg(c);
    const int32_t et = (r - INT32_C(16176));
    if (INT32_C(1748) <= et) {
      if (neg) {
        return INT32_C(1);
      } else {
        return ptlf_ext_cODE_MAX16();
      }
    } else {
      if (et < INT32_C(-2621)) {
        return ptlf_ext_oNE16();
      } else {
        const int32_t qt = ptlf_ext_p16_q(et);
        const int32_t kt = ptlf_ext_p16_k(et);
        const int32_t de = ptlf_ext_asr(((ptlf_ext_mant_q14_at(kt) * ptlf_ext_exp_scale_q10_at(qt)) + INT32_C(32768)), INT32_C(16));
        const int32_t rp = ((neg) ? ((ptlf_ext_bIAS16() - de)) : ((ptlf_ext_bIAS16() + de)));
        if (rp < INT32_C(1)) {
          return INT32_C(1);
        } else {
          if (ptlf_ext_cODE_MAX16() < rp) {
            return ptlf_ext_cODE_MAX16();
          } else {
            return rp;
          }
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_sig_z(int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if (r == INT32_C(0)) {
    return INT32_C(16093);
  } else {
    const int32_t e = ptlf_ext_p16_exp_z(ptlf_ext_p16_neg(c));
    const int32_t re = ptlf_ext_code_r(e);
    if (!(ptlf_ext_code_neg(c))) {
      const int32_t r_out = (ptlf_ext_bIAS16() - ptlf_ext_p16_log1p_part((ptlf_ext_bIAS16() - re)));
      if (r_out < INT32_C(1)) {
        return INT32_C(1);
      } else {
        return r_out;
      }
    } else {
      const int32_t r_out = (((INT32_C(2) * ptlf_ext_bIAS16()) - re) - ptlf_ext_p16_log1p_part((re - ptlf_ext_bIAS16())));
      if (r_out < INT32_C(1)) {
        return INT32_C(1);
      } else {
        if (ptlf_ext_cODE_MAX16() < r_out) {
          return ptlf_ext_cODE_MAX16();
        } else {
          return r_out;
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_silu_z(int32_t c) {
  return ptlf_ext_p16_mul_z(c, ptlf_ext_p16_sig_z(c));
}

PTLF_FINLINE int32_t ptlf_ext_p16_swiglu_z(int32_t g, int32_t u) {
  return ptlf_ext_p16_mul_z(ptlf_ext_p16_silu_z(g), u);
}

PTLF_FINLINE int32_t ptlf_ext_m_msb32(int32_t x) {
  if (INT32_C(65536) <= x) {
    const int32_t n1 = INT32_C(16);
    const int32_t x1 = ptlf_ext_asr(x, INT32_C(16));
    if (INT32_C(256) <= x1) {
      const int32_t n2 = (n1 + INT32_C(8));
      const int32_t x2 = ptlf_ext_asr(x1, INT32_C(8));
      if (INT32_C(16) <= x2) {
        const int32_t n3 = (n2 + INT32_C(4));
        const int32_t x3 = ptlf_ext_asr(x2, INT32_C(4));
        if (INT32_C(4) <= x3) {
          const int32_t n4 = (n3 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x3, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x3) {
            return (n3 + INT32_C(1));
          } else {
            return n3;
          }
        }
      } else {
        if (INT32_C(4) <= x2) {
          const int32_t n4 = (n2 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x2, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x2) {
            return (n2 + INT32_C(1));
          } else {
            return n2;
          }
        }
      }
    } else {
      if (INT32_C(16) <= x1) {
        const int32_t n3 = (n1 + INT32_C(4));
        const int32_t x3 = ptlf_ext_asr(x1, INT32_C(4));
        if (INT32_C(4) <= x3) {
          const int32_t n4 = (n3 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x3, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x3) {
            return (n3 + INT32_C(1));
          } else {
            return n3;
          }
        }
      } else {
        if (INT32_C(4) <= x1) {
          const int32_t n4 = (n1 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x1, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x1) {
            return (n1 + INT32_C(1));
          } else {
            return n1;
          }
        }
      }
    }
  } else {
    const int32_t n1 = INT32_C(0);
    if (INT32_C(256) <= x) {
      const int32_t n2 = (n1 + INT32_C(8));
      const int32_t x2 = ptlf_ext_asr(x, INT32_C(8));
      if (INT32_C(16) <= x2) {
        const int32_t n3 = (n2 + INT32_C(4));
        const int32_t x3 = ptlf_ext_asr(x2, INT32_C(4));
        if (INT32_C(4) <= x3) {
          const int32_t n4 = (n3 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x3, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x3) {
            return (n3 + INT32_C(1));
          } else {
            return n3;
          }
        }
      } else {
        if (INT32_C(4) <= x2) {
          const int32_t n4 = (n2 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x2, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x2) {
            return (n2 + INT32_C(1));
          } else {
            return n2;
          }
        }
      }
    } else {
      if (INT32_C(16) <= x) {
        const int32_t n3 = (n1 + INT32_C(4));
        const int32_t x3 = ptlf_ext_asr(x, INT32_C(4));
        if (INT32_C(4) <= x3) {
          const int32_t n4 = (n3 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x3, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x3) {
            return (n3 + INT32_C(1));
          } else {
            return n3;
          }
        }
      } else {
        if (INT32_C(4) <= x) {
          const int32_t n4 = (n1 + INT32_C(2));
          const int32_t x4 = ptlf_ext_asr(x, INT32_C(2));
          if (INT32_C(2) <= x4) {
            return (n4 + INT32_C(1));
          } else {
            return n4;
          }
        } else {
          if (INT32_C(2) <= x) {
            return (n1 + INT32_C(1));
          } else {
            return n1;
          }
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_bexp_rungs(int32_t bexp) {
  return ptlf_ext_div_rnd((bexp * INT32_C(298180)), INT32_C(1024));
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_encode_norm_r(int neg, int32_t r_bias, int32_t bexp, int32_t s_norm) {
  if (s_norm <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (s_norm < INT32_C(7714527)) {
      const int32_t q_hi = INT32_C(0);
      const int32_t idx0 = ptlf_ext_asr(((ptlf_ext_asr((s_norm + INT32_C(1024)), INT32_C(11)) - INT32_C(2048)) + INT32_C(2)), INT32_C(2));
      const int32_t idx = (((idx0 < INT32_C(0))) ? (INT32_C(0)) : ((((INT32_C(429) < idx0)) ? (INT32_C(429)) : (idx0))));
      const int32_t k = ptlf_ext_k_lut_at(idx);
      const int32_t r_raw = ((((INT32_C(16384) + r_bias) + (q_hi * INT32_C(256))) + k) + ptlf_ext_m_q8_bexp_rungs(bexp));
      const int32_t r_out = (((r_raw < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_raw)) ? (ptlf_ext_cODE_MAX16()) : (r_raw))));
      if (neg) {
        return (ptlf_ext_sIGN16() | r_out);
      } else {
        return r_out;
      }
    } else {
      const int32_t q_hi = INT32_C(1);
      const int32_t s2 = ptlf_ext_asr(((ptlf_ext_asr((s_norm + INT32_C(32)), INT32_C(6)) * INT32_C(2227)) + INT32_C(32)), INT32_C(6));
      const int32_t idx0 = ptlf_ext_asr(((ptlf_ext_asr((s2 + INT32_C(1024)), INT32_C(11)) - INT32_C(2048)) + INT32_C(2)), INT32_C(2));
      const int32_t idx = (((idx0 < INT32_C(0))) ? (INT32_C(0)) : ((((INT32_C(429) < idx0)) ? (INT32_C(429)) : (idx0))));
      const int32_t k = ptlf_ext_k_lut_at(idx);
      const int32_t r_raw = ((((INT32_C(16384) + r_bias) + (q_hi * INT32_C(256))) + k) + ptlf_ext_m_q8_bexp_rungs(bexp));
      const int32_t r_out = (((r_raw < INT32_C(1))) ? (INT32_C(1)) : ((((ptlf_ext_cODE_MAX16() < r_raw)) ? (ptlf_ext_cODE_MAX16()) : (r_raw))));
      if (neg) {
        return (ptlf_ext_sIGN16() | r_out);
      } else {
        return r_out;
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_of_pos_int_z(int32_t n0) {
  if (n0 <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (n0 == INT32_C(1)) {
      return ptlf_ext_oNE16();
    } else {
      const int32_t e2 = ptlf_ext_m_msb32(n0);
      int32_t _t0;
      if (e2 <= INT32_C(22)) {
        _t0 = ptlf_ext_lsl(n0, (INT32_C(22) - e2));
      } else {
        const int32_t half = ptlf_ext_lsl(INT32_C(1), (e2 - INT32_C(23)));
        _t0 = (((n0 <= (INT32_C(2147483647) - half))) ? (ptlf_ext_asr((n0 + half), (e2 - INT32_C(22)))) : (INT32_C(8388607)));
      }
      const int32_t s_norm = _t0;
      return ptlf_ext_m_q8_encode_norm_r(0, INT32_C(0), e2, s_norm);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_ln_z(int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if (r == INT32_C(0)) {
    return (ptlf_ext_sIGN16() | ptlf_ext_cODE_MAX16());
  } else {
    const int32_t d = (r - ptlf_ext_bIAS16());
    if (d == INT32_C(0)) {
      return INT32_C(0);
    } else {
      const int neg = (d < INT32_C(0));
      const int32_t mag = ((neg) ? ((-(d))) : (d));
      const int32_t e2 = ptlf_ext_m_msb32(mag);
      const int32_t s_norm = (((e2 <= INT32_C(22))) ? (ptlf_ext_lsl(mag, (INT32_C(22) - e2))) : (ptlf_ext_asr((mag + ptlf_ext_lsl(INT32_C(1), (e2 - INT32_C(23)))), (e2 - INT32_C(22)))));
      return ptlf_ext_m_q8_encode_norm_r(neg, INT32_C(-2538), e2, s_norm);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_LN2(void) {
  return INT32_C(16230);
}

PTLF_FINLINE int32_t ptlf_ext_p16_softplus_z(int32_t x) {
  if (ptlf_ext_code_r(x) == INT32_C(0)) {
    return ptlf_ext_p16_LN2();
  } else {
    if (!(ptlf_ext_code_neg(x))) {
      return ptlf_ext_p16_add_z(x, ptlf_ext_p16_ln_z(ptlf_ext_p16_add_z(ptlf_ext_oNE16(), ptlf_ext_p16_exp_z(ptlf_ext_p16_neg(x)))));
    } else {
      return ptlf_ext_p16_ln_z(ptlf_ext_p16_add_z(ptlf_ext_oNE16(), ptlf_ext_p16_exp_z(x)));
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_inv_sqrt_dim_z(int32_t d) {
  return ptlf_ext_p16_rsqrt(ptlf_ext_p16_of_pos_int_z(d));
}

PTLF_FINLINE int32_t ptlf_ext_had_trib_corr_z(int32_t k) {
  if (k == INT32_C(0)) {
    return INT32_C(16384);
  } else {
    if (k == INT32_C(1)) {
      return INT32_C(16605);
    } else {
      if (k == INT32_C(2)) {
        return INT32_C(16314);
      } else {
        if (k == INT32_C(3)) {
          return INT32_C(16534);
        } else {
          if (k == INT32_C(4)) {
            return INT32_C(16243);
          } else {
            return INT32_C(16464);
          }
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_clamp_odd_bpw(int32_t b) {
  if (b <= INT32_C(2)) {
    return INT32_C(2);
  } else {
    if (b <= INT32_C(4)) {
      return INT32_C(3);
    } else {
      if (b <= INT32_C(6)) {
        return INT32_C(5);
      } else {
        if (b <= INT32_C(8)) {
          return INT32_C(7);
        } else {
          return INT32_C(9);
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_select_bpw_z(int32_t b_user, int32_t rank, int32_t role) {
  if ((rank == INT32_C(2)) && (role == INT32_C(5))) {
    return INT32_C(7);
  } else {
    if ((!((rank == INT32_C(2)))) || (!((role == INT32_C(7))))) {
      return INT32_C(9);
    } else {
      return ptlf_ext_clamp_odd_bpw(b_user);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_lin_levels(int32_t b) {
  return (ptlf_ext_lsl(INT32_C(1), b) - INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_m_quant_lin_mag(int32_t b, int32_t max_abs, int32_t abs_x) {
  if (max_abs <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t lvls = ptlf_ext_m_lin_levels(b);
    const int32_t q = ptlf_ext_div_rnd((abs_x * lvls), max_abs);
    return ptlf_ext_min(lvls, q);
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_quant_lin_rec(int32_t b, int32_t max_abs) {
  if (max_abs <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_div_rnd(ptlf_ext_lsl(ptlf_ext_m_lin_levels(b), INT32_C(18)), max_abs);
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_quant_lin_mag_rec(int32_t lvls, int32_t abs_x, int32_t rec0) {
  return ptlf_ext_min(lvls, ptlf_ext_asr(((abs_x * rec0) + INT32_C(131072)), INT32_C(18)));
}

PTLF_FINLINE int32_t ptlf_ext_m_rot_fx_exact(int32_t q_max_u, int32_t c) {
  const int32_t r = ptlf_ext_code_r(c);
  if (r == INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t d = (q_max_u - ptlf_ext_asr(r, INT32_C(8)));
    if (d < INT32_C(0)) {
      return INT32_C(0);
    } else {
      if (INT32_C(15) <= d) {
        return INT32_C(0);
      } else {
        const int32_t mag = (ptlf_ext_trib_at((INT32_C(16) - d)) * ptlf_ext_mant_at((r & INT32_C(255))));
        if (ptlf_ext_code_neg(c)) {
          return (-(mag));
        } else {
          return mag;
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_mul_32_div_49(int32_t x) {
  return ((ptlf_ext_zdiv(x, INT32_C(49)) * INT32_C(32)) + ptlf_ext_div_rnd((ptlf_ext_zmod(x, INT32_C(49)) * INT32_C(32)), INT32_C(49)));
}

PTLF_FINLINE ptlf_ext_pair2_t ptlf_ext_horner_ones_divmod(int32_t n0, int32_t a, int32_t m, int32_t q, int32_t r) {
  if (n0 == INT32_C(0)) {
    ptlf_ext_pair2_t _t0 = { q, r };
    return _t0;
  } else {
    const int32_t n_p = (n0 - INT32_C(1));
    const int32_t s = ((INT32_C(2) * r) + a);
    if ((INT32_C(2) * m) <= s) {
      return ptlf_ext_horner_ones_divmod(n_p, a, m, ((INT32_C(2) * q) + INT32_C(2)), (s - (INT32_C(2) * m)));
    } else {
      if (m <= s) {
        return ptlf_ext_horner_ones_divmod(n_p, a, m, ((INT32_C(2) * q) + INT32_C(1)), (s - m));
      } else {
        return ptlf_ext_horner_ones_divmod(n_p, a, m, (INT32_C(2) * q), s);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_quant_lin_exact(int32_t b, int32_t abs_x, int32_t max_abs) {
  if (max_abs <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t lvls = ptlf_ext_m_lin_levels(b);
    if (max_abs <= abs_x) {
      return lvls;
    } else {
      const ptlf_ext_pair2_t _t0 = ptlf_ext_horner_ones_divmod(ptlf_ext_z_to_nat(b), abs_x, max_abs, INT32_C(0), INT32_C(0));
      const int32_t q = _t0.fst;
      const int32_t r = _t0.snd;
      const int32_t q_rnd = (((max_abs <= (INT32_C(2) * r))) ? ((q + INT32_C(1))) : (q));
      return ptlf_ext_min(lvls, q_rnd);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_recon_lin_exact(int32_t lvls, int32_t qv, int32_t max_abs) {
  if (lvls <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t aq = ptlf_ext_abs(qv);
    const int32_t mag = ((ptlf_ext_zdiv(max_abs, lvls) * aq) + ptlf_ext_div_rnd((ptlf_ext_zmod(max_abs, lvls) * aq), lvls));
    if (qv < INT32_C(0)) {
      return (-(mag));
    } else {
      return mag;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_dot_norm_shift(int32_t b, int32_t dot) {
  if (b < INT32_C(5)) {
    return ptlf_ext_lsl(dot, (INT32_C(5) - b));
  } else {
    if (b == INT32_C(5)) {
      return dot;
    } else {
      return ptlf_ext_asr((dot + ptlf_ext_lsl(INT32_C(1), (b - INT32_C(6)))), (b - INT32_C(5)));
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_dot_had5_scale(int32_t b) {
  if (b <= INT32_C(3)) {
    return INT32_C(16522);
  } else {
    if (b <= INT32_C(5)) {
      return INT32_C(16479);
    } else {
      if (b <= INT32_C(7)) {
        return INT32_C(16469);
      } else {
        return INT32_C(16467);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m32_lin_level_i8(int32_t b, int32_t mag) {
  const int32_t lvls = ptlf_ext_m32_levels(b);
  if (mag <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (lvls <= mag) {
      return INT32_C(127);
    } else {
      return ptlf_ext_div_rnd((INT32_C(127) * mag), lvls);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_lin_i8_from_m9(int32_t mag) {
  return ptlf_ext_div_rnd((mag * INT32_C(127)), INT32_C(511));
}

PTLF_FINLINE int32_t ptlf_ext_m_lin_i8_fast(int32_t mag) {
  const int32_t w = ((mag * INT32_C(127)) + INT32_C(255));
  return ptlf_ext_asr(((w + ptlf_ext_asr(w, INT32_C(9))) + INT32_C(1)), INT32_C(9));
}

PTLF_FINLINE int32_t ptlf_ext_m_rel_scale_q12(int32_t q_max_u, int32_t sc) {
  const int32_t r = ptlf_ext_code_r(sc);
  if (r == INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_lsl(ptlf_ext_scale_down_binexp(ptlf_ext_mant_poly3((r & INT32_C(255))), (q_max_u - ptlf_ext_asr(r, INT32_C(8)))), INT32_C(1));
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_rel_scale_q12_exact(int32_t q_max_u, int32_t sc) {
  const int32_t r = ptlf_ext_code_r(sc);
  if (r == INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t d = (q_max_u - ptlf_ext_asr(r, INT32_C(8)));
    if (d < INT32_C(0)) {
      return INT32_C(0);
    } else {
      if (INT32_C(15) <= d) {
        return INT32_C(0);
      } else {
        return ptlf_ext_div_rnd((INT32_C(2) * (ptlf_ext_trib_at((INT32_C(16) - d)) * ptlf_ext_mant_at((r & INT32_C(255))))), INT32_C(3136));
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_mulhrs_s16(int32_t a, int32_t b) {
  return ptlf_ext_asr(((a * b) + INT32_C(16384)), INT32_C(15));
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_chunk_len(int32_t b) {
  if (b <= INT32_C(7)) {
    return INT32_C(16);
  } else {
    return INT32_C(2);
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_dot_shift(int32_t b) {
  if (b <= INT32_C(7)) {
    return INT32_C(0);
  } else {
    return INT32_C(1);
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_chunk_shift(int32_t b, int32_t nb) {
  const int32_t clen = ptlf_ext_m_q8_chunk_len(b);
  const int32_t n_chunks = ptlf_ext_zdiv(((nb + clen) - INT32_C(1)), clen);
  if (n_chunks <= INT32_C(1)) {
    return INT32_C(0);
  } else {
    if (n_chunks <= INT32_C(4)) {
      return INT32_C(2);
    } else {
      if (n_chunks <= INT32_C(16)) {
        return INT32_C(4);
      } else {
        if (n_chunks <= INT32_C(64)) {
          return INT32_C(6);
        } else {
          return INT32_C(8);
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_had_r_off(int32_t b) {
  if (b <= INT32_C(2)) {
    return INT32_C(-2416);
  } else {
    if (b <= INT32_C(3)) {
      return INT32_C(-2772);
    } else {
      if (b <= INT32_C(5)) {
        return INT32_C(-3398);
      } else {
        if (b <= INT32_C(7)) {
          return INT32_C(-3990);
        } else {
          return INT32_C(-4869);
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_width(int32_t b) {
  return (b + INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_radix(int32_t b) {
  return ((INT32_C(2) * ptlf_ext_m_lin_levels(b)) + INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_arity(int32_t b) {
  if (b <= INT32_C(3)) {
    return INT32_C(8);
  } else {
    if (b <= INT32_C(5)) {
      return INT32_C(5);
    } else {
      if (b <= INT32_C(7)) {
        return INT32_C(4);
      } else {
        return INT32_C(3);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_words_per_blk(int32_t b) {
  if (b <= INT32_C(3)) {
    return INT32_C(4);
  } else {
    if (b <= INT32_C(5)) {
      return INT32_C(7);
    } else {
      if (b <= INT32_C(7)) {
        return INT32_C(8);
      } else {
        return INT32_C(11);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_enc_coeff(int32_t lvls, int32_t q) {
  return (q + lvls);
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_dec_coeff(int32_t lvls, int32_t c) {
  return (c - lvls);
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_horner_step(int32_t r, int32_t acc, int32_t c) {
  return ptlf_ext_u32_add(ptlf_ext_u32_mul(acc, r), c);
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_pack3(int32_t b, int32_t q0, int32_t q1, int32_t q2) {
  const int32_t lv = ptlf_ext_m_lin_levels(b);
  const int32_t r = ((INT32_C(2) * lv) + INT32_C(1));
  const int32_t a1 = ptlf_ext_m_poly_horner_step(r, (q2 + lv), (q1 + lv));
  return ptlf_ext_m_poly_horner_step(r, a1, (q0 + lv));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_pack4(int32_t b, int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
  const int32_t lv = ptlf_ext_m_lin_levels(b);
  const int32_t r = ((INT32_C(2) * lv) + INT32_C(1));
  const int32_t a2 = ptlf_ext_m_poly_horner_step(r, (q3 + lv), (q2 + lv));
  const int32_t a1 = ptlf_ext_m_poly_horner_step(r, a2, (q1 + lv));
  return ptlf_ext_m_poly_horner_step(r, a1, (q0 + lv));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_pack5(int32_t b, int32_t q0, int32_t q1, int32_t q2, int32_t q3, int32_t q4) {
  const int32_t lv = ptlf_ext_m_lin_levels(b);
  const int32_t r = ((INT32_C(2) * lv) + INT32_C(1));
  const int32_t a3 = ptlf_ext_m_poly_horner_step(r, (q4 + lv), (q3 + lv));
  const int32_t a2 = ptlf_ext_m_poly_horner_step(r, a3, (q2 + lv));
  const int32_t a1 = ptlf_ext_m_poly_horner_step(r, a2, (q1 + lv));
  return ptlf_ext_m_poly_horner_step(r, a1, (q0 + lv));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_pack8(int32_t b, int32_t q0, int32_t q1, int32_t q2, int32_t q3, int32_t q4, int32_t q5, int32_t q6, int32_t q7) {
  const int32_t lv = ptlf_ext_m_lin_levels(b);
  const int32_t r = ((INT32_C(2) * lv) + INT32_C(1));
  const int32_t a6 = ptlf_ext_m_poly_horner_step(r, (q7 + lv), (q6 + lv));
  const int32_t a5 = ptlf_ext_m_poly_horner_step(r, a6, (q5 + lv));
  const int32_t a4 = ptlf_ext_m_poly_horner_step(r, a5, (q4 + lv));
  const int32_t a3 = ptlf_ext_m_poly_horner_step(r, a4, (q3 + lv));
  const int32_t a2 = ptlf_ext_m_poly_horner_step(r, a3, (q2 + lv));
  const int32_t a1 = ptlf_ext_m_poly_horner_step(r, a2, (q1 + lv));
  return ptlf_ext_m_poly_horner_step(r, a1, (q0 + lv));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_peel_q(int32_t b, int32_t w) {
  return ptlf_ext_u32_div(w, ptlf_ext_m_poly_radix(b));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_peel_c(int32_t b, int32_t w) {
  return (ptlf_ext_u32_mod(w, ptlf_ext_m_poly_radix(b)) - ptlf_ext_m_lin_levels(b));
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_shr_n(int32_t r, int32_t n0, int32_t w) {
  if (n0 == INT32_C(0)) {
    return w;
  } else {
    const int32_t n_p = (n0 - INT32_C(1));
    return ptlf_ext_m_poly_shr_n(r, n_p, ptlf_ext_u32_div(w, r));
  }
}

PTLF_FINLINE int32_t ptlf_ext_m_poly_coeff_at(int32_t b, int32_t j, int32_t w) {
  const int32_t lv = ptlf_ext_m_lin_levels(b);
  const int32_t r = ((INT32_C(2) * lv) + INT32_C(1));
  return (ptlf_ext_u32_mod(ptlf_ext_m_poly_shr_n(r, ptlf_ext_z_to_nat(j), w), r) - lv);
}

PTLF_FINLINE int32_t ptlf_ext_m_mdiv_d2(int32_t w, int32_t w0) {
  return ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, ptlf_ext_u32_shr(w0, w)), INT32_C(1)), w);
}

PTLF_FINLINE int32_t ptlf_ext_m_mdiv_d3(int32_t w, int32_t w0) {
  const int32_t q1 = ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, ptlf_ext_u32_shr(w0, w)), INT32_C(1)), w);
  return ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, q1), INT32_C(1)), w);
}

PTLF_FINLINE int32_t ptlf_ext_m_mdiv_d4(int32_t w, int32_t w0) {
  const int32_t s = ptlf_ext_u32_add(ptlf_ext_u32_shr(w0, w), ptlf_ext_u32_shr(w0, (INT32_C(2) * w)));
  const int32_t q1 = ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, s), INT32_C(1)), w);
  return ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, q1), INT32_C(1)), w);
}

PTLF_FINLINE int32_t ptlf_ext_m_mdiv_d6(int32_t w, int32_t w0) {
  const int32_t s0 = ptlf_ext_u32_add(ptlf_ext_u32_shr(w0, w), ptlf_ext_u32_shr(w0, (INT32_C(2) * w)));
  const int32_t s = ptlf_ext_u32_add(s0, ptlf_ext_u32_shr(s0, (INT32_C(2) * w)));
  const int32_t q1 = ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, s), INT32_C(1)), w);
  return ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, q1), INT32_C(1)), w);
}

PTLF_FINLINE int32_t ptlf_ext_m_mdiv_d8(int32_t w, int32_t w0) {
  const int32_t s0 = ptlf_ext_u32_add(ptlf_ext_u32_shr(w0, w), ptlf_ext_u32_shr(w0, (INT32_C(2) * w)));
  const int32_t s1 = ptlf_ext_u32_add(s0, ptlf_ext_u32_shr(s0, (INT32_C(2) * w)));
  const int32_t s = ptlf_ext_u32_add(s1, ptlf_ext_u32_shr(s1, (INT32_C(4) * w)));
  const int32_t q1 = ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, s), INT32_C(1)), w);
  return ptlf_ext_u32_shr(ptlf_ext_u32_add(ptlf_ext_u32_add(w0, q1), INT32_C(1)), w);
}

PTLF_FINLINE int32_t ptlf_ext_m_mrem_s(int32_t lvls, int32_t r, int32_t w, int32_t q) {
  return ((ptlf_ext_u32_add(w, q) & r) - lvls);
}

PTLF_FINLINE int32_t ptlf_ext_m_attn_v_r_bias(int32_t q_pv) {
  return ((q_pv * INT32_C(256)) - INT32_C(2620));
}

PTLF_FINLINE int32_t ptlf_ext_m_corr_r_off(void) {
  return INT32_C(-1953);
}

PTLF_FINLINE int32_t ptlf_ext_m_q8_encode_hsum(int32_t hsum, int32_t r_bias, int32_t sh_tot) {
  if ((hsum == INT32_C(0)) || (r_bias <= INT32_C(-1000000000))) {
    return INT32_C(0);
  } else {
    if (hsum <= INT32_C(-2147483647)) {
      return ptlf_ext_m_q8_encode_norm_r(1, r_bias, ((INT32_C(30) + sh_tot) - INT32_C(9)), INT32_C(8388607));
    } else {
      const int neg = (hsum < INT32_C(0));
      const int32_t mag = ((neg) ? ((-(hsum))) : (hsum));
      const int32_t e2 = ptlf_ext_m_msb32(mag);
      const int32_t s_norm = (((e2 <= INT32_C(22))) ? (ptlf_ext_lsl(mag, (INT32_C(22) - e2))) : (ptlf_ext_asr((mag + ptlf_ext_lsl(INT32_C(1), (e2 - INT32_C(23)))), (e2 - INT32_C(22)))));
      return ptlf_ext_m_q8_encode_norm_r(neg, r_bias, ((e2 + sh_tot) - INT32_C(9)), s_norm);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_G4_TWO(void) {
  return INT32_C(16675);
}

PTLF_FINLINE int32_t ptlf_ext_p16_G4_HALF(void) {
  return INT32_C(16093);
}

PTLF_FINLINE int32_t ptlf_ext_p16_G4_SQRT_2_PI(void) {
  return INT32_C(16289);
}

PTLF_FINLINE int32_t ptlf_ext_p16_G4_GELU_C(void) {
  return INT32_C(15079);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_layer_rope_n_rot(int32_t n_rot, int32_t head_dim) {
  if ((INT32_C(0) < n_rot) && (n_rot <= head_dim)) {
    return n_rot;
  } else {
    return head_dim;
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_attn_ctx_end(int non_causal, int32_t pos, int32_t seq_len) {
  if (non_causal) {
    if (seq_len <= INT32_C(1)) {
      return INT32_C(0);
    } else {
      return (seq_len - INT32_C(1));
    }
  } else {
    return pos;
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_tanh_z(int32_t x) {
  return ptlf_ext_p16_sub_z(ptlf_ext_p16_mul_z(ptlf_ext_p16_G4_TWO(), ptlf_ext_p16_sig_z(ptlf_ext_p16_mul_z(ptlf_ext_p16_G4_TWO(), x))), ptlf_ext_oNE16());
}

PTLF_FINLINE int32_t ptlf_ext_p16_gelu_tanh_z(int32_t x) {
  const int32_t x3 = ptlf_ext_p16_mul_z(x, ptlf_ext_p16_mul_z(x, x));
  const int32_t inner = ptlf_ext_p16_mul_z(ptlf_ext_p16_G4_SQRT_2_PI(), ptlf_ext_p16_add_z(x, ptlf_ext_p16_mul_z(ptlf_ext_p16_G4_GELU_C(), x3)));
  return ptlf_ext_p16_mul_z(ptlf_ext_p16_G4_HALF(), ptlf_ext_p16_mul_z(x, ptlf_ext_p16_add_z(ptlf_ext_oNE16(), ptlf_ext_p16_tanh_z(inner))));
}

PTLF_FINLINE int32_t ptlf_ext_p16_geglu_z(int32_t gate, int32_t up) {
  return ptlf_ext_p16_mul_z(ptlf_ext_p16_gelu_tanh_z(gate), up);
}

PTLF_FINLINE int32_t ptlf_ext_p16_softcap_z(int32_t cap, int32_t x) {
  return ptlf_ext_p16_mul_z(cap, ptlf_ext_p16_tanh_z(ptlf_ext_p16_div_z(x, cap)));
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_attn_sh_v(int32_t n_ctx) {
  if (n_ctx <= INT32_C(64)) {
    return INT32_C(0);
  } else {
    if (n_ctx <= INT32_C(1024)) {
      return INT32_C(4);
    } else {
      return INT32_C(8);
    }
  }
}

PTLF_FINLINE int ptlf_ext_ptlf_rope_is_split(int32_t rope_type) {
  return (((rope_type == INT32_C(2)) || (rope_type == INT32_C(8))) || (rope_type == INT32_C(40)));
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_altup_correct_elem(int32_t pr_s, int32_t pr_act, int32_t ac, int32_t coef) {
  return ptlf_ext_p16_add_z(pr_s, ptlf_ext_p16_mul_z(ptlf_ext_p16_sub_z(ac, pr_act), coef));
}

PTLF_FINLINE int32_t ptlf_ext_m9_BPW(void) {
  return INT32_C(9);
}

PTLF_FINLINE int32_t ptlf_ext_m9_WORDS_PER_BLK(void) {
  return INT32_C(11);
}

PTLF_FINLINE int32_t ptlf_ext_repack_blk_idx(int32_t n_rows4, int32_t nb, int32_t r, int32_t b) {
  if (r < n_rows4) {
    return ((((ptlf_ext_asr(r, INT32_C(2)) * nb) + b) * INT32_C(4)) + (r & INT32_C(3)));
  } else {
    return (((n_rows4 * nb) + ((r - n_rows4) * nb)) + b);
  }
}

PTLF_FINLINE int32_t ptlf_ext_select_corr_k(int enable_corr, int32_t b) {
  if (!(enable_corr)) {
    return INT32_C(0);
  } else {
    if (b <= INT32_C(3)) {
      return INT32_C(4);
    } else {
      if (b <= INT32_C(5)) {
        return INT32_C(2);
      } else {
        return INT32_C(0);
      }
    }
  }
}

PTLF_FINLINE int ptlf_ext_loader_use_geglu(int32_t arch_id, int has_ple_or_altup) {
  return (((arch_id == INT32_C(1)) || (arch_id == INT32_C(2))) || has_ple_or_altup);
}

PTLF_FINLINE int ptlf_ext_loader_use_reglu(int32_t arch_id) {
  return (arch_id == INT32_C(3));
}

PTLF_FINLINE int ptlf_ext_loader_use_v_norm(int32_t arch_id) {
  return (arch_id == INT32_C(2));
}

PTLF_FINLINE int ptlf_ext_loader_moe_pre_attn_router(int32_t arch_id) {
  return (arch_id == INT32_C(3));
}

PTLF_FINLINE int ptlf_ext_loader_moe_norm_weights(int32_t arch_id, int expert_weights_norm, int has_gate_inp_b, int has_gate_inp_s) {
  return (expert_weights_norm || (has_gate_inp_b || (has_gate_inp_s || (arch_id == INT32_C(4)))));
}

PTLF_FINLINE int ptlf_ext_loader_attn_scale_is_one(int32_t arch_id, int has_altup) {
  return ((arch_id == INT32_C(2)) || has_altup);
}

PTLF_FINLINE int ptlf_ext_loader_embd_scale_enabled(int32_t arch_id, int has_ple_or_altup) {
  return (((arch_id == INT32_C(1)) || (arch_id == INT32_C(2))) || has_ple_or_altup);
}

PTLF_FINLINE int32_t ptlf_ext_loader_kv_src_layer(int has_kv, int32_t kv_src, int32_t l) {
  if ((!(has_kv)) && ((INT32_C(0) <= kv_src) && (kv_src < l))) {
    return kv_src;
  } else {
    return INT32_C(-1);
  }
}

PTLF_FINLINE int ptlf_ext_loader_can_left_rot(int has_ple_or_altup, int has_post_norm, int has_laurel, int has_out_scale, int embd_div32) {
  return ((!(has_ple_or_altup)) && ((!(has_post_norm)) && ((!(has_laurel)) && ((!(has_out_scale)) && embd_div32))));
}

PTLF_FINLINE int32_t ptlf_ext_loader_router_gamma_sel(int moe_pre_attn, int has_gate_inp_s, int has_pre_norm_2) {
  if (moe_pre_attn) {
    return INT32_C(0);
  } else {
    if (has_gate_inp_s) {
      return INT32_C(3);
    } else {
      if (has_pre_norm_2) {
        return INT32_C(2);
      } else {
        return INT32_C(1);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_loader_classify_role(int32_t n_dims, int32_t mask) {
  if (!((n_dims == INT32_C(2)))) {
    if (n_dims == INT32_C(1)) {
      return INT32_C(0);
    } else {
      return INT32_C(1);
    }
  } else {
    if (!(((mask & INT32_C(1)) == INT32_C(0)))) {
      return INT32_C(0);
    } else {
      if (!(((mask & INT32_C(2)) == INT32_C(0)))) {
        return INT32_C(2);
      } else {
        if (!(((mask & INT32_C(4)) == INT32_C(0)))) {
          return INT32_C(3);
        } else {
          if (!(((mask & INT32_C(8)) == INT32_C(0)))) {
            return INT32_C(4);
          } else {
            if (!(((mask & INT32_C(16)) == INT32_C(0)))) {
              return INT32_C(5);
            } else {
              if (!(((mask & INT32_C(32)) == INT32_C(0)))) {
                return INT32_C(6);
              } else {
                return INT32_C(7);
              }
            }
          }
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_loader_pack_mode(int32_t b, int32_t corr_k, int32_t has_amx_or_vnni, int32_t n_rows, int32_t nb) {
  if ((n_rows <= INT32_C(0)) || (nb <= INT32_C(0))) {
    return INT32_C(0);
  } else {
    if ((b == INT32_C(7)) && ((!((has_amx_or_vnni == INT32_C(0)))) && ((INT32_C(16) <= n_rows) && ((n_rows & INT32_C(15)) == INT32_C(0))))) {
      return INT32_C(3);
    } else {
      if ((INT32_C(9) <= b) && (corr_k == INT32_C(0))) {
        return INT32_C(1);
      } else {
        if ((b == INT32_C(7)) && (corr_k == INT32_C(0))) {
          return INT32_C(2);
        } else {
          return INT32_C(0);
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_loader_swar2_guard(int32_t b) {
  if (b <= INT32_C(2)) {
    return INT32_C(11);
  } else {
    return INT32_C(12);
  }
}

PTLF_FINLINE int32_t ptlf_ext_loader_corr_pre_sh(int32_t nb_pow2) {
  if (nb_pow2 <= INT32_C(32)) {
    return INT32_C(0);
  } else {
    if (nb_pow2 <= INT32_C(512)) {
      return INT32_C(4);
    } else {
      return INT32_C(8);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_u16_MAX(void) {
  return INT32_C(65535);
}

PTLF_FINLINE int32_t ptlf_ext_p16_BIAS(void) {
  return INT32_C(16384);
}

PTLF_FINLINE int32_t ptlf_ext_p16_CMAX(void) {
  return INT32_C(32767);
}

PTLF_FINLINE int32_t ptlf_ext_p16_SIGN(void) {
  return INT32_C(32768);
}

typedef struct { int32_t sc_loads; int32_t sc_alu_madd; int32_t sc_hsums; int32_t sc_branches; int32_t sc_spills; } ptlf_ext_simd_block_cost_t;

PTLF_FINLINE int32_t ptlf_ext_simd_total_insns(ptlf_ext_simd_block_cost_t c) {
  return ((((c.sc_loads + c.sc_alu_madd) + c.sc_hsums) + c.sc_branches) + c.sc_spills);
}

PTLF_FINLINE ptlf_ext_simd_block_cost_t ptlf_ext_cost_ggml_q8_0_block(void) {
  ptlf_ext_simd_block_cost_t _t0 = { INT32_C(2), INT32_C(8), INT32_C(0), INT32_C(0), INT32_C(0) };
  return _t0;
}

PTLF_FINLINE ptlf_ext_simd_block_cost_t ptlf_ext_cost_ptlf_dyn_renorm_block(void) {
  ptlf_ext_simd_block_cost_t _t0 = { INT32_C(3), INT32_C(19), INT32_C(5), INT32_C(1), INT32_C(2) };
  return _t0;
}

PTLF_FINLINE ptlf_ext_simd_block_cost_t ptlf_ext_cost_ptlf_m_q8_i8_block(void) {
  ptlf_ext_simd_block_cost_t _t0 = { INT32_C(1), INT32_C(5), INT32_C(0), INT32_C(0), INT32_C(0) };
  return _t0;
}

PTLF_FINLINE ptlf_ext_simd_block_cost_t ptlf_ext_cost_ptlf_m_q8_i16_block(void) {
  ptlf_ext_simd_block_cost_t _t0 = { INT32_C(2), INT32_C(5), INT32_C(0), INT32_C(0), INT32_C(0) };
  return _t0;
}

PTLF_FINLINE int32_t ptlf_ext_cost_layer_chain_insns(ptlf_ext_simd_block_cost_t blk_cost, int32_t nb_embd, int32_t nb_kv, int32_t nb_ff) {
  const int32_t c_blk = ptlf_ext_simd_total_insns(blk_cost);
  const int32_t n_qkv_rows = ((INT32_C(32) * nb_embd) + (INT32_C(64) * nb_kv));
  const int32_t n_wo_rows = (INT32_C(32) * nb_embd);
  const int32_t n_ffn_rows = (INT32_C(64) * nb_ff);
  const int32_t n_down_rows = (INT32_C(32) * nb_embd);
  return ((((((n_qkv_rows * nb_embd) + (n_wo_rows * nb_embd)) + (n_ffn_rows * nb_embd)) + (n_down_rows * nb_ff)) * c_blk) + (INT32_C(24) * ((INT32_C(2) * nb_embd) + nb_ff)));
}

PTLF_FINLINE int32_t ptlf_ext_amx_vnni_off(int32_t kd, int32_t n0, int32_t j) {
  return (((kd * INT32_C(64)) + (n0 * INT32_C(4))) + j);
}

PTLF_FINLINE int32_t ptlf_ext_amx_wsum128_from_sad(int32_t usum) {
  return ((usum - INT32_C(4096)) * INT32_C(128));
}

PTLF_FINLINE int ptlf_ext_ptlf_tg_enable_m3_stage(void) {
  return 0;
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_tg_batch_size(void) {
  return INT32_C(8);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_lmhead_draft_bpw(void) {
  return INT32_C(3);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_lmhead_verify_bpw(void) {
  return INT32_C(9);
}

PTLF_FINLINE int32_t ptlf_ext_tg_lmhead_select_bpw(int32_t n_out, int32_t buf_count) {
  if (INT32_C(8) <= n_out) {
    return ptlf_ext_ptlf_lmhead_verify_bpw();
  } else {
    if ((buf_count + n_out) < ptlf_ext_ptlf_tg_batch_size()) {
      return ptlf_ext_ptlf_lmhead_draft_bpw();
    } else {
      return ptlf_ext_ptlf_lmhead_verify_bpw();
    }
  }
}

PTLF_FINLINE int ptlf_ext_tg_lmhead_should_verify(int32_t n_out, int32_t buf_count) {
  return ((n_out < ptlf_ext_ptlf_tg_batch_size()) && (ptlf_ext_ptlf_tg_batch_size() <= (buf_count + n_out)));
}

PTLF_FINLINE int32_t ptlf_ext_tg_lmhead_next_count(int32_t n_out, int32_t buf_count) {
  if (ptlf_ext_ptlf_tg_batch_size() <= n_out) {
    return INT32_C(0);
  } else {
    if (ptlf_ext_ptlf_tg_batch_size() <= (buf_count + n_out)) {
      return INT32_C(0);
    } else {
      return (buf_count + n_out);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_tg_lmhead_rollback_pos(int32_t base_pos, int32_t n_accepted) {
  return ((base_pos + n_accepted) + INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_tg_radix_clamp_len(int32_t pos, int32_t cur_len) {
  if ((INT32_C(0) <= pos) && (pos <= cur_len)) {
    return pos;
  } else {
    return cur_len;
  }
}

PTLF_FINLINE int32_t ptlf_ext_tg_effective_pos(int32_t raw_pos, int32_t pos_delta) {
  if (raw_pos <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_max(INT32_C(0), (raw_pos - pos_delta));
  }
}

PTLF_FINLINE int32_t ptlf_ext_tg_update_pos_delta(int32_t raw_pos, int32_t expected_rb_pos, int32_t cur_delta) {
  if (raw_pos <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (expected_rb_pos < INT32_C(0)) {
      return cur_delta;
    } else {
      return ptlf_ext_max(INT32_C(0), (raw_pos - expected_rb_pos));
    }
  }
}

PTLF_FINLINE int ptlf_ext_p16_gt_signed_z(int32_t a, int32_t b) {
  return (!(ptlf_ext_p16_le_signed(a, b)));
}

PTLF_FINLINE int32_t ptlf_ext_cost_lmhead_8tok_direct_m9_bytes(int32_t n_vocab, int32_t nb_embd) {
  return (((INT32_C(8) * n_vocab) * nb_embd) * INT32_C(44));
}

PTLF_FINLINE int32_t ptlf_ext_cost_lmhead_8tok_staged_m3_m9_bytes(int32_t n_vocab, int32_t nb_embd) {
  return ((((INT32_C(7) * n_vocab) * nb_embd) * INT32_C(16)) + ((n_vocab * nb_embd) * INT32_C(44)));
}

PTLF_FINLINE int32_t ptlf_ext_p16_PI(void) {
  return INT32_C(16865);
}

PTLF_FINLINE int32_t ptlf_ext_p16_TWOPI(void) {
  return INT32_C(17156);
}

PTLF_FINLINE int32_t ptlf_ext_p16_INV_2PI(void) {
  return INT32_C(15612);
}

PTLF_FINLINE int32_t ptlf_ext_p16_HALF(void) {
  return INT32_C(16093);
}

PTLF_FINLINE int32_t ptlf_ext_p16_INV_6(void) {
  return INT32_C(15631);
}

PTLF_FINLINE int32_t ptlf_ext_p16_INV_24(void) {
  return INT32_C(15049);
}

PTLF_FINLINE int32_t ptlf_ext_p16_INV_120(void) {
  return INT32_C(14373);
}

PTLF_FINLINE int32_t ptlf_ext_p16_ADAM_B1(void) {
  return INT32_C(16340);
}

PTLF_FINLINE int32_t ptlf_ext_p16_ADAM_B2(void) {
  return INT32_C(16383);
}

PTLF_FINLINE int32_t ptlf_ext_p16_ADAM_EPS(void) {
  return INT32_C(10580);
}

PTLF_FINLINE int32_t ptlf_ext_p16_sq_prim_z(int32_t c) {
  return ptlf_ext_p16_mul_z(c, c);
}

PTLF_FINLINE int32_t ptlf_ext_m7_opt_quant_signed(int32_t s_B, int32_t c) {
  const ptlf_ext_m32_elem_t q = ptlf_ext_m32_quant_elem(INT32_C(7), s_B, c);
  if (q.m32_neg) {
    return (-(q.m32_mag));
  } else {
    return q.m32_mag;
  }
}

PTLF_FINLINE int32_t ptlf_ext_m7_opt_dequant_signed(int32_t s_B, int32_t d) {
  if ((s_B <= INT32_C(0)) || (d == INT32_C(0))) {
    return INT32_C(0);
  } else {
    ptlf_ext_m32_elem_t _t0 = { (d < INT32_C(0)), ptlf_ext_abs(d) };
    return ptlf_ext_m32_dequant_elem(INT32_C(7), s_B, _t0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_aLTUP_CKPT_ONE16(void) {
  return INT32_C(16384);
}

PTLF_FINLINE int32_t ptlf_ext_aLTUP_CKPT_MIN_STREAMS(void) {
  return INT32_C(2);
}

PTLF_FINLINE int32_t ptlf_ext_aLTUP_CKPT_MAX_STREAMS(void) {
  return INT32_C(8);
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_clamp_streams(int32_t n0) {
  if (n0 < ptlf_ext_aLTUP_CKPT_MIN_STREAMS()) {
    return ptlf_ext_aLTUP_CKPT_MIN_STREAMS();
  } else {
    if (ptlf_ext_aLTUP_CKPT_MAX_STREAMS() < n0) {
      return ptlf_ext_aLTUP_CKPT_MAX_STREAMS();
    } else {
      return n0;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_should_emit(int32_t enable_altup, int32_t converged, int32_t has_target) {
  if (enable_altup == INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (has_target == INT32_C(0)) {
      return INT32_C(1);
    } else {
      if (converged == INT32_C(0)) {
        return INT32_C(0);
      } else {
        return INT32_C(1);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_proj_elem(int32_t r, int32_t c) {
  if (r == c) {
    return ptlf_ext_aLTUP_CKPT_ONE16();
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_norm_val(void) {
  return ptlf_ext_aLTUP_CKPT_ONE16();
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_predict_coef_val(void) {
  return INT32_C(0);
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_correct_coef_val(void) {
  return INT32_C(0);
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_router_val(void) {
  return INT32_C(0);
}

PTLF_FINLINE int32_t ptlf_ext_altup_ckpt_active_idx(void) {
  return INT32_C(0);
}

PTLF_FINLINE int32_t ptlf_ext_m2_bitnet_clamp(int32_t w) {
  if (w < INT32_C(-3)) {
    return INT32_C(-3);
  } else {
    if (INT32_C(3) < w) {
      return INT32_C(3);
    } else {
      return w;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m2_bitnet_sign_bit(int32_t w) {
  if (ptlf_ext_m2_bitnet_clamp(w) < INT32_C(0)) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_m2_bitnet_b1_bit(int32_t w) {
  const int32_t a = ptlf_ext_abs(ptlf_ext_m2_bitnet_clamp(w));
  if (INT32_C(2) <= a) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_m2_bitnet_b0_bit(int32_t w) {
  const int32_t a = ptlf_ext_abs(ptlf_ext_m2_bitnet_clamp(w));
  if (a == INT32_C(1)) {
    return INT32_C(1);
  } else {
    if (a == INT32_C(3)) {
      return INT32_C(1);
    } else {
      return INT32_C(0);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_m2_bitnet_epilogue(int32_t acc, int32_t dot32, int32_t sc) {
  return (acc + ptlf_ext_asr((dot32 * sc), INT32_C(3)));
}

PTLF_FINLINE int32_t ptlf_ext_swar2_pack(int32_t b, int32_t a0, int32_t a1) {
  return (a0 + (b * a1));
}

PTLF_FINLINE int32_t ptlf_ext_swar2_dot_packed(int32_t b, int32_t u0, int32_t u1, int32_t v0, int32_t v1) {
  return ptlf_ext_zmod(ptlf_ext_zdiv((ptlf_ext_swar2_pack(b, u1, u0) * ptlf_ext_swar2_pack(b, v0, v1)), b), b);
}

PTLF_FINLINE int32_t ptlf_ext_swar2_signed_dot(int32_t b, int32_t mw, int32_t mx, int32_t w0, int32_t w1, int32_t x0, int32_t x1) {
  const int32_t u0 = (w0 + mw);
  const int32_t u1 = (w1 + mw);
  const int32_t v0 = (x0 + mx);
  const int32_t v1 = (x1 + mx);
  return (((ptlf_ext_swar2_dot_packed(b, u0, u1, v0, v1) - (mx * (u0 + u1))) - (mw * (v0 + v1))) + ((INT32_C(2) * mw) * mx));
}

PTLF_FINLINE int32_t ptlf_ext_swar2_pack_sh(int32_t g, int32_t a0, int32_t a1) {
  return (a0 | ptlf_ext_lsl(a1, g));
}

PTLF_FINLINE int32_t ptlf_ext_swar2_dot_sh(int32_t g, int32_t w_rev_packed, int32_t x_packed) {
  return (ptlf_ext_asr((w_rev_packed * x_packed), g) & (ptlf_ext_lsl(INT32_C(1), g) - INT32_C(1)));
}

PTLF_FINLINE int32_t ptlf_ext_swar2_row_pack(int32_t g, int32_t wa, int32_t wb) {
  return (wa + ptlf_ext_lsl(wb, g));
}

PTLF_FINLINE int32_t ptlf_ext_swar2_row_hi(int32_t g, int32_t acc) {
  return ptlf_ext_asr((acc + ptlf_ext_lsl(INT32_C(1), (g - INT32_C(1)))), g);
}

PTLF_FINLINE int32_t ptlf_ext_swar2_row_lo(int32_t g, int32_t acc) {
  return (acc - ptlf_ext_lsl(ptlf_ext_swar2_row_hi(g, acc), g));
}

PTLF_FINLINE int32_t ptlf_ext_iSA_SCALAR(void) {
  return INT32_C(0);
}

PTLF_FINLINE int32_t ptlf_ext_iSA_AVX2(void) {
  return INT32_C(1);
}

PTLF_FINLINE int32_t ptlf_ext_iSA_AVX512(void) {
  return INT32_C(2);
}

PTLF_FINLINE int32_t ptlf_ext_iSA_VNNI(void) {
  return INT32_C(3);
}

PTLF_FINLINE int32_t ptlf_ext_iSA_AMX(void) {
  return INT32_C(4);
}

PTLF_FINLINE int32_t ptlf_ext_iSA_NEON(void) {
  return INT32_C(5);
}

PTLF_FINLINE int32_t ptlf_ext_iSA_I8MM(void) {
  return INT32_C(6);
}

PTLF_FINLINE int32_t ptlf_ext_ceil_div(int32_t n0, int32_t d) {
  if (n0 <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_zdiv(((n0 + d) - INT32_C(1)), d);
  }
}

PTLF_FINLINE int32_t ptlf_ext_weight_blk_bytes(int32_t b) {
  if (b <= INT32_C(3)) {
    return INT32_C(34);
  } else {
    if (b <= INT32_C(5)) {
      return INT32_C(66);
    } else {
      if (b <= INT32_C(7)) {
        return INT32_C(34);
      } else {
        return INT32_C(66);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_weight_blk_bytes_dup(int32_t b) {
  return (ptlf_ext_weight_blk_bytes(b) + (((b <= INT32_C(3))) ? (INT32_C(16)) : ((((b <= INT32_C(5))) ? (INT32_C(28)) : ((((b <= INT32_C(7))) ? (INT32_C(32)) : (INT32_C(44))))))));
}

PTLF_FINLINE int32_t ptlf_ext_gemm_blk_insns(int32_t b, int32_t isa) {
  if (isa == ptlf_ext_iSA_SCALAR()) {
    return INT32_C(64);
  } else {
    if (b <= INT32_C(3)) {
      if (isa == ptlf_ext_iSA_AVX512()) {
        return INT32_C(4);
      } else {
        if (isa == ptlf_ext_iSA_NEON()) {
          return INT32_C(8);
        } else {
          return INT32_C(6);
        }
      }
    } else {
      if (b <= INT32_C(5)) {
        if (isa == ptlf_ext_iSA_AVX512()) {
          return INT32_C(6);
        } else {
          if (isa == ptlf_ext_iSA_NEON()) {
            return INT32_C(12);
          } else {
            return INT32_C(9);
          }
        }
      } else {
        if (b <= INT32_C(7)) {
          if (isa == ptlf_ext_iSA_AMX()) {
            return INT32_C(1);
          } else {
            if (isa == ptlf_ext_iSA_I8MM()) {
              return INT32_C(2);
            } else {
              if (isa == ptlf_ext_iSA_VNNI()) {
                return INT32_C(3);
              } else {
                if (isa == ptlf_ext_iSA_AVX512()) {
                  return INT32_C(4);
                } else {
                  return INT32_C(6);
                }
              }
            }
          }
        } else {
          if (isa == ptlf_ext_iSA_AVX512()) {
            return INT32_C(4);
          } else {
            if (isa == ptlf_ext_iSA_NEON()) {
              return INT32_C(10);
            } else {
              return INT32_C(7);
            }
          }
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_gemm_tok_tile(int32_t b, int32_t isa) {
  if ((isa == ptlf_ext_iSA_AMX()) && (b == INT32_C(7))) {
    return INT32_C(16);
  } else {
    return INT32_C(2);
  }
}

PTLF_FINLINE int32_t ptlf_ext_linear_proj_insns_z(int32_t b, int32_t isa, int32_t n_tok, int32_t n_out, int32_t n_in) {
  return ((ptlf_ext_max(INT32_C(0), n_tok) * ptlf_ext_max(INT32_C(0), n_out)) * ((ptlf_ext_ceil_div(n_in, INT32_C(32)) * ptlf_ext_gemm_blk_insns(b, isa)) + INT32_C(8)));
}

PTLF_FINLINE int32_t ptlf_ext_linear_proj_bytes_z(int32_t b, int32_t isa, int32_t n_tok, int32_t n_out, int32_t n_in) {
  const int32_t nb = ptlf_ext_ceil_div(n_in, INT32_C(32));
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t no = ptlf_ext_max(INT32_C(0), n_out);
  const int32_t act_blk = (((b <= INT32_C(7))) ? (INT32_C(34)) : (INT32_C(66)));
  return (((((ptlf_ext_ceil_div(nt, ptlf_ext_gemm_tok_tile(b, isa)) * no) * nb) * ptlf_ext_weight_blk_bytes(b)) + ((nt * nb) * act_blk)) + ((nt * no) * INT32_C(2)));
}

PTLF_FINLINE int32_t ptlf_ext_dense_layer_insns_z(int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t b, int32_t isa, int32_t n_tok, int32_t kv_len) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t kl = ptlf_ext_max(INT32_C(0), kv_len);
  const int32_t n_q = (n_head * head_dim);
  const int32_t n_kv = (n_head_kv * head_dim);
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nb_hd = ptlf_ext_ceil_div(head_dim, INT32_C(32));
  const int32_t nb_ff = ptlf_ext_ceil_div(n_ff, INT32_C(32));
  const int32_t c_rms = (nt * ((nb_e * INT32_C(4)) + INT32_C(12)));
  const int32_t c_qkv = ptlf_ext_linear_proj_insns_z(b, isa, nt, (ptlf_ext_max(INT32_C(0), n_q) + (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_kv))), n_embd);
  const int32_t c_bias = ((nt * ptlf_ext_ceil_div(ptlf_ext_max(INT32_C(0), (n_q + (INT32_C(2) * n_kv))), INT32_C(16))) * INT32_C(6));
  const int32_t c_rope = (((nt * ptlf_ext_max(INT32_C(0), (n_head + n_head_kv))) * ptlf_ext_ceil_div(ptlf_ext_max(INT32_C(0), head_dim), INT32_C(2))) * INT32_C(10));
  const int32_t c_kvpush = ((((nt * ptlf_ext_max(INT32_C(0), n_head_kv)) * nb_hd) * INT32_C(2)) * INT32_C(48));
  const int32_t c_attn = ((nt * ptlf_ext_max(INT32_C(0), n_head)) * ((kl * ((nb_hd * INT32_C(15)) + INT32_C(14))) + (nb_hd * INT32_C(48))));
  const int32_t c_wo = ptlf_ext_linear_proj_insns_z(b, isa, nt, n_embd, n_q);
  const int32_t c_res = ((nt * nb_e) * INT32_C(64));
  const int32_t c_glu = (ptlf_ext_linear_proj_insns_z(b, isa, nt, (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_ff)), n_embd) + ((nt * ptlf_ext_max(INT32_C(0), n_ff)) * INT32_C(18)));
  const int32_t c_pack = ((nt * nb_ff) * INT32_C(48));
  const int32_t c_wd = ptlf_ext_linear_proj_insns_z(b, isa, nt, n_embd, n_ff);
  return (((((((((((INT32_C(2) * c_rms) + c_qkv) + c_bias) + c_rope) + c_kvpush) + c_attn) + c_wo) + (INT32_C(2) * c_res)) + c_glu) + c_pack) + c_wd);
}

PTLF_FINLINE int32_t ptlf_ext_dense_layer_bytes_z(int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t b, int32_t isa, int32_t n_tok, int32_t kv_len) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t kl = ptlf_ext_max(INT32_C(0), kv_len);
  const int32_t n_q = (n_head * head_dim);
  const int32_t n_kv = (n_head_kv * head_dim);
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nb_hd = ptlf_ext_ceil_div(head_dim, INT32_C(32));
  const int32_t nb_ff = ptlf_ext_ceil_div(n_ff, INT32_C(32));
  const int32_t c_rms = (nt * ((nb_e * INT32_C(4)) + INT32_C(2)));
  const int32_t c_qkv = ptlf_ext_linear_proj_bytes_z(b, isa, nt, (ptlf_ext_max(INT32_C(0), n_q) + (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_kv))), n_embd);
  const int32_t c_bias = (((nt * ptlf_ext_max(INT32_C(0), (n_q + (INT32_C(2) * n_kv)))) * INT32_C(4)) + (ptlf_ext_max(INT32_C(0), (n_q + (INT32_C(2) * n_kv))) * INT32_C(2)));
  const int32_t c_rope = (((nt * ptlf_ext_max(INT32_C(0), (n_head + n_head_kv))) * ptlf_ext_max(INT32_C(0), head_dim)) * INT32_C(4));
  const int32_t c_kvpush = ((((nt * ptlf_ext_max(INT32_C(0), n_head_kv)) * nb_hd) * INT32_C(2)) * INT32_C(130));
  const int32_t c_attn = ((nt * ptlf_ext_max(INT32_C(0), n_head)) * (((kl * nb_hd) * INT32_C(132)) + (nb_hd * INT32_C(128))));
  const int32_t c_wo = ptlf_ext_linear_proj_bytes_z(b, isa, nt, n_embd, n_q);
  const int32_t c_res = ((nt * nb_e) * INT32_C(264));
  const int32_t c_glu = (ptlf_ext_linear_proj_bytes_z(b, isa, nt, (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_ff)), n_embd) + ((nt * ptlf_ext_max(INT32_C(0), n_ff)) * INT32_C(2)));
  const int32_t c_pack = ((nt * nb_ff) * INT32_C(164));
  const int32_t c_wd = ptlf_ext_linear_proj_bytes_z(b, isa, nt, n_embd, n_ff);
  return (((((((((((INT32_C(2) * c_rms) + c_qkv) + c_bias) + c_rope) + c_kvpush) + c_attn) + c_wo) + (INT32_C(2) * c_res)) + c_glu) + c_pack) + c_wd);
}

PTLF_FINLINE int32_t ptlf_ext_cost_tg_step_kinsns(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t isa, int32_t kv_len) {
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t emb = ptlf_ext_zdiv((nb_e * INT32_C(48)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_insns_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, isa, INT32_C(1), kv_len), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv(((((nb_e * INT32_C(4)) + INT32_C(12)) + ptlf_ext_linear_proj_insns_z(INT32_C(9), isa, INT32_C(1), n_vocab, n_embd)) + (ptlf_ext_max(INT32_C(0), n_vocab) * INT32_C(6))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_cost_tg_step_kbytes(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t isa, int32_t kv_len) {
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t emb = ptlf_ext_zdiv((nb_e * INT32_C(164)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_bytes_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, isa, INT32_C(1), kv_len), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv(((((nb_e * INT32_C(4)) + INT32_C(2)) + ptlf_ext_linear_proj_bytes_z(INT32_C(9), isa, INT32_C(1), n_vocab, n_embd)) + (ptlf_ext_max(INT32_C(0), n_vocab) * INT32_C(6))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_cost_pp_step_kinsns(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t isa, int32_t n_tok, int32_t kv_start) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t avg_kv = (ptlf_ext_max(INT32_C(0), kv_start) + ptlf_ext_ceil_div((nt + INT32_C(1)), INT32_C(2)));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t emb = ptlf_ext_zdiv(((nt * nb_e) * INT32_C(48)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_insns_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, isa, nt, avg_kv), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv(((((nb_e * INT32_C(4)) + INT32_C(12)) + ptlf_ext_linear_proj_insns_z(INT32_C(9), isa, INT32_C(1), n_vocab, n_embd)) + (ptlf_ext_max(INT32_C(0), n_vocab) * INT32_C(6))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_cost_pp_step_kbytes(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t isa, int32_t n_tok, int32_t kv_start) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t avg_kv = (ptlf_ext_max(INT32_C(0), kv_start) + ptlf_ext_ceil_div((nt + INT32_C(1)), INT32_C(2)));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t emb = ptlf_ext_zdiv(((nt * nb_e) * INT32_C(164)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_bytes_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, isa, nt, avg_kv), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv(((((nb_e * INT32_C(4)) + INT32_C(2)) + ptlf_ext_linear_proj_bytes_z(INT32_C(9), isa, INT32_C(1), n_vocab, n_embd)) + (ptlf_ext_max(INT32_C(0), n_vocab) * INT32_C(6))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_linear_proj_tiled_bytes_z(int32_t b, int32_t n_tok, int32_t n_out, int32_t n_in) {
  const int32_t nb = ptlf_ext_ceil_div(n_in, INT32_C(32));
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t no = ptlf_ext_max(INT32_C(0), n_out);
  const int32_t act_blk = (((b <= INT32_C(7))) ? (INT32_C(34)) : (INT32_C(66)));
  return (((((ptlf_ext_ceil_div(nt, INT32_C(16)) * no) * nb) * ptlf_ext_weight_blk_bytes(b)) + ((nt * nb) * act_blk)) + ((nt * no) * INT32_C(2)));
}

PTLF_FINLINE int32_t ptlf_ext_dense_layer_simplified_insns_z(int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t b, int32_t isa, int32_t n_tok, int32_t kv_len) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t kl = ptlf_ext_max(INT32_C(0), kv_len);
  const int32_t n_q = (n_head * head_dim);
  const int32_t n_kv = (n_head_kv * head_dim);
  const int32_t d_qkv = ptlf_ext_max(INT32_C(0), (ptlf_ext_max(INT32_C(0), n_q) + (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_kv))));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nb_hd = ptlf_ext_ceil_div(head_dim, INT32_C(32));
  const int32_t nb_ff = ptlf_ext_ceil_div(n_ff, INT32_C(32));
  const int32_t c_rms0 = (nt * ((nb_e * INT32_C(4)) + INT32_C(12)));
  const int32_t c_qkvb = (ptlf_ext_linear_proj_insns_z(b, isa, nt, d_qkv, n_embd) + ((nt * ptlf_ext_ceil_div(d_qkv, INT32_C(16))) * INT32_C(2)));
  const int32_t c_rope = (((nt * ptlf_ext_max(INT32_C(0), (n_head + n_head_kv))) * ptlf_ext_ceil_div(ptlf_ext_max(INT32_C(0), head_dim), INT32_C(2))) * INT32_C(10));
  const int32_t c_kvpush = ((((nt * ptlf_ext_max(INT32_C(0), n_head_kv)) * nb_hd) * INT32_C(2)) * INT32_C(48));
  const int32_t c_attn = ((nt * ptlf_ext_max(INT32_C(0), n_head)) * ((kl * ((nb_hd * INT32_C(15)) + INT32_C(14))) + (nb_hd * INT32_C(48))));
  const int32_t c_wo_rr = ((ptlf_ext_linear_proj_insns_z(b, isa, nt, n_embd, n_q) + ((nt * nb_e) * INT32_C(64))) + (nt * INT32_C(12)));
  const int32_t c_glup = ((ptlf_ext_linear_proj_insns_z(b, isa, nt, (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_ff)), n_embd) + ((nt * ptlf_ext_max(INT32_C(0), n_ff)) * INT32_C(18))) + ((nt * nb_ff) * INT32_C(48)));
  const int32_t c_wd_r = (ptlf_ext_linear_proj_insns_z(b, isa, nt, n_embd, n_ff) + ((nt * nb_e) * INT32_C(64)));
  return (((((((c_rms0 + c_qkvb) + c_rope) + c_kvpush) + c_attn) + c_wo_rr) + c_glup) + c_wd_r);
}

PTLF_FINLINE int32_t ptlf_ext_dense_layer_simplified_bytes_z(int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t b, int32_t n_tok, int32_t kv_len) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t kl = ptlf_ext_max(INT32_C(0), kv_len);
  const int32_t n_q = (n_head * head_dim);
  const int32_t n_kv = (n_head_kv * head_dim);
  const int32_t d_qkv = ptlf_ext_max(INT32_C(0), (ptlf_ext_max(INT32_C(0), n_q) + (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_kv))));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nb_hd = ptlf_ext_ceil_div(head_dim, INT32_C(32));
  const int32_t nb_ff = ptlf_ext_ceil_div(n_ff, INT32_C(32));
  const int32_t c_rms0 = (nt * ((nb_e * INT32_C(4)) + INT32_C(2)));
  const int32_t c_qkvb = (ptlf_ext_linear_proj_tiled_bytes_z(b, nt, d_qkv, n_embd) + (d_qkv * INT32_C(2)));
  const int32_t c_rope = (((nt * ptlf_ext_max(INT32_C(0), (n_head + n_head_kv))) * ptlf_ext_max(INT32_C(0), head_dim)) * INT32_C(4));
  const int32_t c_kvpush = ((((nt * ptlf_ext_max(INT32_C(0), n_head_kv)) * nb_hd) * INT32_C(2)) * INT32_C(130));
  const int32_t c_attn = ((nt * ptlf_ext_max(INT32_C(0), n_head)) * (((kl * nb_hd) * INT32_C(132)) + (nb_hd * INT32_C(128))));
  const int32_t c_wo_rr = ((ptlf_ext_linear_proj_tiled_bytes_z(b, nt, n_embd, n_q) + ((nt * nb_e) * INT32_C(200))) + (nt * INT32_C(2)));
  const int32_t c_glup = (ptlf_ext_linear_proj_tiled_bytes_z(b, nt, (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_ff)), n_embd) + ((nt * nb_ff) * INT32_C(100)));
  const int32_t c_wd_r = (ptlf_ext_linear_proj_tiled_bytes_z(b, nt, n_embd, n_ff) + ((nt * nb_e) * INT32_C(200)));
  return (((((((c_rms0 + c_qkvb) + c_rope) + c_kvpush) + c_attn) + c_wo_rr) + c_glup) + c_wd_r);
}

PTLF_FINLINE int32_t ptlf_ext_cost_tg_simplified_kinsns(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t isa, int32_t kv_len) {
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t emb = ptlf_ext_zdiv((nb_e * INT32_C(48)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_simplified_insns_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, isa, INT32_C(1), kv_len), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv(((((nb_e * INT32_C(4)) + INT32_C(12)) + (ptlf_ext_max(INT32_C(0), n_vocab) * ((nb_e * ptlf_ext_gemm_blk_insns(INT32_C(3), isa)) + INT32_C(8)))) + (ptlf_ext_max(INT32_C(0), n_vocab) * INT32_C(6))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_cost_tg_simplified_kbytes(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t kv_len) {
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nv = ptlf_ext_max(INT32_C(0), n_vocab);
  const int32_t emb = ptlf_ext_zdiv((nb_e * INT32_C(164)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_simplified_bytes_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, INT32_C(1), kv_len), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv((((((nb_e * INT32_C(4)) + INT32_C(2)) + ptlf_ext_zdiv(ptlf_ext_cost_lmhead_8tok_staged_m3_m9_bytes(nv, nb_e), INT32_C(8))) + (nb_e * INT32_C(66))) + (nv * INT32_C(8))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_cost_pp_simplified_kinsns(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t isa, int32_t n_tok, int32_t kv_start) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t avg_kv = (ptlf_ext_max(INT32_C(0), kv_start) + ptlf_ext_ceil_div((nt + INT32_C(1)), INT32_C(2)));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t emb = ptlf_ext_zdiv(((nt * nb_e) * INT32_C(48)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_simplified_insns_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, isa, nt, avg_kv), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv(((((nb_e * INT32_C(4)) + INT32_C(12)) + (ptlf_ext_max(INT32_C(0), n_vocab) * ((nb_e * ptlf_ext_gemm_blk_insns(INT32_C(3), isa)) + INT32_C(8)))) + (ptlf_ext_max(INT32_C(0), n_vocab) * INT32_C(6))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_cost_pp_simplified_kbytes(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b, int32_t n_tok, int32_t kv_start) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t avg_kv = (ptlf_ext_max(INT32_C(0), kv_start) + ptlf_ext_ceil_div((nt + INT32_C(1)), INT32_C(2)));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nv = ptlf_ext_max(INT32_C(0), n_vocab);
  const int32_t emb = ptlf_ext_zdiv(((nt * nb_e) * INT32_C(164)), INT32_C(1000));
  const int32_t lay = (ptlf_ext_max(INT32_C(0), n_layer) * ptlf_ext_zdiv(ptlf_ext_dense_layer_simplified_bytes_z(n_embd, n_head, n_head_kv, head_dim, n_ff, b, nt, avg_kv), INT32_C(1000)));
  const int32_t tail = ptlf_ext_zdiv((((((nb_e * INT32_C(4)) + INT32_C(2)) + ptlf_ext_zdiv(ptlf_ext_cost_lmhead_8tok_staged_m3_m9_bytes(nv, nb_e), INT32_C(8))) + (nb_e * INT32_C(66))) + (nv * INT32_C(8))), INT32_C(1000));
  return ((emb + lay) + tail);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_isa_tok_tile(int32_t b, int32_t isa) {
  if ((isa == ptlf_ext_iSA_AMX()) && (b == INT32_C(7))) {
    return INT32_C(16);
  } else {
    if ((isa == ptlf_ext_iSA_AVX512()) || ((isa == ptlf_ext_iSA_VNNI()) || ((isa == ptlf_ext_iSA_NEON()) || (isa == ptlf_ext_iSA_I8MM())))) {
      return INT32_C(4);
    } else {
      if (isa == ptlf_ext_iSA_AVX2()) {
        return INT32_C(2);
      } else {
        return INT32_C(1);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_should_fuse_glu_pack(int32_t n_ff, int32_t has_cuda) {
  if ((has_cuda == INT32_C(0)) && ((INT32_C(0) < n_ff) && (ptlf_ext_zmod(n_ff, INT32_C(32)) == INT32_C(0)))) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_should_fuse_gemm_res(int32_t has_post_norm, int32_t has_laurel, int32_t has_altup, int32_t has_bias, int32_t has_x_p16) {
  if ((has_post_norm == INT32_C(0)) && ((has_laurel == INT32_C(0)) && ((has_altup == INT32_C(0)) && ((has_bias == INT32_C(0)) && (has_x_p16 == INT32_C(0)))))) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_infer_block_m(int32_t b, int32_t isa) {
  if ((isa == ptlf_ext_iSA_SCALAR()) || (b < INT32_C(2))) {
    return INT32_C(64);
  } else {
    return INT32_C(128);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_infer_block_n(int32_t b, int32_t isa) {
  if (isa == ptlf_ext_iSA_SCALAR()) {
    return INT32_C(16);
  } else {
    if ((isa == ptlf_ext_iSA_AMX()) || ((isa == ptlf_ext_iSA_AVX512()) || (isa == ptlf_ext_iSA_VNNI()))) {
      if (b <= INT32_C(7)) {
        return INT32_C(64);
      } else {
        return INT32_C(32);
      }
    } else {
      if (b <= INT32_C(7)) {
        return INT32_C(32);
      } else {
        return INT32_C(16);
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_load_swar_prep_blk_insns(int32_t b) {
  if (b <= INT32_C(3)) {
    return INT32_C(12);
  } else {
    if (b <= INT32_C(5)) {
      return INT32_C(16);
    } else {
      return INT32_C(0);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_load_swar_prep_blk_bytes(int32_t b) {
  if (b <= INT32_C(3)) {
    return (INT32_C(16) + INT32_C(32));
  } else {
    if (b <= INT32_C(5)) {
      return (INT32_C(28) + INT32_C(64));
    } else {
      return INT32_C(0);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_cost_load_swar_prep_kinsns(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b) {
  const int32_t n_q = (ptlf_ext_max(INT32_C(0), n_head) * ptlf_ext_max(INT32_C(0), head_dim));
  const int32_t n_kv = (ptlf_ext_max(INT32_C(0), n_head_kv) * ptlf_ext_max(INT32_C(0), head_dim));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nb_q = ptlf_ext_ceil_div(n_q, INT32_C(32));
  const int32_t nb_ff = ptlf_ext_ceil_div(n_ff, INT32_C(32));
  const int32_t lay_blks = ((((n_q + (INT32_C(2) * n_kv)) + (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_ff))) * nb_e) + (ptlf_ext_max(INT32_C(0), n_embd) * (nb_q + nb_ff)));
  const int32_t head_blks = (ptlf_ext_max(INT32_C(0), n_vocab) * nb_e);
  return ptlf_ext_zdiv((((ptlf_ext_max(INT32_C(0), n_layer) * lay_blks) + head_blks) * ptlf_ext_load_swar_prep_blk_insns(b)), INT32_C(1000));
}

PTLF_FINLINE int32_t ptlf_ext_cost_load_swar_prep_kbytes(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t b) {
  const int32_t n_q = (ptlf_ext_max(INT32_C(0), n_head) * ptlf_ext_max(INT32_C(0), head_dim));
  const int32_t n_kv = (ptlf_ext_max(INT32_C(0), n_head_kv) * ptlf_ext_max(INT32_C(0), head_dim));
  const int32_t nb_e = ptlf_ext_ceil_div(n_embd, INT32_C(32));
  const int32_t nb_q = ptlf_ext_ceil_div(n_q, INT32_C(32));
  const int32_t nb_ff = ptlf_ext_ceil_div(n_ff, INT32_C(32));
  const int32_t lay_blks = ((((n_q + (INT32_C(2) * n_kv)) + (INT32_C(2) * ptlf_ext_max(INT32_C(0), n_ff))) * nb_e) + (ptlf_ext_max(INT32_C(0), n_embd) * (nb_q + nb_ff)));
  const int32_t head_blks = (ptlf_ext_max(INT32_C(0), n_vocab) * nb_e);
  return ptlf_ext_zdiv((((ptlf_ext_max(INT32_C(0), n_layer) * lay_blks) + head_blks) * ptlf_ext_load_swar_prep_blk_bytes(b)), INT32_C(1000));
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_graph_use_block_par(int32_t n_tokens, int32_t nth0) {
  if ((INT32_C(0) < n_tokens) && (n_tokens < nth0)) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_attn_sched_init(int32_t ith) {
  return ith;
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_attn_sched_step(int32_t nth0) {
  if (nth0 <= INT32_C(0)) {
    return INT32_C(1);
  } else {
    return nth0;
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_rope_tok_idx(int32_t th, int32_t n_heads) {
  if (n_heads <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_zdiv(th, n_heads);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_rope_head_idx(int32_t th, int32_t n_heads) {
  if (n_heads <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_zmod(th, n_heads);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_should_fuse_rms_into_gemm(int32_t n_tokens, int32_t has_laurel, int32_t has_cuda) {
  if (((INT32_C(0) < n_tokens) && (n_tokens <= INT32_C(4))) && ((has_laurel == INT32_C(0)) && (has_cuda == INT32_C(0)))) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_should_fuse_rope_qk(int32_t use_fused_qkv, int32_t has_q_norm, int32_t has_k_norm, int32_t has_q_gate, int32_t is_shared_kv) {
  if ((use_fused_qkv == INT32_C(1)) && ((has_q_norm == INT32_C(0)) && ((has_k_norm == INT32_C(0)) && ((has_q_gate == INT32_C(0)) && (is_shared_kv == INT32_C(0)))))) {
    return INT32_C(1);
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_block_m(int32_t isa) {
  if (isa == ptlf_ext_iSA_SCALAR()) {
    return INT32_C(32);
  } else {
    return INT32_C(64);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_block_n(int32_t isa) {
  if (isa == ptlf_ext_iSA_SCALAR()) {
    return INT32_C(32);
  } else {
    return INT32_C(64);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_gemm_bpw(int32_t isa, int32_t m, int32_t n0, int32_t k) {
  if (((INT32_C(4) <= m) && (INT32_C(4) <= n0)) && ((INT32_C(32) <= k) && (INT32_C(0) <= isa))) {
    return INT32_C(7);
  } else {
    return INT32_C(9);
  }
}

PTLF_FINLINE int32_t ptlf_ext_train_core_mins(int32_t b, int32_t isa, int32_t m, int32_t n0, int32_t k) {
  const int32_t m0 = ptlf_ext_max(INT32_C(0), m);
  const int32_t n1 = ptlf_ext_max(INT32_C(0), n0);
  const int32_t inner = ((ptlf_ext_ceil_div(k, INT32_C(32)) * ptlf_ext_gemm_blk_insns(b, isa)) + INT32_C(8));
  return ptlf_ext_zdiv((ptlf_ext_zdiv((m0 * n1), INT32_C(1000)) * inner), INT32_C(1000));
}

PTLF_FINLINE int32_t ptlf_ext_train_m9_core_mb(int32_t isa, int32_t m, int32_t n0, int32_t k) {
  const int32_t m0 = ptlf_ext_max(INT32_C(0), m);
  const int32_t n1 = ptlf_ext_max(INT32_C(0), n0);
  const int32_t nb = ptlf_ext_ceil_div(k, INT32_C(32));
  const int32_t tile = ptlf_ext_ceil_div(m0, ptlf_ext_gemm_tok_tile(INT32_C(9), isa));
  return ptlf_ext_zdiv((((ptlf_ext_zdiv((tile * n1), INT32_C(1000)) * (nb * INT32_C(66))) + ptlf_ext_zdiv(((m0 * nb) * INT32_C(66)), INT32_C(1000))) + ptlf_ext_zdiv(((m0 * n1) * INT32_C(2)), INT32_C(1000))), INT32_C(1000));
}

PTLF_FINLINE int32_t ptlf_ext_train_t45_core_mb(int32_t isa, int32_t m, int32_t n0, int32_t k) {
  const int32_t m0 = ptlf_ext_max(INT32_C(0), m);
  const int32_t n1 = ptlf_ext_max(INT32_C(0), n0);
  const int32_t nb = ptlf_ext_ceil_div(k, INT32_C(32));
  const int32_t cm = ptlf_ext_ceil_div(m0, ptlf_ext_ptlf_train_block_m(isa));
  const int32_t cn = ptlf_ext_ceil_div(n1, ptlf_ext_ptlf_train_block_n(isa));
  return ptlf_ext_zdiv((((ptlf_ext_zdiv((cm * n1), INT32_C(1000)) * (nb * INT32_C(34))) + (ptlf_ext_zdiv((cn * m0), INT32_C(1000)) * (nb * INT32_C(34)))) + ptlf_ext_zdiv(((m0 * n1) * INT32_C(2)), INT32_C(1000))), INT32_C(1000));
}

PTLF_FINLINE int32_t ptlf_ext_train_lin_mins_z(int32_t isa, int32_t nt, int32_t no, int32_t ni, int32_t use_adamw, int32_t simp) {
  const int32_t nt0 = ptlf_ext_max(INT32_C(0), nt);
  const int32_t no0 = ptlf_ext_max(INT32_C(0), no);
  const int32_t ni0 = ptlf_ext_max(INT32_C(0), ni);
  const int32_t nb_i = ptlf_ext_ceil_div(ni0, INT32_C(32));
  const int32_t nb_o = ptlf_ext_ceil_div(no0, INT32_C(32));
  const int32_t nb_t = ptlf_ext_ceil_div(nt0, INT32_C(32));
  const int32_t nb_p = ptlf_ext_ceil_div((no0 * ni0), INT32_C(32));
  const int32_t b = (((INT32_C(2) <= simp)) ? (INT32_C(7)) : (INT32_C(9)));
  const int32_t q_i = (((INT32_C(2) <= simp)) ? (INT32_C(26)) : (INT32_C(24)));
  const int32_t opt_i = (((use_adamw == INT32_C(0))) ? (ptlf_ext_zdiv((nb_p * INT32_C(80)), INT32_C(1000))) : (ptlf_ext_zdiv((nb_p * INT32_C(140)), INT32_C(1000))));
  const int32_t fwd = (ptlf_ext_train_core_mins(b, isa, nt0, no0, ni0) + ptlf_ext_zdiv((((nt0 + no0) * nb_i) * q_i), INT32_C(1000000)));
  const int32_t bx = (ptlf_ext_train_core_mins(b, isa, nt0, ni0, no0) + (((simp == INT32_C(0))) ? (ptlf_ext_zdiv((ptlf_ext_zdiv(((no0 * ni0) * INT32_C(2)), INT32_C(1000)) + ptlf_ext_zdiv((((nt0 + ni0) * nb_o) * INT32_C(24)), INT32_C(1000))), INT32_C(1000))) : (ptlf_ext_zdiv(((nt0 * nb_o) * q_i), INT32_C(1000000)))));
  const int32_t bw = (ptlf_ext_train_core_mins(b, isa, no0, ni0, nt0) + (((simp == INT32_C(0))) ? (ptlf_ext_zdiv(((ptlf_ext_zdiv((((no0 + ni0) * nt0) * INT32_C(2)), INT32_C(1000)) + ptlf_ext_zdiv((((no0 + ni0) * nb_t) * INT32_C(24)), INT32_C(1000))) + opt_i), INT32_C(1000))) : (ptlf_ext_zdiv((ptlf_ext_zdiv((((no0 + ni0) * nb_t) * q_i), INT32_C(1000)) + opt_i), INT32_C(1000)))));
  return ((fwd + bx) + bw);
}

PTLF_FINLINE int32_t ptlf_ext_train_lin_mb_z(int32_t isa, int32_t nt, int32_t no, int32_t ni, int32_t use_adamw, int32_t simp) {
  const int32_t nt0 = ptlf_ext_max(INT32_C(0), nt);
  const int32_t no0 = ptlf_ext_max(INT32_C(0), no);
  const int32_t ni0 = ptlf_ext_max(INT32_C(0), ni);
  const int32_t nb_i = ptlf_ext_ceil_div(ni0, INT32_C(32));
  const int32_t nb_o = ptlf_ext_ceil_div(no0, INT32_C(32));
  const int32_t nb_t = ptlf_ext_ceil_div(nt0, INT32_C(32));
  const int32_t nb_p = ptlf_ext_ceil_div((no0 * ni0), INT32_C(32));
  const int32_t q_b = (((INT32_C(2) <= simp)) ? (INT32_C(98)) : (INT32_C(130)));
  const int32_t opt_kb = (((use_adamw == INT32_C(0))) ? ((((simp == INT32_C(0))) ? (ptlf_ext_zdiv((nb_p * INT32_C(260)), INT32_C(1000))) : (ptlf_ext_zdiv((nb_p * INT32_C(196)), INT32_C(1000))))) : ((((simp == INT32_C(0))) ? (ptlf_ext_zdiv((nb_p * INT32_C(328)), INT32_C(1000))) : (ptlf_ext_zdiv((nb_p * INT32_C(264)), INT32_C(1000))))));
  const int32_t fwd_c = (((INT32_C(2) <= simp)) ? (ptlf_ext_train_t45_core_mb(isa, nt0, no0, ni0)) : (ptlf_ext_train_m9_core_mb(isa, nt0, no0, ni0)));
  const int32_t bx_c = (((INT32_C(2) <= simp)) ? (ptlf_ext_train_t45_core_mb(isa, nt0, ni0, no0)) : (ptlf_ext_train_m9_core_mb(isa, nt0, ni0, no0)));
  const int32_t bw_c = (((INT32_C(2) <= simp)) ? (ptlf_ext_train_t45_core_mb(isa, no0, ni0, nt0)) : (ptlf_ext_train_m9_core_mb(isa, no0, ni0, nt0)));
  const int32_t fwd = (fwd_c + ptlf_ext_zdiv((((nt0 + no0) * nb_i) * q_b), INT32_C(1000000)));
  const int32_t bx = (bx_c + (((simp == INT32_C(0))) ? (ptlf_ext_zdiv((ptlf_ext_zdiv(((no0 * ni0) * INT32_C(4)), INT32_C(1000)) + ptlf_ext_zdiv((((nt0 + ni0) * nb_o) * INT32_C(130)), INT32_C(1000))), INT32_C(1000))) : (ptlf_ext_zdiv(((nt0 * nb_o) * q_b), INT32_C(1000000)))));
  const int32_t bw = (bw_c + (((simp == INT32_C(0))) ? (ptlf_ext_zdiv(((ptlf_ext_zdiv((((no0 + ni0) * nt0) * INT32_C(4)), INT32_C(1000)) + ptlf_ext_zdiv((((no0 + ni0) * nb_t) * INT32_C(130)), INT32_C(1000))) + opt_kb), INT32_C(1000))) : (ptlf_ext_zdiv(((ptlf_ext_zdiv((((no0 + ni0) * nb_t) * q_b), INT32_C(1000)) + opt_kb) - ptlf_ext_zdiv(((no0 * ni0) * INT32_C(2)), INT32_C(1000))), INT32_C(1000)))));
  return ((fwd + bx) + bw);
}

PTLF_FINLINE int32_t ptlf_ext_cost_train_step_mins(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t isa, int32_t n_tok, int32_t use_adamw, int32_t simp) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t nq = (n_head * head_dim);
  const int32_t kv = (n_head_kv * head_dim);
  const int32_t pairs = ptlf_ext_zdiv((nt * (nt + INT32_C(1))), INT32_C(2));
  const int32_t lay_lin = ((((ptlf_ext_train_lin_mins_z(isa, nt, nq, n_embd, use_adamw, simp) + (INT32_C(2) * ptlf_ext_train_lin_mins_z(isa, nt, kv, n_embd, use_adamw, simp))) + ptlf_ext_train_lin_mins_z(isa, nt, n_embd, nq, use_adamw, simp)) + (INT32_C(2) * ptlf_ext_train_lin_mins_z(isa, nt, n_ff, n_embd, use_adamw, simp))) + ptlf_ext_train_lin_mins_z(isa, nt, n_embd, n_ff, use_adamw, simp));
  const int32_t lay_misc = ptlf_ext_zdiv((((n_head * pairs) * ((head_dim * INT32_C(18)) + INT32_C(42))) + ((nt * n_ff) * INT32_C(46))), INT32_C(1000000));
  const int32_t head_c = (ptlf_ext_train_lin_mins_z(isa, nt, n_vocab, n_embd, use_adamw, simp) + ptlf_ext_zdiv(((nt * n_vocab) * INT32_C(22)), INT32_C(1000000)));
  return ((ptlf_ext_max(INT32_C(0), n_layer) * (lay_lin + lay_misc)) + head_c);
}

PTLF_FINLINE int32_t ptlf_ext_cost_train_step_mb(int32_t n_layer, int32_t n_embd, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_ff, int32_t n_vocab, int32_t isa, int32_t n_tok, int32_t use_adamw, int32_t simp) {
  const int32_t nt = ptlf_ext_max(INT32_C(0), n_tok);
  const int32_t nq = (n_head * head_dim);
  const int32_t kv = (n_head_kv * head_dim);
  const int32_t pairs = ptlf_ext_zdiv((nt * (nt + INT32_C(1))), INT32_C(2));
  const int32_t lay_lin = ((((ptlf_ext_train_lin_mb_z(isa, nt, nq, n_embd, use_adamw, simp) + (INT32_C(2) * ptlf_ext_train_lin_mb_z(isa, nt, kv, n_embd, use_adamw, simp))) + ptlf_ext_train_lin_mb_z(isa, nt, n_embd, nq, use_adamw, simp)) + (INT32_C(2) * ptlf_ext_train_lin_mb_z(isa, nt, n_ff, n_embd, use_adamw, simp))) + ptlf_ext_train_lin_mb_z(isa, nt, n_embd, n_ff, use_adamw, simp));
  const int32_t lay_misc = ptlf_ext_zdiv(((n_head * ((pairs * INT32_C(6)) + ((nt * head_dim) * INT32_C(20)))) + ((nt * n_ff) * INT32_C(16))), INT32_C(1000000));
  const int32_t head_c = (ptlf_ext_train_lin_mb_z(isa, nt, n_vocab, n_embd, use_adamw, simp) + ptlf_ext_zdiv(((nt * n_vocab) * INT32_C(4)), INT32_C(1000000)));
  return ((ptlf_ext_max(INT32_C(0), n_layer) * (lay_lin + lay_misc)) + head_c);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_sw_start(int32_t t, int32_t w) {
  if (w <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_max(INT32_C(0), ((t - w) + INT32_C(1)));
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_sw_len(int32_t t, int32_t w) {
  return ((t - ptlf_ext_ptlf_train_sw_start(t, w)) + INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_radix_carry_len(int32_t n_prev, int32_t w) {
  if (w <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_min(ptlf_ext_max(INT32_C(0), n_prev), w);
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_radix_prefix_use(int32_t t, int32_t w, int32_t carry) {
  if (w <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t need = (w - (t + INT32_C(1)));
    if (need <= INT32_C(0)) {
      return INT32_C(0);
    } else {
      return ptlf_ext_min(ptlf_ext_max(INT32_C(0), carry), need);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_wsum_signed_rel(int32_t rel_mag, int32_t is_neg) {
  if (is_neg == INT32_C(0)) {
    return rel_mag;
  } else {
    return (-(rel_mag));
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_wsum_shift(int32_t len) {
  if (len <= INT32_C(64)) {
    return INT32_C(0);
  } else {
    if (len <= INT32_C(1024)) {
      return INT32_C(4);
    } else {
      return INT32_C(8);
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_omp_min_elems(void) {
  return INT32_C(4096);
}

PTLF_FINLINE int32_t ptlf_ext_omp_barrier_insns(void) {
  return INT32_C(20000);
}

PTLF_FINLINE int32_t ptlf_ext_omp_serial_cost(int32_t _eta0, int32_t _eta1) {
  return (_eta0 * _eta1);
}

PTLF_FINLINE int32_t ptlf_ext_omp_par_cost(int32_t n_threads, int32_t work_per_item, int32_t n_items) {
  if (n_threads <= INT32_C(1)) {
    return ptlf_ext_omp_serial_cost(work_per_item, n_items);
  } else {
    return (ptlf_ext_omp_barrier_insns() + ptlf_ext_ceil_div((work_per_item * n_items), n_threads));
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_train_omp_use(int32_t in_par, int32_t n_threads, int32_t work_per_item, int32_t n_items) {
  if (in_par == INT32_C(0)) {
    if (INT32_C(1) < n_threads) {
      if (ptlf_ext_omp_par_cost(n_threads, work_per_item, n_items) < ptlf_ext_omp_serial_cost(work_per_item, n_items)) {
        return INT32_C(1);
      } else {
        return INT32_C(0);
      }
    } else {
      return INT32_C(0);
    }
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_RUNG_INIT(void) {
  return INT32_C(14336);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_rung_step_z(int32_t w, int32_t g, int32_t delta_r) {
  const int32_t rg = ptlf_ext_code_r(g);
  if ((rg == INT32_C(0)) || (delta_r <= INT32_C(0))) {
    return w;
  } else {
    const int32_t rw = ptlf_ext_code_r(w);
    const int ng = ptlf_ext_code_neg(g);
    const int32_t dr = (((ptlf_ext_cODE_MAX16() < delta_r)) ? (ptlf_ext_cODE_MAX16()) : (delta_r));
    if (rw == INT32_C(0)) {
      if (ng) {
        return ptlf_ext_p16_RUNG_INIT();
      } else {
        return (ptlf_ext_sIGN16() | ptlf_ext_p16_RUNG_INIT());
      }
    } else {
      const int nw = ptlf_ext_code_neg(w);
      if (nw == ng) {
        const int32_t r_p = (rw - dr);
        if (r_p <= INT32_C(0)) {
          return INT32_C(0);
        } else {
          if (nw) {
            return (ptlf_ext_sIGN16() | r_p);
          } else {
            return r_p;
          }
        }
      } else {
        const int32_t r_p = (((ptlf_ext_cODE_MAX16() < (rw + dr))) ? (ptlf_ext_cODE_MAX16()) : ((rw + dr)));
        if (nw) {
          return (ptlf_ext_sIGN16() | r_p);
        } else {
          return r_p;
        }
      }
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_bitpos(int32_t p) {
  return ((ptlf_ext_zmod(p, INT32_C(4)) * INT32_C(8)) + ptlf_ext_zdiv(p, INT32_C(4)));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_lane_weight(int32_t sign, int32_t keep, int32_t p) {
  const int32_t bp = ptlf_ext_oracle_bitpos(p);
  if (ptlf_ext_testbit(keep, bp)) {
    if (ptlf_ext_testbit(sign, bp)) {
      return INT32_C(-1);
    } else {
      return INT32_C(1);
    }
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_block_dot_step(int32_t sign, int32_t keep, int32_t p, int32_t a, int32_t acc) {
  const int32_t w = ptlf_ext_oracle_lane_weight(sign, keep, p);
  if (w == INT32_C(0)) {
    return acc;
  } else {
    if (w < INT32_C(0)) {
      return (acc - a);
    } else {
      return (acc + a);
    }
  }
}

PTLF_FINLINE int ptlf_ext_oracle_keep_p16(int32_t code, int32_t max_r, int32_t thresh_r) {
  const int32_t r = ptlf_ext_code_r(code);
  return ((INT32_C(0) < r) && ((max_r - thresh_r) <= r));
}

PTLF_FINLINE int ptlf_ext_oracle_sign_p16(int32_t _eta0) {
  return ptlf_ext_code_neg(_eta0);
}

PTLF_FINLINE int32_t ptlf_ext_oracle_c255_clamp(int32_t v) {
  if (v < INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (INT32_C(255) < v) {
      return INT32_C(255);
    } else {
      return v;
    }
  }
}

PTLF_FINLINE int ptlf_ext_oracle_keep_i8(int32_t w, int32_t max_abs) {
  const int32_t aw = ptlf_ext_abs(w);
  return ((INT32_C(0) < aw) && (max_abs <= (INT32_C(2) * aw)));
}

PTLF_FINLINE int ptlf_ext_oracle_sign_i8(int32_t w) {
  return (w < INT32_C(0));
}

PTLF_FINLINE int ptlf_ext_oracle_role_enabled(int32_t role_id) {
  return (((role_id == INT32_C(2)) || (role_id == INT32_C(3))) || (role_id == INT32_C(5)));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_lmhead_verify_bpw(void) {
  return INT32_C(7);
}

PTLF_FINLINE int32_t ptlf_ext_oracle_peel_bpw(void) {
  return INT32_C(3);
}

PTLF_FINLINE int ptlf_ext_oracle_should_refresh(int32_t refresh_period, int32_t step_idx) {
  if (refresh_period <= INT32_C(1)) {
    return 1;
  } else {
    return (ptlf_ext_zmod(step_idx, refresh_period) == INT32_C(0));
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_select_k(int32_t n_rows, int32_t k_frac_q8, int32_t min_k, int32_t max_k) {
  if (n_rows <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    const int32_t raw = ptlf_ext_zdiv((n_rows * k_frac_q8), INT32_C(256));
    const int32_t lo = (((raw < min_k)) ? (min_k) : (raw));
    const int32_t hi = (((max_k < lo)) ? (max_k) : (lo));
    if (n_rows < hi) {
      return n_rows;
    } else {
      return hi;
    }
  }
}

PTLF_FINLINE int ptlf_ext_ptlf_diff_verify_tok(int32_t _eta0, int32_t _eta1) {
  return (_eta0 == _eta1);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_diff_advance(int32_t _eta0, int32_t _eta1) {
  return (_eta0 + _eta1);
}

PTLF_FINLINE int32_t ptlf_ext_p16_reglu_z(int32_t gate, int32_t up) {
  return ptlf_ext_p16_mul_z(ptlf_ext_p16_relu(gate), up);
}

PTLF_FINLINE int32_t ptlf_ext_oracle_block_scale_q16(int32_t w_rel, int32_t x_rel) {
  return ptlf_ext_asr((w_rel * x_rel), INT32_C(16));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_block_accum(int32_t total, int32_t bdot, int32_t sc_blk) {
  return (total + ptlf_ext_asr((bdot * sc_blk), INT32_C(6)));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_c255_from_kept(int32_t kept_sum, int32_t kept_cnt) {
  if (kept_cnt <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    return ptlf_ext_oracle_c255_clamp(ptlf_ext_zdiv((kept_sum * INT32_C(2)), kept_cnt));
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_floor_p16(void) {
  return INT32_C(50688);
}

PTLF_FINLINE int ptlf_ext_oracle_should_replace_min(int32_t score, int32_t min_val) {
  return (min_val < score);
}

PTLF_FINLINE int ptlf_ext_ptlf_diff_cache_hit_check(int32_t pos, int32_t expected_pos, int32_t tok, int32_t expected_tok) {
  return ((pos == expected_pos) && ptlf_ext_ptlf_diff_verify_tok(expected_tok, tok));
}

PTLF_FINLINE int ptlf_ext_ptlf_altup_is_active_stream(int32_t _eta0, int32_t _eta1) {
  return (_eta0 == _eta1);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_moe_route_prob(int use_sigmoid, int32_t logit_p16, int32_t softmax_p16) {
  if (use_sigmoid) {
    return ptlf_ext_p16_sig_z(logit_p16);
  } else {
    return softmax_p16;
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_bitpos_id(int32_t p) {
  return p;
}

PTLF_FINLINE int32_t ptlf_ext_oracle_lane_weight_id(int32_t sign, int32_t keep, int32_t p) {
  if (ptlf_ext_testbit(keep, p)) {
    if (ptlf_ext_testbit(sign, p)) {
      return INT32_C(-1);
    } else {
      return INT32_C(1);
    }
  } else {
    return INT32_C(0);
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_heap_parent(int32_t i) {
  return ptlf_ext_zdiv((i - INT32_C(1)), INT32_C(2));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_heap_left(int32_t i) {
  return ((INT32_C(2) * i) + INT32_C(1));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_heap_right(int32_t i) {
  return ((INT32_C(2) * i) + INT32_C(2));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_tile4_id(int32_t r) {
  return ptlf_ext_asr(r, INT32_C(2));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_tile4_base(int32_t tid) {
  return ptlf_ext_lsl(tid, INT32_C(2));
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_diff_clamp_block_len(int32_t n0) {
  if (n0 < INT32_C(1)) {
    return INT32_C(1);
  } else {
    if (INT32_C(64) < n0) {
      return INT32_C(64);
    } else {
      return n0;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_diff_rem_budget(int32_t block_len, int32_t n_committed, int32_t n_pred) {
  const int32_t rem = (block_len - n_committed);
  if (rem <= INT32_C(0)) {
    return INT32_C(0);
  } else {
    if (n_pred <= INT32_C(0)) {
      return INT32_C(0);
    } else {
      if (n_pred < rem) {
        return n_pred;
      } else {
        return rem;
      }
    }
  }
}

PTLF_FINLINE int ptlf_ext_ptlf_diff_cache_can_serve(int32_t block_len, int32_t cursor, int32_t n_valid) {
  return ((INT32_C(0) < block_len) && (cursor < n_valid));
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_diff_cache_store_count(int32_t block_len, int32_t count) {
  if ((block_len <= INT32_C(0)) || (count <= INT32_C(0))) {
    return INT32_C(0);
  } else {
    if (block_len < count) {
      return block_len;
    } else {
      return count;
    }
  }
}

PTLF_FINLINE int ptlf_ext_ptlf_diff_should_reset_block(int32_t n_committed, int32_t block_len) {
  return (block_len <= n_committed);
}

PTLF_FINLINE int32_t ptlf_ext_ptlf_moe_norm_weight_elem(int32_t w, int32_t sum_w) {
  if (ptlf_ext_code_r(sum_w) == INT32_C(0)) {
    return w;
  } else {
    return ptlf_ext_p16_div_z(w, sum_w);
  }
}

PTLF_FINLINE int32_t ptlf_ext_p16_swiglu_clamped_z(int32_t g, int32_t u, int32_t alpha, int32_t limit) {
  const int32_t g_c = ((ptlf_ext_p16_le_signed(g, limit)) ? (g) : (limit));
  const int32_t neg_lim = ptlf_ext_p16_neg(limit);
  const int32_t u_c = ((ptlf_ext_p16_le_signed(u, limit)) ? (((ptlf_ext_p16_le_signed(neg_lim, u)) ? (u) : (neg_lim))) : (limit));
  return ptlf_ext_p16_mul_z(ptlf_ext_p16_mul_z(g_c, ptlf_ext_p16_sig_z(ptlf_ext_p16_mul_z(alpha, g_c))), ptlf_ext_p16_add_z(u_c, ptlf_ext_bIAS16()));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_quant_act_p16_elem(int32_t code, int32_t max_r) {
  const int32_t cr = ptlf_ext_code_r(code);
  if ((cr <= INT32_C(0)) || (INT32_C(1792) <= (max_r - cr))) {
    return INT32_C(0);
  } else {
    const int32_t sh = ptlf_ext_asr((max_r - cr), INT32_C(8));
    const int32_t mag = ptlf_ext_min(INT32_C(127), ptlf_ext_asr(INT32_C(127), sh));
    if (ptlf_ext_code_neg(code)) {
      return (-(mag));
    } else {
      return mag;
    }
  }
}

PTLF_FINLINE int32_t ptlf_ext_oracle_pack_p16_cal_elem(int32_t delta) {
  return ptlf_ext_oracle_c255_clamp((INT32_C(255) - ptlf_ext_asr(delta, INT32_C(1))));
}

PTLF_FINLINE int32_t ptlf_ext_oracle_phase_a_p16_accum(int32_t total, int32_t bdot, int32_t c255) {
  return (total + ptlf_ext_asr((bdot * c255), INT32_C(8)));
}

PTLF_FINLINE int32_t ptlf_ext_dn_conv_mac_p16(int32_t acc, int32_t x, int32_t w) {
  return ptlf_ext_p16_add_z(acc, ptlf_ext_p16_mul_z(x, w));
}

PTLF_FINLINE int32_t ptlf_ext_dn_beta_p16(int32_t _eta0) {
  return ptlf_ext_p16_sig_z(_eta0);
}

PTLF_FINLINE int32_t ptlf_ext_dn_decay_p16(int32_t alpha_p16, int32_t dt_bias_p16, int32_t ssm_a_p16) {
  return ptlf_ext_p16_exp_z(ptlf_ext_p16_mul_z(ssm_a_p16, ptlf_ext_p16_softplus_z(ptlf_ext_p16_add_z(alpha_p16, dt_bias_p16))));
}

PTLF_FINLINE int32_t ptlf_ext_dn_delta_err_p16(int32_t beta, int32_t v_target, int32_t v_pred) {
  return ptlf_ext_p16_mul_z(beta, ptlf_ext_p16_sub_z(v_target, v_pred));
}

PTLF_FINLINE int32_t ptlf_ext_dn_state_update_p16(int32_t s_decayed, int32_t k_i, int32_t delta_j) {
  return ptlf_ext_p16_add_z(s_decayed, ptlf_ext_p16_mul_z(k_i, delta_j));
}

PTLF_FINLINE int32_t ptlf_ext_dn_out_gate_p16(int32_t yn, int32_t z_j) {
  return ptlf_ext_p16_mul_z(yn, ptlf_ext_p16_silu_z(z_j));
}

#endif /* PTLF_EXTRACTED_H */
