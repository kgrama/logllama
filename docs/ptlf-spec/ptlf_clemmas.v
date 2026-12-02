(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_clemmas.v -- Emit usable C99 PTLF16/m32/ops/kernel library and   *)
(*                   Rocq VM-verified lemma test vectors.                *)
(*                                                                       *)
(* Outputs (via @@FILE markers):                                         *)
(*   ptlf_lemmas.h     -- standalone C99 header implementing PTLF16 ops, *)
(*                        m32 quant/dequant, Hadamard, Parseval GEMV/GEMM*)
(*                        and transformer vector ops (no float).         *)
(*   ptlf_lemmas_tv.h  -- Rocq vm_compute test vectors for every lemma.  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith String Ascii.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats
                         ptlf_quant ptlf_ops ptlf_kernels
                         ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_cprint.
From Ltac2 Require Import Ltac2.
Import ListNotations.

Open Scope Z_scope.
Open Scope string_scope.

(* --------------------------------------------------------------------- *)
(* 1. Rocq VM-evaluated test vectors for lemmas & mixed-m kernels        *)
(* --------------------------------------------------------------------- *)

Definition tv_pairs_a : list Z :=
  [0; 1; BIAS16; BIAS16 + RUNGS16; BIAS16 + 2 * RUNGS16;
   BIAS16 - RUNGS16; SIGN16 + BIAS16; SIGN16 + BIAS16 + RUNGS16;
   16500; 16200; 24576; 32767; 32768 + 16500; 32768 + 24576].

Definition tv_pairs_b : list Z :=
  [0; BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 16385; 16640;
   16128; 32768 + 16385; 8192; 24575; 1; 32767; 16500; 32768 + 16500].

Definition tv_add_out : list Z :=
  map (fun '(a, b) => p16_add a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_sub_out : list Z :=
  map (fun '(a, b) => p16_sub a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_mul_out : list Z :=
  map (fun '(a, b) => p16_mul a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_div_out : list Z :=
  map (fun '(a, b) => p16_div a b) (combine tv_pairs_a tv_pairs_b).

Definition tv_unary_in : list Z :=
  [0; 1; 8192; 16128; BIAS16 - RUNGS16; BIAS16; BIAS16 + 1;
   BIAS16 + RUNGS16; BIAS16 + 2 * RUNGS16; 20000; 32767;
   SIGN16; SIGN16 + 1; SIGN16 + BIAS16; SIGN16 + BIAS16 + RUNGS16; 65535].

Definition tv_exp_out  : list Z := map p16_exp tv_unary_in.
Definition tv_sig_out  : list Z := map p16_sigmoid tv_unary_in.
Definition tv_silu_out : list Z := map p16_silu tv_unary_in.

(* Mixed-m GEMV/GEMM smoke vectors (2x5 weights at B=4, 2x5 acts at B=7,5) *)
Definition tv_W : list (list Z) :=
  [[BIAS16; BIAS16 + RUNGS16; SIGN16 + BIAS16; 0; BIAS16 + 2 * RUNGS16];
   [BIAS16; 0; BIAS16; BIAS16; SIGN16 + BIAS16]].

Definition tv_A1 : list Z :=
  [BIAS16; BIAS16; BIAS16; BIAS16; BIAS16].

Definition tv_A2 : list Z :=
  [BIAS16 + RUNGS16; 0; BIAS16; SIGN16 + BIAS16; BIAS16].

Definition tv_gemv_out : list Z :=
  vk_gemv (ptlf_tensor_quant 4 tv_W) (ptlf_act_quant 7 tv_A1).

Definition tv_gemm_out : list Z :=
  List.concat (vk_gemm (ptlf_tensor_quant 4 tv_W)
                       [ptlf_act_quant 7 tv_A1; ptlf_act_quant 5 tv_A2]).

(* Vector ops test vectors on length-4 slice *)
Definition tv_vec_x : list Z := [BIAS16; SIGN16 + BIAS16; 0; BIAS16 + RUNGS16].
Definition tv_vec_g : list Z := [BIAS16; BIAS16; BIAS16; BIAS16].
Definition tv_vec_b : list Z := [0; 0; 0; 0].

Definition tv_rmsnorm_out   : list Z := vk_rmsnorm 1 tv_vec_g tv_vec_x.
Definition tv_layernorm_out : list Z := vk_layernorm 1 tv_vec_g tv_vec_b tv_vec_x.
Definition tv_softmax_out   : list Z := p16_softmax tv_vec_x.
Definition tv_rope_out      : list Z := vk_rope [BIAS16; 0; BIAS16; 0] tv_vec_x.

(* LLaMA graph (ptlf_graph_ffn / ptlf_graph_attn) m7 test vectors *)
Definition tv_I2 : ptlf_quant_tensor :=
  ptlf_tensor_quant 7 [[ONE16; 0]; [0; ONE16]].

Definition tv_m7_x : ptlf_quant_act :=
  m7_pack [ONE16; SIGN16 + ONE16].

Definition tv_m7_dot_val : list Z :=
  [m7_dot tv_m7_x tv_m7_x; m7_rms_scale 1 tv_m7_x].

Definition tv_ffn_rot_out : list Z :=
  hd [] (p16_act_rot_coeffs
           (ffn_swiglu (mk_ffn_params 1 tv_I2 tv_I2 tv_I2) tv_m7_x)).

Definition tv_attn_rot_out : list Z :=
  let s := m7_rms_scale 1 tv_m7_x in
  let hd_p := mk_attn_head tv_I2 tv_I2 tv_I2 tv_I2 in
  hd [] (p16_act_rot_coeffs
           (fst (attn_head_step ONE16 s [(ONE16, 0)] tv_m7_x hd_p []))).

(* Custom loader policy test vectors: (B_user=4, rank, role) -> target B *)
Definition tv_load_bpw : list Z :=
  [ select_tensor_bpw 4 1 RoleNorm1D;
    select_tensor_bpw 4 3 RoleTensor3D;
    select_tensor_bpw 4 2 RoleAltUp;
    select_tensor_bpw 4 2 RoleMoE;
    select_tensor_bpw 4 2 RoleEmbed;
    select_tensor_bpw 4 2 RoleLMHead;
    select_tensor_bpw 4 2 RoleLoRA;
    select_tensor_bpw 4 2 RoleLinear2D;
    select_tensor_bpw 2 2 RoleLinear2D;
    select_tensor_bpw 9 2 RoleLinear2D ].

Definition c_u16_array (name : string) (xs : list Z) : list string :=
  [cat ["static const uint16_t "; name; "["; zstr (Z.of_nat (List.length xs)); "] = {"]]
  ++ rows xs ++ ["};"; ""].

Definition lemmas_tv_header : string :=
  lines (
    [ "// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
      "// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
      "// Generated by docs/ptlf-spec/ptlf_clemmas.v. Do not edit.";
      "// Expected outputs are evaluated inside Rocq's VM from proven lemmas.";
      "#pragma once";
      "";
      "#include <stdint.h>";
      "" ]
    ++ c_u16_array "ptlf_tv_pair_a" tv_pairs_a
    ++ c_u16_array "ptlf_tv_pair_b" tv_pairs_b
    ++ c_u16_array "ptlf_tv_add"    tv_add_out
    ++ c_u16_array "ptlf_tv_sub"    tv_sub_out
    ++ c_u16_array "ptlf_tv_mul"    tv_mul_out
    ++ c_u16_array "ptlf_tv_div"    tv_div_out
    ++ c_u16_array "ptlf_tv_u_in"   tv_unary_in
    ++ c_u16_array "ptlf_tv_exp"    tv_exp_out
    ++ c_u16_array "ptlf_tv_sig"    tv_sig_out
    ++ c_u16_array "ptlf_tv_silu"   tv_silu_out
    ++ c_u16_array "ptlf_tv_gemv"   tv_gemv_out
    ++ c_u16_array "ptlf_tv_gemm"   tv_gemm_out
    ++ c_u16_array "ptlf_tv_vec_x"  tv_vec_x
    ++ c_u16_array "ptlf_tv_vec_g"  tv_vec_g
    ++ c_u16_array "ptlf_tv_vec_b"  tv_vec_b
    ++ c_u16_array "ptlf_tv_rms"    tv_rmsnorm_out
    ++ c_u16_array "ptlf_tv_ln"     tv_layernorm_out
    ++ c_u16_array "ptlf_tv_smax"   tv_softmax_out
    ++ c_u16_array "ptlf_tv_rope"   tv_rope_out
    ++ c_u16_array "ptlf_tv_m7_s"   tv_m7_dot_val
    ++ c_u16_array "ptlf_tv_ffn_rot"  tv_ffn_rot_out
    ++ c_u16_array "ptlf_tv_attn_rot" tv_attn_rot_out
    ++ c_u16_array "ptlf_tv_load_bpw" tv_load_bpw
  ).

(* --------------------------------------------------------------------- *)
(* 2. Usable, standalone C99 header (ptlf_lemmas.h)                      *)
(* --------------------------------------------------------------------- *)

Definition lemmas_c_header : string :=
  lines [
    "// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0";
    "// Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.";
    "// Generated by docs/ptlf-spec/ptlf_clemmas.v. Do not edit.";
    "// Integer-only PTLF16, m32 (B=2..7), Hadamard, Parseval GEMV/GEMM, and ops.";
    "#pragma once";
    "";
    "#include <stdint.h>";
    "#include <stddef.h>";
    "";
    cat ["#define PTLF_RUNGS16     "; zstr RUNGS16];
    cat ["#define PTLF_BIAS16      "; zstr BIAS16];
    cat ["#define PTLF_SIGN16      "; zstr SIGN16];
    cat ["#define PTLF_CODE_MAX16  "; zstr CODE_MAX16];
    cat ["#define PTLF_ONE16       "; zstr ONE16];
    cat ["#define PTLF_CORR_BPW    "; zstr CORR_BPW];
    cat ["#define PTLF_ADD_CUTOFF  "; zstr ADD_CUTOFF];
    cat ["#define PTLF_INV_LN_T16  "; zstr INV_LN_T16];
    cat ["#define PTLF_FP_ONE      "; zstr FP_ONE; "LL"];
    cat ["#define PTLF_TR_FP       "; zstr TR_FP; "LL"];
    cat ["#define PTLF_TR2_FP      "; zstr TR2_FP; "LL"];
    "";
    "typedef struct { int64_t a, b, c; } ptlf_zt_t;";
    "typedef struct { uint8_t neg; uint8_t mag; } ptlf_m32_elem_t;";
    "typedef struct { uint16_t scale; uint8_t len; ptlf_m32_elem_t qs[32]; } ptlf_m32_block_t;";
    "";
    "static inline uint16_t p16_code_r(uint16_t c) { return (uint16_t)(c & PTLF_CODE_MAX16); }";
    "static inline int      p16_code_neg(uint16_t c) { return (c & PTLF_SIGN16) != 0; }";
    "static inline int32_t  p16_q(int32_t e) { return (e + PTLF_BIAS16) / PTLF_RUNGS16 - (PTLF_BIAS16 / PTLF_RUNGS16); }";
    "static inline int32_t  p16_k(int32_t e) { return e - p16_q(e) * PTLF_RUNGS16; }";
    "";
    "static inline ptlf_zt_t zt_up(ptlf_zt_t t) { return (ptlf_zt_t){ t.a + t.b, t.a + t.c, t.a }; }";
    "static inline ptlf_zt_t zt_dn(ptlf_zt_t t) { return (ptlf_zt_t){ t.c, t.a - t.c, t.b - t.c }; }";
    "static inline ptlf_zt_t zt_add(ptlf_zt_t u, ptlf_zt_t v) { return (ptlf_zt_t){ u.a+v.a, u.b+v.b, u.c+v.c }; }";
    "static inline ptlf_zt_t zt_sub(ptlf_zt_t u, ptlf_zt_t v) { return (ptlf_zt_t){ u.a-v.a, u.b-v.b, u.c-v.c }; }";
    "static inline ptlf_zt_t zt_scale(int64_t s, ptlf_zt_t u) { return (ptlf_zt_t){ s*u.a, s*u.b, s*u.c }; }";
    "static inline ptlf_zt_t zt_mul(ptlf_zt_t u, ptlf_zt_t v) {";
    "    return zt_add(zt_add(zt_up(zt_up(zt_scale(u.a, v))), zt_up(zt_scale(u.b, v))), zt_scale(u.c, v));";
    "}";
    "static inline ptlf_zt_t zt_tpow(int32_t n) {";
    "    ptlf_zt_t t = { 0, 0, 1 };";
    "    if (n >= 0) { for (int32_t i = 0; i < n; ++i) t = zt_up(t); }";
    "    else        { for (int32_t i = 0; i < -n; ++i) t = zt_dn(t); }";
    "    return t;";
    "}";
    "static inline int64_t zt_fp(ptlf_zt_t u) { return u.a * PTLF_TR2_FP + u.b * PTLF_TR_FP + u.c * PTLF_FP_ONE; }";
    "static inline int64_t p16_div_rnd(int64_t num, int64_t den) {";
    "    int64_t a = 2 * num + den, b = 2 * den;";
    "    int64_t q = a / b, r = a % b;";
    "    if (r < 0) { q -= 1; }";
    "    return q;";
    "}";
    "static inline uint16_t zt_pack_pos(int neg, int32_t q, ptlf_zt_t u, int64_t D) {";
    "    for (int i = 0; i < 32; ++i) { if (D * PTLF_TR_FP <= zt_fp(u)) { u = zt_dn(u); q += 1; } else break; }";
    "    for (int i = 0; i < 12; ++i) { if (zt_fp(u) < D * PTLF_FP_ONE) { u = zt_up(u); q -= 1; } else break; }";
    "    ptlf_zt_t w = zt_scale(PTLF_RUNGS16 / 2, zt_mul((ptlf_zt_t){1, 0, -1}, zt_sub(u, (ptlf_zt_t){0, 0, D})));";
    "    int64_t k_raw = p16_div_rnd(zt_fp(w), D * PTLF_FP_ONE);";
    "    int64_t k = k_raw < 0 ? 0 : (k_raw > PTLF_RUNGS16 ? PTLF_RUNGS16 : k_raw);";
    "    int64_t r_raw = (int64_t)q * PTLF_RUNGS16 + k + PTLF_BIAS16;";
    "    uint16_t r = (uint16_t)(r_raw < 1 ? 1 : (r_raw > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r_raw));";
    "    return neg ? (uint16_t)(PTLF_SIGN16 | r) : r;";
    "}";
    "";
    "static inline uint16_t p16_neg(uint16_t c) { return p16_code_r(c) == 0 ? 0 : (uint16_t)(c ^ PTLF_SIGN16); }";
    "static inline uint16_t p16_relu(uint16_t c) { return (uint16_t)((uint16_t)(!p16_code_neg(c)) * c); }";
    "";
    "static inline uint16_t p16_combine_ge(int neg1, uint16_t r1, int same_sign, uint16_t r2) {";
    "    if (!same_sign && r1 == r2) return 0;";
    "    int32_t e1 = (int32_t)r1 - PTLF_BIAS16, e2 = (int32_t)r2 - PTLF_BIAS16;";
    "    int32_t q1 = p16_q(e1), k1 = p16_k(e1), q2 = p16_q(e2), k2 = p16_k(e2);";
    "    int32_t d = q1 - q2;";
    "    if (d >= PTLF_ADD_CUTOFF) return neg1 ? (uint16_t)(PTLF_SIGN16 | r1) : r1;";
    "    static const int32_t trib_t[22] = {";
    "        0, 0, 1, 1, 2, 4, 7, 13, 24, 44, 81, 149,";
    "        274, 504, 927, 1705, 3136, 5768, 10609, 19513, 35890, 66012";
    "    };";
    "    int32_t tm0 = trib_t[18], tm1 = trib_t[19];";
    "    int32_t td0 = trib_t[18 - d], td1 = trib_t[19 - d];";
    "    int32_t v1 = PTLF_RUNGS16 * tm0 + k1 * (tm1 - tm0);";
    "    int32_t v2 = PTLF_RUNGS16 * td0 + k2 * (td1 - td0);";
    "    int32_t s  = same_sign ? (v1 + v2) : (v1 - v2);";
    "    int m = 18;";
    "    for (int i = 0; i < 2; ++i) { if (s >= PTLF_RUNGS16 * trib_t[m + 1]) { m++; q1++; } else break; }";
    "    for (int i = 0; i < 14; ++i) { if (s < PTLF_RUNGS16 * trib_t[m]) { m--; q1--; } else break; }";
    "    int32_t tm = trib_t[m], step = trib_t[m + 1] - tm;";
    "    int32_t k_raw = (step <= 0) ? 0 : (int32_t)p16_div_rnd((int64_t)(s - PTLF_RUNGS16 * tm), (int64_t)step);";
    "    int32_t k = k_raw < 0 ? 0 : (k_raw > PTLF_RUNGS16 ? PTLF_RUNGS16 : k_raw);";
    "    int32_t r_raw = q1 * PTLF_RUNGS16 + k + PTLF_BIAS16;";
    "    uint16_t r = (uint16_t)(r_raw < 1 ? 1 : (r_raw > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r_raw));";
    "    return neg1 ? (uint16_t)(PTLF_SIGN16 | r) : r;";
    "}";
    "static inline uint16_t p16_add(uint16_t c1, uint16_t c2) {";
    "    uint16_t r1 = p16_code_r(c1), r2 = p16_code_r(c2);";
    "    if (r1 == 0) return r2 == 0 ? 0 : c2;";
    "    if (r2 == 0) return c1;";
    "    int n1 = p16_code_neg(c1), n2 = p16_code_neg(c2), same = (n1 == n2);";
    "    return (r2 <= r1) ? p16_combine_ge(n1, r1, same, r2) : p16_combine_ge(n2, r2, same, r1);";
    "}";
    "static inline uint16_t p16_sub(uint16_t c1, uint16_t c2) { return p16_add(c1, p16_neg(c2)); }";
    "static inline uint16_t p16_sum_n(const uint16_t * v, size_t n) {";
    "    uint16_t r_max = 0;";
    "    for (size_t i = 0; i < n; ++i) {";
    "        uint16_t r = (uint16_t)(v[i] & PTLF_CODE_MAX16);";
    "        if (r > r_max) r_max = r;";
    "    }";
    "    if (r_max == 0) return 0;";
    "    static const int64_t trib_t[39] = {";
    "        0, 0, 1, 1, 2, 4, 7, 13, 24, 44, 81, 149,";
    "        274, 504, 927, 1705, 3136, 5768, 10609, 19513, 35890, 66012,";
    "        121415, 223317, 410744, 755476, 1389537, 2555757, 4700770, 8646064,";
    "        15902591, 29249425, 53798080, 98950096, 181997601, 334745777,";
    "        615693474, 1132436852, 2082876103";
    "    };";
    "    int32_t e_max = (int32_t)r_max - PTLF_BIAS16;";
    "    int32_t q_max = p16_q(e_max);";
    "    int64_t sum = 0;";
    "    for (size_t i = 0; i < n; ++i) {";
    "        uint16_t c = v[i], r = (uint16_t)(c & PTLF_CODE_MAX16);";
    "        if (r == 0) continue;";
    "        int32_t e = (int32_t)r - PTLF_BIAS16, q = p16_q(e), d = q_max - q;";
    "        if (d > 22) continue;";
    "        int32_t k = e - q * PTLF_RUNGS16;";
    "        int64_t tm0 = trib_t[24 - d], tm1 = trib_t[25 - d];";
    "        int64_t val = (int64_t)PTLF_RUNGS16 * tm0 + (int64_t)k * (tm1 - tm0);";
    "        sum += (c & PTLF_SIGN16) ? -val : val;";
    "    }";
    "    if (sum == 0) return 0;";
    "    int neg = sum < 0;";
    "    int64_t s = neg ? -sum : sum;";
    "    int m = 24; int32_t q_out = q_max;";
    "    while (m < 37 && s >= (int64_t)PTLF_RUNGS16 * trib_t[m + 1]) { ++m; ++q_out; }";
    "    while (m > 2  && s <  (int64_t)PTLF_RUNGS16 * trib_t[m])     { --m; --q_out; }";
    "    if (s < (int64_t)PTLF_RUNGS16 * trib_t[2]) {";
    "        uint16_t acc = 0;";
    "        for (size_t i = 0; i < n; ++i) acc = p16_add(acc, v[i]);";
    "        return acc;";
    "    }";
    "    int64_t tm = trib_t[m], step = trib_t[m + 1] - tm;";
    "    int32_t k_raw = (step <= 0) ? 0 : (int32_t)p16_div_rnd(s - (int64_t)PTLF_RUNGS16 * tm, step);";
    "    int32_t k = k_raw < 0 ? 0 : (k_raw > PTLF_RUNGS16 ? PTLF_RUNGS16 : k_raw);";
    "    int32_t r_raw = q_out * PTLF_RUNGS16 + k + PTLF_BIAS16;";
    "    uint16_t r_out = (uint16_t)(r_raw < 1 ? 1 : (r_raw > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r_raw));";
    "    return neg ? (uint16_t)(PTLF_SIGN16 | r_out) : r_out;";
    "}";
    "static inline uint16_t p16_sum32(const uint16_t * v) { return p16_sum_n(v, 32); }";
    "static inline uint16_t p16_mul(uint16_t c1, uint16_t c2) {";
    "    uint16_t r1 = p16_code_r(c1), r2 = p16_code_r(c2);";
    "    if (r1 == 0 || r2 == 0) return 0;";
    "    int neg = p16_code_neg(c1) ^ p16_code_neg(c2);";
    "    int32_t e1 = (int32_t)r1 - PTLF_BIAS16, e2 = (int32_t)r2 - PTLF_BIAS16;";
    "    int32_t k1 = p16_k(e1), k2 = p16_k(e2);";
    "    ptlf_zt_t u = zt_mul((ptlf_zt_t){0, k1, PTLF_RUNGS16 - k1}, (ptlf_zt_t){0, k2, PTLF_RUNGS16 - k2});";
    "    return zt_pack_pos(neg, p16_q(e1) + p16_q(e2), u, PTLF_RUNGS16 * PTLF_RUNGS16);";
    "}";
    "static inline uint16_t p16_div(uint16_t c1, uint16_t c2) {";
    "    uint16_t r1 = p16_code_r(c1), r2 = p16_code_r(c2);";
    "    if (r1 == 0 || r2 == 0) return 0;";
    "    int neg = p16_code_neg(c1) ^ p16_code_neg(c2);";
    "    int32_t e1 = (int32_t)r1 - PTLF_BIAS16, e2 = (int32_t)r2 - PTLF_BIAS16;";
    "    int32_t k1 = p16_k(e1), k2 = p16_k(e2), cc = PTLF_RUNGS16 - k2;";
    "    ptlf_zt_t adj = { k2 * k2, -PTLF_RUNGS16 * k2, PTLF_RUNGS16 * cc - k2 * k2 };";
    "    int64_t D = (int64_t)k2*k2*k2 - (int64_t)k2*k2*cc + (int64_t)PTLF_RUNGS16*cc*cc;";
    "    ptlf_zt_t u = zt_mul((ptlf_zt_t){0, k1, PTLF_RUNGS16 - k1}, adj);";
    "    return zt_pack_pos(neg, p16_q(e1) - p16_q(e2), u, D);";
    "}";
    "static inline uint16_t p16_shift_rung(int32_t dq, uint16_t c) {";
    "    uint16_t r = p16_code_r(c); if (r == 0) return 0;";
    "    int32_t r2 = (int32_t)r + dq * PTLF_RUNGS16;";
    "    uint16_t rc = (uint16_t)(r2 < 1 ? 1 : (r2 > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r2));";
    "    return p16_code_neg(c) ? (uint16_t)(PTLF_SIGN16 | rc) : rc;";
    "}";
    "static inline uint16_t p16_sqrt(uint16_t c) {";
    "    uint16_t r = p16_code_r(c); if (r == 0 || p16_code_neg(c)) return 0;";
    "    int32_t e = (int32_t)r - PTLF_BIAS16;";
    "    int32_t q_fl = (e >= 0) ? (e / 2) : ((e - 1) / 2);";
    "    int32_t rp = PTLF_BIAS16 + q_fl;";
    "    return (uint16_t)(rp < 1 ? 1 : (rp > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : rp));";
    "}";
    "static inline uint16_t p16_rsqrt(uint16_t c) {";
    "    uint16_t r = p16_code_r(c); if (r == 0 || p16_code_neg(c)) return 0;";
    "    int32_t e = (int32_t)r - PTLF_BIAS16;";
    "    int32_t q_fl = (e >= 0) ? (e / 2) : ((e - 1) / 2);";
    "    int32_t rp = PTLF_BIAS16 - q_fl;";
    "    return (uint16_t)(rp < 1 ? 1 : (rp > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : rp));";
    "}";
    "static inline uint16_t p16_exp(uint16_t c) {";
    "    uint16_t r = p16_code_r(c); if (r == 0) return PTLF_ONE16;";
    "    uint16_t t = p16_mul(c, PTLF_INV_LN_T16); uint16_t rt = p16_code_r(t);";
    "    if (rt == 0) return PTLF_ONE16;";
    "    int neg = p16_code_neg(t); int32_t et = (int32_t)rt - PTLF_BIAS16;";
    "    int32_t qt = p16_q(et), kt = p16_k(et);";
    "    if (qt >= 7) return neg ? 1 : PTLF_CODE_MAX16;";
    "    ptlf_zt_t u = zt_mul(zt_tpow(qt), (ptlf_zt_t){0, kt, PTLF_RUNGS16 - kt});";
    "    int64_t de = p16_div_rnd(zt_fp(u), PTLF_FP_ONE);";
    "    int64_t rp = neg ? (PTLF_BIAS16 - de) : (PTLF_BIAS16 + de);";
    "    return (uint16_t)(rp < 1 ? 1 : (rp > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : rp));";
    "}";
    "static inline uint16_t p16_sigmoid(uint16_t c) { return p16_div(PTLF_ONE16, p16_add(PTLF_ONE16, p16_exp(p16_neg(c)))); }";
    "static inline uint16_t p16_silu(uint16_t c) { return p16_mul(c, p16_sigmoid(c)); }";
    "static inline uint16_t p16_of_pos_int(int32_t n) { return n <= 0 ? 0 : zt_pack_pos(0, 0, (ptlf_zt_t){0, 0, n}, 1); }";
    "";
    "static inline int32_t had_trib_exp_c(int k) { static const int32_t t[6] = {0,1,1,2,2,3}; return t[k < 5 ? k : 5]; }";
    "static inline uint16_t had_trib_corr_c(int k) { static const uint16_t t[6] = {16384,16595,16297,16515,16224,16448}; return t[k < 5 ? k : 5]; }";
    "static inline void p16_fwht(int k, uint16_t * v) {";
    "    if (k == 0) return;";
    "    size_t half = (size_t)1 << (k - 1);";
    "    p16_fwht(k - 1, v); p16_fwht(k - 1, v + half);";
    "    for (size_t i = 0; i < half; ++i) {";
    "        uint16_t a = v[i], b = v[i + half];";
    "        v[i] = p16_add(a, b); v[i + half] = p16_sub(a, b);";
    "    }";
    "}";
    "static inline void p16_block_rot(uint16_t * v, size_t n) {";
    "    size_t off = 0;";
    "    for (int k = 5; k >= 0; --k) {";
    "        if ((n >> k) & 1) {";
    "            size_t len = (size_t)1 << k;";
    "            p16_fwht(k, v + off);";
    "            int32_t fk = had_trib_exp_c(k);";
    "            for (size_t i = 0; i < len; ++i) v[off + i] = p16_shift_rung(-fk, v[off + i]);";
    "            off += len;";
    "        }";
    "    }";
    "}";
    "static inline ptlf_m32_elem_t m32_quant_elem(int B, uint16_t s_B, uint16_t c) {";
    "    uint16_t r = p16_code_r(c); if (s_B == 0 || r == 0) return (ptlf_m32_elem_t){0, 0};";
    "    int32_t delta = (s_B <= r) ? 0 : (int32_t)(s_B - r);";
    "    int32_t stride = 1 << (10 - B), lvls = (1 << B) - 1;";
    "    int64_t idx = p16_div_rnd(delta, stride);";
    "    if (idx >= lvls) return (ptlf_m32_elem_t){0, 0};";
    "    return (ptlf_m32_elem_t){ (uint8_t)p16_code_neg(c), (uint8_t)(lvls - idx) };";
    "}";
    "static inline uint16_t m32_dequant_elem(int B, uint16_t s_B, ptlf_m32_elem_t q) {";
    "    if (s_B == 0 || q.mag == 0) return 0;";
    "    int32_t stride = 1 << (10 - B), lvls = (1 << B) - 1;";
    "    int32_t j = (q.mag > lvls) ? lvls : q.mag;";
    "    int32_t r2 = (int32_t)s_B - (lvls - j) * stride;";
    "    uint16_t rc = (uint16_t)(r2 < 1 ? 1 : (r2 > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r2));";
    "    return q.neg ? (uint16_t)(PTLF_SIGN16 | rc) : rc;";
    "}";
    "static inline uint16_t m32_mixed_rel_prod(int Bw, int Ba, ptlf_m32_elem_t qw, ptlf_m32_elem_t qa) {";
    "    int32_t nz = (qw.mag > 0) * (qa.mag > 0);";
    "    int32_t dw = ((1 << Bw) - 1 - qw.mag) * (1 << (10 - Bw));";
    "    int32_t da = ((1 << Ba) - 1 - qa.mag) * (1 << (10 - Ba));";
    "    int32_t r_raw = PTLF_BIAS16 - (dw + da);";
    "    uint16_t r = (uint16_t)(r_raw >= 1 ? r_raw : 1);";
    "    uint16_t sg = (qw.neg ^ qa.neg) ? (uint16_t)(PTLF_SIGN16 | r) : r;";
    "    return (uint16_t)(nz * sg);";
    "}";
    "static inline uint16_t p16_parseval_block_dot(const uint16_t * w, const uint16_t * a, size_t n) {";
    "    uint16_t acc = 0; size_t off = 0;";
    "    for (int k = 5; k >= 0; --k) {";
    "        if ((n >> k) & 1) {";
    "            size_t len = (size_t)1 << k; uint16_t prods[32];";
    "            for (size_t i = 0; i < len; ++i) prods[i] = p16_mul(w[off + i], a[off + i]);";
    "            uint16_t d = p16_sum_n(prods, len);";
    "            acc = p16_add(acc, p16_mul(had_trib_corr_c(k), d));";
    "            off += len;";
    "        }";
    "    }";
    "    return acc;";
    "}";
    "static inline uint16_t m32_mixed_block_dot_corr(int Bw, int Ba, const ptlf_m32_block_t * wb, const ptlf_m32_block_t * ab, const uint16_t * wc, const uint16_t * ac) {";
    "    size_t n = wb->len, off = 0; uint16_t rel = 0;";
    "    for (int k = 5; k >= 0; --k) {";
    "        if ((n >> k) & 1) {";
    "            size_t len = (size_t)1 << k; uint16_t s = 0;";
    "            for (size_t i = 0; i < len; ++i) s = p16_add(s, m32_mixed_rel_prod(Bw, Ba, wb->qs[off+i], ab->qs[off+i]));";
    "            rel = p16_add(rel, p16_mul(had_trib_corr_c(k), s));";
    "            off += len;";
    "        }";
    "    }";
    "    uint16_t prim = p16_mul(p16_mul(wb->scale, ab->scale), rel);";
    "    uint16_t wr[32], ar[32];";
    "    for (size_t i = 0; i < n; ++i) { wr[i] = m32_dequant_elem(Bw, wb->scale, wb->qs[i]); ar[i] = m32_dequant_elem(Ba, ab->scale, ab->qs[i]); }";
    "    uint16_t corr = p16_add(p16_parseval_block_dot(wr, ac, n), p16_add(p16_parseval_block_dot(wc, ar, n), p16_parseval_block_dot(wc, ac, n)));";
    "    return p16_add(prim, corr);";
    "}";
    "static inline void vk_rmsnorm(uint16_t * dst, uint16_t eps, const uint16_t * gamma, const uint16_t * x, size_t n) {";
    "    uint16_t s = 0; for (size_t i = 0; i < n; ++i) s = p16_add(s, p16_mul(x[i], x[i]));";
    "    uint16_t irms = p16_rsqrt(p16_add(n ? p16_div(s, p16_of_pos_int((int32_t)n)) : 0, eps));";
    "    for (size_t i = 0; i < n; ++i) dst[i] = p16_mul(gamma[i], p16_mul(x[i], irms));";
    "}";
    "static inline void vk_layernorm(uint16_t * dst, uint16_t eps, const uint16_t * gamma, const uint16_t * beta, const uint16_t * x, size_t n) {";
    "    uint16_t s = 0; for (size_t i = 0; i < n; ++i) s = p16_add(s, x[i]);";
    "    uint16_t mu = n ? p16_div(s, p16_of_pos_int((int32_t)n)) : 0, vs = 0;";
    "    for (size_t i = 0; i < n; ++i) { uint16_t xc = p16_sub(x[i], mu); vs = p16_add(vs, p16_mul(xc, xc)); }";
    "    uint16_t istd = p16_rsqrt(p16_add(n ? p16_div(vs, p16_of_pos_int((int32_t)n)) : 0, eps));";
    "    for (size_t i = 0; i < n; ++i) dst[i] = p16_add(beta[i], p16_mul(gamma[i], p16_mul(p16_sub(x[i], mu), istd)));";
    "}";
    "static inline int p16_le_signed(uint16_t a, uint16_t b) {";
    "    uint16_t ra = p16_code_r(a), rb = p16_code_r(b);";
    "    if (ra == 0) return (!p16_code_neg(b)) || (rb == 0);";
    "    if (rb == 0) return p16_code_neg(a);";
    "    int na = p16_code_neg(a), nb = p16_code_neg(b);";
    "    if (na != nb) return na;";
    "    return na ? (rb <= ra) : (ra <= rb);";
    "}";
    "static inline void vk_softmax(uint16_t * dst, const uint16_t * x, size_t n) {";
    "    if (n == 0) return;";
    "    uint16_t m = x[0]; for (size_t i = 1; i < n; ++i) if (p16_le_signed(m, x[i])) m = x[i];";
    "    uint16_t s = 0; for (size_t i = 0; i < n; ++i) { dst[i] = p16_exp(p16_sub(x[i], m)); s = p16_add(s, dst[i]); }";
    "    for (size_t i = 0; i < n; ++i) dst[i] = p16_div(dst[i], s);";
    "}";
    "static inline void vk_rope(uint16_t * dst, const uint16_t * angles, const uint16_t * x, size_t n) {";
    "    for (size_t i = 0; i + 1 < n; i += 2) {";
    "        uint16_t c = angles[i], s = angles[i + 1], x0 = x[i], x1 = x[i + 1];";
    "        dst[i]     = p16_sub(p16_mul(x0, c), p16_mul(x1, s));";
    "        dst[i + 1] = p16_add(p16_mul(x0, s), p16_mul(x1, c));";
    "    }";
    "    if (n & 1) dst[n - 1] = x[n - 1];";
    "}";
    "";
    "// LLaMA graph m7 & attention/FFN primitives (aligned to ptlf_graph_ffn.v / ptlf_graph_attn.v)";
    "typedef struct { ptlf_m32_block_t blk; uint16_t corr_rot[32]; } ptlf_m7_1blk_t;";
    "typedef struct { ptlf_m7_1blk_t k; ptlf_m7_1blk_t v; } ptlf_kv_entry_1blk_t;";
    "static inline uint16_t p16_swiglu(uint16_t gate, uint16_t up) { return p16_mul(p16_silu(gate), up); }";
    "static inline uint16_t p16_inv_sqrt_dim(int32_t d) { return p16_rsqrt(p16_of_pos_int(d)); }";
    "static inline uint16_t p16_max_r_vec(const uint16_t * v, size_t n) {";
    "    uint16_t mx = 0; for (size_t i = 0; i < n; ++i) { uint16_t r = p16_code_r(v[i]); if (r > mx) mx = r; } return mx;";
    "}";
    "static inline void m7_of_rot_1blk(ptlf_m7_1blk_t * out, const uint16_t * rot, size_t n) {";
    "    uint16_t rhat[32], res[32]; out->blk.len = (uint8_t)n; out->blk.scale = p16_max_r_vec(rot, n);";
    "    for (size_t i = 0; i < n; ++i) {";
    "        out->blk.qs[i] = m32_quant_elem(7, out->blk.scale, rot[i]);";
    "        rhat[i] = m32_dequant_elem(7, out->blk.scale, out->blk.qs[i]);";
    "        res[i] = p16_sub(rot[i], rhat[i]);";
    "    }";
    "    uint16_t cs = p16_max_r_vec(res, n);";
    "    for (size_t i = 0; i < n; ++i) out->corr_rot[i] = m32_dequant_elem(PTLF_CORR_BPW, cs, m32_quant_elem(PTLF_CORR_BPW, cs, res[i]));";
    "}";
    "static inline void m7_pack_1blk(ptlf_m7_1blk_t * out, const uint16_t * v, size_t n) {";
    "    uint16_t rot[32]; for (size_t i = 0; i < n; ++i) rot[i] = v[i];";
    "    p16_block_rot(rot, n); m7_of_rot_1blk(out, rot, n);";
    "}";
    "static inline void m7_rot_coeffs_1blk(uint16_t * dst, const ptlf_m7_1blk_t * x) {";
    "    for (size_t i = 0; i < x->blk.len; ++i) dst[i] = p16_add(m32_dequant_elem(7, x->blk.scale, x->blk.qs[i]), x->corr_rot[i]);";
    "}";
    "static inline void m7_add_1blk(ptlf_m7_1blk_t * dst, const ptlf_m7_1blk_t * x, const ptlf_m7_1blk_t * y) {";
    "    uint16_t rx[32], ry[32], rs[32]; m7_rot_coeffs_1blk(rx, x); m7_rot_coeffs_1blk(ry, y);";
    "    for (size_t i = 0; i < x->blk.len; ++i) rs[i] = p16_add(rx[i], ry[i]);";
    "    m7_of_rot_1blk(dst, rs, x->blk.len);";
    "}";
    "static inline uint16_t m7_dot_1blk(const ptlf_m7_1blk_t * x, const ptlf_m7_1blk_t * y) {";
    "    uint16_t rx[32], ry[32]; m7_rot_coeffs_1blk(rx, x); m7_rot_coeffs_1blk(ry, y);";
    "    return p16_parseval_block_dot(rx, ry, x->blk.len);";
    "}";
    "static inline uint16_t m7_rms_scale_1blk(uint16_t eps, const ptlf_m7_1blk_t * x) {";
    "    return p16_rsqrt(p16_add(p16_div(m7_dot_1blk(x, x), p16_of_pos_int((int32_t)x->blk.len)), eps));";
    "}";
    "static inline void m7_wsum_1blk(ptlf_m7_1blk_t * dst, const uint16_t * ps, const ptlf_kv_entry_1blk_t * cache, size_t n_tok) {";
    "    if (n_tok == 0) { m7_pack_1blk(dst, ps, 0); return; }";
    "    size_t d = cache[0].v.blk.len; uint16_t acc[32], rv[32]; m7_rot_coeffs_1blk(rv, &cache[0].v);";
    "    for (size_t i = 0; i < d; ++i) acc[i] = p16_mul(ps[0], rv[i]);";
    "    for (size_t t = 1; t < n_tok; ++t) {";
    "        m7_rot_coeffs_1blk(rv, &cache[t].v);";
    "        for (size_t i = 0; i < d; ++i) acc[i] = p16_add(acc[i], p16_mul(ps[t], rv[i]));";
    "    }";
    "    m7_of_rot_1blk(dst, acc, d);";
    "}";
    "";
    "// Custom PTLF16-on-disk -> m7 / mB loader policy (aligned to ptlf_loader.v)";
    "typedef enum {";
    "    PTLF_ROLE_NORM_1D   = 0,";
    "    PTLF_ROLE_TENSOR_3D = 1,";
    "    PTLF_ROLE_ALTUP     = 2,";
    "    PTLF_ROLE_MOE       = 3,";
    "    PTLF_ROLE_EMBED     = 4,";
    "    PTLF_ROLE_LMHEAD    = 5,";
    "    PTLF_ROLE_LORA      = 6,";
    "    PTLF_ROLE_LINEAR_2D = 7";
    "} ptlf_role_t;";
    "static inline int ptlf_select_bpw(int B_user, int rank, ptlf_role_t role) {";
    "    if (rank != 2 || role != PTLF_ROLE_LINEAR_2D) return 7;";
    "    return B_user < 2 ? 2 : (B_user > 7 ? 7 : B_user);";
    "}"
  ].

Definition ptlf_lemma_files : list (string * string) := [
  ("ptlf_lemmas.h",    lemmas_c_header);
  ("ptlf_lemmas_tv.h", lemmas_tv_header)
].

(* Emit via Ltac2, matching ptlf_emit.v *)
Ltac2 bit (b : constr) : int :=
  match! b with
  | true => 1
  | false => 0
  end.

Ltac2 ascii_code (a : constr) : int :=
  match! a with
  | Ascii ?b0 ?b1 ?b2 ?b3 ?b4 ?b5 ?b6 ?b7 =>
      Int.add (bit b0) (Int.mul 2 (
      Int.add (bit b1) (Int.mul 2 (
      Int.add (bit b2) (Int.mul 2 (
      Int.add (bit b3) (Int.mul 2 (
      Int.add (bit b4) (Int.mul 2 (
      Int.add (bit b5) (Int.mul 2 (
      Int.add (bit b6) (Int.mul 2 (bit b7))))))))))))))
  end.

Ltac2 rec str_len (s : constr) : int :=
  match! s with
  | EmptyString => 0
  | String _ ?r => Int.add 1 (str_len r)
  end.

Ltac2 rec str_fill (buf : string) (i : int) (s : constr) : unit :=
  match! s with
  | EmptyString => ()
  | String ?a ?r =>
      String.set buf i (Char.of_int (ascii_code a));
      str_fill buf (Int.add i 1) r
  end.

Ltac2 to_ltac2_string (s : constr) : string :=
  let buf := String.make (str_len s) (Char.of_int 32) in
  str_fill buf 0 s;
  buf.

Ltac2 rec emit_files (l : constr) : unit :=
  match! l with
  | nil => ()
  | (?path, ?text) :: ?r =>
      Message.print (Message.of_string
        (String.app "@@FILE " (to_ltac2_string path)));
      Message.print (Message.of_string (to_ltac2_string text));
      emit_files r
  end.

Goal True.
Proof.
  emit_files (Std.eval_vm None constr:(ptlf_lemma_files)).
  exact I.
Qed.
