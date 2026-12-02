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
    "#include <string.h>";
    "";
    cat ["#define PTLF_RUNGS16     "; zstr RUNGS16];
    cat ["#define PTLF_BIAS16      "; zstr BIAS16];
    cat ["#define PTLF_SIGN16      "; zstr SIGN16];
    cat ["#define PTLF_CODE_MAX16  "; zstr CODE_MAX16];
    cat ["#define PTLF_ONE16       "; zstr ONE16];
    cat ["#define PTLF_CORR_BPW    "; zstr CORR_BPW];
    cat ["#define PTLF_ADD_CUTOFF  "; zstr ADD_CUTOFF];
    cat ["#define PTLF_INV_LN_T16  "; zstr INV_LN_T16];
    "";
    "typedef struct { uint8_t neg; uint8_t mag; } ptlf_m32_elem_t;";
    "typedef struct { uint16_t scale; uint8_t len; uint8_t qs[32]; } ptlf_m32_block_t;";
    "typedef struct { uint16_t scale; uint8_t len; uint8_t qs[16]; } ptlf_m32_block4_t;";
    "";
    "static inline ptlf_m32_elem_t m32_make_elem(uint8_t neg, uint8_t mag) { ptlf_m32_elem_t e = { neg, mag }; return e; }";
    "static inline uint8_t m32_pack_u8(ptlf_m32_elem_t q) { return (uint8_t)(((q.neg & 1) << 7) | (q.mag & 0x7f)); }";
    "static inline ptlf_m32_elem_t m32_unpack_u8(uint8_t b) { return m32_make_elem((uint8_t)(b >> 7), (uint8_t)(b & 0x7f)); }";
    "static inline ptlf_m32_elem_t m32_get_u4(const uint8_t * qs4, size_t i) {";
    "    uint8_t b = qs4[i >> 1];";
    "    return (i & 1) ? m32_make_elem((uint8_t)((b >> 7) & 1), (uint8_t)((b >> 4) & 0x07))";
    "                   : m32_make_elem((uint8_t)((b >> 3) & 1), (uint8_t)(b & 0x07));";
    "}";
    "static inline void m32_set_u4(uint8_t * qs4, size_t i, ptlf_m32_elem_t q) {";
    "    uint8_t nib = (uint8_t)(((q.neg & 1) << 3) | (q.mag & 0x07));";
    "    if (i & 1) qs4[i >> 1] = (uint8_t)((qs4[i >> 1] & 0x0f) | (nib << 4));";
    "    else       qs4[i >> 1] = (uint8_t)((qs4[i >> 1] & 0xf0) | nib);";
    "}";
    "";
    "static inline uint16_t p16_code_r(uint16_t c) { return (uint16_t)(c & PTLF_CODE_MAX16); }";
    "static inline int      p16_code_neg(uint16_t c) { return (c & PTLF_SIGN16) != 0; }";
    "static inline int32_t  p16_q(int32_t e) { return (e + PTLF_BIAS16) / PTLF_RUNGS16 - (PTLF_BIAS16 / PTLF_RUNGS16); }";
    "static inline int32_t  p16_k(int32_t e) { return e - p16_q(e) * PTLF_RUNGS16; }";
    "";
    "static inline int32_t p16_div_rnd(int32_t num, int32_t den) {";
    "    int32_t a = 2 * num + den, b = 2 * den;";
    "    int32_t q = a / b, r = a % b;";
    "    if (r < 0) { q -= 1; }";
    "    return q;";
    "}";
    "";
    "static inline const int32_t * p16_mant_table(void) {";
    "    static const int32_t mant[256] = {";
    "        2048, 2053, 2058, 2063, 2068, 2073, 2077, 2082, 2087, 2092, 2097, 2102, 2107, 2112, 2117, 2122,";
    "        2128, 2133, 2138, 2143, 2148, 2153, 2158, 2163, 2168, 2174, 2179, 2184, 2189, 2194, 2200, 2205,";
    "        2210, 2215, 2221, 2226, 2231, 2237, 2242, 2247, 2253, 2258, 2263, 2269, 2274, 2280, 2285, 2290,";
    "        2296, 2301, 2307, 2312, 2318, 2323, 2329, 2334, 2340, 2346, 2351, 2357, 2362, 2368, 2374, 2379,";
    "        2385, 2391, 2396, 2402, 2408, 2414, 2419, 2425, 2431, 2437, 2442, 2448, 2454, 2460, 2466, 2472,";
    "        2478, 2484, 2489, 2495, 2501, 2507, 2513, 2519, 2525, 2531, 2537, 2543, 2549, 2555, 2562, 2568,";
    "        2574, 2580, 2586, 2592, 2598, 2605, 2611, 2617, 2623, 2630, 2636, 2642, 2648, 2655, 2661, 2667,";
    "        2674, 2680, 2686, 2693, 2699, 2706, 2712, 2719, 2725, 2732, 2738, 2745, 2751, 2758, 2764, 2771,";
    "        2778, 2784, 2791, 2797, 2804, 2811, 2817, 2824, 2831, 2838, 2844, 2851, 2858, 2865, 2872, 2878,";
    "        2885, 2892, 2899, 2906, 2913, 2920, 2927, 2934, 2941, 2948, 2955, 2962, 2969, 2976, 2983, 2990,";
    "        2997, 3004, 3012, 3019, 3026, 3033, 3040, 3048, 3055, 3062, 3070, 3077, 3084, 3092, 3099, 3106,";
    "        3114, 3121, 3129, 3136, 3143, 3151, 3158, 3166, 3174, 3181, 3189, 3196, 3204, 3212, 3219, 3227,";
    "        3235, 3242, 3250, 3258, 3266, 3273, 3281, 3289, 3297, 3305, 3312, 3320, 3328, 3336, 3344, 3352,";
    "        3360, 3368, 3376, 3384, 3392, 3400, 3408, 3417, 3425, 3433, 3441, 3449, 3458, 3466, 3474, 3482,";
    "        3491, 3499, 3507, 3516, 3524, 3532, 3541, 3549, 3558, 3566, 3575, 3583, 3592, 3600, 3609, 3617,";
    "        3626, 3635, 3643, 3652, 3661, 3670, 3678, 3687, 3696, 3705, 3713, 3722, 3731, 3740, 3749, 3758";
    "    };";
    "    return mant;";
    "}";
    "";
    "static inline const int32_t * p16_inv_q_table(void) {";
    "    static const int32_t inv_q[14] = { 2048, 1113, 605, 329, 179, 97, 53, 29, 16, 9, 5, 3, 1, 1 };";
    "    return inv_q;";
    "}";
    "";
    "static inline uint16_t p16_encode_mant(int neg, int32_t q_out, int32_t s) {";
    "    if (s <= 0) return 0;";
    "    while (s >= 7714527) { s = (s >= 60000000) ? (int32_t)(((uint32_t)s >> 12) * 2227U) : (((s >> 6) * 2227) >> 6); ++q_out; }";
    "    while (s <  4194304) { s = ((s >> 5) * 3767) >> 6; --q_out; if (s <= 0) return 0; }";
    "    static const uint8_t k_lut[430] = {";
    "        0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13,";
    "        13, 14, 15, 16, 16, 17, 18, 19, 20, 20, 21, 22, 23, 24, 24, 25,";
    "        26, 27, 27, 28, 29, 30, 30, 31, 32, 33, 33, 34, 35, 36, 37, 37,";
    "        38, 39, 40, 40, 41, 42, 42, 43, 44, 45, 45, 46, 47, 48, 48, 49,";
    "        50, 51, 51, 52, 53, 53, 54, 55, 56, 56, 57, 58, 58, 59, 60, 61,";
    "        61, 62, 63, 63, 64, 65, 66, 66, 67, 68, 68, 69, 70, 70, 71, 72,";
    "        73, 73, 74, 75, 75, 76, 77, 77, 78, 79, 79, 80, 81, 81, 82, 83,";
    "        83, 84, 85, 85, 86, 87, 87, 88, 89, 89, 90, 91, 91, 92, 93, 93,";
    "        94, 95, 95, 96, 97, 97, 98, 99, 99, 100, 101, 101, 102, 103, 103, 104,";
    "        104, 105, 106, 106, 107, 108, 108, 109, 110, 110, 111, 111, 112, 113, 113, 114,";
    "        115, 115, 116, 116, 117, 118, 118, 119, 120, 120, 121, 121, 122, 123, 123, 124,";
    "        124, 125, 126, 126, 127, 127, 128, 129, 129, 130, 130, 131, 132, 132, 133, 133,";
    "        134, 135, 135, 136, 136, 137, 138, 138, 139, 139, 140, 141, 141, 142, 142, 143,";
    "        144, 144, 145, 145, 146, 146, 147, 148, 148, 149, 149, 150, 150, 151, 152, 152,";
    "        153, 153, 154, 154, 155, 156, 156, 157, 157, 158, 158, 159, 160, 160, 161, 161,";
    "        162, 162, 163, 163, 164, 165, 165, 166, 166, 167, 167, 168, 168, 169, 170, 170,";
    "        171, 171, 172, 172, 173, 173, 174, 174, 175, 176, 176, 177, 177, 178, 178, 179,";
    "        179, 180, 180, 181, 181, 182, 182, 183, 184, 184, 185, 185, 186, 186, 187, 187,";
    "        188, 188, 189, 189, 190, 190, 191, 191, 192, 192, 193, 193, 194, 195, 195, 196,";
    "        196, 197, 197, 198, 198, 199, 199, 200, 200, 201, 201, 202, 202, 203, 203, 204,";
    "        204, 205, 205, 206, 206, 207, 207, 208, 208, 209, 209, 210, 210, 211, 211, 212,";
    "        212, 213, 213, 214, 214, 215, 215, 216, 216, 217, 217, 218, 218, 219, 219, 220,";
    "        220, 221, 221, 222, 222, 222, 223, 223, 224, 224, 225, 225, 226, 226, 227, 227,";
    "        228, 228, 229, 229, 230, 230, 231, 231, 232, 232, 233, 233, 233, 234, 234, 235,";
    "        235, 236, 236, 237, 237, 238, 238, 239, 239, 240, 240, 240, 241, 241, 242, 242,";
    "        243, 243, 244, 244, 245, 245, 246, 246, 246, 247, 247, 248, 248, 249, 249, 250,";
    "        250, 251, 251, 251, 252, 252, 253, 253, 254, 254, 255, 255, 255, 255";
    "    };";
    "    int32_t idx = ((s >> 11) - 2048) >> 2;";
    "    if (idx < 0) idx = 0;";
    "    if (idx > 429) idx = 429;";
    "    int32_t k = k_lut[idx];";
    "    int32_t r_raw = q_out * PTLF_RUNGS16 + k + PTLF_BIAS16;";
    "    uint16_t r_out = (uint16_t)(r_raw < 1 ? 1 : (r_raw > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r_raw));";
    "    return neg ? (uint16_t)(PTLF_SIGN16 | r_out) : r_out;";
    "}";
    "";
    "static inline uint16_t p16_neg(uint16_t c) { return p16_code_r(c) == 0 ? 0 : (uint16_t)(c ^ PTLF_SIGN16); }";
    "static inline uint16_t p16_relu(uint16_t c) { return (uint16_t)((uint16_t)(!p16_code_neg(c)) * c); }";
    "";
    "#define PTLF_LOG_ADD_CUTOFF 2848";
    "";
    "static inline const uint16_t * p16_log1p_table(void) {";
    "    static uint16_t tbl[PTLF_LOG_ADD_CUTOFF];";
    "    static int inited = 0;";
    "    if (!inited) {";
    "        const int32_t * mant = p16_mant_table();";
    "        const int32_t * inv_q = p16_inv_q_table();";
    "        const int32_t v1 = mant[0] * 2048;";
    "        for (int32_t diff = 0; diff < PTLF_LOG_ADD_CUTOFF; ++diff) {";
    "            int32_t e2 = -diff;";
    "            int32_t q2 = p16_q(e2), k2 = p16_k(e2);";
    "            int32_t d = -q2;";
    "            int32_t v2 = (d < PTLF_ADD_CUTOFF) ? (mant[k2] * inv_q[d]) : 0;";
    "            uint16_t c = p16_encode_mant(0, 0, v1 + v2);";
    "            int32_t r = (int32_t)p16_code_r(c) - PTLF_BIAS16;";
    "            tbl[diff] = (uint16_t)(r > 0 ? r : 0);";
    "        }";
    "        inited = 1;";
    "    }";
    "    return tbl;";
    "}";
    "";
    "static inline const uint16_t * p16_log1m_table(void) {";
    "    static uint16_t tbl[PTLF_LOG_ADD_CUTOFF];";
    "    static int inited = 0;";
    "    if (!inited) {";
    "        const int32_t * mant = p16_mant_table();";
    "        const int32_t * inv_q = p16_inv_q_table();";
    "        const int32_t v1 = mant[0] * 2048;";
    "        tbl[0] = 0;";
    "        for (int32_t diff = 1; diff < PTLF_LOG_ADD_CUTOFF; ++diff) {";
    "            int32_t e2 = -diff;";
    "            int32_t q2 = p16_q(e2), k2 = p16_k(e2);";
    "            int32_t d = -q2;";
    "            int32_t v2 = (d < PTLF_ADD_CUTOFF) ? (mant[k2] * inv_q[d]) : 0;";
    "            int32_t s = v1 - v2;";
    "            if (s <= 0) {";
    "                tbl[diff] = PTLF_CODE_MAX16;";
    "            } else {";
    "                uint16_t c = p16_encode_mant(0, 0, s);";
    "                int32_t r = PTLF_BIAS16 - (int32_t)p16_code_r(c);";
    "                tbl[diff] = (uint16_t)(r > 0 ? r : 0);";
    "            }";
    "        }";
    "        inited = 1;";
    "    }";
    "    return tbl;";
    "}";
    "";
    "static inline uint16_t p16_combine_ge(int neg1, uint16_t r1, int same_sign, uint16_t r2) {";
    "    uint16_t diff = (uint16_t)(r1 - r2);";
    "    if (!same_sign && diff == 0) return 0;";
    "    if (diff >= PTLF_LOG_ADD_CUTOFF) return neg1 ? (uint16_t)(PTLF_SIGN16 | r1) : r1;";
    "    int32_t r_out;";
    "    if (same_sign) {";
    "        r_out = (int32_t)r1 + (int32_t)p16_log1p_table()[diff];";
    "        if (r_out > PTLF_CODE_MAX16) r_out = PTLF_CODE_MAX16;";
    "    } else {";
    "        r_out = (int32_t)r1 - (int32_t)p16_log1m_table()[diff];";
    "        if (r_out <= 0) return 0;";
    "    }";
    "    return neg1 ? (uint16_t)(PTLF_SIGN16 | (uint16_t)r_out) : (uint16_t)r_out;";
    "}";
    "static inline uint16_t p16_add(uint16_t c1, uint16_t c2) {";
    "    uint16_t r1 = p16_code_r(c1), r2 = p16_code_r(c2);";
    "    if (r1 == 0) return r2 == 0 ? 0 : c2;";
    "    if (r2 == 0) return c1;";
    "    int n1 = p16_code_neg(c1), n2 = p16_code_neg(c2), same = (n1 == n2);";
    "    return (r2 <= r1) ? p16_combine_ge(n1, r1, same, r2) : p16_combine_ge(n2, r2, same, r1);";
    "}";
    "static inline uint16_t p16_sub(uint16_t c1, uint16_t c2) { return p16_add(c1, p16_neg(c2)); }";
    "static inline uint16_t p16_sum_kahan(const uint16_t * v, size_t n) {";
    "    uint16_t sum = 0, c = 0;";
    "    for (size_t i = 0; i < n; ++i) {";
    "        uint16_t y = p16_sub(v[i], c);";
    "        uint16_t t = p16_add(sum, y);";
    "        c = p16_sub(p16_sub(t, sum), y);";
    "        sum = t;";
    "    }";
    "    return sum;";
    "}";
    "static inline uint16_t p16_sum_block256(const uint16_t * v, size_t n) {";
    "    uint16_t r_max = 0;";
    "    for (size_t i = 0; i < n; ++i) {";
    "        uint16_t r = (uint16_t)(v[i] & PTLF_CODE_MAX16);";
    "        if (r > r_max) r_max = r;";
    "    }";
    "    if (r_max == 0) return 0;";
    "    const int32_t * mant = p16_mant_table();";
    "    const int32_t * inv_q = p16_inv_q_table();";
    "    int32_t e_max = (int32_t)r_max - PTLF_BIAS16;";
    "    int32_t q_max = p16_q(e_max);";
    "    int32_t sum = 0;";
    "    for (size_t i = 0; i < n; ++i) {";
    "        uint16_t c = v[i], r = (uint16_t)(c & PTLF_CODE_MAX16);";
    "        if (r == 0) continue;";
    "        int32_t e = (int32_t)r - PTLF_BIAS16, q = p16_q(e), d = q_max - q;";
    "        if (d >= PTLF_ADD_CUTOFF) continue;";
    "        int32_t k = e - q * PTLF_RUNGS16;";
    "        int32_t val = mant[k] * inv_q[d];";
    "        sum += (c & PTLF_SIGN16) ? -val : val;";
    "    }";
    "    if (sum == 0) return 0;";
    "    int neg = sum < 0;";
    "    int32_t s = neg ? -sum : sum;";
    "    if (s < 16384) return p16_sum_kahan(v, n);";
    "    return p16_encode_mant(neg, q_max, s);";
    "}";
    "static inline uint16_t p16_sum_n(const uint16_t * v, size_t n) {";
    "    if (n <= 256) return p16_sum_block256(v, n);";
    "    uint16_t partials[256];";
    "    size_t np = 0;";
    "    for (size_t off = 0; off < n && np < 256; off += 256) {";
    "        size_t len = (n - off) < 256 ? (n - off) : 256;";
    "        partials[np++] = p16_sum_block256(v + off, len);";
    "    }";
    "    return p16_sum_block256(partials, np);";
    "}";
    "static inline uint16_t p16_sum32(const uint16_t * v) { return p16_sum_n(v, 32); }";
    "static inline uint16_t p16_mul(uint16_t c1, uint16_t c2) {";
    "    uint16_t r1 = p16_code_r(c1), r2 = p16_code_r(c2);";
    "    if (r1 == 0 || r2 == 0) return 0;";
    "    int neg = p16_code_neg(c1) ^ p16_code_neg(c2);";
    "    int32_t r_raw = (int32_t)r1 + (int32_t)r2 - PTLF_BIAS16;";
    "    uint16_t r = (uint16_t)(r_raw < 1 ? 1 : (r_raw > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r_raw));";
    "    return neg ? (uint16_t)(PTLF_SIGN16 | r) : r;";
    "}";
    "static inline uint16_t p16_div(uint16_t c1, uint16_t c2) {";
    "    uint16_t r1 = p16_code_r(c1), r2 = p16_code_r(c2);";
    "    if (r1 == 0 || r2 == 0) return 0;";
    "    int neg = p16_code_neg(c1) ^ p16_code_neg(c2);";
    "    int32_t r_raw = (int32_t)r1 - (int32_t)r2 + PTLF_BIAS16;";
    "    uint16_t r = (uint16_t)(r_raw < 1 ? 1 : (r_raw > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r_raw));";
    "    return neg ? (uint16_t)(PTLF_SIGN16 | r) : r;";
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
    "    if (qt < -13) return PTLF_ONE16;";
    "    const int32_t * mant = p16_mant_table();";
    "    int32_t mval = mant[kt];";
    "    if (qt >= 0) { for (int32_t i = 0; i < qt; ++i) mval = (mval * 3767) >> 11; }";
    "    else         { mval = (mval * p16_inv_q_table()[-qt]) >> 11; }";
    "    int32_t de = (mval + 4) >> 3;";
    "    int32_t rp = neg ? (PTLF_BIAS16 - de) : (PTLF_BIAS16 + de);";
    "    return (uint16_t)(rp < 1 ? 1 : (rp > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : rp));";
    "}";
    "static inline uint16_t p16_sigmoid(uint16_t c) { return p16_div(PTLF_ONE16, p16_add(PTLF_ONE16, p16_exp(p16_neg(c)))); }";
    "static inline uint16_t p16_silu(uint16_t c) { return p16_mul(c, p16_sigmoid(c)); }";
    "static inline uint16_t p16_of_pos_int(int32_t n) {";
    "    if (n <= 0) return 0;";
    "    if (n == 1) return PTLF_ONE16;";
    "    int32_t q = 0;";
    "    while (n >= 16384) { n = (n >> 4) * 2227 >> 8; ++q; }";
    "    int32_t s = n << 11;";
    "    while (s >= 3767) { s = ((s >> 4) * 2227) >> 8; ++q; }";
    "    return p16_encode_mant(0, q, s << 11);";
    "}";
    "/* Exact PTLF16 natural log: ln(T^((r - BIAS16)/256)) = (r - BIAS16) / (256 / ln(T)) (ptlf_deltanet.v: r_ln_ptlf_scale) */";
    "/* 256 / ln(T) = 420.1006 -> PTLF16 code 18922 */";
    "static inline uint16_t p16_ln(uint16_t c) {";
    "    uint16_t r = p16_code_r(c);";
    "    if (r == 0) return (uint16_t)(PTLF_SIGN16 | PTLF_CODE_MAX16);";
    "    int32_t d = (int32_t)r - PTLF_BIAS16;";
    "    if (d == 0) return 0;";
    "    uint16_t abs_d = p16_of_pos_int(d < 0 ? -d : d);";
    "    uint16_t res = p16_div(abs_d, 18922);";
    "    return (d < 0) ? p16_neg(res) : res;";
    "}";
    "/* Overflow-free pure-PTLF16 softplus (ptlf_deltanet.v: r_softplus_stable) */";
    "static inline uint16_t p16_softplus(uint16_t x) {";
    "    if (p16_code_r(x) == 0) return p16_ln(p16_of_pos_int(2));";
    "    if (!p16_code_neg(x)) {";
    "        return p16_add(x, p16_ln(p16_add(PTLF_ONE16, p16_exp(p16_neg(x)))));";
    "    }";
    "    return p16_ln(p16_add(PTLF_ONE16, p16_exp(x)));";
    "}";
    "";
    "static inline int32_t had_trib_exp_c(int k) { static const int32_t t[6] = {0,1,1,2,2,3}; return t[k < 5 ? k : 5]; }";
    "static inline uint16_t had_trib_corr_c(int k) { static const uint16_t t[6] = {16384,16605,16314,16534,16243,16464}; return t[k < 5 ? k : 5]; }";
    "static inline void p16_fwht(int k, uint16_t * v) {";
    "    if (k == 0) return;";
    "    size_t half = (size_t)1 << (k - 1);";
    "    p16_fwht(k - 1, v); p16_fwht(k - 1, v + half);";
    "    for (size_t i = 0; i < half; ++i) {";
    "        uint16_t a = v[i], b = v[i + half];";
    "        v[i] = p16_add(a, b); v[i + half] = p16_sub(a, b);";
    "    }";
    "}";
    "/* Balanced bent +/-1 sign diagonal D (ptlf_hadamard.v: had32_sign_mask):";
    "   16 ones and 16 zeros, max |WH[i]| = 8, eliminates DC bin spike while";
    "   preserving dot products (D^T D = I) and linearity (H*D). */";
    "#define PTLF_HAD32_SIGN_MASK 0x87777888U";
    "static inline void p16_pad_rot32(uint16_t * rot32, const uint16_t * src, size_t len) {";
    "    if (len == 32) {";
    "        for (size_t i = 0; i < 32; ++i) {";
    "            rot32[i] = ((PTLF_HAD32_SIGN_MASK >> i) & 1U) ? p16_neg(src[i]) : src[i];";
    "        }";
    "        p16_fwht(5, rot32);";
    "        for (size_t i = 0; i < 32; ++i) rot32[i] = p16_shift_rung(-3, rot32[i]);";
    "        return;";
    "    }";
    "    if (len == 0) { memset(rot32, 0, 32 * sizeof(uint16_t)); return; }";
    "    size_t period = 2 * len;";
    "    for (size_t i = 0; i < 32; ++i) {";
    "        size_t m = i % period;";
    "        size_t si = (m < len) ? m : (period - 1 - m);";
    "        rot32[i] = ((PTLF_HAD32_SIGN_MASK >> i) & 1U) ? p16_neg(src[si]) : src[si];";
    "    }";
    "    p16_fwht(5, rot32);";
    "    uint16_t scale = p16_sqrt(p16_div(p16_of_pos_int((int32_t)len), p16_of_pos_int(32)));";
    "    for (size_t i = 0; i < 32; ++i) rot32[i] = p16_mul(p16_shift_rung(-3, rot32[i]), scale);";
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
    "    uint16_t r = p16_code_r(c); if (s_B == 0 || r == 0) return m32_make_elem(0, 0);";
    "    int32_t delta = (s_B <= r) ? 0 : (int32_t)(s_B - r);";
    "    int32_t stride = 16 * (1 << (7 - B)), lvls = (1 << B) - 1;";
    "    int32_t idx = p16_div_rnd(delta, stride);";
    "    if (idx >= lvls) return m32_make_elem(0, 0);";
    "    return m32_make_elem((uint8_t)p16_code_neg(c), (uint8_t)(lvls - idx));";
    "}";
    "static inline uint16_t m32_dequant_elem(int B, uint16_t s_B, ptlf_m32_elem_t q) {";
    "    if (s_B == 0 || q.mag == 0) return 0;";
    "    int32_t stride = 16 * (1 << (7 - B)), lvls = (1 << B) - 1;";
    "    int32_t j = (q.mag > lvls) ? lvls : q.mag;";
    "    int32_t r2 = (int32_t)s_B - (lvls - j) * stride;";
    "    uint16_t rc = (uint16_t)(r2 < 1 ? 1 : (r2 > PTLF_CODE_MAX16 ? PTLF_CODE_MAX16 : r2));";
    "    return q.neg ? (uint16_t)(PTLF_SIGN16 | rc) : rc;";
    "}";
    "static inline uint16_t m32_mixed_rel_prod(int Bw, int Ba, ptlf_m32_elem_t qw, ptlf_m32_elem_t qa) {";
    "    int32_t nz = (qw.mag > 0) * (qa.mag > 0);";
    "    int32_t dw = ((1 << Bw) - 1 - qw.mag) * (16 * (1 << (7 - Bw)));";
    "    int32_t da = ((1 << Ba) - 1 - qa.mag) * (16 * (1 << (7 - Ba)));";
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
    "            for (size_t i = 0; i < len; ++i) s = p16_add(s, m32_mixed_rel_prod(Bw, Ba, m32_unpack_u8(wb->qs[off+i]), m32_unpack_u8(ab->qs[off+i])));";
    "            rel = p16_add(rel, p16_mul(had_trib_corr_c(k), s));";
    "            off += len;";
    "        }";
    "    }";
    "    uint16_t prim = p16_mul(p16_mul(wb->scale, ab->scale), rel);";
    "    uint16_t wr[32], ar[32];";
    "    for (size_t i = 0; i < n; ++i) { wr[i] = m32_dequant_elem(Bw, wb->scale, m32_unpack_u8(wb->qs[i])); ar[i] = m32_dequant_elem(Ba, ab->scale, m32_unpack_u8(ab->qs[i])); }";
    "    uint16_t corr = p16_add(p16_parseval_block_dot(wr, ac, n), p16_add(p16_parseval_block_dot(wc, ar, n), p16_parseval_block_dot(wc, ac, n)));";
    "    return p16_add(prim, corr);";
    "}";
    "static inline uint16_t m32_mixed_block4_dot_corr(int Bw, int Ba, const ptlf_m32_block4_t * wb, const ptlf_m32_block_t * ab, const uint16_t * wc, const uint16_t * ac) {";
    "    size_t n = wb->len, off = 0; uint16_t rel = 0;";
    "    for (int k = 5; k >= 0; --k) {";
    "        if ((n >> k) & 1) {";
    "            size_t len = (size_t)1 << k; uint16_t s = 0;";
    "            for (size_t i = 0; i < len; ++i) s = p16_add(s, m32_mixed_rel_prod(Bw, Ba, m32_get_u4(wb->qs, off+i), m32_unpack_u8(ab->qs[off+i])));";
    "            rel = p16_add(rel, p16_mul(had_trib_corr_c(k), s));";
    "            off += len;";
    "        }";
    "    }";
    "    uint16_t prim = p16_mul(p16_mul(wb->scale, ab->scale), rel);";
    "    uint16_t wr[32], ar[32];";
    "    for (size_t i = 0; i < n; ++i) { wr[i] = m32_dequant_elem(Bw, wb->scale, m32_get_u4(wb->qs, i)); ar[i] = m32_dequant_elem(Ba, ab->scale, m32_unpack_u8(ab->qs[i])); }";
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
    "        ptlf_m32_elem_t q = m32_quant_elem(7, out->blk.scale, rot[i]);";
    "        out->blk.qs[i] = m32_pack_u8(q);";
    "        rhat[i] = m32_dequant_elem(7, out->blk.scale, q);";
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
    "    for (size_t i = 0; i < x->blk.len; ++i) dst[i] = p16_add(m32_dequant_elem(7, x->blk.scale, m32_unpack_u8(x->blk.qs[i])), x->corr_rot[i]);";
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
