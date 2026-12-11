(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* abi_header.ml -- Emit declaration-only extern "C" ABI headers.        *)
(*                                                                       *)
(* Zero C function bodies: all implementations live as direct machine    *)
(* code in the emitted ELF64 .o object file.                             *)
(* ===================================================================== *)

open Mir

let c_ty_str = function
  | TVoid -> "void"
  | TI32 -> "int32_t"
  | TI64 -> "int64_t"
  | TPtr -> "const int32_t *"
  | TV16 -> "ptlf_isa_v16_t"
  | TV32 -> "ptlf_isa_v32_t"
  | TB256 -> "ptlf_isa_b8_t"
  | TStruct "pair2" -> "ptlf_ext_pair2_t"
  | TStruct "pair3" -> "ptlf_ext_pair3_t"
  | TStruct "pair4" -> "ptlf_ext_pair4_t"
  | TStruct r -> "ptlf_ext_" ^ r ^ "_t"

let emit_extracted_abi_header (prog : Mir.program) (out_path : string) : unit =
  let oc = open_out out_path in
  output_string oc
"/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. */
/* =====================================================================
 * ptlf_extracted.h -- Declaration-only ABI header for direct-MC PTLF.
 *
 * AUTO-GENERATED via: Rocq Extraction -> ptlf_mc -> raw ELF64 .o.
 * ZERO C function bodies: all symbols are linked directly from
 * ggml/src/ptlf/obj/ptlf_extracted_<target>.o.
 * ===================================================================== */
#ifndef PTLF_EXTRACTED_H
#define PTLF_EXTRACTED_H

#include <stdint.h>

#ifndef PTLF_FINLINE
#if defined(__GNUC__) || defined(__clang__)
#define PTLF_FINLINE static inline __attribute__((always_inline, unused))
#elif defined(_MSC_VER)
#define PTLF_FINLINE static __forceinline
#else
#define PTLF_FINLINE static inline
#endif
#endif

#ifdef __cplusplus
extern \"C\" {
#endif

";
  (* Struct typedefs (scalar only; ISA block structs live in ptlf_extracted_simd.h) *)
  let is_isa_sd = function
    | "b32_i16_t" | "b32_i32_t" | "b32_pair_t" | "b8_pair_t" -> true | _ -> false
  in
  List.iter (fun sd ->
    if not (is_isa_sd sd.sd_name) then begin
      let fields = String.concat " " (List.map (fun (fn, ft) ->
        Printf.sprintf "%s %s;" (c_ty_str ft) fn
      ) sd.sd_fields) in
      Printf.fprintf oc "typedef struct { %s } %s;\n" fields (c_ty_str (TStruct sd.sd_name))
    end
  ) prog.p_structs;
  output_string oc "\n";

  (* Runtime helper declarations *)
  output_string oc
"extern int32_t ptlf_ext_abs(int32_t a);
extern int32_t ptlf_ext_min(int32_t a, int32_t b);
extern int32_t ptlf_ext_max(int32_t a, int32_t b);
extern int32_t ptlf_ext_z_to_nat(int32_t z);
extern int32_t ptlf_ext_zdiv(int32_t a, int32_t b);
extern int32_t ptlf_ext_zmod(int32_t a, int32_t b);
extern int32_t ptlf_ext_zpow(int32_t b, int32_t e);
extern int32_t ptlf_ext_asr(int32_t a, int32_t n);
extern int32_t ptlf_ext_lsl(int32_t a, int32_t n);
extern int32_t ptlf_ext_testbit(int32_t a, int32_t n);
extern int32_t ptlf_ext_nth(int32_t idx, const int32_t * tbl, int32_t len, int32_t def);
extern int32_t ptlf_ext_u32_add(int32_t a, int32_t b);
extern int32_t ptlf_ext_u32_sub(int32_t a, int32_t b);
extern int32_t ptlf_ext_u32_mul(int32_t a, int32_t b);
extern int32_t ptlf_ext_u32_shr(int32_t a, int32_t n);
extern int32_t ptlf_ext_u32_div(int32_t a, int32_t b);
extern int32_t ptlf_ext_u32_mod(int32_t a, int32_t b);

";

  (* .rodata table extern declarations *)
  List.iter (fun rt ->
    Printf.fprintf oc "extern const int32_t %s[%d];\n" rt.rt_name (List.length rt.rt_vals)
  ) prog.p_tables;
  output_string oc "\n";

  (* Scalar function extern declarations (skip SIMD v16/v32/block kernels) *)
  let is_simd_ty = function
    | TV16 | TV32 | TB256 -> true
    | TStruct ("b32_i16_t" | "b32_i32_t" | "b32_pair_t" | "b8_pair_t") -> true
    | _ -> false
  in
  List.iter (fun fn ->
    if is_simd_ty fn.fn_ret || List.exists (fun (_, t) -> is_simd_ty t) fn.fn_params then ()
    else begin
      let params =
        if fn.fn_params = [] then "void"
        else String.concat ", " (List.map (fun (pn, pt) ->
          Printf.sprintf "%s %s" (c_ty_str pt) pn
        ) fn.fn_params)
      in
      Printf.fprintf oc "extern %s %s(%s);\n" (c_ty_str fn.fn_ret) fn.fn_name params
    end
  ) prog.p_funcs;

  output_string oc "\n#ifdef __cplusplus\n}\n#endif\n\n#endif /* PTLF_EXTRACTED_H */\n";
  close_out oc

let emit_lemmas_abi_header (out_path : string) : unit =
  let oc = open_out out_path in
  output_string oc
"/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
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
#include \"ptlf_extracted.h\"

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
extern \"C\" {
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
";
  close_out oc
