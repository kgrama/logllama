(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_extract.v -- Extract unified pure-log PTLF functions to OCaml.   *)
(*                                                                       *)
(* Single interpretation: pure-log T^((r - 16384)/256).                  *)
(* Single pipeline: Rocq Extraction -> OCaml -> ocaml_to_c.ml -> C99.    *)
(* ===================================================================== *)

From Stdlib Require Import ZArith List Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZInt.
From PTLF Require Import ptlf_amx_epilogue ptlf16 ptlf_ops ptlf_mformats ptlf_kernels ptlf_pure_log ptlf_simd_isa.

Extraction Language OCaml.

(* Keep SIMD ISA instructions intact in extracted OCaml for direct SIMD lowering *)
Extraction NoInline
  v16_set1 v16_and v16_or v16_xor v16_andnot
  v16_adds_u16 v16_subs_u16 v16_min_u16 v16_max_u16
  v16_add v16_sub v16_mullo v16_slli v16_srli v16_cmpeq v16_cmpgt_s
  v32_set1 v32_add v32_sub v32_mullo v32_srai v32_slli
  v32_and v32_or v32_min v32_max v32_abs v32_cmpeq v32_cmpgt v32_select.

Extract Inlined Constant Z.shiftr => "(asr)".
Extract Inlined Constant Z.shiftl => "(lsl)".
Extract Inlined Constant Z.land   => "(land)".
Extract Inlined Constant Z.lor    => "(lor)".
Extract Inlined Constant Z.lxor   => "(lxor)".
Extract Inlined Constant Z.abs    => "abs".
Extract Inlined Constant Z.max    => "max".
Extract Inlined Constant Z.min    => "min".
Extract Inlined Constant Z.eqb    => "(=)".
Extract Inlined Constant Z.ltb    => "(<)".
Extract Inlined Constant Z.leb    => "(<=)".
Extract Inlined Constant Z.gtb    => "(>)".
Extract Inlined Constant Z.geb    => "(>=)".
Extract Inlined Constant Z.add    => "(+)".
Extract Inlined Constant Z.sub    => "(-)".
Extract Inlined Constant Z.mul    => "( * )".
Extract Inlined Constant Z.opp    => "(~-)".
Extract Inlined Constant Z.b2z    => "(fun b -> if b then 1 else 0)".
Extract Inlined Constant Z.to_nat => "(fun z -> if z <= 0 then 0 else z)".
Extract Inlined Constant Bool.eqb => "(=)".
Extract Inlined Constant xorb     => "(<>)".
Extract Constant Z.div => "fun a b -> if b = 0 then 0 else let q = a / b in if (a < 0) <> (b < 0) && a mod b <> 0 then q - 1 else q".
Extract Constant Z.modulo => "fun a b -> if b = 0 then 0 else let r = a mod b in if r <> 0 && (r < 0) <> (b < 0) then r + b else r".
Extract Inlined Constant Z.testbit => "(fun a n -> ((a asr n) land 1) <> 0)".
Extract Constant Z.pow => "fun b e -> if e < 0 then 0 else let rec go acc x n = if n = 0 then acc else go (if n land 1 <> 0 then acc * x else acc) (x * x) (n lsr 1) in go 1 b e".
Extract Constant List.nth => "fun n l d -> if n < 0 then d else match Stdlib.List.nth_opt l n with Some v -> v | None -> d".

Extraction "ptlf_extracted.ml"
  (* Unified pure-log PTLF16 tables and primitives *)
  p16_mant_vals
  p16_inv_q_vals
  p16_k_lut_vals
  code_r
  code_neg
  p16_q
  p16_k
  div_rnd
  p16_neg
  p16_relu
  p16_le_signed
  p16_max_signed
  p16_shift_rung
  p16_encode_mant_z
  p16_combine_ge_z
  p16_add_z
  p16_sub_z
  p16_mul_z
  p16_div_z
  p16_sqrt
  p16_rsqrt
  p16_exp_z
  p16_sig_z
  p16_silu_z
  p16_swiglu_z
  p16_of_pos_int_z
  p16_ln_z
  p16_softplus_z
  p16_inv_sqrt_dim_z
  (* Exact log-domain M-format & Hadamard pure-log primitives *)
  m32_levels
  m32_stride
  m32_t2_pow
  m32_quant_elem
  m32_dequant_elem
  m32_mixed_rel_prod
  had_trib_exp
  had_trib_corr_z
  ptlf_select_bpw_z
  (* Proved gather-free epilogue & accumulator primitives *)
  p16_mul_r_z
  mant_poly3
  scale_down_binexp
  inv_q_binexp
  acc_norm1
  acc_merge_vec_step
  transpose4x4_hsum
  rot32_quant_rec
  rot32_quant_mag
  hmodes_corr_k
  (* Proved portable SIMD ISA lane kernels (lowered to AVX-512 / AVX2 / NEON / scalar) *)
  isa_p16_neg_v16
  isa_p16_relu_v16
  isa_p16_mul_v16
  isa_p16_div_v16
  isa_m32_mixed_rel_prod_v16
  isa_mant_poly3_v32
  isa_scale_down_binexp_v32
  isa_rot32_quant_mag_v32.
