(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_extract.v -- Extract unified pure-log PTLF functions to OCaml.   *)
(*                                                                       *)
(* Single interpretation: pure-log T^((r - 16384)/256).                  *)
(* Single pipeline: Rocq Extraction -> OCaml -> ocaml_to_c.ml -> C99.    *)
(* ===================================================================== *)

From Stdlib Require Import ZArith List Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZInt.
From PTLF Require Import ptlf_amx_epilogue ptlf16 ptlf_ops ptlf_mformats ptlf_kernels ptlf_loader ptlf_pure_log ptlf_simd_isa ptlf_lmhead_tg.

Extraction Language OCaml.

(* Keep SIMD ISA instructions intact in extracted OCaml for direct SIMD lowering *)
Extraction NoInline
  v16_set1 v16_and v16_or v16_xor v16_andnot
  v16_adds_u16 v16_subs_u16 v16_min_u16 v16_max_u16
  v16_add v16_sub v16_mullo v16_mulhi_u16 v16_mulhrs_s16 v16_abs_s16 v16_sign_s16
  v16_slli v16_srli v16_cmpeq v16_cmpgt_s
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
  trib_seq_vals
  trib_sub_q2_vals
  p16_log1p_part
  p16_log1m_part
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
  m32_lin_level_i8
  m_lin_levels
  m_quant_lin_mag
  m_quant_lin_rec
  m_quant_lin_mag_rec
  m_dot_norm_shift
  m_dot_had5_scale
  m_lin_i8_from_m8
  m_lin_i8_fast
  m_rel_scale_q12
  m_mulhrs_s16
  m_q8_chunk_len
  m_q8_dot_shift
  m_q8_chunk_shift
  m_q8_had_r_off
  m10_enc_lane
  m10_dec_lane
  m10_pack3_u32
  m10_unpack0
  m10_unpack1
  m10_unpack2
  m_attn_v_r_bias
  m_corr_r_off
  m_u4_to_lin_i8_vals
  m_u4_to_lin_i8
  m_msb32
  m_q8_bexp_rungs
  m_q8_encode_norm_r
  m_q8_encode_hsum
  (* Repacked loader layout primitives *)
  M10_BPW
  M10_WORDS_PER_BLK
  repack_blk_idx
  select_corr_k
  (* Static SIMD instruction-cost model *)
  simd_total_insns
  cost_ggml_q8_0_block
  cost_ptlf_dyn_renorm_block
  cost_ptlf_m_q8_i8_block
  cost_ptlf_m_q8_i16_block
  cost_layer_chain_insns
  (* Two-stage TG LM head (m2 GEMV + n=8 m12 GEMM) & Radix KV rollback *)
  ptlf_tg_enable_m2_stage
  ptlf_tg_batch_size
  ptlf_lmhead_draft_bpw
  ptlf_lmhead_verify_bpw
  tg_lmhead_select_bpw
  tg_lmhead_should_verify
  tg_lmhead_next_count
  tg_lmhead_rollback_pos
  tg_radix_clamp_len
  tg_effective_pos
  tg_update_pos_delta
  p16_gt_signed_z
  cost_lmhead_8tok_direct_m10_bytes
  cost_lmhead_8tok_staged_m2_m10_bytes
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
  isa_rot32_quant_mag_v32
  isa_m_quant_lin_mag_v32
  isa_m_quant_signed_v32
  isa_m_rel_scale_v32
  isa_rot_fx_v32
  isa_m8_to_i8_v16
  isa_m_comb_scale_v16
  isa_m_q8_mac_lane_v32
  isa_m10_u0_v32
  isa_m10_u1_v32
  isa_m10_u2_v32
  isa_acc_norm1_sum_v32
  isa_acc_norm1_q_v32.
