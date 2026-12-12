(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_extract.v -- Extract unified pure-log PTLF functions to OCaml.   *)
(*                                                                       *)
(* Single interpretation: pure-log T^((r - 16384)/256).                  *)
(* Single pipeline: Rocq Extraction -> OCaml -> ocaml_to_c.ml -> C99.    *)
(* ===================================================================== *)

From Stdlib Require Import ZArith List Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZInt.
From PTLF Require Import ptlf_amx_epilogue ptlf16 ptlf_ops ptlf_mformats ptlf_kernels ptlf_loader ptlf_log_lut ptlf_pure_log ptlf_simd_isa ptlf_isa_amx ptlf_isa_neon_adv ptlf_lmhead_tg ptlf_train ptlf_radix_kv_altup ptlf_isa_m2_bitnet ptlf_swar_guard ptlf_infer_cost ptlf_train_cost ptlf_stateless_train ptlf_oracle ptlf_forward_verified.

Extraction Language OCaml.

(* Keep u32 modular ops and SIMD ISA instructions intact in extracted OCaml *)
Extraction NoInline
  u32_mask u32_add u32_sub u32_mul u32_shr u32_div u32_mod
  v16_set1 v16_and v16_or v16_xor v16_andnot
  v16_adds_u16 v16_subs_u16 v16_min_u16 v16_max_u16
  v16_add v16_sub v16_mullo v16_mulhi_u16 v16_mulhrs_s16 v16_abs_s16 v16_sign_s16
  v16_slli v16_srli v16_cmpeq v16_cmpgt_s v16_lut_log1p v16_lut_log1m
  v32_set1 v32_add v32_uadd v32_sub v32_mullo v32_srai v32_srli v32_slli
  v32_and v32_or v32_xor v32_min v32_max v32_abs v32_cmpeq v32_cmpgt v32_select
  b8_set1 b8_add b8_uadd b8_sub b8_mullo b8_and b8_or b8_xor b8_min b8_max b8_abs
  b8_srai b8_srli b8_slli b8_sra_var b8_cmpgt b8_select
  b8_lut_trib b8_lut_mant b8_bfly4 b8_bfly2 b8_bfly1
  b8_m9_tail b8_set7_from0 b8_set7_from1 b8_set7_from2 b8_set7_from3
  b8_hsum b8_hmax
  b16_pack_s32 b8_lo_s16 b8_hi_s16 b16_m9_to_i8
  b32_pack_s16 b32_pack2_m3
  b8_mac_i8 b8_mac2x2_i8 b8_mac4x2_dot32 b8_mac_m9 b8_dot_i16_i8 b8_dot_i16
  b8_swar2_mac_m7 b8_swar2_mac_m9 b8_swar2_mac2_m2 b8_swar2_mac2_m3 b8_swar2_mac2_m5
  b32_u8_bias128 b32_sad_u8 b8_dpbusd b8_dpbusd_pair b8_dpwssd b32_set1_i8
  b32_zip_lo_i8 b32_zip_hi_i8 b8_smmla2 b8_zip64_2x2 b8_combine_lo4 b8_sdot_i8
  b32_oracle_dot_i8.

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
  p16_mant_q14_vals
  p16_exp_scale_q10_vals
  p16_inv_q_vals
  p16_k_lut_vals
  trib_seq_vals
  trib_sub_q2_vals
  p16_log1p_lut_vals
  p16_log1m_lut_vals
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
  clamp_odd_bpw
  ptlf_select_bpw_z
  m32_lin_level_i8
  m_lin_levels
  m_quant_lin_mag
  m_quant_lin_rec
  m_quant_lin_mag_rec
  m_rot_fx_exact
  m_mul_32_div_49
  m_quant_lin_exact
  m_recon_lin_exact
  m_dot_norm_shift
  m_dot_had5_scale
  m_lin_i8_from_m9
  m_lin_i8_fast
  m_rel_scale_q12
  m_rel_scale_q12_exact
  m_mulhrs_s16
  m_q8_chunk_len
  m_q8_dot_shift
  m_q8_chunk_shift
  m_q8_had_r_off
  m_poly_width
  m_poly_radix
  m_poly_arity
  m_poly_words_per_blk
  m_poly_enc_coeff
  m_poly_dec_coeff
  m_poly_horner_step
  m_poly_pack3
  m_poly_pack4
  m_poly_pack5
  m_poly_pack8
  m_poly_peel_q
  m_poly_peel_c
  m_poly_coeff_at
  m_mdiv_d2
  m_mdiv_d3
  m_mdiv_d4
  m_mdiv_d6
  m_mdiv_d8
  m_mrem_s
  m_attn_v_r_bias
  m_corr_r_off
  m_msb32
  m_q8_bexp_rungs
  m_q8_encode_norm_r
  m_q8_encode_hsum
  (* Repacked loader layout & policy primitives *)
  M9_BPW
  M9_WORDS_PER_BLK
  repack_blk_idx
  select_corr_k
  loader_use_geglu
  loader_use_reglu
  loader_use_v_norm
  loader_moe_pre_attn_router
  loader_moe_norm_weights
  loader_attn_scale_is_one
  loader_embd_scale_enabled
  loader_inv_logit_scale
  loader_use_swiglu_clamped
  loader_kv_src_layer
  loader_can_left_rot
  loader_router_gamma_sel
  loader_classify_role
  loader_pack_mode
  loader_swar2_guard
  loader_corr_pre_sh
  loader_nb
  loader_n_rows4
  loader_n_panels16
  loader_row_r_bias
  loader_opt_bpw
  loader_opt_kfrac_q8
  loader_opt_diffusion_blk
  loader_opt_oracle_refresh
  (* Verified forward-pass admission guards & accuracy/cost primitives *)
  ptlf_fwd_bpw_verified
  ptlf_fwd_verify_model
  ptlf_fwd_verify_layer
  ptlf_fwd_levels
  ptlf_fwd_dot_r_bias
  ptlf_fwd_embed_need_hmodes
  ptlf_fwd_embed_scale_elem
  ptlf_fwd_rms_scale_from_sq
  ptlf_fwd_gemm_sh_tot
  ptlf_fwd_gemm_tile_rows
  ptlf_fwd_glu_act
  ptlf_fwd_attn_ctx_start
  ptlf_fwd_layer_n_rot
  ptlf_fwd_gqa_kv_head
  ptlf_fwd_p16_key
  ptlf_fwd_softmax_shift
  ptlf_fwd_softmax_prob
  ptlf_fwd_diffusion_n_draft
  (* Pure-PTLF16 training & polynomial-m7 optimizer state primitives *)
  P16_PI
  P16_TWOPI
  P16_INV_2PI
  P16_HALF
  P16_INV_6
  P16_INV_24
  P16_INV_120
  P16_ADAM_B1
  P16_ADAM_B2
  P16_ADAM_EPS
  p16_sq_prim_z
  m7_opt_quant_signed
  m7_opt_dequant_signed
  (* Static SIMD instruction-cost model *)
  simd_total_insns
  cost_ggml_q8_0_block
  cost_ptlf_dyn_renorm_block
  cost_ptlf_m_q8_i8_block
  cost_ptlf_m_q8_i16_block
  cost_layer_chain_insns
  (* Two-stage TG LM head (m3 GEMV + n=8 m9 GEMM) & Radix KV rollback *)
  ptlf_tg_enable_m3_stage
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
  cost_lmhead_8tok_direct_m9_bytes
  cost_lmhead_8tok_staged_m3_m9_bytes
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
  isa_p16_code_r_v16
  isa_p16_mul_v16
  isa_p16_div_v16
  isa_p16_add_v16
  isa_p16_sub_v16
  isa_ptlf_rung_step_v16
  isa_p16_sig_from_exp_v16
  isa_p16_exp_v32
  isa_m32_mixed_rel_prod_v16
  isa_mant_poly3_v32
  isa_scale_down_binexp_v32
  isa_rot32_quant_mag_v32
  isa_m_quant_lin_mag_v32
  isa_m_quant_signed_v32
  isa_m_rel_scale_v32
  isa_rot_fx_v32
  isa_m9_to_i8_v16
  isa_m_comb_scale_v16
  isa_m_q8_mac_lane_v32
  isa_mdiv1023_d2_v32
  isa_mdiv1023_d3_v32
  isa_mrem1023_s_v32
  isa_mdiv255_d2_v32
  isa_mdiv255_d3_v32
  isa_mdiv255_d4_v32
  isa_mrem255_s_v32
  isa_mdiv63_d2_v32
  isa_mdiv63_d3_v32
  isa_mdiv63_d4_v32
  isa_mdiv63_d6_v32
  isa_mrem63_s_v32
  isa_mdiv15_d2_v32
  isa_mdiv15_d3_v32
  isa_mdiv15_d4_v32
  isa_mdiv15_d6_v32
  isa_mdiv15_d8_v32
  isa_mrem15_s_v32
  isa_acc_norm1_sum_v32
  isa_acc_norm1_q_v32
  (* Proved 32-element block-SIMD ISA kernels *)
  isa_b8_mdiv1023_d2
  isa_b8_mdiv1023_d3
  isa_b8_mrem1023_s
  isa_b8_mdiv255_d2
  isa_b8_mdiv255_d3
  isa_b8_mdiv255_d4
  isa_b8_mrem255_s
  isa_b8_mdiv63_d2
  isa_b8_mdiv63_d3
  isa_b8_mdiv63_d4
  isa_b8_mdiv63_d6
  isa_b8_mrem63_s
  isa_b8_mdiv15_d2
  isa_b8_mdiv15_d3
  isa_b8_mdiv15_d4
  isa_b8_mdiv15_d6
  isa_b8_mdiv15_d8
  isa_b8_mrem15_s
  isa_unpack_m9_i32_b32
  isa_unpack_m9_b32
  isa_unpack_m7_b32
  isa_unpack_m5_b32
  isa_unpack2_m3_b32
  isa_unpack_m3_b32
  isa_fwht32_b32
  isa_rot_fx_exact_b8
  isa_horner_step_b8
  isa_quant_exact_finish_b8
  isa_quant_exact_b3_b8
  isa_quant_exact_b5_b8
  isa_quant_exact_b7_b8
  isa_quant_exact_b9_b8
  isa_quant_signed_b8
  isa_quant32_signed_b32
  isa_pack_i32_to_i16_b32
  isa_m9_to_i8_b32
  isa_m9_add_scaled_b32
  isa_scale_i16_b32
  isa_add_i32_b32
  isa_sub_i32_b32
  isa_max_abs_b32
  isa_wsum_v_m9_mac_b32
  isa_wsum_v_i16_mac_b32
  isa_sra_add_b32
  isa_mac_i8_b8
  isa_mac_m9_b8
  isa_chunk_acc_b8
  isa_hsum8_shr3_b8
  isa_dot32_i16_i8_b32
  isa_dot32_i16_b32
  isa_mac2x2_i8_b8
  isa_mac4x2_dot32_b8
  (* Proved AMX / VNNI / ARMv8.6 NEON i8mm & dotprod ISA kernels *)
  amx_vnni_off
  amx_wsum128_from_sad
  isa_neon_trib_bidx_v16
  isa_amx_u8_bias_b32
  isa_amx_wsum128_b32
  isa_amx_epilogue_b8
  isa_amx_epilogue_v32
  isa_vnni_mac_i8_b8
  isa_vnni_mac2x2_i8_b8
  isa_vnni_dot_i16_b8
  isa_neon_i8mm_mac4x2_b8
  isa_neon_sdot_mac_i8_b8
  isa_neon_sdot_mac2x2_i8_b8
  (* Proved AltUp session checkpoint specification *)
  altup_ckpt_clamp_streams
  altup_ckpt_should_emit
  altup_ckpt_proj_elem
  altup_ckpt_norm_val
  altup_ckpt_predict_coef_val
  altup_ckpt_correct_coef_val
  altup_ckpt_router_val
  altup_ckpt_active_idx
  (* Proved m2 3-bit BitNet/XOR bit-plane GEMV primitives *)
  m2_bitnet_clamp
  m2_bitnet_sign_bit
  m2_bitnet_b1_bit
  m2_bitnet_b0_bit
  m2_bitnet_epilogue
  (* Proved guarded SWAR2 packed arithmetic & SIMD ISA primitives *)
  swar2_pack_sh
  swar2_dot_sh
  swar2_signed_dot
  swar2_row_pack
  isa_swar2_pack8_v32
  isa_swar2_dot8_v32
  isa_swar2_signed_dot8_m2_m3_v32
  isa_swar_byte_pack4_v32
  isa_swar_byte_lo4_v32
  isa_swar_byte_hi4_v32
  isa_swar2_mac_m7_b8
  isa_swar2_mac_m9_b8
  isa_swar2_mac2_m2_b8
  isa_swar2_mac2_m3_b8
  isa_swar2_mac2_m5_b8
  (* Proved full-model pp & tg inference cost model *)
  weight_blk_bytes
  weight_blk_bytes_dup
  gemm_blk_insns
  gemm_tok_tile
  cost_tg_step_kinsns
  cost_tg_step_kbytes
  cost_pp_step_kinsns
  cost_pp_step_kbytes
  cost_tg_simplified_kinsns
  cost_tg_simplified_kbytes
  cost_pp_simplified_kinsns
  cost_pp_simplified_kbytes
  ptlf_isa_tok_tile
  ptlf_should_fuse_glu_pack
  ptlf_should_fuse_gemm_res
  ptlf_infer_block_m
  ptlf_infer_block_n
  cost_load_swar_prep_kinsns
  cost_load_swar_prep_kbytes
  ptlf_graph_use_block_par
  ptlf_attn_sched_init
  ptlf_attn_sched_step
  ptlf_rope_tok_idx
  ptlf_rope_head_idx
  ptlf_should_fuse_rms_into_gemm
  ptlf_should_fuse_rope_qk
  (* Proved full-model training step cost model & Rules T4/T5 policies *)
  ptlf_train_block_m
  ptlf_train_block_n
  ptlf_train_gemm_bpw
  ptlf_train_sw_start
  ptlf_train_sw_len
  ptlf_train_radix_carry_len
  ptlf_train_radix_prefix_use
  ptlf_train_wsum_signed_rel
  ptlf_train_wsum_shift
  ptlf_train_omp_min_elems
  ptlf_train_omp_use
  ptlf_rung_step_z
  cost_train_step_mins
  cost_train_step_mb
  (* Proved 32-lane ternary-peel sign oracle & causal diffusion primitives *)
  oracle_bitpos
  oracle_bitpos_id
  oracle_lane_weight
  oracle_block_dot_step
  oracle_keep_p16
  oracle_sign_p16
  oracle_keep_i8
  oracle_sign_i8
  oracle_c255_clamp
  oracle_role_enabled
  oracle_lmhead_verify_bpw
  oracle_peel_bpw
  oracle_should_refresh
  oracle_select_k
  oracle_block_scale_q16
  oracle_block_accum
  oracle_c255_from_kept
  oracle_floor_p16
  oracle_should_replace_min
  oracle_heap_parent
  oracle_heap_left
  oracle_heap_right
  oracle_tile4_id
  oracle_tile4_base
  isa_oracle_m7_step_b32
  ptlf_diff_verify_tok
  ptlf_diff_advance
  ptlf_diff_cache_hit_check
  ptlf_altup_is_active_stream
  ptlf_moe_route_prob
  p16_reglu_z
  ptlf_layer_rope_n_rot
  ptlf_attn_ctx_end
  p16_tanh_z
  p16_gelu_tanh_z
  p16_geglu_z
  p16_softcap_z
  ptlf_attn_sh_v
  ptlf_rope_is_split
  ptlf_altup_correct_elem
  ptlf_diff_clamp_block_len
  ptlf_diff_rem_budget
  ptlf_diff_cache_can_serve
  ptlf_diff_cache_store_count
  ptlf_diff_should_reset_block
  ptlf_moe_norm_weight_elem
  p16_swiglu_clamped_z
  oracle_quant_act_p16_elem
  oracle_pack_p16_cal_elem
  oracle_phase_a_p16_accum
  dn_conv_mac_p16
  dn_beta_p16
  dn_decay_p16
  dn_delta_err_p16
  dn_state_update_p16
  dn_out_gate_p16
  oracle_default_refresh
  oracle_row_scale_q12
  oracle_phase_a_scale_score
  oracle_tile4_part_start
  oracle_tile4_part_end.
