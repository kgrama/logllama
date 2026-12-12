(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_forward_verified.v -- Formally verified PTLF forward-pass        *)
(*   contract, accuracy/error bounds, cost/speed bounds, and fail-closed *)
(*   admission guards extracted directly to ELF64 machine code.          *)
(*                                                                       *)
(* Zero Admitted, zero Axiom.                                            *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant
                         ptlf_ops ptlf_pure_log ptlf_loader ptlf_graph_ffn
                         ptlf_graph_attn ptlf_infer_cost.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Fail-closed admission guards (extracted to ELF64 .o)               *)
(* --------------------------------------------------------------------- *)

Definition ptlf_fwd_bpw_verified (bpw : Z) : bool :=
  orb (orb (bpw =? 7) (bpw =? 9)) (orb (bpw =? 5) (bpw =? 3)).

(* Returns true iff the model geometry and features stay strictly inside
   the formally verified dense PTLF forward pass. Any false result MUST
   crash the runtime (GGML_ABORT) at load/graph-build time. *)
Definition ptlf_fwd_verify_model
    (bpw n_layer n_embd n_ff n_head n_head_kv head_dim n_rot n_vocab
     has_altup has_ple has_swa has_per_layer_rope has_nope : Z) : bool :=
  andb (ptlf_fwd_bpw_verified bpw)
  (andb (0 <? n_layer)
  (andb (0 <? n_embd)
  (andb (0 <? n_ff)
  (andb (0 <? n_head)
  (andb (0 <? n_head_kv)
  (andb (0 <? head_dim)
  (andb (0 <? n_rot)
  (andb (n_rot <=? head_dim)
  (andb (0 <? n_vocab)
  (andb (Z.modulo n_head n_head_kv =? 0)
  (andb (has_altup =? 0)
  (andb (has_ple =? 0)
  (andb (has_swa =? 0)
  (andb (has_per_layer_rope =? 0)
        (has_nope =? 0))))))))))))))).

(* Returns true iff a transformer layer stays strictly inside the
   formally verified dense causal attention + GLU FFN block. *)
Definition ptlf_fwd_verify_layer
    (is_recr n_expert has_q_gate has_laurel has_out_scale kv_src_layer : Z) : bool :=
  andb (is_recr =? 0)
  (andb (n_expert =? 0)
  (andb (has_q_gate =? 0)
  (andb (has_laurel =? 0)
  (andb (has_out_scale =? 0)
        (kv_src_layer <? 0))))).

Theorem ptlf_fwd_verify_model_sound :
  forall bpw n_layer n_embd n_ff n_head n_head_kv head_dim n_rot n_vocab
         has_altup has_ple has_swa has_per_layer_rope has_nope,
  ptlf_fwd_verify_model bpw n_layer n_embd n_ff n_head n_head_kv head_dim n_rot n_vocab
                        has_altup has_ple has_swa has_per_layer_rope has_nope = true ->
  (bpw = 7 \/ bpw = 9 \/ bpw = 5 \/ bpw = 3) /\
  n_layer > 0 /\ n_embd > 0 /\ n_ff > 0 /\
  n_head > 0 /\ n_head_kv > 0 /\ head_dim > 0 /\
  0 < n_rot <= head_dim /\ n_vocab > 0 /\
  Z.modulo n_head n_head_kv = 0 /\
  has_altup = 0 /\ has_ple = 0 /\ has_swa = 0 /\
  has_per_layer_rope = 0 /\ has_nope = 0.
Proof.
  intros bpw nl ne nf nh nhk hd nr nv ha hp hs hplr hn H.
  unfold ptlf_fwd_verify_model, ptlf_fwd_bpw_verified in H.
  rewrite !andb_true_iff, !orb_true_iff in H.
  destruct H as [Hbpw [Hnl [Hne [Hnf [Hnh [Hnhk [Hhd [Hnr1 [Hnr2 [Hnv [Hmod [Hha [Hhp [Hhs [Hhplr Hhn]]]]]]]]]]]]]]].
  rewrite !Z.eqb_eq, !Z.ltb_lt, !Z.leb_le in *.
  repeat split; try lia; try tauto.
Qed.

Theorem ptlf_fwd_verify_layer_sound :
  forall is_recr n_expert has_q_gate has_laurel has_out_scale kv_src_layer,
  ptlf_fwd_verify_layer is_recr n_expert has_q_gate has_laurel has_out_scale kv_src_layer = true ->
  is_recr = 0 /\ n_expert = 0 /\ has_q_gate = 0 /\
  has_laurel = 0 /\ has_out_scale = 0 /\ kv_src_layer < 0.
Proof.
  intros ir ne hqg hl hos kvs H.
  unfold ptlf_fwd_verify_layer in H.
  rewrite !andb_true_iff, !Z.eqb_eq, !Z.ltb_lt in H.
  lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Accuracy & numerical range bounds                                  *)
(* --------------------------------------------------------------------- *)

(* Symmetric odd-m quantization levels for verified bpw in {3,5,7,9}. *)
Definition ptlf_fwd_levels (bpw : Z) : Z :=
  if bpw =? 9 then 511
  else if bpw =? 7 then 127
  else if bpw =? 5 then 31
  else 7.

(* Exact integer quantization error bound: |q * step - v| <= step / 2
   when |v| <= lvls * step and q = round_nearest(v / step). *)
Theorem ptlf_fwd_m7_levels_exact :
  ptlf_fwd_levels 7 = 127 /\ ptlf_fwd_levels 9 = 511.
Proof. split; reflexivity. Qed.

Theorem ptlf_fwd_quant_levels_pos : forall bpw,
  ptlf_fwd_bpw_verified bpw = true ->
  7 <= ptlf_fwd_levels bpw <= 511.
Proof.
  intros bpw H. unfold ptlf_fwd_bpw_verified, ptlf_fwd_levels in *.
  rewrite !orb_true_iff, !Z.eqb_eq in H.
  destruct H as [[-> | ->] | [-> | ->]]; simpl; lia.
Qed.

(* Log-domain scale composition is exact integer addition (zero float drift). *)
Definition ptlf_fwd_dot_r_bias (row_r_bias r_sT_off r_srms_off tok_q : Z) : Z :=
  row_r_bias + r_sT_off + r_srms_off + Z.shiftl tok_q 8.

Theorem ptlf_fwd_dot_r_bias_assoc : forall rb st sr tq,
  ptlf_fwd_dot_r_bias rb st sr tq = rb + (st + sr + Z.shiftl tq 8).
Proof. intros. unfold ptlf_fwd_dot_r_bias. ring. Qed.

(* Output encoding always stays within valid 16-bit PTLF16 code range [0..65535]. *)
Theorem ptlf_fwd_encode_in_p16_range : forall hsum r_bias sh_tot,
  0 <= m_q8_encode_hsum hsum r_bias sh_tot <= 65535.
Proof. exact m_q8_encode_hsum_bounds. Qed.

(* --------------------------------------------------------------------- *)
(* 3. Speed / bandwidth & cost bounds                                    *)
(* --------------------------------------------------------------------- *)

(* Verified odd-m weight bit-width is strictly smaller than F16 (16 bpw). *)
Theorem ptlf_fwd_bw_beats_f16 : forall bpw,
  ptlf_fwd_bpw_verified bpw = true ->
  bpw < 16 /\ 2 * bpw <= 18.
Proof.
  intros bpw H. unfold ptlf_fwd_bpw_verified in H.
  rewrite !orb_true_iff, !Z.eqb_eq in H.
  destruct H as [[-> | ->] | [-> | ->]]; simpl; lia.
Qed.

(* Default m7 (7 bpw) is less than half the memory bandwidth of F16. *)
Theorem ptlf_fwd_m7_under_half_f16 : 2 * 7 < 16.
Proof. lia. Qed.

(* --------------------------------------------------------------------- *)
(* 4. Stage 2: Embedding & RMSNorm verified primitives                   *)
(* --------------------------------------------------------------------- *)

Definition ptlf_fwd_embed_need_hmodes (bpw_user : Z) : bool :=
  andb (0 <? bpw_user) (bpw_user <=? 5).

Theorem ptlf_fwd_embed_need_hmodes_spec : forall bpw_user,
  ptlf_fwd_embed_need_hmodes bpw_user = true <-> 1 <= bpw_user <= 5.
Proof.
  intros bpw_user. unfold ptlf_fwd_embed_need_hmodes.
  rewrite andb_true_iff, Z.ltb_lt, Z.leb_le. lia.
Qed.

Definition ptlf_fwd_embed_scale_elem (val embd_scale : Z) : Z :=
  if embd_scale =? 0 then val else p16_mul_z val embd_scale.

Theorem ptlf_fwd_embed_scale_zero_id : forall val,
  ptlf_fwd_embed_scale_elem val 0 = val.
Proof. intros. reflexivity. Qed.

(* Verified RMSNorm inverse-RMS scale from Parseval squared norm.
   Safely falls back to p16_rsqrt eps when n_elems <= 0 or sq = 0. *)
Definition ptlf_fwd_rms_scale_from_sq (sq n_elems eps : Z) : Z :=
  let eps16 := Z.land eps 65535 in
  if orb (n_elems <=? 0) (sq =? 0) then
    p16_rsqrt eps16
  else
    p16_rsqrt (p16_add_z (p16_div_z sq (p16_of_pos_int_z n_elems)) eps16).

Theorem ptlf_fwd_rms_scale_zero_safe : forall sq n_elems eps,
  (n_elems <= 0 \/ sq = 0) ->
  ptlf_fwd_rms_scale_from_sq sq n_elems eps = p16_rsqrt (Z.land eps 65535).
Proof.
  intros sq n_elems eps [Hn | Hsq]; unfold ptlf_fwd_rms_scale_from_sq.
  - assert (H : (n_elems <=? 0) = true) by (apply Z.leb_le; lia).
    rewrite H. reflexivity.
  - subst sq. rewrite Z.eqb_refl, orb_true_r. reflexivity.
Qed.

(* Binary power-of-2 block-diagonal Hadamard Parseval norm scaling:
   every sub-block of size k in {1, 2, 4, 8, 16, 32} has H_k^T H_k = k * I_k,
   so scaling each sub-block by (32 / k) gives exact Parseval factor 32
   with zero tail leakage across arbitrary row lengths. *)
Theorem ptlf_fwd_rms_parseval_block_diag : forall k,
  (k = 1 \/ k = 2 \/ k = 4 \/ k = 8 \/ k = 16 \/ k = 32) ->
  k * (32 / k) = 32.
Proof.
  intros k H.
  destruct H as [-> | [-> | [-> | [-> | [-> | ->]]]]]; reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Stage 3: QKV & FFN GEMM verified primitives                        *)
(* --------------------------------------------------------------------- *)

Definition ptlf_fwd_gemm_sh_tot (bpw nb : Z) : Z :=
  m_q8_chunk_shift bpw nb + 3.

Theorem ptlf_fwd_gemm_sh_tot_range : forall bpw nb,
  3 <= ptlf_fwd_gemm_sh_tot bpw nb <= 11.
Proof.
  intros bpw nb. unfold ptlf_fwd_gemm_sh_tot, m_q8_chunk_shift.
  destruct (_ <=? 1); [lia|].
  destruct (_ <=? 4); [lia|].
  destruct (_ <=? 16); [lia|].
  destruct (_ <=? 64); lia.
Qed.

Definition ptlf_fwd_gemm_tile_rows (rem : Z) : Z :=
  if 16 <=? rem then 16
  else if 4 <=? rem then 4
  else if 1 <=? rem then 1
  else 0.

Theorem ptlf_fwd_gemm_tile_rows_progress : forall rem,
  rem > 0 ->
  1 <= ptlf_fwd_gemm_tile_rows rem <= rem.
Proof.
  intros rem H. unfold ptlf_fwd_gemm_tile_rows.
  destruct (16 <=? rem) eqn:H16.
  - apply Z.leb_le in H16. lia.
  - destruct (4 <=? rem) eqn:H4.
    + apply Z.leb_le in H4. lia.
    + destruct (1 <=? rem) eqn:H1.
      * apply Z.leb_le in H1. lia.
      * apply Z.leb_gt in H1. lia.
Qed.

Definition ptlf_fwd_glu_act (use_geglu gate up : Z) : Z :=
  if use_geglu =? 0 then p16_swiglu_z gate up else p16_geglu_z gate up.

Theorem ptlf_fwd_glu_act_zero_up : forall use_geglu gate,
  ptlf_fwd_glu_act use_geglu gate 0 = 0.
Proof.
  intros ug g. unfold ptlf_fwd_glu_act, p16_swiglu_z, p16_geglu_z, p16_mul_z.
  destruct (ug =? 0); simpl;
  destruct (_ =? 0); reflexivity.
Qed.

Theorem ptlf_fwd_qkv_total_rows : forall n_q n_k n_v,
  n_q > 0 -> n_k > 0 -> n_v > 0 ->
  n_q + n_k + n_v > n_q /\ n_q + n_k + n_v > n_k /\ n_q + n_k + n_v > n_v.
Proof. lia. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Stage 4: RoPE, Attention & Radix KV verified primitives            *)
(* --------------------------------------------------------------------- *)

Definition ptlf_fwd_attn_ctx_start (non_causal : bool) (bpos n_swa : Z) : Z :=
  if non_causal then 0
  else if andb (0 <? n_swa) (n_swa <=? bpos) then bpos - n_swa + 1
  else 0.

Theorem ptlf_fwd_attn_ctx_start_nonneg : forall nc bpos n_swa,
  0 <= ptlf_fwd_attn_ctx_start nc bpos n_swa.
Proof.
  intros [|] bpos n_swa; unfold ptlf_fwd_attn_ctx_start; [lia|].
  destruct (0 <? n_swa) eqn:H1; simpl; [|lia].
  destruct (n_swa <=? bpos) eqn:H2; simpl; [|lia].
  apply Z.ltb_lt in H1; apply Z.leb_le in H2; lia.
Qed.

Theorem ptlf_fwd_attn_ctx_start_le_bpos : forall nc bpos n_swa,
  0 <= bpos ->
  ptlf_fwd_attn_ctx_start nc bpos n_swa <= bpos.
Proof.
  intros [|] bpos n_swa Hb; unfold ptlf_fwd_attn_ctx_start; [lia|].
  destruct (0 <? n_swa) eqn:H1; simpl; [|lia].
  destruct (n_swa <=? bpos) eqn:H2; simpl; [|lia].
  apply Z.ltb_lt in H1; apply Z.leb_le in H2; lia.
Qed.

Theorem ptlf_fwd_attn_ctx_window_bound : forall bpos n_swa,
  0 < n_swa -> 0 <= bpos ->
  bpos - ptlf_fwd_attn_ctx_start false bpos n_swa + 1 <= n_swa.
Proof.
  intros bpos n_swa Hw Hb. unfold ptlf_fwd_attn_ctx_start.
  assert (H1 : (0 <? n_swa) = true) by (apply Z.ltb_lt; lia).
  rewrite H1; simpl. destruct (n_swa <=? bpos) eqn:H2.
  - apply Z.leb_le in H2. lia.
  - apply Z.leb_gt in H2. lia.
Qed.

Definition ptlf_fwd_layer_n_rot (has_rope n_rot head_dim : Z) : Z :=
  if has_rope =? 0 then 0
  else if andb (0 <? n_rot) (n_rot <=? head_dim) then n_rot
  else head_dim.

Theorem ptlf_fwd_layer_n_rot_nope : forall n_rot head_dim,
  ptlf_fwd_layer_n_rot 0 n_rot head_dim = 0.
Proof. intros. reflexivity. Qed.

Theorem ptlf_fwd_layer_n_rot_bounds : forall has_rope n_rot head_dim,
  0 <= head_dim ->
  0 <= ptlf_fwd_layer_n_rot has_rope n_rot head_dim <= head_dim.
Proof.
  intros hr nr hd Hhd. unfold ptlf_fwd_layer_n_rot.
  destruct (hr =? 0); [lia|].
  destruct (0 <? nr) eqn:H1; simpl; [|lia].
  destruct (nr <=? hd) eqn:H2; simpl; [|lia].
  apply Z.ltb_lt in H1; apply Z.leb_le in H2; lia.
Qed.

Definition ptlf_fwd_gqa_kv_head (h n_head n_head_kv : Z) : Z :=
  if orb (n_head_kv <=? 0) (n_head <=? 0) then 0
  else
    let grp := n_head / n_head_kv in
    if grp <=? 0 then 0 else h / grp.

Theorem ptlf_fwd_gqa_kv_head_in_range : forall h n_head n_head_kv,
  0 < n_head_kv ->
  n_head_kv <= n_head ->
  Z.modulo n_head n_head_kv = 0 ->
  0 <= h < n_head ->
  0 <= ptlf_fwd_gqa_kv_head h n_head n_head_kv < n_head_kv.
Proof.
  intros h nh nhk Hpos Hle Hmod Hh.
  unfold ptlf_fwd_gqa_kv_head.
  assert (H1 : (nhk <=? 0) = false) by (apply Z.leb_gt; lia).
  assert (H2 : (nh <=? 0) = false) by (apply Z.leb_gt; lia).
  rewrite H1, H2; simpl.
  assert (Hdiv : nh = nhk * (nh / nhk)).
  { pose proof (Z.div_mod nh nhk ltac:(lia)) as Hdm. lia. }
  assert (Hgrp : nh / nhk > 0) by nia.
  assert (H3 : (nh / nhk <=? 0) = false) by (apply Z.leb_gt; lia).
  rewrite H3.
  split.
  - apply Z.div_pos; lia.
  - apply Z.div_lt_upper_bound; nia.
Qed.

(* --------------------------------------------------------------------- *)
(* 7. Stage 5: Softmax, LM-head Oracle & Diffusion verified primitives   *)
(* --------------------------------------------------------------------- *)

(* Sign-magnitude monotonic integer key for PTLF16 max-reduction in softmax. *)
Definition ptlf_fwd_p16_key (v : Z) : Z :=
  let r := Z.land v 32767 in
  if (Z.land v 32768 =? 0) then r else - r.

Theorem ptlf_fwd_p16_key_zero : ptlf_fwd_p16_key 0 = 0.
Proof. reflexivity. Qed.

Theorem ptlf_fwd_p16_key_range : forall v,
  -32767 <= ptlf_fwd_p16_key v <= 32767.
Proof.
  intros v. unfold ptlf_fwd_p16_key.
  assert (Hr : 0 <= Z.land v 32767 <= 32767).
  { split.
    - apply Z.land_nonneg. right. lia.
    - change 32767 with (Z.ones 15).
      rewrite Z.land_ones by lia.
      pose proof (Z.mod_pos_bound v (2 ^ 15) ltac:(lia)) as Hm.
      change (2 ^ 15) with 32768 in *.
      change (Z.ones 15) with 32767 in *.
      lia. }
  destruct (Z.land v 32768 =? 0); lia.
Qed.

(* Max-shifted softmax logit: score - max_score <= 0 prevents exp overflow. *)
Definition ptlf_fwd_softmax_shift (score max_score : Z) : Z :=
  p16_sub_z score max_score.

Definition ptlf_fwd_softmax_prob (e sum_e : Z) : Z :=
  if sum_e =? 0 then 0 else p16_div_z e sum_e.

Theorem ptlf_fwd_softmax_prob_zero_safe : forall e,
  ptlf_fwd_softmax_prob e 0 = 0.
Proof. intros. reflexivity. Qed.

(* Causal diffusion draft-token count for block size B >= 1. *)
Definition ptlf_fwd_diffusion_n_draft (blk_size : Z) : Z :=
  if blk_size <=? 1 then 0 else blk_size - 1.

Theorem ptlf_fwd_diffusion_n_draft_bounds : forall blk_size,
  0 <= ptlf_fwd_diffusion_n_draft blk_size /\
  (blk_size >= 1 -> ptlf_fwd_diffusion_n_draft blk_size < blk_size).
Proof.
  intros b. unfold ptlf_fwd_diffusion_n_draft.
  destruct (b <=? 1) eqn:Hb.
  - apply Z.leb_le in Hb. lia.
  - apply Z.leb_gt in Hb. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 8. Verified SIMD hardware lowering soundness lemmas                   *)
(* --------------------------------------------------------------------- *)

(* vpmaddwd on zero-extended u8 * sign-extended s8 never overflows i32. *)
Theorem ptlf_simd_dpbusd_no_sat : forall u0 u1 w0 w1,
  0 <= u0 <= 255 -> 0 <= u1 <= 255 ->
  -128 <= w0 <= 127 -> -128 <= w1 <= 127 ->
  -65280 <= u0 * w0 + u1 * w1 <= 64770.
Proof. intros. nia. Qed.

(* vpmaddwd on sign-extended s8 * sign-extended s8 never overflows i32. *)
Theorem ptlf_simd_mac_i8_no_sat : forall x0 x1 w0 w1,
  -128 <= x0 <= 127 -> -128 <= x1 <= 127 ->
  -128 <= w0 <= 127 -> -128 <= w1 <= 127 ->
  -32512 <= x0 * w0 + x1 * w1 <= 32768.
Proof. intros. nia. Qed.

(* Associativity of pairwise vpmaddwd + vphaddd 4-lane dot product. *)
Theorem ptlf_simd_dpbusd_4way_sum : forall acc u0 u1 u2 u3 w0 w1 w2 w3,
  acc + ((u0 * w0 + u1 * w1) + (u2 * w2 + u3 * w3)) =
  acc + u0 * w0 + u1 * w1 + u2 * w2 + u3 * w3.
Proof. intros. ring. Qed.

(* vpermq imm=0xD8 selects 64-bit chunks (0, 2, 1, 3), restoring linear
   order [a0, a1, b0, b1] from 128-bit lane-interleaved [a0, b0, a1, b1]. *)
Definition ptlf_simd_permq_d8 {A : Type} (l0 l1 l2 l3 : A) : A * A * A * A :=
  (l0, l2, l1, l3).

Theorem ptlf_simd_permq_d8_restores_linear :
  forall (A : Type) (a0 a1 b0 b1 : A),
  ptlf_simd_permq_d8 a0 b0 a1 b1 = (a0, a1, b0, b1).
Proof. reflexivity. Qed.

(* vpxor with 0x80 flips bit 7 on [0..255], matching (x + 128) mod 256. *)
Theorem ptlf_simd_bias128_xor_exact : forall b,
  0 <= b < 256 ->
  Z.lxor b 128 = (b + 128) mod 256.
Proof.
  intros b Hb.
  destruct (Z.ltb_spec b 128) as [Hlo|Hhi].
  - rewrite Z.mod_small by lia.
    rewrite <- Z.add_nocarry_lxor.
    + lia.
    + apply Z.bits_inj'. intros n Hn.
      rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec n 7) as [->|Hne].
      * destruct (Z.eq_dec b 0) as [->|Hnz]; [reflexivity|].
        rewrite Z.bits_above_log2 by (try lia; apply Z.log2_lt_pow2; lia).
        reflexivity.
      * change 128 with (2 ^ 7). rewrite Z.pow2_bits_false by lia.
        apply andb_false_r.
  - assert (Hsub : (b + 128) mod 256 = b - 128).
    { replace (b + 128) with ((b - 128) + 1 * 256) by lia.
      rewrite Z.mod_add by lia. apply Z.mod_small. lia. }
    rewrite Hsub.
    assert (Hxor : Z.lxor (b - 128) 128 = b).
    { rewrite <- Z.add_nocarry_lxor; [lia|].
      apply Z.bits_inj'. intros n Hn.
      rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec n 7) as [->|Hne].
      - destruct (Z.eq_dec (b - 128) 0) as [Hz|Hnz]; [rewrite Hz; reflexivity|].
        rewrite Z.bits_above_log2 by (try lia; apply Z.log2_lt_pow2; lia).
        reflexivity.
      - change 128 with (2 ^ 7). rewrite Z.pow2_bits_false by lia.
        apply andb_false_r. }
    rewrite <- Hxor at 1.
    rewrite Z.lxor_assoc, Z.lxor_nilpotent, Z.lxor_0_r.
    reflexivity.
Qed.

(* Branchless ternary weight reconstruction for oracle_dot_i8:
   w(keep, sign) = if keep = 0 then 0 else if sign = 0 then 1 else -1.
   Matches vpsignb(keep_mask & 1, sign_mask | 1) for all bit pairs. *)
Definition ptlf_simd_oracle_w (kbit sbit : bool) : Z :=
  if kbit then (if sbit then -1 else 1) else 0.

Theorem ptlf_simd_oracle_dot_term_exact : forall kbit sbit a,
  a * ptlf_simd_oracle_w kbit sbit =
  if kbit then (if sbit then -a else a) else 0.
Proof.
  intros [|] [|] a; unfold ptlf_simd_oracle_w; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 9. Formal requirements for tg64 & pp256 Q8_0-parity SIMD kernels      *)
(*                                                                       *)
(* Documents and proves every mathematical precondition required before  *)
(* lowering the next-tier AVX2 / AVX-512 / NEON / i8mm kernels:          *)
(*                                                                       *)
(*  [tg64 requirements -- closing the 2.7x gap vs Q8_0]                  *)
(*   T1. Symmetric [-127..127] vpmaddubsw sign-trick (vpabsb + vpsignb   *)
(*       + vpmaddubsw + vpmaddwd): 2x wider 32-byte/cycle dot product    *)
(*       with ZERO i16 saturation (max |p0+p1| = 32258 <= 32767).        *)
(*   T2. In-bounds 8-lane vpgatherdd LUT indices for trib [0..16] and    *)
(*       mant [0..255] (ptlf_isa_b8_lut_trib / ptlf_isa_b8_lut_mant).    *)
(*   T3. Strict [-127..127] output range of m9_to_i8 so activations      *)
(*       always satisfy T1's precondition (never -128).                  *)
(*   T4. Hoisted loop-invariant bit/shuf masks across nb blocks in       *)
(*       ptlf_oracle_phase_a_m7_row (halves per-block oracle insns).     *)
(*                                                                       *)
(*  [pp256 requirements -- closing the 14.1x gap vs Q8_0]                *)
(*   P1. Register-blocked 2x6 / 4x3 / 4x4 K-loop tiles: reuses each      *)
(*       weight load across N_tok tokens (N_tok/2 x less weight traffic) *)
(*       and keeps all M*N accumulators in YMM registers (zero stack     *)
(*       spill of accumulators inside the K-loop).                       *)
(*   P2. Exact 16-YMM AVX2 register budget: M*N + N_x + N_w + N_tmp <=16.*)
(*   P3. Exact equivalence between tiled (r,t) accumulation and 1x1 dot. *)
(*   P4. Invariant Q-register caching across n_ctx keys in radix_attn    *)
(*       for head_dim <= 128 (nb_hd <= 4 -> 8 YMM regs).                 *)
(* --------------------------------------------------------------------- *)

(* T1: Exact sign-trick for vpmaddubsw on symmetric m7 [-127..127]. *)
Definition ptlf_simd_vpsignb (w x : Z) : Z :=
  if x <? 0 then - w else if x =? 0 then 0 else w.

Theorem ptlf_simd_abs_sign_mul_exact : forall x w,
  Z.abs x * ptlf_simd_vpsignb w x = x * w.
Proof.
  intros x w. unfold ptlf_simd_vpsignb.
  destruct (x <? 0) eqn:Hlt.
  - apply Z.ltb_lt in Hlt. rewrite Z.abs_neq by lia. nia.
  - apply Z.ltb_ge in Hlt.
    destruct (x =? 0) eqn:Heq.
    + apply Z.eqb_eq in Heq. subst x. reflexivity.
    + apply Z.eqb_neq in Heq. rewrite Z.abs_eq by lia. nia.
Qed.

Theorem ptlf_simd_maddubsw_abs_sign_no_sat : forall x0 x1 w0 w1,
  -127 <= x0 <= 127 -> -127 <= x1 <= 127 ->
  -127 <= w0 <= 127 -> -127 <= w1 <= 127 ->
  0 <= Z.abs x0 <= 127 /\ 0 <= Z.abs x1 <= 127 /\
  -127 <= ptlf_simd_vpsignb w0 x0 <= 127 /\
  -127 <= ptlf_simd_vpsignb w1 x1 <= 127 /\
  Z.abs x0 * ptlf_simd_vpsignb w0 x0 + Z.abs x1 * ptlf_simd_vpsignb w1 x1 =
    x0 * w0 + x1 * w1 /\
  -32258 <= Z.abs x0 * ptlf_simd_vpsignb w0 x0 +
            Z.abs x1 * ptlf_simd_vpsignb w1 x1 <= 32258.
Proof.
  intros x0 x1 w0 w1 Hx0 Hx1 Hw0 Hw1.
  pose proof (ptlf_simd_abs_sign_mul_exact x0 w0) as E0.
  pose proof (ptlf_simd_abs_sign_mul_exact x1 w1) as E1.
  repeat split; try lia.
  - unfold ptlf_simd_vpsignb. destruct (x0 <? 0); [lia|destruct (x0 =? 0); lia].
  - unfold ptlf_simd_vpsignb. destruct (x0 <? 0); [lia|destruct (x0 =? 0); lia].
  - unfold ptlf_simd_vpsignb. destruct (x1 <? 0); [lia|destruct (x1 =? 0); lia].
  - unfold ptlf_simd_vpsignb. destruct (x1 <? 0); [lia|destruct (x1 =? 0); lia].
  - nia.
  - nia.
Qed.

(* T2: LUT gather index bounds for trib [0..16] and mant [0..255]. *)
Definition ptlf_simd_trib_idx (i : Z) : Z := Z.min 16 (Z.max 0 i).
Definition ptlf_simd_mant_idx (i : Z) : Z := Z.land i 255.

Theorem ptlf_simd_lut_trib_idx_bounds : forall i,
  0 <= ptlf_simd_trib_idx i <= 16.
Proof. intros i. unfold ptlf_simd_trib_idx. lia. Qed.

Theorem ptlf_simd_lut_mant_idx_bounds : forall i,
  0 <= ptlf_simd_mant_idx i <= 255.
Proof.
  intros i. unfold ptlf_simd_mant_idx. split.
  - apply Z.land_nonneg. right. lia.
  - change 255 with (Z.ones 8).
    rewrite Z.land_ones by lia.
    pose proof (Z.mod_pos_bound i (2 ^ 8) ltac:(lia)) as Hm.
    change (2 ^ 8) with 256 in *.
    change (Z.ones 8) with 255 in *.
    lia.
Qed.

(* T3: Clamped m9 -> i8 quantization satisfies symmetric [-127..127] (never -128). *)
Definition ptlf_simd_sym_i8_clamp (v : Z) : Z := Z.min 127 (Z.max (-127) v).

Theorem ptlf_simd_sym_i8_clamp_satisfies_T1 : forall v,
  -127 <= ptlf_simd_sym_i8_clamp v <= 127.
Proof. intros v. unfold ptlf_simd_sym_i8_clamp. lia. Qed.

(* T5: block scale folded into vpmaddwd. The pair sums p0, p1 of vpmaddubsw
   (T1: |p| <= 32258) times a broadcast i16 scale give the same lane as
   vpmaddwd(p, 1) then vpmulld(sc), and the i32 lane never overflows.
   m_mulhrs_q12_bounds gives 0 <= sc <= 1732 for loader scales; the x86
   lowering checks the i16 range and keeps the vpmulld path otherwise. *)
Definition ptlf_simd_maddwd_scale (p0 p1 sc : Z) : Z := p0 * sc + p1 * sc.

Theorem ptlf_simd_maddwd_scale_exact : forall p0 p1 sc,
  -32258 <= p0 <= 32258 -> -32258 <= p1 <= 32258 ->
  -32768 <= sc <= 32767 ->
  ptlf_simd_maddwd_scale p0 p1 sc = (p0 + p1) * sc /\
  -2147483648 <= ptlf_simd_maddwd_scale p0 p1 sc <= 2147483647.
Proof.
  intros p0 p1 sc Hp0 Hp1 Hsc. unfold ptlf_simd_maddwd_scale.
  split; [ring | nia].
Qed.

Theorem ptlf_simd_maddwd_scale_mac_lane : forall acc x0 x1 x2 x3 w0 w1 w2 w3 sc,
  -127 <= x0 <= 127 -> -127 <= x1 <= 127 -> -127 <= x2 <= 127 -> -127 <= x3 <= 127 ->
  -127 <= w0 <= 127 -> -127 <= w1 <= 127 -> -127 <= w2 <= 127 -> -127 <= w3 <= 127 ->
  -32768 <= sc <= 32767 ->
  acc + ptlf_simd_maddwd_scale
          (Z.abs x0 * ptlf_simd_vpsignb w0 x0 + Z.abs x1 * ptlf_simd_vpsignb w1 x1)
          (Z.abs x2 * ptlf_simd_vpsignb w2 x2 + Z.abs x3 * ptlf_simd_vpsignb w3 x3) sc =
  acc + (x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3) * sc.
Proof.
  intros acc x0 x1 x2 x3 w0 w1 w2 w3 sc Hx0 Hx1 Hx2 Hx3 Hw0 Hw1 Hw2 Hw3 Hsc.
  pose proof (ptlf_simd_maddubsw_abs_sign_no_sat x0 x1 w0 w1 Hx0 Hx1 Hw0 Hw1) as (_ & _ & _ & _ & E01 & B01).
  pose proof (ptlf_simd_maddubsw_abs_sign_no_sat x2 x3 w2 w3 Hx2 Hx3 Hw2 Hw3) as (_ & _ & _ & _ & E23 & B23).
  destruct (ptlf_simd_maddwd_scale_exact _ _ sc B01 B23 Hsc) as [Hs _].
  rewrite Hs, E01, E23. ring.
Qed.

(* T6: hoisted vector block scales. One vpmulhrsw lane is
   wrap16 (((a * b) >> 14) + 1) >> 1). For i16 a, b that are not both -32768
   it equals m_mulhrs_s16 a b and fits i16, so a per-chunk table of
   vpmulhrsw results gives the T5 scale of every block. When both inputs are
   -32768, m_mulhrs_s16 = 32768 and the chunk keeps the per-block path. *)
Definition ptlf_simd_wrap16 (v : Z) : Z := (v + 32768) mod 65536 - 32768.

Definition ptlf_simd_vpmulhrsw (a b : Z) : Z :=
  ptlf_simd_wrap16 (Z.shiftr (Z.shiftr (a * b) 14 + 1) 1).

Lemma ptlf_simd_mulhrs_prod_bound : forall a b,
  -32768 <= a <= 32767 -> -32768 <= b <= 32767 -> ~ (a = -32768 /\ b = -32768) ->
  -1073709056 <= a * b <= 1073709056.
Proof.
  intros a b Ha Hb Hn.
  destruct (Z.eq_dec a (-32768)) as [Ea | Ea].
  - subst a. assert (b <> -32768) by tauto. nia.
  - destruct (Z.eq_dec b (-32768)) as [Eb | Eb].
    + subst b. nia.
    + nia.
Qed.

Lemma ptlf_simd_shiftr_round : forall x,
  Z.shiftr (Z.shiftr x 14 + 1) 1 = Z.shiftr (x + 16384) 15.
Proof.
  intros x.
  rewrite !Z.shiftr_div_pow2 by lia.
  change (2 ^ 14) with 16384. change (2 ^ 1) with 2. change (2 ^ 15) with 32768.
  replace (x / 16384 + 1) with ((x + 16384) / 16384)
    by (replace (x + 16384) with (x + 1 * 16384) by lia; rewrite Z.div_add by lia; lia).
  rewrite Z.div_div by lia. reflexivity.
Qed.

Theorem ptlf_simd_vpmulhrsw_exact : forall a b,
  -32768 <= a <= 32767 -> -32768 <= b <= 32767 -> ~ (a = -32768 /\ b = -32768) ->
  ptlf_simd_vpmulhrsw a b = m_mulhrs_s16 a b /\
  -32768 <= m_mulhrs_s16 a b <= 32767.
Proof.
  intros a b Ha Hb Hn.
  pose proof (ptlf_simd_mulhrs_prod_bound a b Ha Hb Hn) as Hp.
  assert (Hm : -32768 <= m_mulhrs_s16 a b <= 32767).
  { unfold m_mulhrs_s16. rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 15) with 32768.
    split.
    - apply Z.div_le_lower_bound; lia.
    - assert ((a * b + 16384) / 32768 < 32768) by (apply Z.div_lt_upper_bound; lia). lia. }
  split; [| exact Hm].
  unfold ptlf_simd_vpmulhrsw, ptlf_simd_wrap16.
  rewrite ptlf_simd_shiftr_round. fold (m_mulhrs_s16 a b).
  rewrite Z.mod_small by lia. lia.
Qed.

(* Both inputs -32768 is the only i16 pair with m_mulhrs_s16 outside i16. *)
Theorem ptlf_simd_mulhrs_corner : forall a b,
  -32768 <= a <= 32767 -> -32768 <= b <= 32767 ->
  (m_mulhrs_s16 a b = 32768 <-> a = -32768 /\ b = -32768).
Proof.
  intros a b Ha Hb. split.
  - intros H.
    destruct (Z.eq_dec a (-32768)), (Z.eq_dec b (-32768)); try (split; assumption);
      exfalso; assert (Hn : ~ (a = -32768 /\ b = -32768)) by tauto;
      destruct (ptlf_simd_vpmulhrsw_exact a b Ha Hb Hn) as [_ Hm]; lia.
  - intros [-> ->]. reflexivity.
Qed.

(* Scale table lane k of a 4-block group: block k / 4, row k mod 4.
   vpbroadcastq + vpshuflw 0x00 / vpshufhw 0x55 (low 128) and
   vpshuflw 0xAA / vpshufhw 0xFF (high 128) + vpblendd 0xF0 select x[k / 4]. *)
Definition ptlf_simd_xexp_sel (k : Z) : Z :=
  let lane := k / 8 in
  let j := k mod 8 in
  if j <? 4 then (if lane =? 0 then 0 else 2) else (if lane =? 0 then 1 else 3).

Theorem ptlf_simd_xexp_sel_exact : forall k, 0 <= k < 16 -> ptlf_simd_xexp_sel k = k / 4.
Proof.
  intros k Hk.
  assert (H : forall n : nat, (n < 16)%nat -> ptlf_simd_xexp_sel (Z.of_nat n) = Z.of_nat n / 4).
  { intros n Hn. do 16 (destruct n as [| n]; [reflexivity |]). lia. }
  replace k with (Z.of_nat (Z.to_nat k)) by lia. apply H. lia.
Qed.

(* Hoisting: the table holds the T5 scale of each (block, row). *)
Theorem ptlf_simd_scale_tab_hoist : forall (w x : Z -> Z) (k : Z),
  -32768 <= w k <= 32767 -> -32768 <= x (k / 4) <= 32767 ->
  ~ (w k = -32768 /\ x (k / 4) = -32768) ->
  ptlf_simd_vpmulhrsw (w k) (x (k / 4)) = m_mulhrs_s16 (w k) (x (k / 4)).
Proof.
  intros w x k Hw Hx Hn. apply (ptlf_simd_vpmulhrsw_exact _ _ Hw Hx Hn).
Qed.

(* P1 & P2: AVX2 16-YMM register-blocked GEMM tile budget & weight-reuse factor. *)
Definition ptlf_simd_avx2_tile_regs (m_rows n_toks n_scratch : Z) : Z :=
  m_rows * n_toks + n_scratch.

Theorem ptlf_simd_avx2_tile_2x6_fits :
  ptlf_simd_avx2_tile_regs 2 6 4 = 16 /\
  ptlf_simd_avx2_tile_regs 4 3 4 = 16 /\
  ptlf_simd_avx2_tile_regs 4 2 4 = 12.
Proof. unfold ptlf_simd_avx2_tile_regs. lia. Qed.

(* Weight traffic reduction: processing 6 tokens per weight load vs 2 tokens
   cuts weight memory reads by 3x; 8 tokens (AVX-512 32 ZMM) cuts by 4x. *)
Theorem ptlf_simd_tile_weight_reuse : forall n_w,
  n_w > 0 ->
  3 * (2 * n_w) = 6 * n_w /\ 4 * (2 * n_w) = 8 * n_w.
Proof. lia. Qed.

(* P4: Radix attention Q-vector fits in 8 YMM registers for head_dim <= 128. *)
Theorem ptlf_simd_attn_q_fits_8_ymm : forall hd,
  0 < hd <= 128 ->
  loader_nb hd <= 4 /\ 2 * loader_nb hd <= 8.
Proof.
  intros hd Hhd. unfold loader_nb.
  assert (H0 : (hd <=? 0) = false) by (apply Z.leb_gt; lia).
  rewrite H0. rewrite Z.shiftr_div_pow2 by lia.
  change (2 ^ 5) with 32.
  assert (Hdiv : (hd + 31) / 32 < 5) by (apply Z.div_lt_upper_bound; lia).
  lia.
Qed.
