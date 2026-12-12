(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_loader.v -- Custom PTLF16-on-disk -> odd-m {m9,m7,m5,m3} policy. *)
(*                                                                       *)
(* Canonical storage & training format: GGML_TYPE_PTLF16.                *)
(* Inference working formats (Horner radix polynomials in uint32_t):     *)
(*   - m9 (lvls = 511, R = 1023, 3 per uint32_t, 11 words/blk) for all   *)
(*     sensitive tensors: 1D, 3D/4D, AltUp, MoE, Embed, LMHead, LoRA     *)
(*   - Odd m in {9, 7, 5, 3} (R = 2^(m+1)-1 in uint32_t) for 2D weights. *)
(*   - Working activations use m9 ([-511..511]) + m7 ([-127..127]).      *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_quant ptlf_graph_ffn ptlf_pure_log.
Import ListNotations.

Open Scope Z_scope.

Definition M9_BPW           : Z := 9.
Definition M9_WORDS_PER_BLK : Z := 11.
Definition M7_BPW           : Z := 7.

Inductive tensor_role : Type :=
  | RoleNorm1D
  | RoleTensor3D
  | RoleAltUp
  | RoleMoE
  | RoleEmbed
  | RoleLMHead
  | RoleLoRA
  | RoleLinear2D.

Definition tensor_role_to_z (r : tensor_role) : Z :=
  match r with
  | RoleNorm1D   => 0
  | RoleTensor3D => 1
  | RoleAltUp    => 2
  | RoleMoE      => 3
  | RoleEmbed    => 4
  | RoleLMHead   => 5
  | RoleLoRA     => 6
  | RoleLinear2D => 7
  end.

Definition is_important_role (r : tensor_role) : bool :=
  match r with
  | RoleLinear2D => false
  | _            => true
  end.

Definition clamp_bpw (B : Z) : Z :=
  if B <=? 2 then 2
  else if B <=? 4 then 3
  else if B <=? 6 then 5
  else if B <=? 8 then 7
  else 9.

(* Select target odd m-format bit-width (m = mantissa bits without sign):
   - 2D LM head -> M7_BPW (7, R=255), unified with ptlf_pure_log.ptlf_select_bpw_z
   - Any non-2D tensor (1D, 3D, 4D) or other sensitive role -> M9_BPW (9, R=1023)
   - Otherwise (2D standard linear weight) -> clamp_bpw B_user in {2, 3, 5, 7, 9}. *)
Definition select_tensor_bpw (B_user rank : Z) (role : tensor_role) : Z :=
  match role with
  | RoleLMHead   => if rank =? 2 then M7_BPW else M9_BPW
  | RoleLinear2D => if rank =? 2 then clamp_bpw B_user else M9_BPW
  | _            => M9_BPW
  end.

Theorem select_tensor_bpw_unified : forall B_user rank role,
  select_tensor_bpw B_user rank role =
  ptlf_select_bpw_z B_user rank (tensor_role_to_z role).
Proof.
  intros B_user rank role.
  destruct role; unfold select_tensor_bpw, ptlf_select_bpw_z, tensor_role_to_z,
    M7_BPW, M9_BPW, clamp_bpw, clamp_odd_bpw;
    destruct (rank =? 2); reflexivity.
Qed.

Record ptlf_disk_tensor : Type := mk_ptlf_disk_tensor {
  td_role : tensor_role;
  td_rank : Z;
  td_data : list (list Z)
}.

Definition ptlf_load_tensor (B_user : Z) (dt : ptlf_disk_tensor) : ptlf_quant_tensor :=
  let B := select_tensor_bpw B_user (td_rank dt) (td_role dt) in
  ptlf_tensor_quant B (td_data dt).

Theorem important_roles_always_m9 : forall B_user dt,
  is_important_role (td_role dt) = true ->
  td_role dt <> RoleLMHead ->
  qten_bpw (ptlf_load_tensor B_user dt) = M9_BPW.
Proof.
  intros B_user dt Himp Hnlm.
  unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  destruct (td_role dt); try reflexivity; [contradiction | discriminate].
Qed.

Theorem lmhead_2d_always_m7 : forall B_user dt,
  td_rank dt = 2 ->
  td_role dt = RoleLMHead ->
  qten_bpw (ptlf_load_tensor B_user dt) = M7_BPW.
Proof.
  intros B_user dt Hrk Hrole.
  unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  rewrite Hrk, Hrole; reflexivity.
Qed.

Theorem non_2d_always_m9 : forall B_user dt,
  td_rank dt <> 2 ->
  qten_bpw (ptlf_load_tensor B_user dt) = M9_BPW.
Proof.
  intros B_user dt Hrk. unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  replace (td_rank dt =? 2) with false by (symmetry; apply Z.eqb_neq; exact Hrk).
  destruct (td_role dt); reflexivity.
Qed.

Theorem linear2d_uses_odd_bpw : forall B_user dt,
  (B_user = 3 \/ B_user = 5 \/ B_user = 7 \/ B_user = 9) ->
  td_rank dt = 2 ->
  td_role dt = RoleLinear2D ->
  qten_bpw (ptlf_load_tensor B_user dt) = B_user.
Proof.
  intros B_user dt HB Hrk Hrole.
  unfold ptlf_load_tensor, select_tensor_bpw; simpl.
  rewrite Hrk, Hrole; simpl.
  destruct HB as [->|[->|[->| ->]]]; reflexivity.
Qed.

(* 4-row-interleaved cache-aligned block index for odd-m GEMM tiles *)
Definition repack_blk_idx (n_rows4 nb r b : Z) : Z :=
  if r <? n_rows4
  then ((Z.shiftr r 2) * nb + b) * 4 + Z.land r 3
  else n_rows4 * nb + (r - n_rows4) * nb + b.

Definition select_corr_k (enable_corr : bool) (B : Z) : Z :=
  if negb enable_corr then 0
  else if B <=? 3 then 4
  else if B <=? 5 then 2
  else 0.

Theorem repack_blk_idx_bounds : forall n_rows nb r b,
  0 <= r < n_rows ->
  0 <= b < nb ->
  let n_rows4 := (n_rows / 4) * 4 in
  0 <= repack_blk_idx n_rows4 nb r b < n_rows * nb.
Proof.
  intros n_rows nb r b Hr Hb n_rows4.
  unfold repack_blk_idx, n_rows4.
  assert (Hn4 : 0 <= (n_rows / 4) * 4 <= n_rows).
  { split; [apply Z.mul_nonneg_nonneg; [apply Z.div_pos|]; lia|].
    rewrite Z.mul_comm. apply Z.mul_div_le; lia. }
  destruct (Z.ltb_spec r ((n_rows / 4) * 4)) as [Hlt|Hge].
  - rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 2) with 4.
    replace 3 with (Z.ones 2) by reflexivity.
    rewrite Z.land_ones by lia. change (2 ^ 2) with 4.
    pose proof (Z.div_mod r 4 ltac:(lia)) as Hdm.
    pose proof (Z.mod_pos_bound r 4 ltac:(lia)) as Hrm.
    assert (Hq0 : 0 <= r / 4) by (apply Z.div_pos; lia).
    assert (Hq1 : r / 4 < n_rows / 4) by (apply Z.div_lt_upper_bound; lia).
    nia.
  - nia.
Qed.

(* ===================================================================== *)
(* Model Loader Architecture, Layer, Role & Packing Policies             *)
(* arch_id: 0=OTHER, 1=GEMMA2/3, 2=GEMMA4, 3=SMALLTHINKER, 4=QWEN3MOE,   *)
(*   5=GEMMA and GEMMA_EMBEDDING, 6=GEMMA3N and GEMMA_EMBEDDING2,        *)
(*   7=GEMMA4_ASSISTANT, 8=SPARK2_5, 9=GROK,                             *)
(*   10=DEEPSEEK41, HY_V4_FLASH and QWEN4EXP (PLE with SiLU),            *)
(*   11=GRANITE family (inv_logit_scale),                                *)
(*   12=LLAMA family, 13=QWEN family, 14=DEEPSEEK family,                *)
(*   15=MISTRAL family, 16=COHERE family, 17=PHI family,                 *)
(*   18=GLM family, 19=NEMOTRON family, 20=MINICPM family,               *)
(*   21=MINIMAX family, 22=SWIGLU_CLAMPED (OPENAI_MOE, MINIMAX_M3),      *)
(*   23=FALCON family, 24=HUNYUAN family, 25=EXAONE family,              *)
(*   26=OLMO family, 27=LFM family, 28=BERT family, 29=T5 family,        *)
(*   30=GPT/legacy family, 31=SSM/RWKV/MoE-hybrid family                 *)
(* ===================================================================== *)

(* GELU feed-forward: ids 1, 2 and 5 to 9.  A PLE or AltUp tensor also
   selects it, but not for id 10. *)
Definition loader_use_geglu (arch_id : Z) (has_ple_or_altup : bool) : bool :=
  andb (negb (arch_id =? 10))
    (orb (orb (orb (arch_id =? 1) (arch_id =? 2))
              (andb (5 <=? arch_id) (arch_id <=? 9)))
         has_ple_or_altup).

Definition loader_use_reglu (arch_id : Z) : bool :=
  arch_id =? 3.

Definition loader_use_v_norm (arch_id : Z) : bool :=
  arch_id =? 2.

Definition loader_moe_pre_attn_router (arch_id : Z) : bool :=
  arch_id =? 3.

Definition loader_moe_norm_weights
    (arch_id : Z) (expert_weights_norm has_gate_inp_b has_gate_inp_s : bool) : bool :=
  orb expert_weights_norm (orb has_gate_inp_b (orb has_gate_inp_s (arch_id =? 4))).

(* The source passes an attention scale of 1: ids 2, 6, 7 and 9. *)
Definition loader_attn_scale_is_one (arch_id : Z) (has_altup : bool) : bool :=
  orb (orb (orb (arch_id =? 2) (arch_id =? 6))
           (orb (arch_id =? 7) (arch_id =? 9)))
      has_altup.

(* Token embeddings times sqrt(n_embd): ids 1, 2, 5 and 6. *)
Definition loader_embd_scale_enabled (arch_id : Z) (has_ple_or_altup : bool) : bool :=
  andb (negb (arch_id =? 10))
    (orb (orb (orb (arch_id =? 1) (arch_id =? 2))
              (orb (arch_id =? 5) (arch_id =? 6)))
         has_ple_or_altup).

(* Logit scale divides logits by f_logit_scale instead of multiplying: id 11 (Granite family). *)
Definition loader_inv_logit_scale (arch_id : Z) : bool :=
  arch_id =? 11.

(* Clamped SwiGLU (alpha=1.702, limit=7.0): id 22 (OpenAI-MoE, MiniMax-M3). *)
Definition loader_use_swiglu_clamped (arch_id : Z) : bool :=
  arch_id =? 22.

(* The embedding scale is on only where the GELU feed-forward is on. *)
Theorem loader_embd_scale_implies_geglu : forall a pa,
  loader_embd_scale_enabled a pa = true -> loader_use_geglu a pa = true.
Proof.
  intros a pa. unfold loader_embd_scale_enabled, loader_use_geglu.
  destruct (a =? 10); cbn [negb andb]; [discriminate|].
  destruct pa; [rewrite !orb_true_r; reflexivity|]. rewrite !orb_false_r.
  destruct (Z.eqb_spec a 1); [reflexivity|].
  destruct (Z.eqb_spec a 2); [reflexivity|]. cbn [orb].
  destruct (Z.eqb_spec a 5) as [-> |]; [reflexivity|].
  destruct (Z.eqb_spec a 6) as [-> |]; [reflexivity|]. discriminate.
Qed.

(* Ids 0 to 4 keep the flags they had before ids 5 to 10 existed. *)
Theorem loader_flags_legacy : forall a pa altup,
  0 <= a <= 4 ->
  loader_use_geglu a pa = orb (orb (a =? 1) (a =? 2)) pa /\
  loader_embd_scale_enabled a pa = orb (orb (a =? 1) (a =? 2)) pa /\
  loader_attn_scale_is_one a altup = orb (a =? 2) altup.
Proof.
  intros a pa altup H.
  assert (Ha : a = 0 \/ a = 1 \/ a = 2 \/ a = 3 \/ a = 4) by lia.
  destruct Ha as [-> | [-> | [-> | [-> | ->]]]]; destruct pa, altup; repeat split; reflexivity.
Qed.

Definition loader_kv_src_layer (has_kv : bool) (kv_src l : Z) : Z :=
  if andb (negb has_kv) (andb (0 <=? kv_src) (kv_src <? l))
  then kv_src
  else -1.

Theorem loader_kv_src_valid : forall has_kv kv_src l,
  let res := loader_kv_src_layer has_kv kv_src l in
  res = -1 \/ 0 <= res < l.
Proof.
  intros has_kv kv_src l.
  unfold loader_kv_src_layer.
  destruct has_kv; simpl; [left; reflexivity|].
  destruct (Z.leb_spec 0 kv_src); simpl; [|left; reflexivity].
  destruct (Z.ltb_spec kv_src l); simpl; [right; lia | left; reflexivity].
Qed.

Definition loader_can_left_rot
    (has_ple_or_altup has_post_norm has_laurel has_out_scale embd_div32 : bool) : bool :=
  andb (negb has_ple_or_altup)
    (andb (negb has_post_norm)
      (andb (negb has_laurel)
        (andb (negb has_out_scale) embd_div32))).

(* Router gamma source selector:
   0=NONE, 1=FFN_NORM, 2=PRE_NORM_2, 3=GATE_INP_S *)
Definition loader_router_gamma_sel
    (moe_pre_attn has_gate_inp_s has_pre_norm_2 : bool) : Z :=
  if moe_pre_attn then 0
  else if has_gate_inp_s then 3
  else if has_pre_norm_2 then 2
  else 1.

Theorem loader_router_gamma_sel_bounds : forall a b c,
  0 <= loader_router_gamma_sel a b c <= 3.
Proof.
  intros [] [] []; simpl; lia.
Qed.

(* Role classification precedence over 6-bit name-match mask:
   bit0 (1):  norm/bias     -> 0 (NORM_1D)
   bit1 (2):  altup/ple     -> 2 (ALTUP)
   bit2 (4):  moe/exp       -> 3 (MOE)
   bit3 (8):  embd          -> 4 (EMBED)
   bit4 (16): output/lmhead -> 5 (LMHEAD)
   bit5 (32): lora/laurel   -> 6 (LORA)
   none                     -> 7 (LINEAR_2D) *)
Definition loader_classify_role (n_dims mask : Z) : Z :=
  if negb (n_dims =? 2) then
    if n_dims =? 1 then 0 else 1
  else if negb (Z.land mask 1 =? 0) then 0
  else if negb (Z.land mask 2 =? 0) then 2
  else if negb (Z.land mask 4 =? 0) then 3
  else if negb (Z.land mask 8 =? 0) then 4
  else if negb (Z.land mask 16 =? 0) then 5
  else if negb (Z.land mask 32 =? 0) then 6
  else 7.

Theorem loader_classify_role_bounds : forall n_dims mask,
  0 <= loader_classify_role n_dims mask <= 7.
Proof.
  intros n_dims mask.
  unfold loader_classify_role.
  destruct (n_dims =? 2); simpl.
  - repeat match goal with
    | |- context[if ?c then _ else _] => destruct c
    end; lia.
  - destruct (n_dims =? 1); lia.
Qed.

(* Load-time weight packing mode:
   0=POLY, 1=DIRECT_M9, 2=DIRECT_M7, 3=AMX_M7 *)
Definition loader_pack_mode (B corr_k has_amx_or_vnni n_rows nb : Z) : Z :=
  if orb (n_rows <=? 0) (nb <=? 0) then 0
  else if andb (B =? 7)
               (andb (negb (has_amx_or_vnni =? 0))
                     (andb (16 <=? n_rows) (Z.land n_rows 15 =? 0))) then 3
  else if andb (9 <=? B) (corr_k =? 0) then 1
  else if andb (B =? 7) (corr_k =? 0) then 2
  else 0.

Theorem loader_pack_mode_bounds : forall B corr_k has_amx_or_vnni n_rows nb,
  0 <= loader_pack_mode B corr_k has_amx_or_vnni n_rows nb <= 3.
Proof.
  intros B corr_k has_amx_or_vnni n_rows nb.
  unfold loader_pack_mode.
  repeat match goal with
  | |- context[if ?c then _ else _] => destruct c
  end; lia.
Qed.

Definition loader_swar2_guard (B : Z) : Z :=
  if B <=? 2 then 11 else 12.

Theorem loader_swar2_guard_bounds : forall B,
  11 <= loader_swar2_guard B <= 12.
Proof.
  intros B. unfold loader_swar2_guard. destruct (B <=? 2); lia.
Qed.

Definition loader_corr_pre_sh (nb_pow2 : Z) : Z :=
  if nb_pow2 <=? 32 then 0
  else if nb_pow2 <=? 512 then 4
  else 8.

Theorem loader_corr_pre_sh_bounds : forall nb_pow2,
  0 <= loader_corr_pre_sh nb_pow2 <= 8.
Proof.
  intros nb_pow2. unfold loader_corr_pre_sh.
  destruct (nb_pow2 <=? 32); [lia|].
  destruct (nb_pow2 <=? 512); lia.
Qed.

(* --------------------------------------------------------------------- *)
(* Verified load-time geometry, row_r_bias, and optimal runtime defaults *)
(* --------------------------------------------------------------------- *)

Definition loader_nb (n_cols : Z) : Z :=
  if n_cols <=? 0 then 0 else Z.shiftr (n_cols + 31) 5.

Theorem loader_nb_bounds : forall n_cols,
  0 < n_cols ->
  0 < loader_nb n_cols /\ n_cols <= loader_nb n_cols * 32 /\ loader_nb n_cols * 32 < n_cols + 32.
Proof.
  intros n_cols H. unfold loader_nb.
  replace (n_cols <=? 0) with false by (symmetry; apply Z.leb_gt; lia).
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 5) with 32.
  pose proof (Z.div_mod (n_cols + 31) 32 ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound (n_cols + 31) 32 ltac:(lia)) as Hrm.
  lia.
Qed.

Definition loader_n_rows4 (n_rows : Z) : Z :=
  if n_rows <=? 0 then 0 else Z.shiftl (Z.shiftr (n_rows + 3) 2) 2.

Theorem loader_n_rows4_bounds : forall n_rows,
  0 <= n_rows ->
  n_rows <= loader_n_rows4 n_rows /\ loader_n_rows4 n_rows < n_rows + 4 /\
  Z.modulo (loader_n_rows4 n_rows) 4 = 0.
Proof.
  intros n_rows H. unfold loader_n_rows4.
  destruct (Z.leb_spec n_rows 0) as [Hle|Hgt].
  - assert (n_rows = 0) by lia. subst. repeat split; lia.
  - rewrite Z.shiftl_mul_pow2, Z.shiftr_div_pow2 by lia. change (2 ^ 2) with 4.
    pose proof (Z.div_mod (n_rows + 3) 4 ltac:(lia)) as Hdm.
    pose proof (Z.mod_pos_bound (n_rows + 3) 4 ltac:(lia)) as Hrm.
    repeat split; try lia.
    apply Z.mod_mul; lia.
Qed.

Definition loader_n_panels16 (n_rows : Z) : Z :=
  if n_rows <=? 0 then 0 else Z.shiftr n_rows 4.

Theorem loader_n_panels16_bounds : forall n_rows,
  0 <= n_rows ->
  0 <= loader_n_panels16 n_rows * 16 <= n_rows.
Proof.
  intros n_rows H. unfold loader_n_panels16.
  destruct (Z.leb_spec n_rows 0); [lia|].
  rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 4) with 16.
  pose proof (Z.div_mod n_rows 16 ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound n_rows 16 ltac:(lia)) as Hrm.
  lia.
Qed.

Definition loader_row_r_bias (rw_max sr_r had_r_off : Z) : Z :=
  if orb (rw_max <=? 0) (sr_r <=? 0) then -1000000001
  else (sr_r - 16384) + Z.shiftl (Z.shiftr rw_max 8 - 64) 8 + had_r_off.

Theorem loader_row_r_bias_zero_sentinel : forall rw_max sr_r had_r_off,
  (rw_max <= 0 \/ sr_r <= 0) ->
  loader_row_r_bias rw_max sr_r had_r_off = -1000000001.
Proof.
  intros rw sr ho [H|H]; unfold loader_row_r_bias.
  - replace (rw <=? 0) with true by (symmetry; apply Z.leb_le; lia). reflexivity.
  - replace (sr <=? 0) with true by (symmetry; apply Z.leb_le; lia).
    rewrite orb_true_r. reflexivity.
Qed.

Definition loader_opt_bpw : Z := 7.
Definition loader_opt_kfrac_q8 : Z := 16.
Definition loader_opt_diffusion_blk (non_causal : bool) : Z := if non_causal then 0 else 8.
Definition loader_opt_oracle_refresh (non_causal : bool) : Z := if non_causal then 0 else 1.

Theorem loader_opt_causal_defaults :
  loader_opt_bpw = 7 /\
  loader_opt_kfrac_q8 = 16 /\
  loader_opt_diffusion_blk false = 8 /\
  loader_opt_oracle_refresh false = 1 /\
  loader_opt_diffusion_blk true = 0 /\
  loader_opt_oracle_refresh true = 0.
Proof. repeat split; reflexivity. Qed.
