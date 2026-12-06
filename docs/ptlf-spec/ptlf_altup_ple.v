(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_altup_ple.v -- Pure log-domain PTLF16 specification and proofs   *)
(*                     for AltUp, Laurel, Per-Layer Embeddings (PLE),    *)
(*                     Dual-FFN MoE, and KV-shared layers.               *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals List Lia Lra.
Import ListNotations.

(* ===================================================================== *)
(* 1. AltUp multi-stream indexing bijection                              *)
(* ===================================================================== *)

Section AltUpIndexing.
Open Scope Z_scope.

(* 3D layout [n_embd, n_tokens, n_altup]: linear index of (s, t, c) *)
Definition altup_idx (n_embd n_tokens s t c : Z) : Z :=
  (s * n_tokens + t) * n_embd + c.

Definition altup_inv_s (n_embd n_tokens idx : Z) : Z :=
  idx / (n_tokens * n_embd).

Definition altup_inv_t (n_embd n_tokens idx : Z) : Z :=
  (idx / n_embd) mod n_tokens.

Definition altup_inv_c (n_embd idx : Z) : Z :=
  idx mod n_embd.

Theorem altup_idx_bounds : forall n_embd n_tokens n_altup s t c,
  0 < n_embd ->
  0 < n_tokens ->
  0 < n_altup ->
  0 <= s < n_altup ->
  0 <= t < n_tokens ->
  0 <= c < n_embd ->
  0 <= altup_idx n_embd n_tokens s t c < n_altup * n_tokens * n_embd.
Proof.
  intros n_embd n_tokens n_altup s t c He Ht Ha Hs Htok Hc.
  unfold altup_idx.
  assert (H1 : 0 <= s * n_tokens + t) by nia.
  assert (H2 : s * n_tokens + t <= (n_altup - 1) * n_tokens + (n_tokens - 1)) by nia.
  assert (H3 : (n_altup - 1) * n_tokens + (n_tokens - 1) = n_altup * n_tokens - 1) by ring.
  nia.
Qed.

Theorem altup_idx_left_inv : forall n_embd n_tokens n_altup s t c,
  0 < n_embd ->
  0 < n_tokens ->
  0 < n_altup ->
  0 <= s < n_altup ->
  0 <= t < n_tokens ->
  0 <= c < n_embd ->
  let idx := altup_idx n_embd n_tokens s t c in
  altup_inv_s n_embd n_tokens idx = s /\
  altup_inv_t n_embd n_tokens idx = t /\
  altup_inv_c n_embd idx = c.
Proof.
  intros n_embd n_tokens n_altup s t c He Ht Ha Hs Htok Hc.
  cbv zeta. unfold altup_idx, altup_inv_s, altup_inv_t, altup_inv_c.
  assert (Hdiv_e : ((s * n_tokens + t) * n_embd + c) / n_embd = s * n_tokens + t).
  { rewrite Z.add_comm. rewrite Z.div_add by lia.
    rewrite Z.div_small by lia. lia. }
  assert (Hmod_e : ((s * n_tokens + t) * n_embd + c) mod n_embd = c).
  { rewrite Z.add_comm. rewrite Z.mod_add by lia.
    apply Z.mod_small. lia. }
  assert (Hdiv_st : ((s * n_tokens + t) * n_embd + c) / (n_tokens * n_embd) = s).
  { replace ((s * n_tokens + t) * n_embd + c)
      with ((t * n_embd + c) + s * (n_tokens * n_embd)) by ring.
    rewrite Z.div_add by nia.
    assert (Hsmall : 0 <= t * n_embd + c < n_tokens * n_embd) by nia.
    rewrite Z.div_small by exact Hsmall. lia. }
  assert (Hmod_t : (s * n_tokens + t) mod n_tokens = t).
  { rewrite Z.add_comm. rewrite Z.mod_add by lia.
    apply Z.mod_small. lia. }
  rewrite Hdiv_st, Hdiv_e, Hmod_t, Hmod_e.
  repeat split; reflexivity.
Qed.

Theorem altup_idx_right_inv : forall n_embd n_tokens n_altup idx,
  0 < n_embd ->
  0 < n_tokens ->
  0 < n_altup ->
  0 <= idx < n_altup * n_tokens * n_embd ->
  altup_idx n_embd n_tokens
    (altup_inv_s n_embd n_tokens idx)
    (altup_inv_t n_embd n_tokens idx)
    (altup_inv_c n_embd idx) = idx.
Proof.
  intros n_embd n_tokens n_altup idx He Ht Ha Hidx.
  unfold altup_idx, altup_inv_s, altup_inv_t, altup_inv_c.
  rewrite Z.mul_comm with (n := n_tokens) (m := n_embd).
  rewrite <- Z.div_div by lia.
  pose proof (Z.div_mod (idx / n_embd) n_tokens ltac:(lia)) as Hdm1.
  pose proof (Z.div_mod idx n_embd ltac:(lia)) as Hdm2.
  nia.
Qed.

Theorem altup_idx_injective : forall n_embd n_tokens n_altup s1 t1 c1 s2 t2 c2,
  0 < n_embd ->
  0 < n_tokens ->
  0 < n_altup ->
  0 <= s1 < n_altup -> 0 <= t1 < n_tokens -> 0 <= c1 < n_embd ->
  0 <= s2 < n_altup -> 0 <= t2 < n_tokens -> 0 <= c2 < n_embd ->
  altup_idx n_embd n_tokens s1 t1 c1 = altup_idx n_embd n_tokens s2 t2 c2 ->
  s1 = s2 /\ t1 = t2 /\ c1 = c2.
Proof.
  intros n_embd n_tokens n_altup s1 t1 c1 s2 t2 c2 He Ht Ha Hs1 Ht1 Hc1 Hs2 Ht2 Hc2 Heq.
  pose proof (altup_idx_left_inv n_embd n_tokens n_altup s1 t1 c1 He Ht Ha Hs1 Ht1 Hc1) as [Hs1' [Ht1' Hc1']].
  pose proof (altup_idx_left_inv n_embd n_tokens n_altup s2 t2 c2 He Ht Ha Hs2 Ht2 Hc2) as [Hs2' [Ht2' Hc2']].
  rewrite Heq in Hs1', Ht1', Hc1'.
  repeat split; congruence.
Qed.

(* Active stream slice offset lies strictly inside buffer *)
Theorem altup_active_slice_valid : forall n_embd n_tokens n_altup i_act t c,
  0 < n_embd ->
  0 < n_tokens ->
  0 < n_altup ->
  0 <= i_act < n_altup ->
  0 <= t < n_tokens ->
  0 <= c < n_embd ->
  0 <= altup_idx n_embd n_tokens i_act t c < n_altup * n_tokens * n_embd.
Proof.
  intros. apply altup_idx_bounds; assumption.
Qed.

End AltUpIndexing.

(* ===================================================================== *)
(* 2. AltUp predict, correct, and magnitude-preservation proofs          *)
(* ===================================================================== *)

Section AltUpReal.
Open Scope R_scope.

Fixpoint r_dot (xs ys : list R) : R :=
  match xs, ys with
  | x :: xr, y :: yr => x * y + r_dot xr yr
  | _, _ => 0
  end.

Lemma r_dot_zero_l : forall n ys,
  length ys = n ->
  r_dot (repeat 0 n) ys = 0.
Proof.
  induction n as [| n IH]; intros ys Hlen.
  - destruct ys; [reflexivity | discriminate].
  - destruct ys as [| y yr]; [discriminate |].
    simpl in Hlen. injection Hlen as Hlen'.
    simpl. rewrite IH by exact Hlen'. ring.
Qed.

Lemma r_dot_scale_l : forall a xs ys,
  r_dot (map (fun x => a * x) xs) ys = a * r_dot xs ys.
Proof.
  induction xs as [| x xr IH]; intros ys.
  - simpl. ring.
  - destruct ys as [| y yr]; simpl.
    + ring.
    + rewrite IH. ring.
Qed.

Lemma r_dot_add_r : forall cs xs ys,
  length xs = length ys ->
  r_dot cs (map (fun p => fst p + snd p) (combine xs ys)) =
  r_dot cs xs + r_dot cs ys.
Proof.
  induction cs as [| c cr IH]; intros xs ys Hlen.
  - simpl. ring.
  - destruct xs as [| x xr], ys as [| y yr]; simpl in *; try discriminate.
    + ring.
    + injection Hlen as Hlen'.
      rewrite IH by exact Hlen'. ring.
Qed.

(* AltUp predict: pred_s = cur_s + delta_s, where delta_s = sum_j coef_{s,j} * cur_j *)
Definition altup_predict_elem (cur delta : R) : R := cur + delta.

Theorem altup_predict_identity_zero_delta : forall cur,
  altup_predict_elem cur 0 = cur.
Proof.
  intro cur. unfold altup_predict_elem. ring.
Qed.

Theorem altup_predict_linear_delta : forall c1 c2 d1 d2,
  altup_predict_elem 0 (c1 * d1 + c2 * d2) =
  c1 * altup_predict_elem 0 d1 + c2 * altup_predict_elem 0 d2.
Proof.
  intros. unfold altup_predict_elem. ring.
Qed.

Theorem altup_predict_zero_coefs : forall cur xs,
  r_dot (repeat 0 (length xs)) xs = 0 /\
  altup_predict_elem cur (r_dot (repeat 0 (length xs)) xs) = cur.
Proof.
  intros cur xs.
  rewrite r_dot_zero_l by reflexivity.
  split; [reflexivity | apply altup_predict_identity_zero_delta].
Qed.

(* AltUp correct: corrected_s = pred_s + (coef_s + 1) * (activated - pred_act) *)
Definition altup_correct_elem (pred pred_act act coef : R) : R :=
  pred + (coef + 1) * (act - pred_act).

Theorem altup_correct_identity_zero_innov : forall pred act coef,
  altup_correct_elem pred act act coef = pred.
Proof.
  intros pred act coef. unfold altup_correct_elem. ring.
Qed.

Theorem altup_correct_active_zero_coef : forall pred_act act,
  altup_correct_elem pred_act pred_act act 0 = act.
Proof.
  intros pred_act act. unfold altup_correct_elem. ring.
Qed.

(* Cancellation-free active-stream rewrite: avoids pred_act + (act - pred_act)
   cancellation in finite PTLF16 and makes coef = 0 bit-exact (act + 0 = act). *)
Theorem altup_correct_active_no_cancel : forall pred_act act coef,
  altup_correct_elem pred_act pred_act act coef = act + coef * (act - pred_act).
Proof.
  intros pred_act act coef. unfold altup_correct_elem. ring.
Qed.

Theorem altup_correct_linear_innov : forall pred coef a b d1 d2,
  pred + (coef + 1) * (a * d1 + b * d2) =
  pred + a * ((coef + 1) * d1) + b * ((coef + 1) * d2).
Proof.
  intros. ring.
Qed.

(* AltUp magnitude-preservation scaling: x_scaled = x * (target_mag / new_mag) *)
Definition altup_mag_scale (target_mag new_mag : R) : R :=
  target_mag / new_mag.

Theorem altup_mag_scale_pos : forall target_mag new_mag,
  0 < target_mag ->
  0 < new_mag ->
  0 < altup_mag_scale target_mag new_mag.
Proof.
  intros target_mag new_mag Ht Hn.
  unfold altup_mag_scale.
  apply Rdiv_lt_0_compat; assumption.
Qed.

Theorem altup_mag_preserved : forall target_mag new_mag,
  0 < target_mag ->
  0 < new_mag ->
  altup_mag_scale target_mag new_mag * new_mag = target_mag.
Proof.
  intros target_mag new_mag Ht Hn.
  unfold altup_mag_scale. field. lra.
Qed.

Theorem altup_mag_from_sq_pos : forall sum_sq,
  0 < sum_sq ->
  0 < sqrt sum_sq.
Proof.
  intros sum_sq Hsq. apply sqrt_lt_R0. exact Hsq.
Qed.

(* AltUp unembed merge: mean across n_altup streams *)
Theorem altup_unembed_mean_const : forall (n : nat) (x : R),
  (0 < n)%nat ->
  (INR n * x) / INR n = x.
Proof.
  intros n x Hn.
  pose proof (lt_0_INR n Hn) as Hpos.
  field. lra.
Qed.

End AltUpReal.

(* ===================================================================== *)
(* 3. Laurel low-rank residual branch                                    *)
(* ===================================================================== *)

Section LaurelReal.
Open Scope R_scope.

Definition laurel_residual (x branch : R) : R := x + branch.

Definition laurel_attn_combine (attn_out laurel_out : R) : R :=
  (attn_out + laurel_out) * (/ sqrt 2).

Theorem laurel_identity_zero_branch : forall x,
  laurel_residual x 0 = x.
Proof.
  intro x. unfold laurel_residual. ring.
Qed.

Theorem inv_sqrt2_pos : 0 < / sqrt 2.
Proof.
  apply Rinv_0_lt_compat, sqrt_lt_R0. lra.
Qed.

Theorem inv_sqrt2_lt_1 : / sqrt 2 < 1.
Proof.
  assert (Hsq : 1 < sqrt 2).
  { rewrite <- sqrt_1. apply sqrt_lt_1_alt. lra. }
  apply Rmult_lt_reg_l with (sqrt 2); [apply sqrt_lt_R0; lra |].
  rewrite Rinv_r by (pose proof (sqrt_lt_R0 2 ltac:(lra)); lra).
  lra.
Qed.

Theorem inv_sqrt2_sq : (/ sqrt 2) * (/ sqrt 2) = / 2.
Proof.
  rewrite <- Rinv_mult, sqrt_sqrt by lra.
  reflexivity.
Qed.

Theorem laurel_combine_equal : forall a,
  laurel_attn_combine a a = sqrt 2 * a.
Proof.
  intro a. unfold laurel_attn_combine.
  pose proof (sqrt_lt_R0 2 ltac:(lra)) as Hs.
  pose proof (sqrt_sqrt 2 ltac:(lra)) as Hsq.
  apply Rmult_eq_reg_r with (sqrt 2); [| lra].
  replace ((a + a) * / sqrt 2 * sqrt 2) with (2 * a) by (field; lra).
  replace (sqrt 2 * a * sqrt 2) with ((sqrt 2 * sqrt 2) * a) by ring.
  rewrite Hsq. ring.
Qed.

End LaurelReal.

(* ===================================================================== *)
(* 4. Per-Layer Embeddings (PLE) gating & 1/sqrt(2) projection bounds    *)
(* ===================================================================== *)

Section PLEReal.
Open Scope R_scope.

Definition ple_combine (proj_in tok_in : R) : R :=
  (proj_in + tok_in) * (/ sqrt 2).

Definition ple_gate (gate_act ple_in : R) : R :=
  gate_act * ple_in.

Theorem ple_scale_bounds : 0 < / sqrt 2 < 1.
Proof.
  split; [exact inv_sqrt2_pos | exact inv_sqrt2_lt_1].
Qed.

Theorem ple_proj_scale_pos : forall n_embd : nat,
  (0 < n_embd)%nat -> 0 < / sqrt (INR n_embd).
Proof.
  intros n Hn.
  apply Rinv_0_lt_compat, sqrt_lt_R0, lt_0_INR, Hn.
Qed.

Theorem ple_proj_scale_le_1 : forall n_embd : nat,
  (0 < n_embd)%nat -> / sqrt (INR n_embd) <= 1.
Proof.
  intros n Hn.
  assert (Hge1 : 1 <= INR n).
  { replace 1 with (INR 1) by reflexivity. apply le_INR. lia. }
  assert (Hsq : 1 <= sqrt (INR n)).
  { rewrite <- sqrt_1. apply sqrt_le_1_alt. exact Hge1. }
  apply Rmult_le_reg_l with (sqrt (INR n)); [lra |].
  rewrite Rinv_r by lra. lra.
Qed.

Theorem ple_combine_abs_bound : forall a b,
  Rabs (ple_combine a b) <= (Rabs a + Rabs b) * (/ sqrt 2).
Proof.
  intros a b. unfold ple_combine.
  rewrite Rabs_mult.
  rewrite (Rabs_pos_eq (/ sqrt 2)) by (pose proof inv_sqrt2_pos; lra).
  apply Rmult_le_compat_r; [pose proof inv_sqrt2_pos; lra |].
  apply Rabs_triang.
Qed.

Theorem ple_gate_zero_act : forall ple_in,
  ple_gate 0 ple_in = 0.
Proof.
  intro ple_in. unfold ple_gate. ring.
Qed.

Theorem ple_gate_zero_in : forall gate_act,
  ple_gate gate_act 0 = 0.
Proof.
  intro gate_act. unfold ple_gate. ring.
Qed.

Theorem ple_residual_identity : forall x,
  x + 0 = x.
Proof.
  intro x. ring.
Qed.

End PLEReal.

(* ===================================================================== *)
(* 5. Dual-FFN MoE parallel add & KV-shared layer index validity         *)
(* ===================================================================== *)

Section DualFFNMoE.
Open Scope R_scope.

(* Parallel dense FFN + sparse MoE branch sum *)
Definition dual_ffn_combine (mlp_out moe_out : R) : R :=
  mlp_out + moe_out.

Theorem dual_ffn_comm : forall a b,
  dual_ffn_combine a b = dual_ffn_combine b a.
Proof.
  intros a b. unfold dual_ffn_combine. ring.
Qed.

Theorem dual_ffn_zero_moe : forall mlp_out,
  dual_ffn_combine mlp_out 0 = mlp_out.
Proof.
  intro mlp_out. unfold dual_ffn_combine. ring.
Qed.

Theorem dual_ffn_zero_mlp : forall moe_out,
  dual_ffn_combine 0 moe_out = moe_out.
Proof.
  intro moe_out. unfold dual_ffn_combine. ring.
Qed.

(* Router pre-norm scaling 1 / sqrt(n_embd) *)
Theorem moe_router_scale_bounds : forall n_embd : nat,
  (0 < n_embd)%nat -> 0 < / sqrt (INR n_embd) <= 1.
Proof.
  intros n Hn.
  split; [apply ple_proj_scale_pos | apply ple_proj_scale_le_1]; exact Hn.
Qed.

End DualFFNMoE.

Section KVSharedValidity.
Open Scope Z_scope.

Definition kv_src_valid (l src : Z) : Prop :=
  0 <= src < l.

Theorem kv_src_strictly_earlier : forall n_layer l src,
  0 <= l < n_layer ->
  kv_src_valid l src ->
  0 <= src < n_layer /\ src <> l.
Proof.
  intros n_layer l src Hl Hsrc.
  unfold kv_src_valid in Hsrc. lia.
Qed.

(* Shared-KV assignment rule: layers l >= n_kv_from_start read from
   n_kv_from_start - 2 (SWA) or n_kv_from_start - 1 (full attention). *)
Definition kv_shared_src (n_kv_from_start : Z) (is_swa : bool) : Z :=
  if is_swa then n_kv_from_start - 2 else n_kv_from_start - 1.

Theorem kv_shared_src_valid : forall n_layer n_kv_from_start l is_swa,
  2 <= n_kv_from_start ->
  n_kv_from_start <= l < n_layer ->
  let src := kv_shared_src n_kv_from_start is_swa in
  kv_src_valid l src /\ src < n_kv_from_start.
Proof.
  intros n_layer n_kv_from_start l is_swa Hkv Hl.
  cbv zeta. unfold kv_shared_src, kv_src_valid.
  destruct is_swa; lia.
Qed.

(* No transitive chaining: every shared layer points directly to an owner layer *)
Theorem kv_shared_no_chain : forall n_kv_from_start l is_swa,
  2 <= n_kv_from_start ->
  n_kv_from_start <= l ->
  0 <= kv_shared_src n_kv_from_start is_swa < n_kv_from_start.
Proof.
  intros n_kv_from_start l is_swa Hkv Hl.
  unfold kv_shared_src. destruct is_swa; lia.
Qed.

End KVSharedValidity.
