(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_radix_kv_altup.v -- Formal Coq/Rocq derivation mapping           *)
(* Radix Prefix KV Attention (ptlf_radix_kv.v) to:                       *)
(*   1. Laurel low-rank residual branch: W_R (phi (W_L q))               *)
(*   2. AltUp predict-correct stream updates (ptlf_altup_ple.v)          *)
(*                                                                       *)
(* Zero Admitted, zero Axioms.                                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_radix_kv ptlf_altup_ple.
Import ListNotations.

Open Scope R_scope.

(* --------------------------------------------------------------------- *)
(* 0. Real list sum and positive-weight helpers                          *)
(* --------------------------------------------------------------------- *)

Fixpoint r_sum (xs : list R) : R :=
  match xs with
  | [] => 0
  | x :: xr => x + r_sum xr
  end.

Lemma r_sum_app : forall xs ys,
  r_sum (xs ++ ys) = r_sum xs + r_sum ys.
Proof.
  induction xs as [| x xr IH]; intro ys; simpl.
  - ring.
  - rewrite IH. ring.
Qed.

Lemma r_dot_app : forall xs1 xs2 ys1 ys2,
  length xs1 = length ys1 ->
  r_dot (xs1 ++ xs2) (ys1 ++ ys2) = r_dot xs1 ys1 + r_dot xs2 ys2.
Proof.
  induction xs1 as [| x xr IH]; intros xs2 ys1 ys2 Hlen;
    destruct ys1 as [| y yr]; simpl in *; try discriminate.
  - ring.
  - injection Hlen as Hlen'.
    rewrite IH by exact Hlen'. ring.
Qed.

Lemma r_sum_nonneg : forall xs,
  Forall (fun x => 0 <= x) xs ->
  0 <= r_sum xs.
Proof.
  induction xs as [| x xr IH]; intros Hall; simpl.
  - lra.
  - inversion Hall; subst. specialize (IH H2). lra.
Qed.

Lemma r_sum_pos_of_pos : forall xs,
  xs <> [] ->
  Forall (fun x => 0 < x) xs ->
  0 < r_sum xs.
Proof.
  induction xs as [| x xr IH]; intros Hne Hall; [contradiction |].
  inversion Hall; subst. simpl.
  destruct xr as [| y yr].
  - simpl. lra.
  - assert (Hsub : 0 < r_sum (y :: yr)).
    { apply IH; [discriminate | exact H2]. }
    lra.
Qed.

(* ===================================================================== *)
(* 1. Radix KV Attention as a Laurel Low-Rank Residual Branch            *)
(* ===================================================================== *)
(*                                                                       *)
(* Given cached prefix keys K = [k_0; ...; k_{L-1}] (W_L) and values     *)
(* V = [v_0; ...; v_{L-1}] (W_R), scaled dot-product attention is:       *)
(*   h_c = scale * <k_c, q>            (left projection W_L q)           *)
(*   w_c = exp(h_c)                    (unnormalized bottleneck weights) *)
(*   p_c = w_c / sum_j w_j             (softmax bottleneck phi(W_L q))   *)
(*   y   = sum_c p_c * v_c = <p, V>    (right projection W_R phi(W_L q)) *)
(* ===================================================================== *)

Definition kv_left_proj (K : list (list R)) (scale : R) (q : list R) : list R :=
  map (fun k => scale * r_dot k q) K.

Definition kv_unnorm_weights (K : list (list R)) (scale : R) (q : list R) : list R :=
  map exp (kv_left_proj K scale q).

Definition kv_denom (K : list (list R)) (scale : R) (q : list R) : R :=
  r_sum (kv_unnorm_weights K scale q).

Definition kv_unnorm_num (K : list (list R)) (V : list R) (scale : R) (q : list R) : R :=
  r_dot (kv_unnorm_weights K scale q) V.

Definition kv_softmax_weights (K : list (list R)) (scale : R) (q : list R) : list R :=
  let ws := kv_unnorm_weights K scale q in
  let Z  := r_sum ws in
  map (fun w => w / Z) ws.

(* Laurel low-rank bottleneck: W_R (phi (W_L q)) *)
Definition laurel_kv_branch (K : list (list R)) (V : list R) (scale : R) (q : list R) : R :=
  r_dot (kv_softmax_weights K scale q) V.

(* Direct ratio form of causal KV attention: N / Z *)
Definition kv_attn_ratio (K : list (list R)) (V : list R) (scale : R) (q : list R) : R :=
  kv_unnorm_num K V scale q / kv_denom K scale q.

Lemma kv_unnorm_weights_pos : forall K scale q,
  Forall (fun w => 0 < w) (kv_unnorm_weights K scale q).
Proof.
  induction K as [| k kr IH]; intros scale q; simpl.
  - constructor.
  - constructor; [apply exp_pos | apply IH].
Qed.

Lemma kv_denom_pos : forall K scale q,
  K <> [] ->
  0 < kv_denom K scale q.
Proof.
  intros K scale q Hne. unfold kv_denom.
  apply r_sum_pos_of_pos.
  - unfold kv_unnorm_weights, kv_left_proj. destruct K; [contradiction | discriminate].
  - apply kv_unnorm_weights_pos.
Qed.

Lemma r_dot_div_const_l : forall Z ws V,
  Z <> 0 ->
  r_dot (map (fun w => w / Z) ws) V = r_dot ws V / Z.
Proof.
  intros Z ws V HZ.
  replace (map (fun w => w / Z) ws) with (map (fun w => (/ Z) * w) ws).
  - rewrite r_dot_scale_l. field. exact HZ.
  - induction ws as [| w wr IH]; simpl; [reflexivity |].
    f_equal; [field; exact HZ | exact IH].
Qed.

(* Theorem 1: Causal KV attention is identically a Laurel low-rank branch W_R (phi (W_L q)). *)
Theorem kv_attn_is_laurel_branch : forall K V scale q,
  K <> [] ->
  kv_attn_ratio K V scale q = laurel_kv_branch K V scale q.
Proof.
  intros K V scale q Hne.
  unfold kv_attn_ratio, laurel_kv_branch, kv_softmax_weights, kv_unnorm_num, kv_denom.
  pose proof (kv_denom_pos K scale q Hne) as Hpos.
  unfold kv_denom in Hpos.
  rewrite r_dot_div_const_l by lra.
  reflexivity.
Qed.

Lemma kv_unnorm_weights_app : forall Kp Ks scale q,
  kv_unnorm_weights (Kp ++ Ks) scale q =
  kv_unnorm_weights Kp scale q ++ kv_unnorm_weights Ks scale q.
Proof.
  intros Kp Ks scale q.
  unfold kv_unnorm_weights, kv_left_proj.
  rewrite !map_app. reflexivity.
Qed.

Lemma kv_denom_app : forall Kp Ks scale q,
  kv_denom (Kp ++ Ks) scale q = kv_denom Kp scale q + kv_denom Ks scale q.
Proof.
  intros Kp Ks scale q.
  unfold kv_denom. rewrite kv_unnorm_weights_app, r_sum_app. reflexivity.
Qed.

Lemma kv_unnorm_num_app : forall Kp Ks Vp Vs scale q,
  length Kp = length Vp ->
  kv_unnorm_num (Kp ++ Ks) (Vp ++ Vs) scale q =
  kv_unnorm_num Kp Vp scale q + kv_unnorm_num Ks Vs scale q.
Proof.
  intros Kp Ks Vp Vs scale q Hlen.
  unfold kv_unnorm_num.
  rewrite kv_unnorm_weights_app.
  apply r_dot_app.
  unfold kv_unnorm_weights, kv_left_proj. rewrite !length_map. exact Hlen.
Qed.

(* Theorem 2: Radix prefix-split attention is an exact convex combination of
   the cached prefix Laurel branch and the active suffix Laurel branch. *)
Theorem radix_prefix_split_laurel_sum : forall Kp Ks Vp Vs scale q,
  Kp <> [] ->
  Ks <> [] ->
  length Kp = length Vp ->
  let Zp := kv_denom Kp scale q in
  let Zs := kv_denom Ks scale q in
  laurel_kv_branch (Kp ++ Ks) (Vp ++ Vs) scale q =
  (Zp / (Zp + Zs)) * laurel_kv_branch Kp Vp scale q +
  (Zs / (Zp + Zs)) * laurel_kv_branch Ks Vs scale q.
Proof.
  intros Kp Ks Vp Vs scale q Hp Hs Hlen Zp Zs.
  assert (Hps : Kp ++ Ks <> []) by (destruct Kp; [contradiction | discriminate]).
  rewrite <- !kv_attn_is_laurel_branch by assumption.
  unfold kv_attn_ratio.
  rewrite kv_unnorm_num_app by exact Hlen.
  rewrite kv_denom_app.
  pose proof (kv_denom_pos Kp scale q Hp) as HZp.
  pose proof (kv_denom_pos Ks scale q Hs) as HZs.
  fold Zp in HZp. fold Zs in HZs. fold Zp Zs.
  field. split; [lra | split; lra].
Qed.

(* Theorem 3: Empty suffix reduces identically to the cached prefix Laurel branch. *)
Theorem radix_laurel_empty_suffix : forall Kp Vp scale q,
  laurel_kv_branch (Kp ++ []) (Vp ++ []) scale q = laurel_kv_branch Kp Vp scale q.
Proof.
  intros Kp Vp scale q. rewrite !app_nil_r. reflexivity.
Qed.

(* ===================================================================== *)
(* 2. Incremental Radix KV Decode as an AltUp Correct Update             *)
(* ===================================================================== *)
(*                                                                       *)
(* Appending token (w_new, v_new) to a prefix state (y_prev = N/Z, Z):   *)
(*   y_new = (N + w_new * v_new) / (Z + w_new)                           *)
(*         = y_prev + (w_new / (Z + w_new)) * (v_new - y_prev)           *)
(*         = altup_correct_elem y_prev y_prev v_new coef                 *)
(* where coef = w_new / (Z + w_new) - 1  so  coef + 1 = w_new/(Z+w_new). *)
(* ===================================================================== *)

Definition kv_altup_coef (Z_prev w_new : R) : R :=
  w_new / (Z_prev + w_new) - 1.

Theorem kv_altup_coef_bounds : forall Z_prev w_new,
  0 < Z_prev ->
  0 < w_new ->
  -1 < kv_altup_coef Z_prev w_new < 0 /\
  0 < kv_altup_coef Z_prev w_new + 1 < 1.
Proof.
  intros Z_prev w_new HZ Hw.
  unfold kv_altup_coef.
  assert (Hpos : 0 < w_new / (Z_prev + w_new)).
  { apply Rdiv_lt_0_compat; lra. }
  assert (Hlt1 : w_new / (Z_prev + w_new) < 1).
  { apply Rmult_lt_reg_r with (Z_prev + w_new); [lra |].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra. }
  lra.
Qed.

(* Theorem 4: One incremental tg decode step is IDENTICAL to altup_correct_elem. *)
Theorem radix_kv_step_is_altup_correct : forall N Z w v,
  0 < Z ->
  0 <= w ->
  (N + w * v) / (Z + w) =
  altup_correct_elem (N / Z) (N / Z) v (kv_altup_coef Z w).
Proof.
  intros N Z w v HZ Hw.
  unfold altup_correct_elem, kv_altup_coef.
  field. split; lra.
Qed.

(* Theorem 5: Zero new-token weight gives identity (coef = -1, gate = 0). *)
Theorem radix_kv_zero_weight_identity : forall y Z v,
  0 < Z ->
  altup_correct_elem y y v (kv_altup_coef Z 0) = y.
Proof.
  intros y Z v HZ.
  unfold altup_correct_elem, kv_altup_coef.
  field. lra.
Qed.

(* Cancellation-free direct-alpha parameterization: avoids (w/(Z+w) - 1) + 1
   underflow to 0 in PTLF16 when Z > 1120 * w during long-context decode. *)
Definition kv_altup_alpha (Z_prev w_new : R) : R :=
  w_new / (Z_prev + w_new).

Theorem kv_altup_alpha_bounds : forall Z_prev w_new,
  0 < Z_prev ->
  0 < w_new ->
  0 < kv_altup_alpha Z_prev w_new < 1.
Proof.
  intros Z_prev w_new HZ Hw.
  unfold kv_altup_alpha.
  split.
  - apply Rdiv_lt_0_compat; lra.
  - apply Rmult_lt_reg_r with (Z_prev + w_new); [lra |].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra.
Qed.

Theorem radix_kv_step_alpha_exact : forall N Z w v,
  0 < Z ->
  0 <= w ->
  (N + w * v) / (Z + w) =
  (N / Z) + kv_altup_alpha Z w * (v - N / Z).
Proof.
  intros N Z w v HZ Hw.
  unfold kv_altup_alpha.
  field. split; lra.
Qed.

(* Theorem 6: Merging an entire radix suffix chunk (Ks, Vs) into a cached prefix
   (Kp, Vp) is a SINGLE altup_correct_elem step where:
     pred = pred_act = laurel_kv_branch Kp Vp scale q,
     act             = laurel_kv_branch Ks Vs scale q,
     coef            = kv_altup_coef (kv_denom Kp scale q) (kv_denom Ks scale q). *)
Theorem radix_kv_prefix_merge_is_altup_correct : forall Kp Ks Vp Vs scale q,
  Kp <> [] ->
  Ks <> [] ->
  length Kp = length Vp ->
  let yp := laurel_kv_branch Kp Vp scale q in
  let ys := laurel_kv_branch Ks Vs scale q in
  let Zp := kv_denom Kp scale q in
  let Zs := kv_denom Ks scale q in
  laurel_kv_branch (Kp ++ Ks) (Vp ++ Vs) scale q =
  altup_correct_elem yp yp ys (kv_altup_coef Zp Zs).
Proof.
  intros Kp Ks Vp Vs scale q Hp Hs Hlen yp ys Zp Zs.
  rewrite radix_prefix_split_laurel_sum by assumption.
  fold yp ys Zp Zs.
  unfold altup_correct_elem, kv_altup_coef.
  pose proof (kv_denom_pos Kp scale q Hp) as HZp.
  pose proof (kv_denom_pos Ks scale q Hs) as HZs.
  fold Zp in HZp. fold Zs in HZs.
  field. lra.
Qed.

(* ===================================================================== *)
(* 3. Multi-Step Online Radix Decode = Iterated AltUp Correct            *)
(* ===================================================================== *)

Fixpoint altup_kv_fold (y Z : R) (steps : list (R * R)) : R * R :=
  match steps with
  | [] => (y, Z)
  | (w, v) :: rest =>
      let y' := altup_correct_elem y y v (kv_altup_coef Z w) in
      altup_kv_fold y' (Z + w) rest
  end.

Fixpoint steps_num (steps : list (R * R)) : R :=
  match steps with
  | [] => 0
  | (w, v) :: rest => w * v + steps_num rest
  end.

Fixpoint steps_den (steps : list (R * R)) : R :=
  match steps with
  | [] => 0
  | (w, _) :: rest => w + steps_den rest
  end.

(* Theorem 7: Iterating altup_correct_elem over any suffix of nonneg-weight
   tokens computes the EXACT full causal attention output (N0 + sum w_i v_i) / (Z0 + sum w_i). *)
Theorem altup_kv_fold_exact : forall steps N0 Z0,
  0 < Z0 ->
  Forall (fun p => 0 <= fst p) steps ->
  altup_kv_fold (N0 / Z0) Z0 steps =
  ((N0 + steps_num steps) / (Z0 + steps_den steps), Z0 + steps_den steps).
Proof.
  induction steps as [| [w v] rest IH]; intros N0 Z0 HZ0 Hall; simpl.
  - f_equal; [field; lra | ring].
  - inversion Hall as [| ? ? Hw Hrest]; subst. simpl in Hw.
    rewrite <- radix_kv_step_is_altup_correct by assumption.
    rewrite IH by (lra || exact Hrest).
    f_equal; [f_equal; ring | ring].
Qed.

(* ===================================================================== *)
(* 4. Multi-Stream Radix Bank as AltUp Predict + Correct                 *)
(* ===================================================================== *)
(*                                                                       *)
(* Given S cached radix prefix streams (N_s / Z_s, Z_s) for s = 0..S-1:  *)
(*   - AltUp Predict mixes the S streams with router weights Z_s/sum(Z)  *)
(*   - AltUp Correct incorporates the new token (w_t, v_t)               *)
(* ===================================================================== *)

Definition radix_bank_predict (ys Zs : list R) : R :=
  let Ztot := r_sum Zs in
  altup_predict_elem 0 (r_dot (map (fun z => z / Ztot) Zs) ys).

Lemma r_dot_z_div_y : forall Ns Zs,
  length Ns = length Zs ->
  Forall (fun z => 0 < z) Zs ->
  r_dot Zs (map (fun p => fst p / snd p) (combine Ns Zs)) = r_sum Ns.
Proof.
  induction Ns as [| n nr IH]; intros Zs Hlen Hpos;
    destruct Zs as [| z zr]; simpl in *; try discriminate.
  - reflexivity.
  - injection Hlen as Hlen'.
    inversion Hpos as [| ? ? Hz Hzr]; subst.
    rewrite IH by assumption.
    field. lra.
Qed.

(* Theorem 8: Multi-stream AltUp Predict over S radix KV streams equals
   the exact pooled causal attention output (sum N_s) / (sum Z_s). *)
Theorem radix_bank_predict_exact : forall Ns Zs,
  Zs <> [] ->
  length Ns = length Zs ->
  Forall (fun z => 0 < z) Zs ->
  let ys := map (fun p => fst p / snd p) (combine Ns Zs) in
  radix_bank_predict ys Zs = r_sum Ns / r_sum Zs.
Proof.
  intros Ns Zs Hne Hlen Hpos ys.
  unfold radix_bank_predict, altup_predict_elem.
  pose proof (r_sum_pos_of_pos Zs Hne Hpos) as HZtot.
  rewrite r_dot_div_const_l by lra.
  unfold ys.
  rewrite r_dot_z_div_y by assumption.
  ring.
Qed.

(* Theorem 9: Full AltUp Predict + Correct over S radix streams + new token (w_t, v_t)
   equals exact attention over all S streams plus token t. *)
Theorem radix_bank_predict_then_correct_exact : forall Ns Zs w_t v_t,
  Zs <> [] ->
  length Ns = length Zs ->
  Forall (fun z => 0 < z) Zs ->
  0 <= w_t ->
  let ys   := map (fun p => fst p / snd p) (combine Ns Zs) in
  let pred := radix_bank_predict ys Zs in
  let Ztot := r_sum Zs in
  altup_correct_elem pred pred v_t (kv_altup_coef Ztot w_t) =
  (r_sum Ns + w_t * v_t) / (Ztot + w_t).
Proof.
  intros Ns Zs w_t v_t Hne Hlen Hpos Hw ys pred Ztot.
  unfold pred, ys.
  rewrite radix_bank_predict_exact by assumption.
  fold Ztot.
  pose proof (r_sum_pos_of_pos Zs Hne Hpos) as HZtot.
  fold Ztot in HZtot.
  rewrite <- radix_kv_step_is_altup_correct by assumption.
  reflexivity.
Qed.

(* ===================================================================== *)
(* 5. Pure-Integer AltUp Session Checkpoint Specification (Extracted)    *)
(* ===================================================================== *)
(*                                                                       *)
(* Pure Z PTLF16 code initializers for emitting an AltUp checkpoint      *)
(* when a training session reaches its target loss.                      *)
(* Uses BIAS16 = 16384 (PTLF16 encoding of +1.0) so identity projections *)
(* preserve stream magnitudes (altup_mag_preserved / altup_unembed_mean) *)
(* and zero predict/correct coefs satisfy altup_predict_zero_coefs and   *)
(* altup_correct_active_zero_coef at session handoff.                    *)
(* ===================================================================== *)

Section AltUpSessionCheckpoint.
Open Scope Z_scope.

Definition ALTUP_CKPT_ONE16 : Z := 16384.
Definition ALTUP_CKPT_MIN_STREAMS : Z := 2.
Definition ALTUP_CKPT_MAX_STREAMS : Z := 8.

Definition altup_ckpt_clamp_streams (n : Z) : Z :=
  if n <? ALTUP_CKPT_MIN_STREAMS then ALTUP_CKPT_MIN_STREAMS
  else if ALTUP_CKPT_MAX_STREAMS <? n then ALTUP_CKPT_MAX_STREAMS
  else n.

Theorem altup_ckpt_clamp_streams_bounds : forall n,
  2 <= altup_ckpt_clamp_streams n <= 8.
Proof.
  intro n. unfold altup_ckpt_clamp_streams, ALTUP_CKPT_MIN_STREAMS, ALTUP_CKPT_MAX_STREAMS.
  destruct (Z.ltb_spec n 2); [lia |].
  destruct (Z.ltb_spec 8 n); lia.
Qed.

(* Emit AltUp session checkpoint iff --altup is enabled and either
   target loss was reached or no target gate was set. *)
Definition altup_ckpt_should_emit (enable_altup converged has_target : Z) : Z :=
  if Z.eqb enable_altup 0 then 0
  else if Z.eqb has_target 0 then 1
  else if Z.eqb converged 0 then 0
  else 1.

Theorem altup_ckpt_should_emit_sound : forall en conv ht,
  altup_ckpt_should_emit en conv ht = 1 <-> (en <> 0 /\ (ht = 0 \/ conv <> 0)).
Proof.
  intros en conv ht. unfold altup_ckpt_should_emit.
  destruct (Z.eqb_spec en 0), (Z.eqb_spec ht 0), (Z.eqb_spec conv 0); split; intros H;
    try lia; try tauto; try (destruct H as [H1 [H2 | H2]]; lia).
Qed.

(* Identity diagonal PTLF16 element for altup_proj / altup_unembd_proj. *)
Definition altup_ckpt_proj_elem (r c : Z) : Z :=
  if Z.eqb r c then ALTUP_CKPT_ONE16 else 0.

Theorem altup_ckpt_proj_diag : forall r,
  altup_ckpt_proj_elem r r = 16384.
Proof.
  intro r. unfold altup_ckpt_proj_elem, ALTUP_CKPT_ONE16.
  rewrite Z.eqb_refl. reflexivity.
Qed.

Theorem altup_ckpt_proj_offdiag : forall r c,
  r <> c -> altup_ckpt_proj_elem r c = 0.
Proof.
  intros r c Hne. unfold altup_ckpt_proj_elem.
  destruct (Z.eqb_spec r c); [contradiction | reflexivity].
Qed.

(* Unit PTLF16 scale (+1.0) for altup_router_norm / altup_correct_scale. *)
Definition altup_ckpt_norm_val : Z := ALTUP_CKPT_ONE16.

(* Zero-initialized predict/correct/router weights: exact identity at handoff. *)
Definition altup_ckpt_predict_coef_val : Z := 0.
Definition altup_ckpt_correct_coef_val : Z := 0.
Definition altup_ckpt_router_val : Z := 0.

Definition altup_ckpt_active_idx : Z := 0.

End AltUpSessionCheckpoint.
