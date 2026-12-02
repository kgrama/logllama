(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_attn_sinks_glu.v -- Weight-bearing proofs for generic            *)
(*   model-agnostic pure-PTLF16 ops:                                     *)
(*                                                                       *)
(*   1. Attention-sink softmax (positivity, strict sum < 1,              *)
(*      total mass = 1 with sink, shift invariance)                      *)
(*   2. Clamped SwiGLU with +1 residual gate (clamp bounds, zeros)       *)
(*   3. Per-expert 2D bias flat indexing bijection                       *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals List Lia Lra.
Import ListNotations.

(* --------------------------------------------------------------------- *)
(* 1. Real-domain Attention-Sink Softmax & Clamped SwiGLU                *)
(* --------------------------------------------------------------------- *)

Section AttnSinksGluReal.
Open Scope R_scope.

Fixpoint sum_exp_shifted (m : R) (scores : list R) : R :=
  match scores with
  | [] => 0
  | s :: rest => exp (s - m) + sum_exp_shifted m rest
  end.

Lemma sum_exp_shifted_nonneg : forall m scores, 0 <= sum_exp_shifted m scores.
Proof.
  intros m scores. induction scores as [| s rest IH]; simpl.
  - lra.
  - pose proof (exp_pos (s - m)). lra.
Qed.

Definition sink_denom (m s_sink : R) (scores : list R) : R :=
  exp (s_sink - m) + sum_exp_shifted m scores.

Lemma sink_denom_pos : forall m s_sink scores, 0 < sink_denom m s_sink scores.
Proof.
  intros m s_sink scores. unfold sink_denom.
  pose proof (exp_pos (s_sink - m)).
  pose proof (sum_exp_shifted_nonneg m scores).
  lra.
Qed.

Definition sink_prob (m s_sink : R) (scores : list R) (s : R) : R :=
  exp (s - m) / sink_denom m s_sink scores.

Theorem sink_prob_pos : forall m s_sink scores s,
  0 < sink_prob m s_sink scores s.
Proof.
  intros m s_sink scores s. unfold sink_prob.
  apply Rdiv_lt_0_compat; [apply exp_pos | apply sink_denom_pos].
Qed.

(* Context probabilities sum strictly below 1 because the sink absorbs
   strictly positive mass exp(s_sink - m) / Z. *)
Theorem sink_softmax_mass_partition : forall m s_sink scores,
  let Z := sink_denom m s_sink scores in
  sum_exp_shifted m scores / Z < 1 /\
  sum_exp_shifted m scores / Z + exp (s_sink - m) / Z = 1.
Proof.
  intros m s_sink scores. cbv zeta.
  pose proof (sink_denom_pos m s_sink scores) as HZ.
  pose proof (exp_pos (s_sink - m)) as Hs.
  unfold sink_denom in *.
  split.
  - apply (Rmult_lt_reg_r (exp (s_sink - m) + sum_exp_shifted m scores)); [exact HZ|].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l, Rmult_1_r, Rmult_1_l by lra. lra.
  - field. lra.
Qed.

(* Shift invariance: shifting all logits and m by any constant c preserves Z *)
Lemma sum_exp_shifted_shift : forall m c scores,
  sum_exp_shifted (m + c) (map (fun s => s + c) scores) = sum_exp_shifted m scores.
Proof.
  intros m c scores. induction scores as [| s rest IH]; simpl.
  - reflexivity.
  - replace (s + c - (m + c)) with (s - m) by ring.
    rewrite IH. reflexivity.
Qed.

Theorem sink_denom_shift_inv : forall m c s_sink scores,
  sink_denom (m + c) (s_sink + c) (map (fun s => s + c) scores) =
  sink_denom m s_sink scores.
Proof.
  intros m c s_sink scores. unfold sink_denom.
  replace (s_sink + c - (m + c)) with (s_sink - m) by ring.
  rewrite sum_exp_shifted_shift. reflexivity.
Qed.

(* Clamped SwiGLU with +1 residual gate *)
Definition r_sig (x : R) : R := / (1 + exp (- x)).

Definition r_swiglu_clamped (alpha limit gate up : R) : R :=
  let x := Rmin gate limit in
  let y := Rmax (- limit) (Rmin up limit) in
  x * r_sig (alpha * x) * (y + 1).

Theorem r_swiglu_clamped_zero_gate : forall alpha limit up,
  0 <= limit -> r_swiglu_clamped alpha limit 0 up = 0.
Proof.
  intros alpha limit up Hlim. unfold r_swiglu_clamped.
  rewrite Rmin_left by lra. ring.
Qed.

Theorem r_swiglu_clamped_zero_up_neg1 : forall alpha limit gate,
  1 <= limit -> r_swiglu_clamped alpha limit gate (-1) = 0.
Proof.
  intros alpha limit gate Hlim. unfold r_swiglu_clamped.
  rewrite (Rmin_left (-1) limit) by lra.
  rewrite (Rmax_right (-limit) (-1)) by lra.
  ring.
Qed.

Theorem r_swiglu_clamped_bounds : forall limit gate up,
  0 <= limit ->
  Rmin gate limit <= limit /\
  - limit <= Rmax (- limit) (Rmin up limit) <= limit.
Proof.
  intros limit gate up Hlim.
  repeat split.
  - apply Rmin_r.
  - apply Rmax_l.
  - apply Rmax_lub; [lra | apply Rmin_r].
Qed.

End AttnSinksGluReal.

(* --------------------------------------------------------------------- *)
(* 2. Per-expert 2D bias flat indexing bijection                         *)
(* --------------------------------------------------------------------- *)

Section ExpertBiasIndex.
Open Scope Z_scope.

Definition exp_bias_idx (n e r : Z) : Z := e * n + r.

Lemma exp_bias_idx_bounds : forall E n e r,
  0 <= e < E -> 0 <= r < n ->
  0 <= exp_bias_idx n e r < E * n.
Proof.
  intros E n e r He Hr. unfold exp_bias_idx. nia.
Qed.

Lemma exp_bias_idx_inj : forall n e1 r1 e2 r2,
  0 <= r1 < n -> 0 <= r2 < n ->
  exp_bias_idx n e1 r1 = exp_bias_idx n e2 r2 ->
  e1 = e2 /\ r1 = r2.
Proof.
  intros n e1 r1 e2 r2 Hr1 Hr2 Heq. unfold exp_bias_idx in Heq.
  assert (He : e1 = e2) by nia.
  subst. lia.
Qed.

End ExpertBiasIndex.
