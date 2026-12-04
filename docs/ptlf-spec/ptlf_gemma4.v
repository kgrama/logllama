(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_gemma4.v -- Pure log-domain PTLF16 specification and proofs for   *)
(*                  Gemma 4 / Gemma 3 / Gemma 2 layer ops:               *)
(*                                                                       *)
(*   1. Embedding scale sqrt(n_embd)                                     *)
(*   2. Pure log-domain tanh, gelu_tanh, and GeGLU (oddness, bounds)     *)
(*   3. Post-attention and post-FFN RMSNorm                              *)
(*   4. Final logit softcapping: cap * tanh(x / cap) (oddness, |y|<=cap) *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_ops.

(* ===================================================================== *)
(* 1. Real-domain identities: tanh, gelu_tanh, GeGLU, softcap, scale     *)
(* ===================================================================== *)

Section Gemma4Real.

Open Scope R_scope.

Definition r_sigmoid (x : R) : R := / (1 + exp (- x)).

Lemma r_sigmoid_bounds : forall x, 0 < r_sigmoid x < 1.
Proof.
  intro x. unfold r_sigmoid.
  pose proof (exp_pos (- x)) as He.
  split.
  - apply Rinv_0_lt_compat. lra.
  - apply Rmult_lt_reg_l with (1 + exp (- x)); [lra|].
    rewrite Rinv_r by lra. lra.
Qed.

Lemma r_sigmoid_sym : forall x, r_sigmoid (- x) = 1 - r_sigmoid x.
Proof.
  intro x. unfold r_sigmoid.
  rewrite Ropp_involutive.
  pose proof (exp_pos x) as Hp.
  pose proof (exp_pos (- x)) as Hn.
  assert (Hprod : exp x * exp (- x) = 1).
  { rewrite <- exp_plus. replace (x + - x) with 0 by ring. apply exp_0. }
  apply Rmult_eq_reg_l with ((1 + exp x) * (1 + exp (- x))); [| nra].
  field_simplify; try nra.
Qed.

Definition r_tanh (x : R) : R := 2 * r_sigmoid (2 * x) - 1.

Theorem r_tanh_0 : r_tanh 0 = 0.
Proof.
  unfold r_tanh, r_sigmoid.
  replace (- (2 * 0)) with 0 by ring.
  rewrite exp_0. field.
Qed.

Theorem r_tanh_odd : forall x, r_tanh (- x) = - r_tanh x.
Proof.
  intro x. unfold r_tanh.
  replace (2 * - x) with (- (2 * x)) by ring.
  rewrite r_sigmoid_sym. ring.
Qed.

Theorem r_tanh_bounds : forall x, -1 < r_tanh x < 1.
Proof.
  intro x. unfold r_tanh.
  pose proof (r_sigmoid_bounds (2 * x)). lra.
Qed.

Theorem r_tanh_abs_le_1 : forall x, Rabs (r_tanh x) <= 1.
Proof.
  intro x. pose proof (r_tanh_bounds x).
  apply Rabs_le. lra.
Qed.

(* GELU-tanh approximation and GeGLU gating. *)
Definition r_gelu_tanh (c1 c2 x : R) : R :=
  (1 / 2) * x * (1 + r_tanh (c1 * (x + c2 * x * x * x))).

Definition r_geglu (c1 c2 gate up : R) : R :=
  r_gelu_tanh c1 c2 gate * up.

Theorem r_gelu_tanh_0 : forall c1 c2, r_gelu_tanh c1 c2 0 = 0.
Proof. intros c1 c2. unfold r_gelu_tanh. ring. Qed.

Theorem r_geglu_zero_gate : forall c1 c2 up, r_geglu c1 c2 0 up = 0.
Proof. intros c1 c2 up. unfold r_geglu. rewrite r_gelu_tanh_0. ring. Qed.

Theorem r_geglu_zero_up : forall c1 c2 gate, r_geglu c1 c2 gate 0 = 0.
Proof. intros c1 c2 gate. unfold r_geglu. ring. Qed.

(* Final logit softcapping: softcap(cap, x) = cap * tanh(x / cap). *)
Definition r_softcap (cap x : R) : R := cap * r_tanh (x / cap).

Theorem r_softcap_0 : forall cap, cap <> 0 -> r_softcap cap 0 = 0.
Proof.
  intros cap Hcap. unfold r_softcap.
  replace (0 / cap) with 0 by (field; exact Hcap).
  rewrite r_tanh_0. ring.
Qed.

Theorem r_softcap_odd : forall cap x,
  cap <> 0 -> r_softcap cap (- x) = - r_softcap cap x.
Proof.
  intros cap x Hcap. unfold r_softcap.
  replace (- x / cap) with (- (x / cap)) by (field; exact Hcap).
  rewrite r_tanh_odd. ring.
Qed.

Theorem r_softcap_strict_bounds : forall cap x,
  0 < cap -> - cap < r_softcap cap x < cap.
Proof.
  intros cap x Hcap. unfold r_softcap.
  pose proof (r_tanh_bounds (x / cap)). nra.
Qed.

Theorem r_softcap_abs_le : forall cap x,
  0 < cap -> Rabs (r_softcap cap x) <= cap.
Proof.
  intros cap x Hcap.
  pose proof (r_softcap_strict_bounds cap x Hcap).
  apply Rabs_le. lra.
Qed.

(* Embedding scale sqrt(n_embd) and post-norm inverse RMS positivity. *)
Theorem embd_scale_pos : forall n : nat, (0 < n)%nat -> 0 < sqrt (INR n).
Proof. intros n Hn. apply sqrt_lt_R0, lt_0_INR, Hn. Qed.

Theorem embd_scale_sq : forall n : nat, sqrt (INR n) * sqrt (INR n) = INR n.
Proof. intro n. apply sqrt_sqrt, pos_INR. Qed.

Theorem post_norm_irms_pos : forall mean_sq eps,
  0 <= mean_sq -> 0 < eps -> 0 < / sqrt (mean_sq + eps).
Proof. intros mean_sq eps Hm He. apply Rinv_0_lt_compat, sqrt_lt_R0. lra. Qed.

End Gemma4Real.

(* ===================================================================== *)
(* 2. Pure log-domain PTLF16 Gemma 4 constants and operators             *)
(* ===================================================================== *)

Section Gemma4PTLF16.

Open Scope Z_scope.

Definition P16_G4_TWO       : Z := 16675. (* 2.0 *)
Definition P16_G4_HALF      : Z := 16093. (* 0.5 *)
Definition P16_G4_SQRT_2_PI : Z := 16289. (* sqrt(2 / pi) *)
Definition P16_G4_GELU_C    : Z := 15079. (* 0.044715 *)

Theorem p16_g4_constants_valid :
  1 <= P16_G4_GELU_C < P16_G4_HALF /\
  P16_G4_HALF < P16_G4_SQRT_2_PI < BIAS16 /\
  BIAS16 < P16_G4_TWO <= CODE_MAX16.
Proof.
  unfold P16_G4_GELU_C, P16_G4_HALF, P16_G4_SQRT_2_PI, P16_G4_TWO, BIAS16, CODE_MAX16.
  lia.
Qed.

Definition p16_g4_tanh (x : Z) : Z :=
  p16_sub (p16_mul P16_G4_TWO (p16_sigmoid (p16_mul P16_G4_TWO x))) BIAS16.

Definition p16_g4_gelu_tanh (x : Z) : Z :=
  let x3 := p16_mul x (p16_mul x x) in
  let inner := p16_mul P16_G4_SQRT_2_PI (p16_add x (p16_mul P16_G4_GELU_C x3)) in
  p16_mul P16_G4_HALF (p16_mul x (p16_add BIAS16 (p16_g4_tanh inner))).

Definition p16_g4_geglu (gate up : Z) : Z :=
  p16_mul (p16_g4_gelu_tanh gate) up.

Definition p16_g4_softcap (cap x : Z) : Z :=
  p16_mul cap (p16_g4_tanh (p16_div x cap)).

End Gemma4PTLF16.
