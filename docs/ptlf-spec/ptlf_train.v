(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_train.v -- Coq specification for pure-PTLF16 training using      *)
(*                 PTLF16 primitives and Shannon noise-floor bounds.     *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_shannon ptlf_hadamard.

Open Scope Z_scope.

(* Pure-PTLF16 constants for RoPE Taylor cos/sin and AdamW. *)
Definition P16_PI       : Z := 16865.
Definition P16_TWOPI    : Z := 17156.
Definition P16_INV_2PI  : Z := 15612.
Definition P16_HALF     : Z := 16093.
Definition P16_INV_6    : Z := 15631.
Definition P16_INV_24   : Z := 15049.
Definition P16_INV_120  : Z := 14373.
Definition P16_ADAM_B1  : Z := 16340.
Definition P16_ADAM_B2  : Z := 16383.
Definition P16_ADAM_EPS : Z := 10580.

(* Log-domain square via p16_mul (g * g). *)
Definition p16_sq_prim (c : Z) : Z := p16_mul c c.

Theorem p16_shannon_train_floor_valid :
  0 < sh_exp_eloss_q30 shannon_ptlf16 /\
  sh_exp_eloss_q30 shannon_ptlf16 < SHAN_Q30 /\
  1 <= P16_ADAM_EPS < P16_ADAM_B1 /\
  P16_ADAM_B1 < P16_ADAM_B2 < BIAS16.
Proof.
  unfold shannon_ptlf16, SHAN_Q30, FP_ONE, P16_ADAM_EPS, P16_ADAM_B1, P16_ADAM_B2, BIAS16.
  simpl. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* Hadamard-basis (H * D) training invariance (zero iFWHT on weights)    *)
(* --------------------------------------------------------------------- *)

Section HadamardTrain.

Open Scope R_scope.

Lemma srot_vscale : forall k s c v,
  srot k s (vscale c v) = vscale c (srot k s v).
Proof.
  intros k s c v. unfold srot.
  rewrite sign_diag_vscale, rot_vscale. reflexivity.
Qed.

(* 1. Forward dot product in H*D basis equals spatial dot product. *)
Theorem train_had_fwd_dot : forall k s w x,
  length s = (2 ^ k)%nat -> length w = (2 ^ k)%nat -> length x = (2 ^ k)%nat ->
  vdot (srot k s w) (srot k s x) = vdot w x.
Proof. intros. apply srot_vdot; assumption. Qed.

(* 2. Weight-decay L2 norm is invariant under H*D rotation. *)
Theorem train_had_wd_invariance : forall k s w,
  length s = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  sumsq (srot k s w) = sumsq w.
Proof. intros. apply srot_sumsq; assumption. Qed.

(* 3. Gradient transform: d(loss)/d(H D w) = dy * (H D x) = H D (dy * x),
      so AdamW in the H*D basis needs no inverse FWHT on weights/grads. *)
Theorem train_had_grad_transform : forall k s dy x,
  vscale dy (srot k s x) = srot k s (vscale dy x).
Proof. intros. symmetry. apply srot_vscale. Qed.

(* 4. Backward input gradient: applying D*H to dx_rot = dy * (H D w)
      recovers exact spatial dx = dy * w. *)
Theorem train_had_bwd_x : forall k s dy w,
  length s = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  sign_diag s (rot k (vscale dy (srot k s w))) = vscale dy w.
Proof.
  intros k s dy w Hs Hw.
  rewrite <- srot_vscale.
  apply srot_inverse; [exact Hs | rewrite vscale_length; exact Hw].
Qed.

(* 5. Linearity of D*H lets multi-branch backward sums (e.g. Q+K+V or
      gate+up) accumulate in rotated space and invert once. *)
Theorem train_had_bwd_x_add : forall k s u w,
  length s = (2 ^ k)%nat -> length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  sign_diag s (rot k (vadd u w)) =
  vadd (sign_diag s (rot k u)) (sign_diag s (rot k w)).
Proof.
  intros k s u w Hs Hu Hw.
  rewrite rot_vadd_h by assumption.
  apply sign_diag_vadd; rewrite !rot_length by assumption; lia.
Qed.

(* 6. Embedding lookup/scatter round-trip: D*H recovers spatial embedding
      from in-place rotated tok_embd. *)
Theorem train_had_embd_roundtrip : forall k s e,
  length s = (2 ^ k)%nat -> length e = (2 ^ k)%nat ->
  sign_diag s (rot k (srot k s e)) = e.
Proof. intros. apply srot_inverse; assumption. Qed.

End HadamardTrain.
