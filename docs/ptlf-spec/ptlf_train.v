(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_train.v -- Coq specification for pure-PTLF16 training using      *)
(*                 PTLF16 primitives and Shannon noise-floor bounds.     *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_shannon ptlf_hadamard ptlf_pure_log.
Import ListNotations.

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
Definition p16_sq_prim_z (c : Z) : Z := p16_mul_z c c.

(* Signed [-127..127] m7 log-domain optimizer state quantizer & dequantizer
   for polynomial-packed uint32_t[8] AdamW / SGD moment blocks. *)
Definition m7_opt_quant_signed (s_B c : Z) : Z :=
  let q := m32_quant_elem 7 s_B c in
  if m32_neg q then - (m32_mag q) else m32_mag q.

Definition m7_opt_dequant_signed (s_B d : Z) : Z :=
  if orb (s_B <=? 0) (d =? 0) then 0
  else m32_dequant_elem 7 s_B (mk_m32_elem (d <? 0) (Z.abs d)).

Theorem m7_opt_quant_signed_bounds : forall s_B c,
  -127 <= m7_opt_quant_signed s_B c <= 127.
Proof.
  intros s_B c. unfold m7_opt_quant_signed.
  assert (HB : valid_bpw 7) by (unfold valid_bpw; lia).
  pose proof (m32_quant_elem_bounds 7 s_B c HB) as Hbnd.
  change (m32_levels 7) with 127 in Hbnd.
  destruct (m32_neg (m32_quant_elem 7 s_B c)); lia.
Qed.

Theorem m7_opt_signed_dequant_equiv : forall s_B c,
  m7_opt_dequant_signed s_B (m7_opt_quant_signed s_B c) =
  m32_dequant_elem 7 s_B (m32_quant_elem 7 s_B c).
Proof.
  intros s_B c. unfold m7_opt_dequant_signed, m7_opt_quant_signed.
  assert (HB : valid_bpw 7) by (unfold valid_bpw; lia).
  pose proof (m32_quant_elem_bounds 7 s_B c HB) as Hbnd.
  change (m32_levels 7) with 127 in Hbnd.
  set (q := m32_quant_elem 7 s_B c) in *.
  destruct (Z.leb_spec s_B 0) as [Hs | Hs].
  - simpl. unfold m32_dequant_elem.
    destruct (Z.leb_spec s_B 0); [reflexivity | lia].
  - simpl. destruct (Z.eq_dec (m32_mag q) 0) as [Hz | Hnz].
    + rewrite Hz. destruct (m32_neg q); simpl;
      unfold m32_dequant_elem; rewrite Hz;
      destruct (Z.leb_spec s_B 0); reflexivity.
    + assert (Hpos : 0 < m32_mag q) by lia.
      destruct (m32_neg q) eqn:Hneg.
      * destruct (Z.eqb_spec (- m32_mag q) 0); [lia |].
        destruct (Z.ltb_spec (- m32_mag q) 0); [| lia].
        replace (Z.abs (- m32_mag q)) with (m32_mag q) by lia.
        destruct q as [qn qm]; simpl in *; subst; reflexivity.
      * destruct (Z.eqb_spec (m32_mag q) 0); [lia |].
        destruct (Z.ltb_spec (m32_mag q) 0); [lia |].
        replace (Z.abs (m32_mag q)) with (m32_mag q) by lia.
        destruct q as [qn qm]; simpl in *; subst; reflexivity.
Qed.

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

(* 7. Zero-padded 2^k Hadamard inner-product invariance for tail blocks
      (e.g. K = n_tokens < 32 in bwd_w or non-multiple-of-32 dims). *)
Lemma vdot_repeat_zero : forall n,
  vdot (repeat 0 n) (repeat 0 n) = 0.
Proof.
  induction n as [| n' IH]; simpl; [lra | rewrite IH; lra].
Qed.

Lemma vdot_app_eq : forall u1 u2 w1 w2,
  length u1 = length w1 ->
  vdot (u1 ++ u2) (w1 ++ w2) = vdot u1 w1 + vdot u2 w2.
Proof.
  induction u1 as [| a u1' IH]; intros u2 [| b w1'] w2 Hlen; simpl in *; try discriminate.
  - lra.
  - injection Hlen as Hlen'. rewrite (IH u2 w1' w2 Hlen'). lra.
Qed.

Theorem train_zpad_srot_vdot : forall k s u w n,
  length s = (2 ^ k)%nat ->
  length u = length w ->
  (length u + n = 2 ^ k)%nat ->
  vdot (srot k s (u ++ repeat 0 n)) (srot k s (w ++ repeat 0 n)) = vdot u w.
Proof.
  intros k s u w n Hs Huw Htot.
  rewrite srot_vdot.
  - rewrite vdot_app_eq by exact Huw.
    rewrite vdot_repeat_zero. lra.
  - exact Hs.
  - rewrite length_app, repeat_length. exact Htot.
  - rewrite length_app, repeat_length. lia.
Qed.

End HadamardTrain.
