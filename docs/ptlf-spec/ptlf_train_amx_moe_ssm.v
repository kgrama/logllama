(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_train_amx_moe_ssm.v -- Formal Rocq proofs for:                   *)
(*   1. AMX-INT8 training GEMM (forward, bwd_x, bwd_w): exact scale,     *)
(*      zero-padding invariance, transpose identities, int32 no-overflow *)
(*   2. MoE router softmax backward & active-expert sparsity             *)
(*   3. SSM / Gated DeltaNet BPTT adjoint identities                     *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals List Lra Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_amx_epilogue.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. AMX-INT8 Training GEMM Arithmetic & No-Overflow Lemmas             *)
(* --------------------------------------------------------------------- *)

(* dpbusd offset correction: sum_i (a_i + 128) * b_i - 128 * sum_i b_i = sum_i a_i * b_i *)
Fixpoint dot_z (xs ys : list Z) : Z :=
  match xs, ys with
  | x :: xr, y :: yr => x * y + dot_z xr yr
  | _, _ => 0
  end.

Fixpoint sum_z (xs : list Z) : Z :=
  match xs with
  | [] => 0
  | x :: xr => x + sum_z xr
  end.

Lemma amx_dpbusd_offset_exact : forall xs ys,
  length xs = length ys ->
  dot_z (map (fun x => x + 128) xs) ys - 128 * sum_z ys = dot_z xs ys.
Proof.
  induction xs as [| x xr IH]; intros [| y yr] Hlen; cbn [dot_z sum_z map length] in *; try discriminate; try lia.
  injection Hlen as Hlen'. specialize (IH yr Hlen'). nia.
Qed.

(* Zero-padding invariance: appending zeros to K does not change dot_z *)
Lemma amx_zero_pad_invariance : forall xs ys n,
  length xs = length ys ->
  dot_z (xs ++ repeat 0 n) (ys ++ repeat 0 n) = dot_z xs ys.
Proof.
  induction xs as [| x xr IH]; intros [| y yr] n Hlen; simpl in *; try discriminate.
  - induction n as [| n' IHn]; simpl; lia.
  - rewrite IH by lia. lia.
Qed.

(* Strict int32 no-overflow for AMX dpbusd dot * mant (K=32, |a|,|b|<=127, mant<=3758) *)
Lemma amx_dot_bound : forall xs ys,
  (length xs <= 32)%nat ->
  Forall (fun x => -127 <= x <= 127) xs ->
  Forall (fun y => -127 <= y <= 127) ys ->
  -516128 <= dot_z xs ys <= 516128.
Proof.
  assert (Hgen : forall k xs ys,
    (length xs <= k)%nat ->
    Forall (fun x => -127 <= x <= 127) xs ->
    Forall (fun y => -127 <= y <= 127) ys ->
    - (Z.of_nat k * 16129) <= dot_z xs ys <= Z.of_nat k * 16129).
  { induction k as [| k' IH]; intros [| x xr] [| y yr] Hlen Hx Hy; simpl in *; try lia.
    - inversion Hx; subst. inversion Hy; subst.
      specialize (IH xr yr ltac:(lia) H2 H4).
      assert (Hxy : -16129 <= x * y <= 16129) by nia.
      lia. }
  intros xs ys Hlen Hx Hy.
  specialize (Hgen 32%nat xs ys Hlen Hx Hy).
  change (Z.of_nat 32 * 16129) with 516128 in Hgen. exact Hgen.
Qed.

Theorem amx_dpbusd_mant_no_overflow : forall dot mant,
  -516128 <= dot <= 516128 ->
  2048 <= mant <= 3758 ->
  -2147483648 <= dot * mant <= 2147483647.
Proof.
  intros dot mant Hd Hm. nia.
Qed.

(* Transpose identities for GEMM backward dX and dW *)
Section GemmTranspose.
  Open Scope R_scope.

  Fixpoint rsum (n : nat) (f : nat -> R) : R :=
    match n with
    | O => 0
    | S n' => rsum n' f + f n'
    end.

  (* Forward: Y[t, r] = sum_c X[t, c] * W[r, c] *)
  (* Backward dX: dX[t, c] = sum_r dY[t, r] * W[r, c] = sum_r dY[t, r] * W^T[c, r] *)
  Theorem amx_bwd_x_transpose_eq :
    forall (R_dim : nat) (dY W : nat -> nat -> R) (t c : nat),
    rsum R_dim (fun r => dY t r * W r c) =
    rsum R_dim (fun r => dY t r * (fun c' r' => W r' c') c r).
  Proof.
    intros. reflexivity.
  Qed.

  (* Backward dW: dW[r, c] = sum_t dY[t, r] * X[t, c] = sum_t dY^T[r, t] * X^T[c, t] *)
  Theorem amx_bwd_w_transpose_eq :
    forall (T_dim : nat) (dY X : nat -> nat -> R) (r c : nat),
    rsum T_dim (fun t => dY t r * X t c) =
    rsum T_dim (fun t => (fun r' t' => dY t' r') r t * (fun c' t' => X t' c') c t).
  Proof.
    intros. reflexivity.
  Qed.

  (* Exact unrotated AMX scale recovery:
     dot = 127^2 * (a . b) / (sc_a * sc_b)
     cs  = dot * (2048 * T^(rem/256)) / 2^13
     val = (cs * 2^10 / 2^22) * T^cq = (127^2 / 2^14) * (a . b)
     Multiplying by (128/127)^2 recovers exact (a . b). *)
  Theorem amx_unrot_scale_exact : forall (ab sc_a sc_b Tq Trem : R),
    sc_a <> 0 -> sc_b <> 0 ->
    Tq * Trem = sc_a * sc_b ->
    let dot := (127 * 127) * ab / (sc_a * sc_b) in
    let cs  := dot * (2048 * Trem) / 8192 in
    let acc_val := (cs * 1024 / 4194304) * Tq in
    ((128 * 128) / (127 * 127)) * acc_val = ab.
  Proof.
    intros ab sc_a sc_b Tq Trem Hsa Hsb Hprod.
    cbv zeta.
    assert (Heq :
      (128 * 128 / (127 * 127)) *
      ((127 * 127 * ab / (sc_a * sc_b) * (2048 * Trem) / 8192 * 1024 / 4194304) * Tq) =
      ab * (Tq * Trem) / (sc_a * sc_b))
      by (field; split; assumption).
    rewrite Heq, Hprod. field. split; assumption.
  Qed.

(* --------------------------------------------------------------------- *)
(* 2. MoE Router Softmax Backward & Sparse Expert Feedback Lemmas        *)
(* --------------------------------------------------------------------- *)

  Lemma rsum_ext : forall n f g,
    (forall i, (i < n)%nat -> f i = g i) -> rsum n f = rsum n g.
  Proof.
    induction n as [| n' IH]; intros f g H; simpl; [reflexivity |].
    rewrite (IH f g) by (intros; apply H; lia).
    rewrite H by lia. reflexivity.
  Qed.

  Lemma rsum_sub : forall n f g,
    rsum n (fun i => f i - g i) = rsum n f - rsum n g.
  Proof.
    induction n as [| n' IH]; intros f g; simpl; [lra | rewrite IH; lra].
  Qed.

  Lemma rsum_scale_r : forall n c f,
    rsum n (fun i => f i * c) = rsum n f * c.
  Proof.
    induction n as [| n' IH]; intros c f; simpl; [lra | rewrite IH; lra].
  Qed.

  (* Router softmax backward preserves tangent sum = 0 when sum_k w_k = 1 *)
  Theorem moe_router_softmax_bwd_sum_zero :
    forall (K : nat) (w g : nat -> R),
    rsum K w = 1 ->
    let dot_wg := rsum K (fun j => w j * g j) in
    rsum K (fun k => w k * (g k - dot_wg)) = 0.
  Proof.
    intros K w g Hsum. cbv zeta.
    rewrite (rsum_ext K _ (fun k => w k * g k - w k * rsum K (fun j => w j * g j)))
      by (intros; ring).
    rewrite rsum_sub, rsum_scale_r, Hsum. ring.
  Qed.

  (* Clamped SwiGLU derivative: zero gradient outside clamp bounds *)
  Definition clamp_deriv (x lo hi : R) : R :=
    if Rlt_dec x lo then 0 else if Rgt_dec x hi then 0 else 1.

  Theorem moe_clamp_deriv_zero_hi : forall x lo hi,
    x > hi -> lo <= hi -> clamp_deriv x lo hi = 0.
  Proof.
    intros x lo hi Hgt Hle. unfold clamp_deriv.
    destruct (Rlt_dec x lo); [reflexivity |].
    destruct (Rgt_dec x hi); [reflexivity | lra].
  Qed.

  Theorem moe_clamp_deriv_zero_lo : forall x lo hi,
    x < lo -> clamp_deriv x lo hi = 0.
  Proof.
    intros x lo hi Hlt. unfold clamp_deriv.
    destruct (Rlt_dec x lo); [reflexivity | lra].
  Qed.

  Theorem moe_clamp_deriv_inside : forall x lo hi,
    lo <= x <= hi -> clamp_deriv x lo hi = 1.
  Proof.
    intros x lo hi [Hlo Hhi]. unfold clamp_deriv.
    destruct (Rlt_dec x lo); [lra |].
    destruct (Rgt_dec x hi); [lra | reflexivity].
  Qed.

(* --------------------------------------------------------------------- *)
(* 3. SSM / Gated DeltaNet BPTT Adjoint Identity                         *)
(* --------------------------------------------------------------------- *)

  (* Single-step scalarized DeltaNet adjoint identity:
     Forward perturbation:
       dS_dec = decay * dS_prev + d_decay * S_prev
       dv_pred = k * dS_dec + S_dec * dk
       ddelta = beta * (dv - dv_pred) + d_beta * (v - v_pred)
       dS_cur = dS_dec + k * ddelta + delta * dk
       do_cur = q * dS_cur + S_cur * dq
     Reverse adjoint:
       adj_S_cur = q * adj_o
       adj_delta = k * adj_S_cur
       adj_v     = beta * adj_delta
       adj_vpred = - beta * adj_delta
       adj_S_dec = adj_S_cur + k * adj_vpred
       adj_S_prev = decay * adj_S_dec
     Exact directional-derivative duality:
       adj_o * do_cur = adj_q * dq + adj_k * dk + adj_v * dv
                      + adj_beta * d_beta + adj_decay * d_decay + adj_S_prev * dS_prev *)
  Theorem deltanet_bptt_adjoint_identity :
    forall (decay beta S_prev k v q dS_prev d_decay dk dv d_beta dq adj_o : R),
    let S_dec  := decay * S_prev in
    let v_pred := S_dec * k in
    let delta  := beta * (v - v_pred) in
    let S_cur  := S_dec + k * delta in
    (* Forward tangent *)
    let dS_dec  := decay * dS_prev + d_decay * S_prev in
    let dv_pred := k * dS_dec + S_dec * dk in
    let ddelta  := beta * (dv - dv_pred) + d_beta * (v - v_pred) in
    let dS_cur  := dS_dec + k * ddelta + delta * dk in
    let do_cur  := q * dS_cur + S_cur * dq in
    (* Reverse adjoint *)
    let adj_S_cur  := q * adj_o in
    let adj_q      := S_cur * adj_o in
    let adj_delta  := k * adj_S_cur in
    let adj_v      := beta * adj_delta in
    let adj_vpred  := - beta * adj_delta in
    let adj_beta   := (v - v_pred) * adj_delta in
    let adj_S_dec  := adj_S_cur + k * adj_vpred in
    let adj_k      := delta * adj_S_cur + S_dec * adj_vpred in
    let adj_decay  := S_prev * adj_S_dec in
    let adj_S_prev := decay * adj_S_dec in
    adj_o * do_cur =
      adj_q * dq + adj_k * dk + adj_v * dv +
      adj_beta * d_beta + adj_decay * d_decay + adj_S_prev * dS_prev.
  Proof.
    intros.
    unfold adj_S_prev, adj_decay, adj_k, adj_S_dec, adj_beta, adj_vpred,
           adj_v, adj_delta, adj_q, adj_S_cur,
           do_cur, dS_cur, ddelta, dv_pred, dS_dec,
           S_cur, delta, v_pred, S_dec.
    ring.
  Qed.

End GemmTranspose.
