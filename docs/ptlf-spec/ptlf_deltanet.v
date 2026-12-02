(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_deltanet.v -- Pure log-domain PTLF16 specification and proofs    *)
(*                    for Gated DeltaNet / Qwen3.5 recurrent layers:     *)
(*                                                                       *)
(*   1. Softplus positivity & overflow-free shift identity               *)
(*   2. Decay gate exp(a * softplus(x)) in (0, 1] for a <= 0             *)
(*   3. Update gate beta = sigmoid(x) in (0, 1)                          *)
(*   4. L2-norm reciprocal scale positivity                              *)
(*   5. Recurrent state index bijection h*(dk*dv) + i*dv + j             *)
(*   6. Pure-PTLF16 softplus, decay, beta, and Q-gate definitions        *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals Lia Lra PeanoNat.
From PTLF Require Import ptlf_trib ptlf16 ptlf_quant ptlf_ops.

(* ===================================================================== *)
(* 1. Real-domain invariants: softplus, decay, beta, L2-norm scale       *)
(* ===================================================================== *)

Section DeltaNetReal.

Open Scope R_scope.

Definition r_softplus (x : R) : R := ln (1 + exp x).

Theorem r_softplus_pos : forall x, 0 < r_softplus x.
Proof.
  intro x. unfold r_softplus.
  rewrite <- ln_1.
  apply ln_increasing; [lra |].
  pose proof (exp_pos x). lra.
Qed.

Theorem r_softplus_stable : forall x,
  r_softplus x = x + ln (1 + exp (- x)).
Proof.
  intro x. unfold r_softplus.
  pose proof (exp_pos x) as Hp.
  pose proof (exp_pos (- x)) as Hn.
  assert (Hprod : exp x * exp (- x) = 1).
  { rewrite <- exp_plus. replace (x + - x) with 0 by ring. apply exp_0. }
  replace x with (ln (exp x)) at 2 by apply ln_exp.
  rewrite <- ln_mult; [| exact Hp | lra].
  f_equal. nra.
Qed.

(* Exact natural-log scaling for PTLF16 rung offset d = r - BIAS16:
   ln(T^(d / 256)) = (d / 256) * ln(T) = d / (256 / ln(T)). *)
Theorem r_ln_ptlf_scale : forall d lnT,
  lnT > 0 ->
  ln (exp ((d / 256) * lnT)) = d / (256 / lnT).
Proof.
  intros d lnT Hln.
  rewrite ln_exp. field. lra.
Qed.

Definition r_decay (a x : R) : R := exp (a * r_softplus x).

Theorem r_decay_bounds : forall a x,
  a <= 0 -> 0 < r_decay a x <= 1.
Proof.
  intros a x Ha. unfold r_decay.
  split.
  - apply exp_pos.
  - rewrite <- exp_0.
    pose proof (r_softplus_pos x) as Hsp.
    assert (Hle : a * r_softplus x <= 0) by nra.
    destruct (Rle_lt_or_eq_dec _ _ Hle) as [Hlt | Heq].
    + left. apply exp_increasing. exact Hlt.
    + right. rewrite Heq. reflexivity.
Qed.

Theorem r_decay_strict_lt_1 : forall a x,
  a < 0 -> 0 < r_decay a x < 1.
Proof.
  intros a x Ha. unfold r_decay.
  split.
  - apply exp_pos.
  - rewrite <- exp_0.
    apply exp_increasing.
    pose proof (r_softplus_pos x) as Hsp. nra.
Qed.

Definition r_dn_beta (x : R) : R := / (1 + exp (- x)).

Theorem r_dn_beta_bounds : forall x, 0 < r_dn_beta x < 1.
Proof.
  intro x. unfold r_dn_beta.
  pose proof (exp_pos (- x)) as He.
  split.
  - apply Rinv_0_lt_compat. lra.
  - apply Rmult_lt_reg_l with (1 + exp (- x)); [lra |].
    rewrite Rinv_r by lra. lra.
Qed.

Theorem r_l2_scale_pos : forall s eps,
  0 <= s -> 0 < eps -> 0 < / sqrt (s + eps).
Proof.
  intros s eps Hs Heps.
  apply Rinv_0_lt_compat.
  apply sqrt_lt_R0. lra.
Qed.

Close Scope R_scope.

End DeltaNetReal.

(* ===================================================================== *)
(* 2. Recurrent state & conv1d index bijections                          *)
(* ===================================================================== *)

Section DeltaNetIndex.

Open Scope nat_scope.

Definition dn_state_idx (dk dv h i j : nat) : nat :=
  h * (dk * dv) + i * dv + j.

Theorem dn_state_idx_lt : forall H dk dv h i j,
  h < H -> i < dk -> j < dv ->
  dn_state_idx dk dv h i j < H * (dk * dv).
Proof.
  intros H dk dv h i j Hh Hi Hj.
  unfold dn_state_idx.
  assert (H1 : i * dv + j < dk * dv).
  { apply Nat.lt_le_trans with ((i + 1) * dv); [nia |].
    apply Nat.mul_le_mono_r. lia. }
  apply Nat.lt_le_trans with ((h + 1) * (dk * dv)).
  - rewrite Nat.mul_add_distr_r, Nat.mul_1_l. lia.
  - apply Nat.mul_le_mono_r. lia.
Qed.

Theorem dn_state_idx_inj : forall dk dv h1 i1 j1 h2 i2 j2,
  i1 < dk -> j1 < dv -> i2 < dk -> j2 < dv ->
  dn_state_idx dk dv h1 i1 j1 = dn_state_idx dk dv h2 i2 j2 ->
  h1 = h2 /\ i1 = i2 /\ j1 = j2.
Proof.
  intros dk dv h1 i1 j1 h2 i2 j2 Hi1 Hj1 Hi2 Hj2 Heq.
  unfold dn_state_idx in Heq.
  assert (Hdv : 0 < dv) by lia.
  assert (Hdkdv : 0 < dk * dv) by nia.
  assert (Hb1 : i1 * dv + j1 < dk * dv) by nia.
  assert (Hb2 : i2 * dv + j2 < dk * dv) by nia.
  assert (Hh : h1 = h2).
  { destruct (Nat.lt_trichotomy h1 h2) as [Hlt | [He | Hgt]]; [| exact He |].
    - assert ((h1 + 1) * (dk * dv) <= h2 * (dk * dv)) by (apply Nat.mul_le_mono_r; lia). nia.
    - assert ((h2 + 1) * (dk * dv) <= h1 * (dk * dv)) by (apply Nat.mul_le_mono_r; lia). nia. }
  subst h2.
  assert (Hij : i1 * dv + j1 = i2 * dv + j2) by lia.
  assert (Hi : i1 = i2).
  { destruct (Nat.lt_trichotomy i1 i2) as [Hlt | [He | Hgt]]; [| exact He |].
    - assert ((i1 + 1) * dv <= i2 * dv) by (apply Nat.mul_le_mono_r; lia). nia.
    - assert ((i2 + 1) * dv <= i1 * dv) by (apply Nat.mul_le_mono_r; lia). nia. }
  subst i2.
  repeat split; lia.
Qed.

Theorem dn_state_idx_surj : forall H dk dv idx,
  0 < dk -> 0 < dv -> idx < H * (dk * dv) ->
  exists h i j, h < H /\ i < dk /\ j < dv /\ dn_state_idx dk dv h i j = idx.
Proof.
  intros H dk dv idx Hdk Hdv Hidx.
  assert (Hdkdv : dk * dv <> 0) by nia.
  assert (Hdv0 : dv <> 0) by lia.
  set (h := idx / (dk * dv)).
  set (rem := idx mod (dk * dv)).
  set (i := rem / dv).
  set (j := rem mod dv).
  exists h, i, j.
  assert (Hdiv1 : idx = (dk * dv) * h + rem) by (apply Nat.div_mod; exact Hdkdv).
  assert (Hrem : rem < dk * dv) by (apply Nat.mod_upper_bound; exact Hdkdv).
  assert (Hdiv2 : rem = dv * i + j) by (apply Nat.div_mod; exact Hdv0).
  assert (Hj : j < dv) by (apply Nat.mod_upper_bound; exact Hdv0).
  assert (Hh : h < H).
  { apply Nat.Div0.div_lt_upper_bound. rewrite Nat.mul_comm. exact Hidx. }
  assert (Hi : i < dk).
  { apply Nat.Div0.div_lt_upper_bound. rewrite Nat.mul_comm. exact Hrem. }
  unfold dn_state_idx.
  repeat split; try assumption; nia.
Qed.

Definition dn_conv_idx (d_conv c j : nat) : nat := c * d_conv + j.

Theorem dn_conv_idx_lt : forall C d_conv c j,
  c < C -> j < d_conv -> dn_conv_idx d_conv c j < C * d_conv.
Proof.
  intros C d_conv c j Hc Hj.
  unfold dn_conv_idx.
  apply Nat.lt_le_trans with ((c + 1) * d_conv); [nia |].
  apply Nat.mul_le_mono_r. lia.
Qed.

Theorem dn_conv_idx_inj : forall d_conv c1 j1 c2 j2,
  j1 < d_conv -> j2 < d_conv ->
  dn_conv_idx d_conv c1 j1 = dn_conv_idx d_conv c2 j2 ->
  c1 = c2 /\ j1 = j2.
Proof.
  intros d_conv c1 j1 c2 j2 Hj1 Hj2 Heq.
  unfold dn_conv_idx in Heq.
  assert (Hc : c1 = c2).
  { destruct (Nat.lt_trichotomy c1 c2) as [Hlt | [He | Hgt]]; [| exact He |].
    - assert ((c1 + 1) * d_conv <= c2 * d_conv) by (apply Nat.mul_le_mono_r; lia). nia.
    - assert ((c2 + 1) * d_conv <= c1 * d_conv) by (apply Nat.mul_le_mono_r; lia). nia. }
  subst c2. split; lia.
Qed.

Close Scope nat_scope.

End DeltaNetIndex.

(* ===================================================================== *)
(* 3. Pure-PTLF16 DeltaNet scalar specs                                  *)
(* ===================================================================== *)

Section DeltaNetPTLF16.

Open Scope Z_scope.

Definition p16_ln_spec (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then Z.lor SIGN16 CODE_MAX16
  else
    let d := r - BIAS16 in
    if d =? 0 then 0
    else
      let abs_d := p16_of_pos_int (Z.abs d) in
      let res := p16_div abs_d INV_LN_T16 in
      if d <? 0 then p16_neg res else res.

Definition p16_softplus_spec (x : Z) : Z :=
  if code_r x =? 0 then p16_ln_spec (p16_of_pos_int 2)
  else if negb (code_neg x) then
    p16_add x (p16_ln_spec (p16_add BIAS16 (p16_exp (p16_neg x))))
  else
    p16_ln_spec (p16_add BIAS16 (p16_exp x)).

Definition p16_dn_decay_spec (a alpha dt : Z) : Z :=
  p16_exp (p16_mul a (p16_softplus_spec (p16_add alpha dt))).

Definition p16_dn_beta_spec (b : Z) : Z :=
  p16_sigmoid b.

Definition p16_qgate_mul_spec (attn_val gate_val : Z) : Z :=
  p16_mul attn_val (p16_sigmoid gate_val).

Close Scope Z_scope.

End DeltaNetPTLF16.
