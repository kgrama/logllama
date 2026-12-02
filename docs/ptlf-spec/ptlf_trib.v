(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_trib.v -- the tribonacci scale ladder.                           *)
(*                                                                       *)
(* T is the real root of x^3 = x^2 + x + 1 in [1,2], about           *)
(* 1.8392867552141612.  Every integer power of T is an exact element of  *)
(* Z[T]: T^n = a*T^2 + b*T + c, carried as the integer triple (a,b,c).   *)
(*                                                                       *)
(* Result: the up map (a,b,c) -> (a+b, a+c, a) and the down map          *)
(* (a,b,c) -> (c, a-c, b-c) are mutually inverse on Z^3 and multiply the *)
(* value by T and by T^-1; tpow n evaluates to T^n at every integer n.   *)
(*                                                                       *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals Lia Lra.

Open Scope R_scope.

(* --------------------------------------------------------------------- *)
(* 1. T exists, is unique in [1,2], and satisfies the cubic               *)
(* --------------------------------------------------------------------- *)

Definition trib_poly (x : R) : R := x*x*x - x*x - x - 1.

Lemma trib_poly_cont : continuity trib_poly.
Proof. unfold trib_poly. reg. Qed.

Definition trib_root : {z : R | 1 <= z <= 2 /\ trib_poly z = 0}.
Proof.
  apply IVT.
  - exact trib_poly_cont.
  - lra.
  - unfold trib_poly; lra.
  - unfold trib_poly; lra.
Defined.

Definition TR : R := proj1_sig trib_root.

Lemma TR_spec : 1 <= TR <= 2 /\ trib_poly TR = 0.
Proof. exact (proj2_sig trib_root). Qed.

Lemma TR_range : 1 <= TR <= 2.
Proof. exact (proj1 TR_spec). Qed.

(* T^3 = T^2 + T + 1. *)
Theorem TR_cubic : TR * TR * TR = TR * TR + TR + 1.
Proof.
  pose proof (proj2 TR_spec) as Hz. unfold trib_poly in Hz. lra.
Qed.

Lemma TR_gt_1 : 1 < TR.
Proof.
  pose proof TR_range as Hr. pose proof TR_cubic as Hc.
  destruct Hr as [H1 H2].
  assert (TR <> 1) by (intro E; rewrite E in Hc; lra).
  lra.
Qed.

Lemma TR_pos : 0 < TR. Proof. pose proof TR_gt_1; lra. Qed.
Lemma TR_neq_0 : TR <> 0. Proof. pose proof TR_pos; lra. Qed.

Lemma trib_diff : forall x y,
  trib_poly y - trib_poly x = (y - x) * (y*y + y*x + x*x - y - x - 1).
Proof. intros. unfold trib_poly. ring. Qed.

(* The root is unique on [1,2]: the second factor is positive there. *)
Theorem TR_unique : forall z, 1 <= z <= 2 -> trib_poly z = 0 -> z = TR.
Proof.
  intros z [Hz1 Hz2] Hz0.
  pose proof TR_range as [Ht1 Ht2]. pose proof TR_gt_1 as Hg.
  pose proof (proj2 TR_spec) as Ht0.
  pose proof (trib_diff z TR) as Hd.
  assert (H1 : 0 < TR*TR - TR) by nra.
  assert (H2 : 0 <= z*z - z) by nra.
  assert (H3 : 0 <= TR*z - 1) by nra.
  assert (Hf : 0 < TR*TR + TR*z + z*z - TR - z - 1) by lra.
  nra.
Qed.

(* The sign of trib_poly locates T, so a rational bracket is a pair of
   lra evaluations. *)
Lemma TR_lower : forall z, 1 <= z <= 2 -> trib_poly z < 0 -> z < TR.
Proof.
  intros z [Hz1 Hz2] Hneg.
  pose proof TR_range as [Ht1 Ht2]. pose proof TR_gt_1 as Hg.
  pose proof (proj2 TR_spec) as Ht0.
  pose proof (trib_diff z TR) as Hd.
  assert (H1 : 0 < TR*TR - TR) by nra.
  assert (H2 : 0 <= z*z - z) by nra.
  assert (H3 : 0 <= TR*z - 1) by nra.
  assert (Hf : 0 < TR*TR + TR*z + z*z - TR - z - 1) by lra.
  nra.
Qed.

Lemma TR_upper : forall z, 1 <= z <= 2 -> 0 < trib_poly z -> TR < z.
Proof.
  intros z [Hz1 Hz2] Hpos.
  pose proof TR_range as [Ht1 Ht2]. pose proof TR_gt_1 as Hg.
  pose proof (proj2 TR_spec) as Ht0.
  pose proof (trib_diff z TR) as Hd.
  assert (H1 : 0 < TR*TR - TR) by nra.
  assert (H2 : 0 <= z*z - z) by nra.
  assert (H3 : 0 <= TR*z - 1) by nra.
  assert (Hf : 0 < TR*TR + TR*z + z*z - TR - z - 1) by lra.
  nra.
Qed.

Corollary TR_bounds : 18/10 < TR < 184/100.
Proof.
  split.
  - apply TR_lower; unfold trib_poly; lra.
  - apply TR_upper; unfold trib_poly; lra.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Z[T]: the exact triple and the two maps                          *)
(* --------------------------------------------------------------------- *)

Definition ztv (t : Z * Z * Z) : R :=
  let '(a, b, c) := t in IZR a * (TR * TR) + IZR b * TR + IZR c.

(* (a, b, c) -> (a + b, a + c, a) *)
Definition zt_up (t : Z * Z * Z) : Z * Z * Z :=
  let '(a, b, c) := t in ((a + b)%Z, (a + c)%Z, a).

(* (a, b, c) -> (c, a - c, b - c) *)
Definition zt_dn (t : Z * Z * Z) : Z * Z * Z :=
  let '(a, b, c) := t in (c, (a - c)%Z, (b - c)%Z).

(* One step of the recurrence, at the level of reals: multiplying by T is
   the coefficient shift, because T^3 folds back into the triple. *)
Lemma zt_shift : forall x y z : R,
  TR * (x * (TR * TR) + y * TR + z) = (x + y) * (TR * TR) + (x + z) * TR + x.
Proof.
  intros x y z. pose proof TR_cubic as Hc.
  replace (TR * (x * (TR * TR) + y * TR + z))
     with (x * (TR * TR * TR) + y * (TR * TR) + z * TR) by ring.
  rewrite Hc. ring.
Qed.

Theorem zt_up_mul : forall t, ztv (zt_up t) = TR * ztv t.
Proof.
  intros [[a b] c]. cbn. rewrite !plus_IZR. symmetry. apply zt_shift.
Qed.

Theorem zt_dn_mul : forall t, TR * ztv (zt_dn t) = ztv t.
Proof.
  intros [[a b] c]. cbn. rewrite !minus_IZR, zt_shift. ring.
Qed.

(* The two maps are inverse on Z^3, so a negative power is built without
   taking a reciprocal. *)
Theorem zt_dn_up : forall t, zt_dn (zt_up t) = t.
Proof. intros [[a b] c]. cbn. repeat f_equal; lia. Qed.

Theorem zt_up_dn : forall t, zt_up (zt_dn t) = t.
Proof. intros [[a b] c]. cbn. repeat f_equal; lia. Qed.

(* T^-1 = T^2 - T - 1, as the down map applied to T^0. *)
Example zt_dn_one : zt_dn (0, 0, 1)%Z = (1, -1, -1)%Z.
Proof. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 3. tpow: the iterated maps, and their value                           *)
(* --------------------------------------------------------------------- *)

Fixpoint zt_upn (k : nat) (t : Z * Z * Z) : Z * Z * Z :=
  match k with O => t | S k' => zt_up (zt_upn k' t) end.

Fixpoint zt_dnn (k : nat) (t : Z * Z * Z) : Z * Z * Z :=
  match k with O => t | S k' => zt_dn (zt_dnn k' t) end.

(* Start at T^0 = (0,0,1) and apply the up or down map |n| times. *)
Definition zt_one : Z * Z * Z := (0, 0, 1)%Z.

Definition tpow (n : Z) : Z * Z * Z :=
  if Z.leb 0 n then zt_upn (Z.to_nat n) zt_one else zt_dnn (Z.to_nat (- n)) zt_one.

Lemma ztv_one : ztv zt_one = 1.
Proof. unfold zt_one, ztv. simpl. lra. Qed.

Lemma zt_upn_val : forall k t, ztv (zt_upn k t) = TR ^ k * ztv t.
Proof.
  induction k as [|k IH]; intro t; simpl.
  - lra.
  - rewrite zt_up_mul, IH. lra.
Qed.

Lemma zt_dnn_val : forall k t, TR ^ k * ztv (zt_dnn k t) = ztv t.
Proof.
  induction k as [|k IH]; intro t; simpl.
  - lra.
  - rewrite <- (IH t).
    pose proof (zt_dn_mul (zt_dnn k t)) as H. rewrite <- H. ring.
Qed.

Lemma TR_pow_neq_0 : forall k, TR ^ k <> 0.
Proof. intro k. apply pow_nonzero, TR_neq_0. Qed.

Theorem tpow_val : forall n, ztv (tpow n) = powerRZ TR n.
Proof.
  intro n. unfold tpow. destruct (Z.leb_spec 0 n) as [Hn|Hn].
  - rewrite zt_upn_val, ztv_one, Rmult_1_r.
    rewrite pow_powerRZ, Z2Nat.id by lia. reflexivity.
  - assert (Hk : TR ^ Z.to_nat (- n) * ztv (zt_dnn (Z.to_nat (- n)) zt_one) = 1)
      by (rewrite zt_dnn_val; apply ztv_one).
    assert (Hv : ztv (zt_dnn (Z.to_nat (- n)) zt_one) = / (TR ^ Z.to_nat (- n))).
    { apply (Rmult_eq_reg_l (TR ^ Z.to_nat (- n))); [| apply TR_pow_neq_0].
      rewrite Hk, Rinv_r by apply TR_pow_neq_0. reflexivity. }
    rewrite Hv.
    replace n with (- (- n))%Z at 2 by lia.
    rewrite powerRZ_neg' by exact TR_neq_0.
    rewrite pow_powerRZ, Z2Nat.id by lia. reflexivity.
Qed.

(* The ladder is multiplicative at every integer exponent. *)
Corollary tpow_additive : forall m n,
  ztv (tpow (m + n)) = ztv (tpow m) * ztv (tpow n).
Proof.
  intros m n. rewrite !tpow_val. apply powerRZ_add, TR_neq_0.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Sign of the coefficients                                            *)
(* --------------------------------------------------------------------- *)

Definition zt_nonneg (t : Z * Z * Z) : Prop :=
  let '(a, b, c) := t in (0 <= a /\ 0 <= b /\ 0 <= c)%Z.

(* Going up, all three coefficients stay non-negative, so evaluating a
   positive power sums three like-signed terms. *)
Theorem zt_upn_nonneg : forall k, zt_nonneg (zt_upn k zt_one).
Proof.
  induction k as [|k IH]; simpl.
  - unfold zt_one; simpl; lia.
  - destruct (zt_upn k zt_one) as [[a b] c]. simpl in *. lia.
Qed.

(* A negative power is the reciprocal of the positive one. *)
Theorem tpow_neg_is_reciprocal : forall n, (0 < n)%Z ->
  ztv (tpow (- n)) = / ztv (tpow n).
Proof.
  intros n Hn. rewrite !tpow_val.
  rewrite powerRZ_neg' by exact TR_neq_0. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Table extent                                                       *)
(* --------------------------------------------------------------------- *)

Definition TOFF : Z := 143.

(* The power table holds 2*TOFF + 1 entries, index k + TOFF for exponent
   k.  TOFF keeps T^+-TOFF a normal float: T^143 = 1.03e38 is under
   FLT_MAX and T^-143 = 1.22e-38 is over FLT_MIN. *)
Definition tscale_index (k : Z) : Z := k + TOFF.

Theorem tscale_index_range : forall k,
  (- TOFF <= k <= TOFF)%Z -> (0 <= tscale_index k <= 2 * TOFF)%Z.
Proof. unfold tscale_index, TOFF. lia. Qed.

(* --------------------------------------------------------------------- *)
(* 6. T^k as a real, for the rest of the spec                             *)
(* --------------------------------------------------------------------- *)

Definition pw (k : Z) : R := powerRZ TR k.

Lemma pw_val : forall k, pw k = ztv (tpow k).
Proof. intro k. unfold pw. rewrite tpow_val. reflexivity. Qed.

Lemma pw_pos : forall k, 0 < pw k.
Proof. intro k. apply powerRZ_lt, TR_pos. Qed.

Lemma pw_1 : pw 1 = TR.
Proof. unfold pw. simpl. ring. Qed.

Lemma pw_add : forall m n, pw (m + n) = pw m * pw n.
Proof. intros. apply powerRZ_add, TR_neq_0. Qed.

Lemma pw_ge_1 : forall k, (0 <= k)%Z -> 1 <= pw k.
Proof.
  intros k Hk. unfold pw.
  rewrite <- (Z2Nat.id k) by lia. rewrite <- pow_powerRZ.
  apply pow_R1_Rle. pose proof TR_gt_1; lra.
Qed.

Lemma pw_mono : forall m n, (m <= n)%Z -> pw m <= pw n.
Proof.
  intros m n H. replace n with (m + (n - m))%Z by lia. rewrite pw_add.
  pose proof (pw_pos m). pose proof (pw_ge_1 (n - m) ltac:(lia)). nra.
Qed.

Lemma pw_gt_1 : forall k, (0 < k)%Z -> 1 < pw k.
Proof.
  intros k Hk. replace k with (1 + (k - 1))%Z by lia.
  rewrite pw_add, pw_1.
  pose proof (pw_ge_1 (k - 1) ltac:(lia)). pose proof TR_gt_1. nra.
Qed.

Lemma pw_strict : forall m n, (m < n)%Z -> pw m < pw n.
Proof.
  intros m n H. replace n with (m + (n - m))%Z by lia. rewrite pw_add.
  pose proof (pw_pos m). pose proof (pw_gt_1 (n - m) ltac:(lia)). nra.
Qed.
