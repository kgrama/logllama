(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_hadamard.v -- the block rotation used by the PTLF mX formats.    *)
(*                                                                       *)
(* A Walsh-Hadamard transform on 2^k values, normalised by 1/sqrt(2^k),  *)
(* and a chunked form for lengths that are not a power of two: the       *)
(* length is split into its binary parts (31 = 16+8+4+2+1) and each part *)
(* is rotated on its own.  A part of length 1 is left as is.             *)
(*                                                                       *)
(* Results:                                                              *)
(*   - the unnormalised transform applied twice is 2^k times the input;  *)
(*   - it scales the sum of squares by 2^k;                              *)
(*   - the normalised rotation is its own inverse and keeps the sum of   *)
(*     squares, so an error vector has the same size on both sides;      *)
(*   - the same three facts hold for the chunked rotation;               *)
(*   - the binary split of any n <= 32 sums back to n.                   *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
Import ListNotations.

Open Scope R_scope.

(* --------------------------------------------------------------------- *)
(* 1. Vectors as lists                                                   *)
(* --------------------------------------------------------------------- *)

Fixpoint vzip (f : R -> R -> R) (u w : list R) : list R :=
  match u, w with
  | a :: u', b :: w' => f a b :: vzip f u' w'
  | _, _ => []
  end.

Notation vadd := (vzip Rplus).
Notation vsub := (vzip Rminus).

Definition vscale (c : R) (v : list R) : list R := map (Rmult c) v.

Fixpoint sumsq (v : list R) : R :=
  match v with [] => 0 | a :: v' => a * a + sumsq v' end.

Lemma vzip_nil_r : forall f u, vzip f u [] = [].
Proof. intros f [|a u]; reflexivity. Qed.

Lemma vzip_length : forall f u w,
  length u = length w -> length (vzip f u w) = length u.
Proof.
  intros f u. induction u as [|a u IH]; intros [|b w] H; simpl in *;
    try lia; try reflexivity.
  f_equal. apply IH. lia.
Qed.

Lemma vzip_app : forall f u1 u2 w1 w2, length u1 = length w1 ->
  vzip f (u1 ++ u2) (w1 ++ w2) = vzip f u1 w1 ++ vzip f u2 w2.
Proof.
  intros f u1. induction u1 as [|a u1 IH]; intros u2 [|b w1] w2 H; simpl in *;
    try lia; try reflexivity.
  f_equal. apply IH. lia.
Qed.

Lemma firstn_vzip : forall f n u w,
  firstn n (vzip f u w) = vzip f (firstn n u) (firstn n w).
Proof.
  intros f n. induction n as [|n IH]; intros [|a u] [|b w]; simpl;
    try reflexivity.
  f_equal. apply IH.
Qed.

Lemma skipn_vzip : forall f n u w,
  skipn n (vzip f u w) = vzip f (skipn n u) (skipn n w).
Proof.
  intros f n. induction n as [|n IH]; intros [|a u] [|b w]; simpl;
    try reflexivity; try (symmetry; apply vzip_nil_r).
  apply IH.
Qed.

Lemma sumsq_app : forall u w, sumsq (u ++ w) = sumsq u + sumsq w.
Proof. induction u as [|a u IH]; intro w; simpl; [ring | rewrite IH; ring]. Qed.

Lemma vscale_length : forall c v, length (vscale c v) = length v.
Proof. intros. unfold vscale. apply length_map. Qed.

Lemma vscale_app : forall c u w, vscale c (u ++ w) = vscale c u ++ vscale c w.
Proof. intros. unfold vscale. apply map_app. Qed.

Lemma firstn_vscale : forall n c v, firstn n (vscale c v) = vscale c (firstn n v).
Proof. intros. unfold vscale. apply firstn_map. Qed.

Lemma skipn_vscale : forall n c v, skipn n (vscale c v) = vscale c (skipn n v).
Proof. intros. unfold vscale. apply skipn_map. Qed.

Lemma vscale_vscale : forall c d v, vscale c (vscale d v) = vscale (c * d) v.
Proof.
  intros. unfold vscale. rewrite map_map. apply map_ext. intro. ring.
Qed.

Lemma vscale_1 : forall v, vscale 1 v = v.
Proof.
  unfold vscale. induction v as [|a v IH]; simpl; [reflexivity|].
  rewrite IH, Rmult_1_l. reflexivity.
Qed.

Lemma vscale_vadd : forall c u w, vscale c (vadd u w) = vadd (vscale c u) (vscale c w).
Proof.
  intros c u. induction u as [|a u IH]; intros [|b w]; unfold vscale in *; simpl;
    try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma vscale_vsub : forall c u w, vscale c (vsub u w) = vsub (vscale c u) (vscale c w).
Proof.
  intros c u. induction u as [|a u IH]; intros [|b w]; unfold vscale in *; simpl;
    try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma sumsq_vscale : forall c v, sumsq (vscale c v) = c * c * sumsq v.
Proof.
  intros c v. unfold vscale. induction v as [|a v IH]; simpl; [ring|].
  rewrite IH. ring.
Qed.

Lemma vsub_as_vadd : forall u w, vsub u w = vadd u (vscale (-1) w).
Proof.
  intro u. induction u as [|a u IH]; intros [|b w]; unfold vscale in *; simpl;
    try reflexivity.
  f_equal; [ring | apply IH].
Qed.

(* Pointwise identities behind one butterfly step. *)
Lemma vadd_swap : forall a b c d,
  vadd (vadd a b) (vadd c d) = vadd (vadd a c) (vadd b d).
Proof.
  intro a. induction a as [|x a IH]; intros [|y b] [|z c] [|t d]; simpl;
    try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma vsub_swap : forall a b c d,
  vsub (vadd a b) (vadd c d) = vadd (vsub a c) (vsub b d).
Proof.
  intro a. induction a as [|x a IH]; intros [|y b] [|z c] [|t d]; simpl;
    try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma vadd_vadd_vsub : forall a b,
  length a = length b -> vadd (vadd a b) (vsub a b) = vscale 2 a.
Proof.
  unfold vscale. intro a. induction a as [|x a IH]; intros [|y b] H; simpl in *;
    try lia; try reflexivity.
  f_equal; [ring | apply IH; lia].
Qed.

Lemma vsub_vadd_vsub : forall a b,
  length a = length b -> vsub (vadd a b) (vsub a b) = vscale 2 b.
Proof.
  unfold vscale. intro a. induction a as [|x a IH]; intros [|y b] H; simpl in *;
    try lia; try reflexivity.
  f_equal; [ring | apply IH; lia].
Qed.

Lemma sumsq_vadd_vsub : forall a b, length a = length b ->
  sumsq (vadd a b) + sumsq (vsub a b) = 2 * (sumsq a + sumsq b).
Proof.
  intro a. induction a as [|x a IH]; intros [|y b] H; simpl in *;
    try lia; try ring.
  specialize (IH b ltac:(lia)). nra.
Qed.

Lemma firstn_app_len : forall (l1 l2 : list R) n,
  length l1 = n -> firstn n (l1 ++ l2) = l1.
Proof.
  intros l1 l2 n H. subst n.
  induction l1 as [|a l1 IH]; simpl; [reflexivity | f_equal; exact IH].
Qed.

Lemma skipn_app_len : forall (l1 l2 : list R) n,
  length l1 = n -> skipn n (l1 ++ l2) = l2.
Proof.
  intros l1 l2 n H. subst n.
  induction l1 as [|a l1 IH]; simpl; [reflexivity | exact IH].
Qed.

(* --------------------------------------------------------------------- *)
(* 2. The transform on 2^k values                                        *)
(* --------------------------------------------------------------------- *)

(* Halves a and b become (Ha + Hb) and (Ha - Hb). *)
Fixpoint fwht (k : nat) (v : list R) : list R :=
  match k with
  | O => v
  | S k' =>
      let ha := fwht k' (firstn (2 ^ k') v) in
      let hb := fwht k' (skipn (2 ^ k') v) in
      vadd ha hb ++ vsub ha hb
  end.

Lemma pow2_S : forall k, (2 ^ S k = 2 ^ k + 2 ^ k)%nat.
Proof. intro k. simpl. lia. Qed.

Lemma fwht_length : forall k v,
  length v = (2 ^ k)%nat -> length (fwht k v) = (2 ^ k)%nat.
Proof.
  induction k as [|k IH]; intros v Hv; cbn [fwht]; [exact Hv|].
  rewrite pow2_S in *.
  assert (Ha : length (firstn (2 ^ k) v) = (2 ^ k)%nat)
    by (rewrite length_firstn; lia).
  assert (Hb : length (skipn (2 ^ k) v) = (2 ^ k)%nat)
    by (rewrite length_skipn; lia).
  pose proof (IH _ Ha) as HA. pose proof (IH _ Hb) as HB.
  rewrite length_app, !vzip_length by lia. lia.
Qed.

Lemma fwht_vscale : forall k c v, fwht k (vscale c v) = vscale c (fwht k v).
Proof.
  induction k as [|k IH]; intros c v; cbn [fwht]; [reflexivity|].
  rewrite firstn_vscale, skipn_vscale, !IH.
  rewrite vscale_app, vscale_vadd, vscale_vsub. reflexivity.
Qed.

Lemma fwht_vadd : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  fwht k (vadd u w) = vadd (fwht k u) (fwht k w).
Proof.
  induction k as [|k IH]; intros u w Hu Hw; cbn [fwht]; [reflexivity|].
  rewrite pow2_S in Hu, Hw.
  rewrite firstn_vzip, skipn_vzip.
  rewrite IH by (first [rewrite length_firstn | rewrite length_skipn]; lia).
  rewrite IH by (first [rewrite length_firstn | rewrite length_skipn]; lia).
  set (a1 := fwht k (firstn (2 ^ k) u)). set (a2 := fwht k (skipn (2 ^ k) u)).
  set (b1 := fwht k (firstn (2 ^ k) w)). set (b2 := fwht k (skipn (2 ^ k) w)).
  assert (L1 : length a1 = (2 ^ k)%nat)
    by (apply fwht_length; rewrite length_firstn; lia).
  assert (L2 : length a2 = (2 ^ k)%nat)
    by (apply fwht_length; rewrite length_skipn; lia).
  assert (L3 : length b1 = (2 ^ k)%nat)
    by (apply fwht_length; rewrite length_firstn; lia).
  assert (L4 : length b2 = (2 ^ k)%nat)
    by (apply fwht_length; rewrite length_skipn; lia).
  rewrite (vzip_app Rplus (vadd a1 a2) (vsub a1 a2) (vadd b1 b2) (vsub b1 b2))
    by (rewrite !vzip_length; lia).
  rewrite (vadd_swap a1 b1 a2 b2), (vsub_swap a1 b1 a2 b2). reflexivity.
Qed.

Lemma fwht_vsub : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  fwht k (vsub u w) = vsub (fwht k u) (fwht k w).
Proof.
  intros k u w Hu Hw. rewrite !vsub_as_vadd.
  rewrite fwht_vadd by (try rewrite vscale_length; assumption).
  rewrite fwht_vscale. reflexivity.
Qed.

Theorem fwht_invol : forall k v,
  length v = (2 ^ k)%nat -> fwht k (fwht k v) = vscale (2 ^ k) v.
Proof.
  induction k as [|k IH]; intros v Hv.
  - cbn [fwht pow]. symmetry. apply vscale_1.
  - pose proof Hv as Hv'. rewrite pow2_S in Hv'.
    cbn [fwht].
    set (a := firstn (2 ^ k) v). set (b := skipn (2 ^ k) v).
    assert (La : length a = (2 ^ k)%nat) by (unfold a; rewrite length_firstn; lia).
    assert (Lb : length b = (2 ^ k)%nat) by (unfold b; rewrite length_skipn; lia).
    set (ha := fwht k a). set (hb := fwht k b).
    assert (LA : length ha = (2 ^ k)%nat) by (apply fwht_length; exact La).
    assert (LB : length hb = (2 ^ k)%nat) by (apply fwht_length; exact Lb).
    rewrite firstn_app_len, skipn_app_len by (rewrite vzip_length; lia).
    rewrite fwht_vadd, fwht_vsub by first [exact LA | exact LB].
    unfold ha, hb. rewrite !IH by first [exact La | exact Lb].
    rewrite vadd_vadd_vsub, vsub_vadd_vsub by (rewrite !vscale_length; lia).
    rewrite !vscale_vscale, <- vscale_app.
    unfold a, b. rewrite firstn_skipn. reflexivity.
Qed.

Theorem fwht_sumsq : forall k v,
  length v = (2 ^ k)%nat -> sumsq (fwht k v) = 2 ^ k * sumsq v.
Proof.
  induction k as [|k IH]; intros v Hv.
  - cbn [fwht pow]. ring.
  - pose proof Hv as Hv'. rewrite pow2_S in Hv'.
    cbn [fwht].
    set (a := firstn (2 ^ k) v). set (b := skipn (2 ^ k) v).
    assert (La : length a = (2 ^ k)%nat) by (unfold a; rewrite length_firstn; lia).
    assert (Lb : length b = (2 ^ k)%nat) by (unfold b; rewrite length_skipn; lia).
    assert (LA : length (fwht k a) = (2 ^ k)%nat) by (apply fwht_length; exact La).
    assert (LB : length (fwht k b) = (2 ^ k)%nat) by (apply fwht_length; exact Lb).
    rewrite sumsq_app, sumsq_vadd_vsub by lia.
    rewrite !IH by first [exact La | exact Lb].
    assert (Hs : sumsq v = sumsq a + sumsq b)
      by (unfold a, b; rewrite <- sumsq_app, firstn_skipn; reflexivity).
    rewrite Hs. change (2 ^ S k) with (2 * 2 ^ k). ring.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. The normalised rotation                                            *)
(* --------------------------------------------------------------------- *)

Definition rot (k : nat) (v : list R) : list R := vscale (/ sqrt (2 ^ k)) (fwht k v).

Lemma pow2_pos : forall k, 0 < 2 ^ k.
Proof. intro k. apply pow_lt. lra. Qed.

Lemma inv_sqrt_sq : forall k, / sqrt (2 ^ k) * / sqrt (2 ^ k) * 2 ^ k = 1.
Proof.
  intro k. pose proof (pow2_pos k).
  rewrite <- Rinv_mult, sqrt_sqrt by lra. field. lra.
Qed.

Lemma rot_length : forall k v,
  length v = (2 ^ k)%nat -> length (rot k v) = (2 ^ k)%nat.
Proof. intros k v H. unfold rot. rewrite vscale_length. apply fwht_length, H. Qed.

Theorem rot_invol : forall k v, length v = (2 ^ k)%nat -> rot k (rot k v) = v.
Proof.
  intros k v H. unfold rot.
  rewrite fwht_vscale, fwht_invol by exact H.
  rewrite !vscale_vscale, inv_sqrt_sq. apply vscale_1.
Qed.

Theorem rot_sumsq : forall k v, length v = (2 ^ k)%nat -> sumsq (rot k v) = sumsq v.
Proof.
  intros k v H. unfold rot.
  rewrite sumsq_vscale, fwht_sumsq by exact H.
  pose proof (inv_sqrt_sq k) as E. set (c := / sqrt (2 ^ k)) in *.
  replace (c * c * (2 ^ k * sumsq v)) with (c * c * 2 ^ k * sumsq v) by ring.
  rewrite E. ring.
Qed.

Lemma rot_vsub : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  rot k (vsub u w) = vsub (rot k u) (rot k w).
Proof.
  intros k u w Hu Hw. unfold rot. rewrite fwht_vsub by assumption.
  apply vscale_vsub.
Qed.

Lemma rot_vscale : forall k c v, rot k (vscale c v) = vscale c (rot k v).
Proof.
  intros. unfold rot. rewrite fwht_vscale, !vscale_vscale. f_equal. ring.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Chunked rotation for any length                                    *)
(* --------------------------------------------------------------------- *)

Fixpoint span (ks : list nat) : nat :=
  match ks with [] => O | k :: ks' => (2 ^ k + span ks')%nat end.

(* Each exponent k takes the next 2^k values and rotates them. *)
Fixpoint crot (ks : list nat) (v : list R) : list R :=
  match ks with
  | [] => v
  | k :: ks' => rot k (firstn (2 ^ k) v) ++ crot ks' (skipn (2 ^ k) v)
  end.

Lemma crot_length : forall ks v,
  length v = span ks -> length (crot ks v) = length v.
Proof.
  induction ks as [|k ks IH]; intros v H; cbn [crot]; [reflexivity|].
  simpl in H.
  rewrite length_app, rot_length by (rewrite length_firstn; lia).
  rewrite IH by (rewrite length_skipn; lia).
  rewrite length_skipn. lia.
Qed.

Theorem crot_invol : forall ks v, length v = span ks -> crot ks (crot ks v) = v.
Proof.
  induction ks as [|k ks IH]; intros v H; cbn [crot]; [reflexivity|].
  simpl in H.
  assert (Ha : length (firstn (2 ^ k) v) = (2 ^ k)%nat)
    by (rewrite length_firstn; lia).
  assert (Hb : length (skipn (2 ^ k) v) = span ks)
    by (rewrite length_skipn; lia).
  rewrite firstn_app_len, skipn_app_len by (apply rot_length, Ha).
  rewrite rot_invol, IH by assumption.
  apply firstn_skipn.
Qed.

Theorem crot_sumsq : forall ks v, length v = span ks -> sumsq (crot ks v) = sumsq v.
Proof.
  induction ks as [|k ks IH]; intros v H; cbn [crot]; [reflexivity|].
  simpl in H.
  rewrite sumsq_app, rot_sumsq by (rewrite length_firstn; lia).
  rewrite IH by (rewrite length_skipn; lia).
  rewrite <- sumsq_app, firstn_skipn. reflexivity.
Qed.

Theorem crot_vsub : forall ks u w,
  length u = span ks -> length w = span ks ->
  crot ks (vsub u w) = vsub (crot ks u) (crot ks w).
Proof.
  induction ks as [|k ks IH]; intros u w Hu Hw; cbn [crot]; [reflexivity|].
  simpl in Hu, Hw.
  rewrite firstn_vzip, skipn_vzip.
  rewrite rot_vsub by (rewrite length_firstn; lia).
  rewrite IH by (rewrite length_skipn; lia).
  rewrite vzip_app; [reflexivity|].
  rewrite !rot_length by (rewrite length_firstn; lia). reflexivity.
Qed.

(* Dividing by the scale before or after the rotation gives the same
   values: the rotation is linear. *)
Theorem crot_vscale : forall ks c v, crot ks (vscale c v) = vscale c (crot ks v).
Proof.
  induction ks as [|k ks IH]; intros c v; cbn [crot]; [reflexivity|].
  rewrite firstn_vscale, skipn_vscale, rot_vscale, IH, vscale_app.
  reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. The binary split of a block length                                 *)
(* --------------------------------------------------------------------- *)

(* Set bits of n, largest first.  A block holds at most 32 values. *)
Definition chunk_exps (n : nat) : list nat :=
  filter (fun k => Nat.testbit n k) (5 :: 4 :: 3 :: 2 :: 1 :: 0 :: nil)%nat.

Definition chunk_check : bool :=
  forallb (fun n => Nat.eqb (span (chunk_exps n)) n) (seq 0 33).

Lemma chunk_check_ok : chunk_check = true.
Proof. vm_compute. reflexivity. Qed.

Theorem chunk_span : forall n, (n <= 32)%nat -> span (chunk_exps n) = n.
Proof.
  intros n Hn. pose proof chunk_check_ok as C.
  unfold chunk_check in C. rewrite forallb_forall in C.
  apply Nat.eqb_eq, C, in_seq. lia.
Qed.

Example chunk_full : chunk_exps 32 = (5 :: nil)%nat.
Proof. reflexivity. Qed.

Example chunk_31 : chunk_exps 31 = (4 :: 3 :: 2 :: 1 :: 0 :: nil)%nat.
Proof. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Dot-product invariance and signed Hadamard (H * D)                 *)
(* --------------------------------------------------------------------- *)

Fixpoint vdot (u w : list R) : R :=
  match u, w with
  | a :: u', b :: w' => a * b + vdot u' w'
  | _, _ => 0
  end.

Lemma vdot_vadd_sumsq : forall u w,
  length u = length w ->
  sumsq (vadd u w) = sumsq u + 2 * vdot u w + sumsq w.
Proof.
  intro u. induction u as [|a u IH]; intros [|b w] H; simpl in *;
    try lia; [ring|].
  rewrite IH by lia. ring.
Qed.

Theorem rot_vadd_h : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  rot k (vadd u w) = vadd (rot k u) (rot k w).
Proof.
  intros k u w Hu Hw. unfold rot.
  rewrite fwht_vadd by assumption. apply vscale_vadd.
Qed.

Theorem rot_vdot : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  vdot (rot k u) (rot k w) = vdot u w.
Proof.
  intros k u w Hu Hw.
  assert (Hlu : length (rot k u) = (2 ^ k)%nat) by (apply rot_length; exact Hu).
  assert (Hlw : length (rot k w) = (2 ^ k)%nat) by (apply rot_length; exact Hw).
  assert (Hsum : sumsq (vadd (rot k u) (rot k w)) = sumsq (vadd u w)).
  { rewrite <- rot_vadd_h by assumption.
    apply rot_sumsq. rewrite vzip_length; lia. }
  rewrite !vdot_vadd_sumsq in Hsum by lia.
  rewrite !rot_sumsq in Hsum by assumption.
  lra.
Qed.

(* Diagonal +/-1 sign-flip operator D: negates selected entries. *)
Fixpoint sign_diag (s : list bool) (v : list R) : list R :=
  match s, v with
  | neg :: s', a :: v' => (if neg then -a else a) :: sign_diag s' v'
  | _, _ => []
  end.

Lemma sign_diag_length : forall s v,
  length s = length v -> length (sign_diag s v) = length v.
Proof.
  intro s. induction s as [|b s IH]; intros [|a v] H; simpl in *;
    try lia; try reflexivity.
  f_equal. apply IH. lia.
Qed.

(* D^T D = D^2 = I. *)
Theorem sign_diag_invol : forall s v,
  length s = length v -> sign_diag s (sign_diag s v) = v.
Proof.
  intro s. induction s as [|b s IH]; intros [|a v] H; simpl in *;
    try lia; try reflexivity.
  f_equal; [destruct b; ring | apply IH; lia].
Qed.

Theorem sign_diag_sumsq : forall s v,
  length s = length v -> sumsq (sign_diag s v) = sumsq v.
Proof.
  intro s. induction s as [|b s IH]; intros [|a v] H; simpl in *;
    try lia; try ring.
  rewrite IH by lia. destruct b; ring.
Qed.

Theorem sign_diag_vdot : forall s u w,
  length s = length u -> length u = length w ->
  vdot (sign_diag s u) (sign_diag s w) = vdot u w.
Proof.
  intro s. induction s as [|b s IH]; intros [|a u] [|c w] H1 H2; simpl in *;
    try lia; try ring.
  rewrite IH by lia. destruct b; ring.
Qed.

Theorem sign_diag_vadd : forall s u w,
  length s = length u -> length u = length w ->
  sign_diag s (vadd u w) = vadd (sign_diag s u) (sign_diag s w).
Proof.
  intro s. induction s as [|b s IH]; intros [|a u] [|c w] H1 H2; simpl in *;
    try lia; try reflexivity.
  f_equal; [destruct b; ring | apply IH; lia].
Qed.

Theorem sign_diag_vscale : forall s c v,
  sign_diag s (vscale c v) = vscale c (sign_diag s v).
Proof.
  intro s. induction s as [|b s IH]; intros c [|a v]; simpl;
    try reflexivity.
  f_equal; [destruct b; ring | apply IH].
Qed.

(* Signed Walsh-Hadamard transform: srot k s v = H * (D * v). *)
Definition srot (k : nat) (s : list bool) (v : list R) : list R :=
  rot k (sign_diag s v).

Theorem srot_length : forall k s v,
  length s = (2 ^ k)%nat -> length v = (2 ^ k)%nat ->
  length (srot k s v) = (2 ^ k)%nat.
Proof.
  intros k s v Hs Hv. unfold srot.
  apply rot_length. rewrite sign_diag_length; lia.
Qed.

(* Parseval / L2-norm invariance of H * D. *)
Theorem srot_sumsq : forall k s v,
  length s = (2 ^ k)%nat -> length v = (2 ^ k)%nat ->
  sumsq (srot k s v) = sumsq v.
Proof.
  intros k s v Hs Hv. unfold srot.
  rewrite rot_sumsq by (rewrite sign_diag_length; lia).
  apply sign_diag_sumsq. lia.
Qed.

(* Inner-product invariance of H * D: <H D u, H D w> = <u, w>. *)
Theorem srot_vdot : forall k s u w,
  length s = (2 ^ k)%nat -> length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  vdot (srot k s u) (srot k s w) = vdot u w.
Proof.
  intros k s u w Hs Hu Hw. unfold srot.
  rewrite rot_vdot by (rewrite sign_diag_length; lia).
  apply sign_diag_vdot; lia.
Qed.

(* Linearity of H * D (preserves rotated-domain residual addition). *)
Theorem srot_vadd : forall k s u w,
  length s = (2 ^ k)%nat -> length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  srot k s (vadd u w) = vadd (srot k s u) (srot k s w).
Proof.
  intros k s u w Hs Hu Hw. unfold srot.
  rewrite sign_diag_vadd by lia.
  apply rot_vadd_h; rewrite sign_diag_length; lia.
Qed.

(* Exact inverse: (H * D)^-1 = D * H. *)
Theorem srot_inverse : forall k s v,
  length s = (2 ^ k)%nat -> length v = (2 ^ k)%nat ->
  sign_diag s (rot k (srot k s v)) = v.
Proof.
  intros k s v Hs Hv. unfold srot.
  rewrite rot_invol by (rewrite sign_diag_length; lia).
  apply sign_diag_invol. lia.
Qed.

(* Concrete 32-bit balanced bent sign mask PTLF_HAD32_SIGN_MASK = 0x87777888U:
   bit i = (i_0 & i_1) ^ (i_2 & i_3) ^ i_4.
   16 ones and 16 zeros -> DC bin (rot32[0]) of any constant vector is 0,
   and max |WH[i]| = 8 (optimal for balanced 32-bit +/-1 sequences). *)
Definition had32_sign_mask : Z := 2272753800%Z. (* 0x87777888 *)

Definition had32_signs : list bool :=
  map (fun i => Z.testbit had32_sign_mask (Z.of_nat i)) (seq 0 32).

Theorem had32_signs_length : length had32_signs = 32%nat.
Proof. reflexivity. Qed.

Theorem had32_signs_balanced : length (filter (fun b => b) had32_signs) = 16%nat.
Proof. vm_compute. reflexivity. Qed.

(* Antisymmetry of had32_sign_mask (0x8777 XOR 0x7888 = 0xFFFF):
   bit (i + 16) = negb (bit i) for all i in [0..15], enabling Stage 1 of
   FWHT32 to fuse sign_diag using a single 16-bit mask 0x7888. *)
Theorem had32_sign_mask_antisymmetric :
  forallb (fun i =>
    Bool.eqb (Z.testbit had32_sign_mask (Z.of_nat (i + 16)))
             (negb (Z.testbit had32_sign_mask (Z.of_nat i)))) (seq 0 16) = true.
Proof. vm_compute. reflexivity. Qed.

Lemma fwht_0_sum : forall k v,
  length v = (2 ^ k)%nat ->
  hd 0 (fwht k v) = fold_right Rplus 0 v.
Proof.
  induction k as [|k IH]; intros v Hv.
  - destruct v as [|a [|b v']]; simpl in *; try lia; ring.
  - simpl in Hv. cbn [fwht].
    set (ha := fwht k (firstn (2 ^ k) v)).
    set (hb := fwht k (skipn (2 ^ k) v)).
    assert (Hha : length ha = (2 ^ k)%nat) by (apply fwht_length; rewrite length_firstn; lia).
    assert (Hhb : length hb = (2 ^ k)%nat) by (apply fwht_length; rewrite length_skipn; lia).
    assert (Hha_ne : ha <> []) by (intro H; rewrite H in Hha; simpl in Hha; pose proof (Nat.pow_nonzero 2 k ltac:(lia)); lia).
    assert (Hhb_ne : hb <> []) by (intro H; rewrite H in Hhb; simpl in Hhb; pose proof (Nat.pow_nonzero 2 k ltac:(lia)); lia).
    destruct ha as [|a ha'] eqn:Eha; [contradiction|].
    destruct hb as [|b hb'] eqn:Ehb; [contradiction|].
    simpl.
    assert (Ha : a = fold_right Rplus 0 (firstn (2 ^ k) v)).
    { replace a with (hd 0 (a :: ha')) by reflexivity.
      rewrite <- Eha. apply IH. rewrite length_firstn; lia. }
    assert (Hb : b = fold_right Rplus 0 (skipn (2 ^ k) v)).
    { replace b with (hd 0 (b :: hb')) by reflexivity.
      rewrite <- Ehb. apply IH. rewrite length_skipn; lia. }
    rewrite Ha, Hb.
    rewrite <- (firstn_skipn (2 ^ k) v) at 3.
    clear. induction (firstn (2 ^ k) v) as [|x xs IHxs]; simpl; [ring | rewrite <- IHxs; ring].
Qed.

Lemma fold_sign_repeat : forall s c,
  fold_right Rplus 0 (sign_diag s (repeat c (length s))) =
  (INR (length (filter negb s)) - INR (length (filter (fun b => b) s))) * c.
Proof.
  induction s as [|b s IH]; intro c; cbn [length repeat sign_diag filter fold_right]; [simpl; ring|].
  rewrite IH. destruct b; cbn [filter negb length]; rewrite ?S_INR; ring.
Qed.

Theorem had32_dc_zero : forall c,
  hd 0 (srot 5 had32_signs (repeat c 32)) = 0.
Proof.
  intro c. unfold srot, rot, vscale.
  set (w := fwht 5 (sign_diag had32_signs (repeat c 32))).
  assert (Hwlen : length w = 32%nat).
  { unfold w. replace 32%nat with (2 ^ 5)%nat by reflexivity.
    apply fwht_length. rewrite sign_diag_length; [apply repeat_length|].
    rewrite had32_signs_length, repeat_length. reflexivity. }
  destruct w as [|w0 w'] eqn:Ew; [simpl in Hwlen; lia|].
  simpl.
  assert (Hw0 : w0 = fold_right Rplus 0 (sign_diag had32_signs (repeat c 32))).
  { replace w0 with (hd 0 (w0 :: w')) by reflexivity.
    rewrite <- Ew. unfold w. apply fwht_0_sum.
    rewrite sign_diag_length; [apply repeat_length|].
    rewrite had32_signs_length, repeat_length. reflexivity. }
  rewrite Hw0.
  replace 32%nat with (length had32_signs) by reflexivity.
  rewrite fold_sign_repeat.
  assert (Hpos : length (filter negb had32_signs) = 16%nat) by (vm_compute; reflexivity).
  rewrite Hpos, had32_signs_balanced. ring.
Qed.

(* --------------------------------------------------------------------- *)
(* 8. Left-rotation associativity: H (W x) = (H W) x                     *)
(* --------------------------------------------------------------------- *)

Lemma rot_vadd : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  rot k (vadd u w) = vadd (rot k u) (rot k w).
Proof.
  intros k u w Hu Hw. unfold rot. rewrite fwht_vadd by assumption.
  set (fu := fwht k u). set (fw := fwht k w). clearbody fu fw. clear Hu Hw.
  revert fw. induction fu as [|a u' IH]; intros [|b w']; cbn [vscale vadd vzip map combine]; try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma vscale_0_repeat : forall n,
  vscale 0 (repeat 0 n) = repeat 0 n.
Proof.
  induction n as [|n IH]; simpl; [reflexivity | f_equal; [ring | exact IH]].
Qed.

Lemma fwht_repeat0 : forall k,
  fwht k (repeat 0 (2 ^ k)) = repeat 0 (2 ^ k).
Proof.
  intro k.
  replace (repeat 0 (2 ^ k)) with (vscale 0 (repeat 0 (2 ^ k))) at 1 by apply vscale_0_repeat.
  rewrite fwht_vscale.
  pose proof (fwht_length k (repeat 0 (2 ^ k)) (repeat_length 0 (2 ^ k))) as Hl.
  set (w := fwht k (repeat 0 (2 ^ k))) in *. clearbody w.
  revert Hl. generalize (2 ^ k)%nat.
  induction w as [|a w' IH]; intros [|m] Hl; simpl in *; try discriminate; [reflexivity |].
  f_equal; [ring | apply IH; lia].
Qed.

Lemma rot_repeat0 : forall k,
  rot k (repeat 0 (2 ^ k)) = repeat 0 (2 ^ k).
Proof.
  intro k. unfold rot. rewrite fwht_repeat0.
  generalize (2 ^ k)%nat. induction n as [|n IH]; simpl; [reflexivity | f_equal; [ring | exact IH]].
Qed.

Fixpoint vlincomb (n : nat) (xs : list R) (cols : list (list R)) : list R :=
  match xs, cols with
  | x :: xs', c :: cols' => vadd (vscale x c) (vlincomb n xs' cols')
  | _, _ => repeat 0 n
  end.

Lemma vlincomb_length : forall n xs cols,
  Forall (fun c => length c = n) cols ->
  length (vlincomb n xs cols) = n.
Proof.
  intros n xs. induction xs as [|x xs' IH]; intros [|c cols'] H; simpl; try apply repeat_length.
  rewrite Forall_cons_iff in H. destruct H as [Hc Htl].
  unfold vadd. rewrite vzip_length; [rewrite vscale_length; exact Hc | rewrite vscale_length, IH by exact Htl; exact Hc].
Qed.

(* Left-multiplying a matrix W by H (rotating each column) commutes with
   matrix-vector multiplication: H (W x) = (H W) x. *)
Theorem rot_lincomb : forall k xs cols,
  Forall (fun c => length c = (2 ^ k)%nat) cols ->
  rot k (vlincomb (2 ^ k) xs cols) = vlincomb (2 ^ k) xs (map (rot k) cols).
Proof.
  intros k xs. induction xs as [|x xs' IH]; intros [|c cols'] H; simpl; try apply rot_repeat0.
  rewrite Forall_cons_iff in H. destruct H as [Hc Htl].
  rewrite rot_vadd; [| rewrite vscale_length; exact Hc | apply vlincomb_length; exact Htl].
  rewrite rot_vscale, IH by exact Htl.
  reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 9. Integer 5-stage radix-2 FWHT32 for SIMD fixed-point rotation       *)
(* --------------------------------------------------------------------- *)

From Stdlib Require Import ZArith.
Local Open Scope Z_scope.

Fixpoint vadd_Z (u w : list Z) : list Z :=
  match u, w with
  | a :: u', b :: w' => (a + b) :: vadd_Z u' w'
  | _, _ => []
  end.

Fixpoint vsub_Z (u w : list Z) : list Z :=
  match u, w with
  | a :: u', b :: w' => (a - b) :: vsub_Z u' w'
  | _, _ => []
  end.

Fixpoint vscale_Z (s : Z) (v : list Z) : list Z :=
  match v with
  | [] => []
  | a :: v' => (s * a) :: vscale_Z s v'
  end.

Fixpoint fwht_Z (k : nat) (v : list Z) : list Z :=
  match k with
  | O => v
  | S k' =>
      let h := Nat.pow 2 k' in
      let a := firstn h v in
      let b := skipn h v in
      fwht_Z k' (vadd_Z a b) ++ fwht_Z k' (vsub_Z a b)
  end.

(* One butterfly stage with stride h across consecutive 2*h blocks *)
Fixpoint fwht_stage_Z (fuel h : nat) (v : list Z) : list Z :=
  match fuel with
  | O => []
  | S fuel' =>
      match v with
      | [] => []
      | _ =>
          let a := firstn h v in
          let b := firstn h (skipn h v) in
          let rest := skipn (h + h) v in
          vadd_Z a b ++ vsub_Z a b ++ fwht_stage_Z fuel' h rest
      end
  end.

(* Explicit 5-stage SIMD butterfly (strides 16, 8, 4, 2, 1) on 32 int32s *)
Definition fwht32_simd_Z (v : list Z) : list Z :=
  let s1 := fwht_stage_Z 1 16 v in
  let s2 := fwht_stage_Z 2 8 s1 in
  let s3 := fwht_stage_Z 4 4 s2 in
  let s4 := fwht_stage_Z 8 2 s3 in
  fwht_stage_Z 16 1 s4.

Lemma vadd_Z_length : forall u w,
  length u = length w -> length (vadd_Z u w) = length u.
Proof.
  induction u as [|a u' IH]; intros [|b w'] H; simpl in *; try discriminate; [reflexivity | f_equal; apply IH; lia].
Qed.

Lemma vsub_Z_length : forall u w,
  length u = length w -> length (vsub_Z u w) = length u.
Proof.
  induction u as [|a u' IH]; intros [|b w'] H; simpl in *; try discriminate; [reflexivity | f_equal; apply IH; lia].
Qed.

Lemma vadd_Z_scale : forall s u w,
  vadd_Z (vscale_Z s u) (vscale_Z s w) = vscale_Z s (vadd_Z u w).
Proof.
  intros s u. induction u as [|a u' IH]; intros [|b w']; simpl; try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma vsub_Z_scale : forall s u w,
  vsub_Z (vscale_Z s u) (vscale_Z s w) = vscale_Z s (vsub_Z u w).
Proof.
  intros s u. induction u as [|a u' IH]; intros [|b w']; simpl; try reflexivity.
  f_equal; [ring | apply IH].
Qed.

Lemma firstn_vscale_Z : forall n s v,
  firstn n (vscale_Z s v) = vscale_Z s (firstn n v).
Proof.
  induction n as [|n IH]; intros s [|a v']; simpl; try reflexivity.
  f_equal. apply IH.
Qed.

Lemma skipn_vscale_Z : forall n s v,
  skipn n (vscale_Z s v) = vscale_Z s (skipn n v).
Proof.
  induction n as [|n IH]; intros s [|a v']; simpl; try reflexivity.
  apply IH.
Qed.

Lemma vscale_Z_app : forall s u w,
  vscale_Z s (u ++ w) = vscale_Z s u ++ vscale_Z s w.
Proof.
  intros s u w. induction u as [|a u' IH]; simpl; [reflexivity | f_equal; exact IH].
Qed.

(* Common-scale factoring: FWHT over Z commutes with scalar multiplication *)
Theorem fwht_Z_scale_factor_exact : forall k s v,
  fwht_Z k (vscale_Z s v) = vscale_Z s (fwht_Z k v).
Proof.
  induction k as [|k' IH]; intros s v; simpl; [reflexivity |].
  rewrite firstn_vscale_Z, skipn_vscale_Z, vadd_Z_scale, vsub_Z_scale.
  rewrite !IH, vscale_Z_app. reflexivity.
Qed.

Lemma Forall_vadd_Z : forall B u w,
  Forall (fun x => Z.abs x <= B) u ->
  Forall (fun x => Z.abs x <= B) w ->
  Forall (fun x => Z.abs x <= 2 * B) (vadd_Z u w).
Proof.
  intros B u. induction u as [|a u' IH]; intros [|b w'] Hu Hw; cbn [vadd_Z]; try exact (Forall_nil _).
  inversion Hu as [|? ? Ha Hu']; subst.
  inversion Hw as [|? ? Hb Hw']; subst.
  constructor; [lia | apply IH; assumption].
Qed.

Lemma Forall_vsub_Z : forall B u w,
  Forall (fun x => Z.abs x <= B) u ->
  Forall (fun x => Z.abs x <= B) w ->
  Forall (fun x => Z.abs x <= 2 * B) (vsub_Z u w).
Proof.
  intros B u. induction u as [|a u' IH]; intros [|b w'] Hu Hw; cbn [vsub_Z]; try exact (Forall_nil _).
  inversion Hu as [|? ? Ha Hu']; subst.
  inversion Hw as [|? ? Hb Hw']; subst.
  constructor; [lia | apply IH; assumption].
Qed.

Lemma Forall_firstn : forall A (P : A -> Prop) n l,
  Forall P l -> Forall P (firstn n l).
Proof.
  intros A P n. induction n as [|n IH]; intros [|a l'] H; simpl; try exact (Forall_nil _).
  inversion H; subst. constructor; [assumption | apply IH; assumption].
Qed.

Lemma Forall_skipn : forall A (P : A -> Prop) n l,
  Forall P l -> Forall P (skipn n l).
Proof.
  intros A P n. induction n as [|n IH]; intros [|a l'] H; simpl; try assumption; try exact (Forall_nil _).
  inversion H; subst. apply IH; assumption.
Qed.

(* Overflow bound: |x_i| <= B -> every output of fwht_Z k satisfies |y_j| <= 2^k * B *)
Theorem fwht_Z_bound : forall k B v,
  Forall (fun x => Z.abs x <= B) v ->
  Forall (fun y => Z.abs y <= Z.of_nat (Nat.pow 2 k) * B) (fwht_Z k v).
Proof.
  induction k as [|k' IH]; intros B v Hv; cbn [fwht_Z].
  - eapply Forall_impl; [| exact Hv]. intros x Hx. change (Z.of_nat (Nat.pow 2 0)) with 1. rewrite Z.mul_1_l. exact Hx.
  - apply Forall_app; split.
    + eapply Forall_impl; [| apply IH; apply Forall_vadd_Z; [apply Forall_firstn | apply Forall_skipn]; exact Hv].
      intros y Hy. rewrite Nat.pow_succ_r', Nat2Z.inj_mul. change (Z.of_nat 2) with 2.
      replace (2 * Z.of_nat (Nat.pow 2 k') * B) with (Z.of_nat (Nat.pow 2 k') * (2 * B)) by ring. exact Hy.
    + eapply Forall_impl; [| apply IH; apply Forall_vsub_Z; [apply Forall_firstn | apply Forall_skipn]; exact Hv].
      intros y Hy. rewrite Nat.pow_succ_r', Nat2Z.inj_mul. change (Z.of_nat 2) with 2.
      replace (2 * Z.of_nat (Nat.pow 2 k') * B) with (Z.of_nat (Nat.pow 2 k') * (2 * B)) by ring. exact Hy.
Qed.

(* Concrete int32 no-overflow bound for 32-element PTLF fixed-point FWHT:
   each input |x_i| <= 3767 -> every output |y_j| <= 32 * 3767 = 120544 << 2^31. *)
Theorem fwht32_i32_no_overflow : forall v,
  Forall (fun x => Z.abs x <= 3767) v ->
  Forall (fun y => Z.abs y <= 120544 /\ -2147483648 <= y <= 2147483647) (fwht_Z 5 v).
Proof.
  intros v Hv.
  pose proof (fwht_Z_bound 5 3767 v Hv) as Hb.
  eapply Forall_impl; [| exact Hb].
  intros y Hy. change (Z.of_nat (Nat.pow 2 5) * 3767) with 120544 in Hy.
  split; [exact Hy | apply Z.abs_le in Hy; lia].
Qed.

(* Exact equivalence of 5-stage iterative SIMD butterfly to recursive fwht_Z 5 *)
Theorem fwht32_stage5_equiv : forall
  x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15
  x16 x17 x18 x19 x20 x21 x22 x23 x24 x25 x26 x27 x28 x29 x30 x31 : Z,
  let v := [x0; x1; x2; x3; x4; x5; x6; x7; x8; x9; x10; x11; x12; x13; x14; x15;
            x16; x17; x18; x19; x20; x21; x22; x23; x24; x25; x26; x27; x28; x29; x30; x31] in
  fwht32_simd_Z v = fwht_Z 5 v.
Proof.
  intros. vm_compute. reflexivity.
Qed.
