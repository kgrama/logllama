(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_cuda_proofs.v -- Formal Rocq proofs for pure-integer CUDA PTLF   *)
(*                       kernels: signed DP4A, no-overflow, exact scale, *)
(*                       32-lane warp butterfly reduction, and grid/warp *)
(*                       index bijections.                               *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals List Lra Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_amx_epilogue ptlf_train_amx_moe_ssm.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Signed DP4A (__dp4a) 4x int8 dot product (no +128 offset needed)   *)
(* --------------------------------------------------------------------- *)

Definition dp4a_step (a0 a1 a2 a3 b0 b1 b2 b3 acc : Z) : Z :=
  acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3).

Fixpoint dot_dp4a (xs ys : list Z) (acc : Z) : Z :=
  match xs, ys with
  | a0 :: a1 :: a2 :: a3 :: xr, b0 :: b1 :: b2 :: b3 :: yr =>
      dot_dp4a xr yr (dp4a_step a0 a1 a2 a3 b0 b1 b2 b3 acc)
  | _, _ => acc
  end.

Lemma dot_dp4a_acc_shift : forall xs ys acc,
  dot_dp4a xs ys acc = acc + dot_dp4a xs ys 0.
Proof.
  fix IH 1.
  intros xs ys acc.
  destruct xs as [| a0 [| a1 [| a2 [| a3 xr]]]];
  destruct ys as [| b0 [| b1 [| b2 [| b3 yr]]]];
  simpl; try lia.
  unfold dp4a_step.
  rewrite (IH xr yr (acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3))).
  rewrite (IH xr yr (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3)).
  lia.
Qed.

Theorem cuda_dp4a_exact : forall xs ys,
  length xs = length ys ->
  (Nat.modulo (length xs) 4 = 0)%nat ->
  dot_dp4a xs ys 0 = dot_z xs ys.
Proof.
  fix IH 1.
  intros xs ys Hlen Hmod.
  destruct xs as [| a0 [| a1 [| a2 [| a3 xr]]]];
  destruct ys as [| b0 [| b1 [| b2 [| b3 yr]]]];
  cbn [dot_dp4a dot_z length] in *; try discriminate; try reflexivity;
  try (vm_compute in Hmod; discriminate).
  unfold dp4a_step.
  rewrite dot_dp4a_acc_shift.
  assert (Hlen' : length xr = length yr) by lia.
  assert (Hmod' : (Nat.modulo (length xr) 4 = 0)%nat).
  { replace (S (S (S (S (length xr))))) with (length xr + 1 * 4)%nat in Hmod by lia.
    rewrite Nat.Div0.mod_add in Hmod. exact Hmod. }
  rewrite (IH xr yr Hlen' Hmod'). lia.
Qed.

Lemma mant_poly3_range : forall k,
  0 <= k <= 255 -> 2048 <= mant_poly3 k <= 3758.
Proof.
  assert (Hall : forallb (fun n => let m := mant_poly3 (Z.of_nat n) in andb (2048 <=? m) (m <=? 3758)) (seq 0 256) = true)
    by (vm_compute; reflexivity).
  intros k Hk.
  rewrite forallb_forall in Hall.
  assert (Hin : In (Z.to_nat k) (seq 0 256)) by (apply in_seq; lia).
  specialize (Hall (Z.to_nat k) Hin).
  rewrite Z2Nat.id in Hall by lia.
  apply Bool.andb_true_iff in Hall as [H1 H2].
  apply Z.leb_le in H1. apply Z.leb_le in H2. lia.
Qed.

(* Strict int32 no-overflow for signed DP4A block32 dot * mant_poly3 *)
Theorem cuda_dp4a_mant_no_overflow : forall xs ys k,
  length xs = 32%nat ->
  length ys = 32%nat ->
  Forall (fun x => -127 <= x <= 127) xs ->
  Forall (fun y => -127 <= y <= 127) ys ->
  0 <= k <= 255 ->
  -2147483648 <= dot_dp4a xs ys 0 * mant_poly3 k <= 2147483647.
Proof.
  intros xs ys k Hlx Hly Hx Hy Hk.
  rewrite cuda_dp4a_exact; [| lia | rewrite Hlx; reflexivity].
  apply amx_dpbusd_mant_no_overflow.
  - apply amx_dot_bound; [lia | exact Hx | exact Hy].
  - apply mant_poly3_range; exact Hk.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. 32-Lane Warp Butterfly Reduction (__shfl_xor_sync) Exactness       *)
(* --------------------------------------------------------------------- *)

Definition warp_step (stride : Z) (v : Z -> Z) (lane : Z) : Z :=
  v lane + v (Z.lxor lane stride).

Definition warp_reduce32 (v : Z -> Z) (lane : Z) : Z :=
  let v1 := warp_step 16 v in
  let v2 := warp_step 8  v1 in
  let v3 := warp_step 4  v2 in
  let v4 := warp_step 2  v3 in
  warp_step 1 v4 lane.

Fixpoint zsum_nat (n : nat) (f : Z -> Z) : Z :=
  match n with
  | O => 0
  | S n' => zsum_nat n' f + f (Z.of_nat n')
  end.

Theorem cuda_warp_reduce32_lane0 : forall v,
  warp_reduce32 v 0 = zsum_nat 32 v.
Proof.
  intro v.
  unfold warp_reduce32, warp_step.
  cbn. ring.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Grid / Block Thread Index & Warp-Strided Block Partition Bijection *)
(* --------------------------------------------------------------------- *)

Theorem cuda_grid_idx_bijection : forall grid bdim idx,
  0 < bdim ->
  0 <= idx < grid * bdim ->
  let bid := idx / bdim in
  let tid := idx mod bdim in
  0 <= bid < grid /\ 0 <= tid < bdim /\ bid * bdim + tid = idx.
Proof.
  intros grid bdim idx Hbd Hidx.
  cbv zeta.
  repeat split.
  - apply Z.div_pos; lia.
  - apply Z.div_lt_upper_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - pose proof (Z.div_mod idx bdim ltac:(lia)). lia.
Qed.

Theorem cuda_warp_stride_partition : forall nb b,
  0 <= b < nb ->
  let lane := b mod 32 in
  let step := b / 32 in
  0 <= lane < 32 /\ 0 <= step /\ step * 32 + lane = b.
Proof.
  intros nb b Hb.
  cbv zeta.
  repeat split.
  - apply Z.mod_pos_bound; lia.
  - apply Z.mod_pos_bound; lia.
  - apply Z.div_pos; lia.
  - pose proof (Z.div_mod b 32 ltac:(lia)). lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. INT8 Tensor Core WMMA 16x16x16 -> K=32 Split Exactness             *)
(* --------------------------------------------------------------------- *)

Lemma dot_z_app : forall xs1 xs2 ys1 ys2,
  length xs1 = length ys1 ->
  dot_z (xs1 ++ xs2) (ys1 ++ ys2) = dot_z xs1 ys1 + dot_z xs2 ys2.
Proof.
  induction xs1 as [| x xr IH]; intros xs2 [| y yr] ys2 Hlen; simpl in *; try discriminate; try lia.
  rewrite IH by lia. lia.
Qed.

(* Two 16-element INT8 Tensor Core WMMA halves equal the exact 32-element dot product *)
Theorem cuda_wmma_k32_split_exact : forall a_lo a_hi b_lo b_hi,
  length a_lo = 16%nat ->
  length b_lo = 16%nat ->
  dot_z a_lo b_lo + dot_z a_hi b_hi = dot_z (a_lo ++ a_hi) (b_lo ++ b_hi).
Proof.
  intros a_lo a_hi b_lo b_hi Ha Hb.
  rewrite dot_z_app by lia. reflexivity.
Qed.

Theorem cuda_wmma_k32_no_overflow : forall a_lo a_hi b_lo b_hi k,
  length a_lo = 16%nat -> length a_hi = 16%nat ->
  length b_lo = 16%nat -> length b_hi = 16%nat ->
  Forall (fun x => -127 <= x <= 127) (a_lo ++ a_hi) ->
  Forall (fun y => -127 <= y <= 127) (b_lo ++ b_hi) ->
  0 <= k <= 255 ->
  -2147483648 <= (dot_z a_lo b_lo + dot_z a_hi b_hi) * mant_poly3 k <= 2147483647.
Proof.
  intros a_lo a_hi b_lo b_hi k H1 H2 H3 H4 Ha Hb Hk.
  rewrite cuda_wmma_k32_split_exact by lia.
  apply amx_dpbusd_mant_no_overflow.
  - apply amx_dot_bound; [rewrite length_app; lia | exact Ha | exact Hb].
  - apply mant_poly3_range; exact Hk.
Qed.
