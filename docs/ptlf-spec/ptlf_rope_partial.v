(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_rope_partial.v -- Weight-bearing proofs for generic partial RoPE *)
(*   (0 < n_rot <= head_dim), split-half (NEOX/MROPE/IMROPE) vs adjacent *)
(*   pairing, identity tail [n_rot, head_dim), and frequency scaling.    *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals Lia Lra.

Section PartialRopeIndex.
Open Scope Z_scope.

(* Split-half pairing (NEOX / MROPE / IMROPE): pairs (j, j + half) *)
Lemma split_half_pair_bounds : forall hd n_rot j,
  0 < n_rot <= hd ->
  n_rot = 2 * (n_rot / 2) ->
  0 <= j < n_rot / 2 ->
  let half := n_rot / 2 in
  0 <= j < n_rot /\ 0 <= j + half < n_rot /\ j <> j + half /\ j + half < hd.
Proof.
  intros hd n_rot j Hrot Hev Hj. cbv zeta. lia.
Qed.

(* Adjacent pairing (NORM): pairs (2*j, 2*j + 1) *)
Lemma adjacent_pair_bounds : forall hd n_rot j,
  0 < n_rot <= hd ->
  n_rot = 2 * (n_rot / 2) ->
  0 <= j < n_rot / 2 ->
  0 <= 2 * j < n_rot /\ 0 <= 2 * j + 1 < n_rot /\ 2 * j <> 2 * j + 1 /\ 2 * j + 1 < hd.
Proof.
  intros hd n_rot j Hrot Hev Hj. lia.
Qed.

(* Tail coordinates [n_rot, hd) are disjoint from rotated prefix [0, n_rot) *)
Lemma partial_rope_tail_disjoint : forall hd n_rot i k,
  0 < n_rot <= hd ->
  0 <= i < n_rot ->
  n_rot <= k < hd ->
  i <> k.
Proof.
  intros hd n_rot i k Hrot Hi Hk. lia.
Qed.

End PartialRopeIndex.

Section PartialRopeReal.
Open Scope R_scope.

(* 2D Givens rotation preserves Euclidean squared norm *)
Theorem rope_pair_norm_preserved : forall c s x0 x1,
  c * c + s * s = 1 ->
  (c * x0 - s * x1) * (c * x0 - s * x1) +
  (s * x0 + c * x1) * (s * x0 + c * x1) =
  x0 * x0 + x1 * x1.
Proof.
  intros c s x0 x1 Hcs.
  replace ((c * x0 - s * x1) * (c * x0 - s * x1) + (s * x0 + c * x1) * (s * x0 + c * x1))
    with ((c * c + s * s) * (x0 * x0 + x1 * x1)) by ring.
  rewrite Hcs. ring.
Qed.

(* Scaled frequency theta / f preserves positivity for positive f > 0 *)
Lemma rope_freq_scale_well_defined : forall theta f,
  0 < f -> theta / f * f = theta.
Proof.
  intros theta f Hf. field. lra.
Qed.

(* Quarter-wave BAM angle reduction trig identities:
   sin_qtr(t) = sin(t) for t in [0, pi/2], cos(t) = sin(pi/2 - t). *)
Lemma bam_q0_cos : forall t, cos t = sin (PI / 2 - t).
Proof. intro t. rewrite sin_minus, sin_PI2, cos_PI2. ring. Qed.

Lemma bam_q1_sin : forall t, sin (PI / 2 + t) = sin (PI / 2 - t).
Proof.
  intro t. rewrite sin_plus, sin_PI2, cos_PI2, <- bam_q0_cos. ring.
Qed.

Lemma bam_q1_cos : forall t, cos (PI / 2 + t) = - sin t.
Proof.
  intro t. rewrite cos_plus, sin_PI2, cos_PI2. ring.
Qed.

Lemma bam_q2_sin : forall t, sin (PI + t) = - sin t.
Proof.
  intro t. rewrite sin_plus, sin_PI, cos_PI. ring.
Qed.

Lemma bam_q2_cos : forall t, cos (PI + t) = - sin (PI / 2 - t).
Proof.
  intro t. rewrite cos_plus, sin_PI, cos_PI, bam_q0_cos. ring.
Qed.

Lemma bam_q3_sin : forall t, sin (3 * PI / 2 + t) = - sin (PI / 2 - t).
Proof.
  intro t.
  replace (3 * PI / 2 + t) with (PI + (PI / 2 + t)) by lra.
  rewrite bam_q2_sin, bam_q1_sin. reflexivity.
Qed.

Lemma bam_q3_cos : forall t, cos (3 * PI / 2 + t) = sin t.
Proof.
  intro t.
  replace (3 * PI / 2 + t) with (PI + (PI / 2 + t)) by lra.
  rewrite cos_plus, sin_PI, cos_PI, bam_q1_cos. ring.
Qed.

End PartialRopeReal.

Section BAMIndex.
Open Scope Z_scope.

(* 32-bit Binary Angular Measurement (2^32 = 2*pi):
   quad = (ang / 2^30) mod 4 in [0, 3],
   idx  = (ang / 2^20) mod 1024 in [0, 1023],
   both idx and 1024 - idx stay strictly inside [0, 1024]. *)
Lemma bam_quad_idx_bounds : forall ang,
  0 <= ang ->
  let quad := (ang / 1073741824) mod 4 in
  let idx  := (ang / 1048576) mod 1024 in
  0 <= quad <= 3 /\ 0 <= idx <= 1023 /\ 0 <= 1024 - idx <= 1024.
Proof.
  intros ang Hang. cbv zeta.
  pose proof (Z.mod_pos_bound (ang / 1073741824) 4 ltac:(lia)).
  pose proof (Z.mod_pos_bound (ang / 1048576) 1024 ltac:(lia)).
  lia.
Qed.

(* Round-to-nearest BAM quadrant & table index (eliminates floor phase lag). *)
Lemma bam_quad_idx_round_bounds : forall ang,
  0 <= ang ->
  let ang_r := ang + 524288 in
  let quad  := (ang_r / 1073741824) mod 4 in
  let idx   := (ang_r / 1048576) mod 1024 in
  0 <= quad <= 3 /\ 0 <= idx <= 1023 /\ 0 <= 1024 - idx <= 1024.
Proof.
  intros ang Hang. cbv zeta.
  pose proof (Z.mod_pos_bound ((ang + 524288) / 1073741824) 4 ltac:(lia)).
  pose proof (Z.mod_pos_bound ((ang + 524288) / 1048576) 1024 ltac:(lia)).
  lia.
Qed.

End BAMIndex.
