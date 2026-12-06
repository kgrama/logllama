(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_isa_m2_bitnet.v -- Formal Coq/Rocq derivation of m2 3-bit        *)
(* BitNet/XOR bit-plane GEMV (sign_mask, b1_mask, b0_mask).              *)
(*                                                                       *)
(* Every m2 weight w in {-3, -2, -1, 0, +1, +2, +3} decomposes into:     *)
(*   - 3 bit-planes: (sign, b1, b0) in {0,1}^3, 12 bytes per 32 weights  *)
(*   - Equivalently two BitNet ternary planes: w = 2*t1 + t0             *)
(*   - Multiplier-free dot product:                                      *)
(*       sum_i w_i * x_i = 2 * sum_{b1_i=1} s_i*x_i + sum_{b0_i=1} s_i*x_i *)
(*                                                                       *)
(* Zero Admitted, zero Axioms.                                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Pure-integer m2 bit-plane encoders (extracted to C99)              *)
(* --------------------------------------------------------------------- *)

Definition m2_bitnet_clamp (w : Z) : Z :=
  if w <? -3 then -3
  else if 3 <? w then 3
  else w.

Definition m2_bitnet_sign_bit (w : Z) : Z :=
  if m2_bitnet_clamp w <? 0 then 1 else 0.

Definition m2_bitnet_b1_bit (w : Z) : Z :=
  let a := Z.abs (m2_bitnet_clamp w) in
  if 2 <=? a then 1 else 0.

Definition m2_bitnet_b0_bit (w : Z) : Z :=
  let a := Z.abs (m2_bitnet_clamp w) in
  if Z.eqb a 1 then 1
  else if Z.eqb a 3 then 1
  else 0.

Definition m2_bitnet_epilogue (acc dot32 sc : Z) : Z :=
  acc + Z.shiftr (dot32 * sc) 3.

Definition m2_bitnet_bytes_per_block : Z := 12.

(* --------------------------------------------------------------------- *)
(* 2. Exact reconstruction and two-ternary-plane equivalence             *)
(* --------------------------------------------------------------------- *)

Definition m2_sign_val (s : Z) : Z :=
  if Z.eqb s 0 then 1 else -1.

Definition m2_reconstruct (s b1 b0 : Z) : Z :=
  m2_sign_val s * (2 * b1 + b0).

Definition m2_t1 (w : Z) : Z :=
  m2_sign_val (m2_bitnet_sign_bit w) * m2_bitnet_b1_bit w.

Definition m2_t0 (w : Z) : Z :=
  m2_sign_val (m2_bitnet_sign_bit w) * m2_bitnet_b0_bit w.

Theorem m2_bitnet_clamp_bounds : forall w,
  -3 <= m2_bitnet_clamp w <= 3.
Proof.
  intro w. unfold m2_bitnet_clamp.
  destruct (Z.ltb_spec w (-3)); [lia |].
  destruct (Z.ltb_spec 3 w); lia.
Qed.

Theorem m2_bitnet_clamp_id : forall w,
  -3 <= w <= 3 -> m2_bitnet_clamp w = w.
Proof.
  intros w Hw. unfold m2_bitnet_clamp.
  destruct (Z.ltb_spec w (-3)); [lia |].
  destruct (Z.ltb_spec 3 w); lia.
Qed.

Theorem m2_bitplane_exact : forall w,
  -3 <= w <= 3 ->
  m2_reconstruct (m2_bitnet_sign_bit w) (m2_bitnet_b1_bit w) (m2_bitnet_b0_bit w) = w.
Proof.
  intros w Hw.
  assert (Hcases : w = -3 \/ w = -2 \/ w = -1 \/ w = 0 \/ w = 1 \/ w = 2 \/ w = 3) by lia.
  destruct Hcases as [-> | [-> | [-> | [-> | [-> | [-> | ->]]]]]]; reflexivity.
Qed.

Theorem m2_two_ternary_exact : forall w,
  -3 <= w <= 3 ->
  -1 <= m2_t1 w <= 1 /\ -1 <= m2_t0 w <= 1 /\ 2 * m2_t1 w + m2_t0 w = w.
Proof.
  intros w Hw.
  assert (Hcases : w = -3 \/ w = -2 \/ w = -1 \/ w = 0 \/ w = 1 \/ w = 2 \/ w = 3) by lia.
  destruct Hcases as [-> | [-> | [-> | [-> | [-> | [-> | ->]]]]]];
    unfold m2_t1, m2_t0, m2_sign_val, m2_bitnet_sign_bit, m2_bitnet_b1_bit, m2_bitnet_b0_bit, m2_bitnet_clamp;
    simpl; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Multiplier-free bit-plane dot product theorem                      *)
(* --------------------------------------------------------------------- *)

Fixpoint z_dot (ws xs : list Z) : Z :=
  match ws, xs with
  | w :: wr, x :: xr => w * x + z_dot wr xr
  | _, _ => 0
  end.

Fixpoint z_plane_sum (bs ss xs : list Z) : Z :=
  match bs, ss, xs with
  | b :: br, s :: sr, x :: xr =>
      (if Z.eqb b 0 then 0 else if Z.eqb s 0 then x else -x) + z_plane_sum br sr xr
  | _, _, _ => 0
  end.

Definition m2_bitplane_dot (ws xs : list Z) : Z :=
  let ss  := map m2_bitnet_sign_bit ws in
  let b1s := map m2_bitnet_b1_bit ws in
  let b0s := map m2_bitnet_b0_bit ws in
  2 * z_plane_sum b1s ss xs + z_plane_sum b0s ss xs.

Lemma m2_bitplane_elem_dot : forall w x,
  -3 <= w <= 3 ->
  2 * (if Z.eqb (m2_bitnet_b1_bit w) 0 then 0 else if Z.eqb (m2_bitnet_sign_bit w) 0 then x else -x) +
      (if Z.eqb (m2_bitnet_b0_bit w) 0 then 0 else if Z.eqb (m2_bitnet_sign_bit w) 0 then x else -x) =
  w * x.
Proof.
  intros w x Hw.
  assert (Hcases : w = -3 \/ w = -2 \/ w = -1 \/ w = 0 \/ w = 1 \/ w = 2 \/ w = 3) by lia.
  destruct Hcases as [-> | [-> | [-> | [-> | [-> | [-> | ->]]]]]];
    cbv -[Z.mul Z.add Z.opp]; ring.
Qed.

Theorem m2_bitplane_dot_exact : forall ws xs,
  Forall (fun w => -3 <= w <= 3) ws ->
  m2_bitplane_dot ws xs = z_dot ws xs.
Proof.
  induction ws as [| w wr IH]; intros xs Hall.
  - destruct xs; reflexivity.
  - inversion Hall as [| ? ? Hw Hwr]; subst.
    destruct xs as [| x xr].
    + unfold m2_bitplane_dot; simpl; ring.
    + specialize (IH xr Hwr).
      pose proof (m2_bitplane_elem_dot w x Hw) as Helem.
      unfold m2_bitplane_dot in *. cbv zeta in *. cbn [map z_plane_sum z_dot].
      rewrite <- IH, <- Helem. ring.
Qed.

(* 2.67x bandwidth reduction vs int8 amx_b (12B vs 32B per 32-weight block) *)
Theorem m2_bitnet_bandwidth_lt_amx :
  3 * m2_bitnet_bytes_per_block < 2 * 32.
Proof.
  unfold m2_bitnet_bytes_per_block. lia.
Qed.
