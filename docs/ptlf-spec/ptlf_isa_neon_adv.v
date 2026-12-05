(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)

From Stdlib Require Import ZArith Lia.
From PTLF Require Import ptlf_pure_log ptlf_simd_isa.
Open Scope Z_scope.

Definition dot8_b8 (u v : b8_t) : Z := let '(q0, q1) := quad4_b8 u v in q0 + q1.

Definition b32_zip_lo_i8 (a b : b32_t) : b32_t := mk_b32 (mk_b16 (b16_lo (b32_lo a)) (b16_lo (b32_lo b))) (mk_b16 (b16_hi (b32_lo a)) (b16_hi (b32_lo b))).

Definition b32_zip_hi_i8 (a b : b32_t) : b32_t := mk_b32 (mk_b16 (b16_lo (b32_hi a)) (b16_lo (b32_hi b))) (mk_b16 (b16_hi (b32_hi a)) (b16_hi (b32_hi b))).

Definition b8_smmla2 (acc : b8_t) (xp wap wbp : b32_t) : b8_t :=
  let x0a := b16_lo (b32_lo xp) in let x1a := b16_hi (b32_lo xp) in
  let x0b := b16_lo (b32_hi xp) in let x1b := b16_hi (b32_hi xp) in
  let w0a := b16_lo (b32_lo wap) in let w1a := b16_hi (b32_lo wap) in
  let w0b := b16_lo (b32_hi wap) in let w1b := b16_hi (b32_hi wap) in
  let w2a := b16_lo (b32_lo wbp) in let w3a := b16_hi (b32_lo wbp) in
  let w2b := b16_lo (b32_hi wbp) in let w3b := b16_hi (b32_hi wbp) in
  b8_add acc (mk_b8 (dot8_b8 x0a w0a + dot8_b8 x0b w0b) (dot8_b8 x0a w1a + dot8_b8 x0b w1b) (dot8_b8 x1a w0a + dot8_b8 x1b w0b) (dot8_b8 x1a w1a + dot8_b8 x1b w1b) (dot8_b8 x0a w2a + dot8_b8 x0b w2b) (dot8_b8 x0a w3a + dot8_b8 x0b w3b) (dot8_b8 x1a w2a + dot8_b8 x1b w2b) (dot8_b8 x1a w3a + dot8_b8 x1b w3b)).

Definition b8_zip64_2x2 (m : b8_t) : b8_t := mk_b8 (b8_0 m) (b8_1 m) (b8_4 m) (b8_5 m) (b8_2 m) (b8_3 m) (b8_6 m) (b8_7 m).

Definition b8_combine_lo4 (sc0 sc1 : b8_t) : b8_t := mk_b8 (b8_0 sc0) (b8_1 sc0) (b8_2 sc0) (b8_3 sc0) (b8_0 sc1) (b8_1 sc1) (b8_2 sc1) (b8_3 sc1).

Definition b8_sdot_i8 (acc : b8_t) (vx w : b32_t) : b8_t := b8_add acc (b8_dot_i8_quads vx w).

Definition isa_neon_i8mm_mac4x2_b8 (acc : b8_t) (vx0 vx1 w0 w1 w2 w3 : b32_t) (sc0 sc1 : b8_t) : b8_t :=
  let x_lo := b32_zip_lo_i8 vx0 vx1 in
  let x_hi := b32_zip_hi_i8 vx0 vx1 in
  let wa_lo := b32_zip_lo_i8 w0 w1 in
  let wa_hi := b32_zip_hi_i8 w0 w1 in
  let wb_lo := b32_zip_lo_i8 w2 w3 in
  let wb_hi := b32_zip_hi_i8 w2 w3 in
  let m := b8_smmla2 (b8_smmla2 (b8_set1 0) x_lo wa_lo wb_lo) x_hi wa_hi wb_hi in
  let dt := b8_zip64_2x2 m in
  b8_add acc (b8_srai (b8_mullo dt (b8_combine_lo4 sc0 sc1)) 3).

Definition isa_neon_sdot_mac_i8_b8 (acc : b8_t) (vx w : b32_t) (sc : Z) : b8_t := b8_add acc (b8_mullo (b8_sdot_i8 (b8_set1 0) vx w) (b8_set1 sc)).

Definition isa_neon_sdot_mac2x2_i8_b8 (acc : b32_i32_t) (vx0 vx1 wa wb : b32_t) (sc0a sc0b sc1a sc1b : Z) : b32_i32_t :=
  mk_b32_i32 (isa_neon_sdot_mac_i8_b8 (b32_i32_0 acc) vx0 wa sc0a) (isa_neon_sdot_mac_i8_b8 (b32_i32_1 acc) vx0 wb sc0b) (isa_neon_sdot_mac_i8_b8 (b32_i32_2 acc) vx1 wa sc1a) (isa_neon_sdot_mac_i8_b8 (b32_i32_3 acc) vx1 wb sc1b).

Definition isa_neon_trib_bidx_v16 (u : Z) : Z := v16_add (v16_or (v16_slli u 1) (v16_slli u 9)) (v16_set1 256).

Lemma dot32_split_dot8 : forall vx w : b32_t,
  b8_hsum (b8_dot_i8_quads vx w) =
  dot8_b8 (b16_lo (b32_lo vx)) (b16_lo (b32_lo w)) +
  dot8_b8 (b16_hi (b32_lo vx)) (b16_hi (b32_lo w)) +
  dot8_b8 (b16_lo (b32_hi vx)) (b16_lo (b32_hi w)) +
  dot8_b8 (b16_hi (b32_hi vx)) (b16_hi (b32_hi w)).
Proof.
  intros [[x0 x1] [x2 x3]] [[w0 w1] [w2 w3]].
  Opaque quad4_b8.
  unfold b8_dot_i8_quads, dot8_b8, b8_hsum.
  cbn [b32_lo b32_hi b16_lo b16_hi b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7].
  destruct (quad4_b8 x0 w0), (quad4_b8 x1 w1), (quad4_b8 x2 w2), (quad4_b8 x3 w3).
  cbn [b32_lo b32_hi b16_lo b16_hi b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7]. lia.
  Transparent quad4_b8.
Qed.

Theorem isa_neon_i8mm_mac4x2_equiv : forall acc vx0 vx1 w0 w1 w2 w3 sc0 sc1,
  isa_neon_i8mm_mac4x2_b8 acc vx0 vx1 w0 w1 w2 w3 sc0 sc1 =
  isa_mac4x2_dot32_b8 acc vx0 vx1 w0 w1 w2 w3 sc0 sc1.
Proof.
  intros acc vx0 vx1 w0 w1 w2 w3 sc0 sc1.
  Opaque dot8_b8 Z.shiftr Z.mul.
  destruct acc, sc0, sc1.
  destruct vx0 as [[? ?] [? ?]], vx1 as [[? ?] [? ?]].
  destruct w0 as [[? ?] [? ?]], w1 as [[? ?] [? ?]], w2 as [[? ?] [? ?]], w3 as [[? ?] [? ?]].
  unfold isa_mac4x2_dot32_b8, b8_mac4x2_dot32, dot32_q8_term.
  rewrite !dot32_split_dot8.
  cbv -[dot8_b8 Z.shiftr Z.mul Z.add].
  f_equal; f_equal; f_equal; f_equal; lia.
  Transparent dot8_b8 Z.shiftr Z.mul.
Qed.

Theorem isa_neon_sdot_mac_i8_equiv : forall acc vx w sc, isa_neon_sdot_mac_i8_b8 acc vx w sc = isa_mac_i8_b8 acc vx w sc.
Proof.
  intros acc vx w sc.
  unfold isa_neon_sdot_mac_i8_b8, isa_mac_i8_b8, b8_mac_i8, b8_sdot_i8, b8_set1.
  reflexivity.
Qed.

Theorem isa_neon_sdot_mac2x2_i8_equiv : forall acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b, isa_neon_sdot_mac2x2_i8_b8 acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b = isa_mac2x2_i8_b8 acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b.
Proof.
  intros acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b.
  unfold isa_neon_sdot_mac2x2_i8_b8, isa_mac2x2_i8_b8, b8_mac2x2_i8.
  destruct acc as [a0 a1 a2 a3].
  f_equal; apply isa_neon_sdot_mac_i8_equiv.
Qed.

Theorem isa_neon_trib_bidx_v16_spec : forall k : Z,
  0 <= k <= 16 ->
  Z.land (isa_neon_trib_bidx_v16 k) 255 = 2 * k /\
  Z.shiftr (isa_neon_trib_bidx_v16 k) 8 = 2 * k + 1 /\
  0 <= 2 * k + 1 < 48.
Proof.
  intros k Hk.
  assert (k = 0 \/ k = 1 \/ k = 2 \/ k = 3 \/ k = 4 \/ k = 5 \/ k = 6 \/ k = 7 \/
          k = 8 \/ k = 9 \/ k = 10 \/ k = 11 \/ k = 12 \/ k = 13 \/ k = 14 \/ k = 15 \/ k = 16) as Hc by lia.
  destruct Hc as [->|[->|[->|[->|[->|[->|[->|[->|[->|[->|[->|[->|[->|[->|[->|[->| ->]]]]]]]]]]]]]]]];
    vm_compute; repeat split; try reflexivity; discriminate.
Qed.
