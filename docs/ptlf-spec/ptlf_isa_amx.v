(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)

From Stdlib Require Import ZArith Lia Ring.
From PTLF Require Import ptlf_pure_log ptlf_simd_isa.
Open Scope Z_scope.

Definition b32_u8_bias128 (x : b32_t) : b32_t :=
  mk_b32
    (mk_b16 (b8_map1 (fun v => v + 128) (b16_lo (b32_lo x)))
            (b8_map1 (fun v => v + 128) (b16_hi (b32_lo x))))
    (mk_b16 (b8_map1 (fun v => v + 128) (b16_lo (b32_hi x)))
            (b8_map1 (fun v => v + 128) (b16_hi (b32_hi x)))).

Definition b32_sad_u8 (u : b32_t) : Z :=
  b8_hsum (b16_lo (b32_lo u)) + b8_hsum (b16_hi (b32_lo u)) +
  b8_hsum (b16_lo (b32_hi u)) + b8_hsum (b16_hi (b32_hi u)).

Definition b8_dpbusd (acc : b8_t) (u w : b32_t) : b8_t :=
  b8_add acc (b8_dot_i8_quads u w).

Definition b8_dpbusd_pair (acc0 acc1 : b8_t) (u wa wb : b32_t) : b8_t * b8_t :=
  (b8_dpbusd acc0 u wa, b8_dpbusd acc1 u wb).

Definition b8_dpwssd (acc : b8_t) (x w : b16_t) : b8_t :=
  let xl := b16_lo x in
  let xh := b16_hi x in
  let wl := b16_lo w in
  let wh := b16_hi w in
  b8_add acc (mk_b8 (b8_0 xl * b8_0 wl + b8_1 xl * b8_1 wl)
                    (b8_2 xl * b8_2 wl + b8_3 xl * b8_3 wl)
                    (b8_4 xl * b8_4 wl + b8_5 xl * b8_5 wl)
                    (b8_6 xl * b8_6 wl + b8_7 xl * b8_7 wl)
                    (b8_0 xh * b8_0 wh + b8_1 xh * b8_1 wh)
                    (b8_2 xh * b8_2 wh + b8_3 xh * b8_3 wh)
                    (b8_4 xh * b8_4 wh + b8_5 xh * b8_5 wh)
                    (b8_6 xh * b8_6 wh + b8_7 xh * b8_7 wh)).

Definition b32_set1_i8 (v : Z) : b32_t :=
  mk_b32 (mk_b16 (b8_set1 v) (b8_set1 v)) (mk_b16 (b8_set1 v) (b8_set1 v)).

Definition amx_vnni_off (kd n j : Z) : Z := kd * 64 + n * 4 + j.
Definition amx_wsum128_from_sad (usum : Z) : Z := (usum - 4096) * 128.

Definition isa_amx_u8_bias_b32 (x : b32_t) : b32_t := b32_u8_bias128 x.

Definition isa_amx_wsum128_b32 (w : b32_t) : Z :=
  amx_wsum128_from_sad (b32_sad_u8 (b32_u8_bias128 w)).

Definition isa_amx_epilogue_b8 (acc dot_u8 wsum128 sc : b8_t) : b8_t :=
  b8_add acc (b8_srai (b8_mullo (b8_sub dot_u8 wsum128) sc) 3).

Definition isa_amx_epilogue_v32 (acc dot_u8 wsum128 sc : Z) : Z :=
  v32_add acc (v32_srai (v32_mullo (v32_sub dot_u8 wsum128) sc) 3).

Definition isa_vnni_mac_i8_b8 (acc : b8_t) (vx w : b32_t) (sc : Z) : b8_t :=
  let v128 := b32_set1_i8 128 in
  let nw := b8_sub (b8_set1 0) (b8_dpbusd (b8_set1 0) v128 w) in
  let q := b8_dpbusd nw (b32_u8_bias128 vx) w in
  b8_add acc (b8_mullo q (b8_set1 sc)).

Definition isa_vnni_mac2x2_i8_b8 (acc : b32_i32_t) (vx0 vx1 wa wb : b32_t) (sc0a sc0b sc1a sc1b : Z) : b32_i32_t :=
  let v128 := b32_set1_i8 128 in
  let u0 := b32_u8_bias128 vx0 in
  let u1 := b32_u8_bias128 vx1 in
  let '(swa, swb) := b8_dpbusd_pair (b8_set1 0) (b8_set1 0) v128 wa wb in
  let nwa := b8_sub (b8_set1 0) swa in
  let nwb := b8_sub (b8_set1 0) swb in
  let '(d0a, d0b) := b8_dpbusd_pair nwa nwb u0 wa wb in
  let '(d1a, d1b) := b8_dpbusd_pair nwa nwb u1 wa wb in
  mk_b32_i32
    (b8_add (b32_i32_0 acc) (b8_mullo d0a (b8_set1 sc0a)))
    (b8_add (b32_i32_1 acc) (b8_mullo d0b (b8_set1 sc0b)))
    (b8_add (b32_i32_2 acc) (b8_mullo d1a (b8_set1 sc1a)))
    (b8_add (b32_i32_3 acc) (b8_mullo d1b (b8_set1 sc1b))).

Definition isa_vnni_dot_i16_b8 (x w : b32_i16_t) : b8_t :=
  b8_dpwssd (b8_dpwssd (b8_set1 0) (b32_i16_lo x) (b32_i16_lo w)) (b32_i16_hi x) (b32_i16_hi w).

Lemma b8_hsum_bias128 : forall a : b8_t, b8_hsum (b8_map1 (fun v => v + 128) a) = b8_hsum a + 1024.
Proof.
  intros [].
  unfold b8_hsum, b8_map1.
  cbn. ring.
Qed.

Theorem isa_amx_wsum128_equiv : forall w : b32_t, isa_amx_wsum128_b32 w = 128 * b32_sad_u8 w.
Proof.
  intros [ [l0 h0] [l1 h1] ].
  unfold isa_amx_wsum128_b32, amx_wsum128_from_sad, b32_sad_u8, b32_u8_bias128, b32_lo, b32_hi, b16_lo, b16_hi.
  cbn.
  rewrite !b8_hsum_bias128.
  assert (H : (b8_hsum l0 + 1024 + (b8_hsum h0 + 1024) + (b8_hsum l1 + 1024) + (b8_hsum h1 + 1024) - 4096) * 128 = 128 * (b8_hsum l0 + b8_hsum h0 + b8_hsum l1 + b8_hsum h1)). { lia. } exact H.
Qed.

Lemma quad4_bias128_diff : forall x y : b8_t,
  fst (quad4_b8 (b8_map1 (fun v => v + 128) x) y) - fst (quad4_b8 (b8_set1 128) y) = fst (quad4_b8 x y) /\
  snd (quad4_b8 (b8_map1 (fun v => v + 128) x) y) - snd (quad4_b8 (b8_set1 128) y) = snd (quad4_b8 x y).
Proof.
  intros [x0 x1 x2 x3 x4 x5 x6 x7] [y0 y1 y2 y3 y4 y5 y6 y7].
  unfold quad4_b8, b8_map1, b8_set1; cbn [b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7 fst snd].
  split; ring.
Qed.

Lemma b8_dpbusd_signed_eq : forall vx w,
  b8_dpbusd (b8_sub (b8_set1 0) (b8_dpbusd (b8_set1 0) (b32_set1_i8 128) w)) (b32_u8_bias128 vx) w = b8_dot_i8_quads vx w.
Proof.
  intros [[x0 x1] [x2 x3]] [[w0 w1] [w2 w3]].
  Opaque quad4_b8 b8_map1 b8_set1.
  unfold b8_dpbusd, b32_set1_i8, b32_u8_bias128, b8_dot_i8_quads, b8_add, b8_sub, b8_map2.
  cbn [b32_lo b32_hi b16_lo b16_hi b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7].
  destruct (quad4_bias128_diff x0 w0) as [H0a H0b].
  destruct (quad4_bias128_diff x1 w1) as [H1a H1b].
  destruct (quad4_bias128_diff x2 w2) as [H2a H2b].
  destruct (quad4_bias128_diff x3 w3) as [H3a H3b].
  destruct (quad4_b8 (b8_map1 (fun v => v + 128) x0) w0), (quad4_b8 (b8_set1 128) w0), (quad4_b8 x0 w0),
           (quad4_b8 (b8_map1 (fun v => v + 128) x1) w1), (quad4_b8 (b8_set1 128) w1), (quad4_b8 x1 w1),
           (quad4_b8 (b8_map1 (fun v => v + 128) x2) w2), (quad4_b8 (b8_set1 128) w2), (quad4_b8 x2 w2),
           (quad4_b8 (b8_map1 (fun v => v + 128) x3) w3), (quad4_b8 (b8_set1 128) w3), (quad4_b8 x3 w3).
  Transparent b8_set1.
  unfold b8_set1.
  cbn [fst snd b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7] in *.
  f_equal; lia.
  Transparent quad4_b8 b8_map1.
Qed.

Theorem isa_vnni_mac_i8_equiv : forall acc vx w sc, isa_vnni_mac_i8_b8 acc vx w sc = isa_mac_i8_b8 acc vx w sc.
Proof.
  intros acc vx w sc.
  unfold isa_vnni_mac_i8_b8, isa_mac_i8_b8, b8_mac_i8.
  rewrite b8_dpbusd_signed_eq.
  reflexivity.
Qed.

Theorem isa_vnni_mac2x2_i8_equiv : forall acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b,
  isa_vnni_mac2x2_i8_b8 acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b = isa_mac2x2_i8_b8 acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b.
Proof.
  intros acc vx0 vx1 wa wb sc0a sc0b sc1a sc1b.
  unfold isa_vnni_mac2x2_i8_b8, isa_mac2x2_i8_b8, b8_mac2x2_i8, b8_mac_i8, b8_dpbusd_pair.
  cbv zeta.
  rewrite !b8_dpbusd_signed_eq; reflexivity.
Qed.

Theorem isa_vnni_dot_i16_equiv : forall x w, isa_vnni_dot_i16_b8 x w = b8_dot_i16 x w.
Proof.
  intros [[xl0 xl1] [xh0 xh1]] [[wl0 wl1] [wh0 wh1]].
  unfold isa_vnni_dot_i16_b8, b8_dot_i16, b8_dot_i16_quads, b8_dpwssd, b8_add, b8_set1, b8_map2.
  cbn [b32_i16_lo b32_i16_hi b16_lo b16_hi b8_0 b8_1 b8_2 b8_3 b8_4 b8_5 b8_6 b8_7].
  f_equal; ring.
Qed.

Theorem amx_vnni_off_bounds_inj : forall kd1 n1 j1 kd2 n2 j2,
  0 <= kd1 < 8 -> 0 <= n1 < 16 -> 0 <= j1 < 4 ->
  0 <= kd2 < 8 -> 0 <= n2 < 16 -> 0 <= j2 < 4 ->
  0 <= amx_vnni_off kd1 n1 j1 < 512 /\
  (amx_vnni_off kd1 n1 j1 = amx_vnni_off kd2 n2 j2 -> kd1 = kd2 /\ n1 = n2 /\ j1 = j2).
Proof.
  intros kd1 n1 j1 kd2 n2 j2 Hkd1 Hn1 Hj1 Hkd2 Hn2 Hj2.
  unfold amx_vnni_off.
  split; [lia | intros Heq; lia].
Qed.

Lemma b8_hsum_dot_128 : forall w : b32_t,
  b8_hsum (b8_dot_i8_quads (b32_set1_i8 128) w) = 128 * b32_sad_u8 w.
Proof.
  intros [[[] []] [[] []]].
  cbv -[Z.add Z.mul].
  ring.
Qed.

Lemma amx_dot_u8_sub_wsum128 : forall vx w,
  b8_hsum (b8_dot_i8_quads (b32_u8_bias128 vx) w) - isa_amx_wsum128_b32 w =
  b8_hsum (b8_dot_i8_quads vx w).
Proof.
  intros vx w.
  rewrite <- (b8_dpbusd_signed_eq vx w).
  rewrite isa_amx_wsum128_equiv, <- b8_hsum_dot_128.
  unfold b8_dpbusd.
  set (a := b8_dot_i8_quads (b32_u8_bias128 vx) w).
  set (b := b8_dot_i8_quads (b32_set1_i8 128) w).
  assert (Hb0 : b8_add (b8_set1 0) b = b) by
    (clearbody b; destruct b; cbv -[Z.add]; f_equal; lia).
  rewrite Hb0.
  clearbody a b; destruct a, b; cbv -[Z.add Z.sub]; lia.
Qed.

Theorem isa_amx_epilogue_lane_equiv : forall acc vx w sc,
  b8_0 (isa_amx_epilogue_b8 (b8_set1 acc)
          (b8_set1 (b8_hsum (b8_dot_i8_quads (b32_u8_bias128 vx) w)))
          (b8_set1 (isa_amx_wsum128_b32 w))
          (b8_set1 sc)) =
  acc + dot32_q8_term vx w sc.
Proof.
  intros acc vx w sc.
  Opaque b8_set1 b8_map1 b8_map2.
  unfold isa_amx_epilogue_b8, dot32_q8_term, b8_add, b8_srai, b8_mullo, b8_sub.
  repeat (rewrite b8_set1_map1 || rewrite b8_set1_map2).
  rewrite b8_0_set1, amx_dot_u8_sub_wsum128.
  reflexivity.
  Transparent b8_set1 b8_map1 b8_map2.
Qed.

Theorem isa_amx_epilogue_v32_equiv : forall acc vx w sc,
  isa_amx_epilogue_v32 acc (b8_hsum (b8_dot_i8_quads (b32_u8_bias128 vx) w)) (isa_amx_wsum128_b32 w) sc =
  acc + dot32_q8_term vx w sc.
Proof.
  intros acc vx w sc.
  unfold isa_amx_epilogue_v32, dot32_q8_term, v32_add, v32_srai, v32_mullo, v32_sub.
  rewrite amx_dot_u8_sub_wsum128.
  reflexivity.
Qed.
