(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_swar_guard.v -- Guarded SWAR (Single-Register Multiple-Operands) *)
(* packed arithmetic and single-multiply dot products for PTLF linear    *)
(* mantissas, with zero unpacking and zero extra memory.                 *)
(*                                                                       *)
(* Key idea:                                                             *)
(*   Pack K offset-binary linear-mantissa weights/activations into one   *)
(*   register with guard stride B = 2^g between lanes so partial sums    *)
(*   never carry across lane boundaries.                                 *)
(*   - SWAR add/scale: 1 register op performs K lane ops simultaneously. *)
(*   - SWAR dot (convolution): 1 multiply (rev W) * X places the exact   *)
(*     K-element dot product <w, x> in lane (K-1), extracted by a single *)
(*     shift-and-mask with zero unpacking.                               *)
(*                                                                       *)
(* Zero Admitted, zero Axioms.                                           *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Lia.
From PTLF Require Import ptlf_pure_log ptlf_simd_isa.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Guarded radix-B SWAR packing and lane extraction                   *)
(* --------------------------------------------------------------------- *)

Fixpoint swar_pack (B : Z) (xs : list Z) : Z :=
  match xs with
  | [] => 0
  | x :: xr => x + B * swar_pack B xr
  end.

Definition swar_lane (B : Z) (i : nat) (packed : Z) : Z :=
  (packed / B ^ Z.of_nat i) mod B.

Theorem swar_pack_bounds : forall B xs,
  0 < B ->
  Forall (fun x => 0 <= x < B) xs ->
  0 <= swar_pack B xs < B ^ Z.of_nat (length xs).
Proof.
  intros B xs HB Hall.
  induction xs as [| x xr IH].
  - simpl. lia.
  - inversion Hall as [| ? ? Hx Hxr]; subst.
    specialize (IH Hxr).
    simpl length. rewrite Nat2Z.inj_succ, Z.pow_succ_r by lia.
    simpl swar_pack. nia.
Qed.

Lemma swar_pack_div_B : forall B x xr,
  0 < B ->
  0 <= x < B ->
  (x + B * swar_pack B xr) / B = swar_pack B xr.
Proof.
  intros B x xr HB Hx.
  rewrite Z.add_comm, Z.mul_comm, Z.div_add_l by lia.
  rewrite Z.div_small by exact Hx. lia.
Qed.

Lemma swar_pack_mod_B : forall B x xr,
  0 < B ->
  0 <= x < B ->
  (x + B * swar_pack B xr) mod B = x.
Proof.
  intros B x xr HB Hx.
  rewrite Z.mul_comm, Z.mod_add by lia.
  apply Z.mod_small. exact Hx.
Qed.

Theorem swar_lane_exact : forall B xs i,
  0 < B ->
  Forall (fun x => 0 <= x < B) xs ->
  (i < length xs)%nat ->
  swar_lane B i (swar_pack B xs) = nth i xs 0.
Proof.
  intros B xs. induction xs as [| x xr IH]; intros i HB Hall Hi.
  - simpl in Hi; lia.
  - inversion Hall as [| ? ? Hx Hxr]; subst.
    destruct i as [| i'].
    + unfold swar_lane. simpl. rewrite Z.div_1_r.
      apply swar_pack_mod_B; assumption.
    + unfold swar_lane in *.
      simpl nth. simpl swar_pack.
      rewrite Nat2Z.inj_succ, Z.pow_succ_r by lia.
      rewrite <- Z.div_div by (try lia; apply Z.pow_pos_nonneg; lia).
      rewrite swar_pack_div_B by assumption.
      apply IH; [exact HB | exact Hxr | simpl in Hi; lia].
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Guarded SWAR vector addition and scalar multiply (zero unpack)     *)
(* --------------------------------------------------------------------- *)

Fixpoint zip_add (xs ys : list Z) : list Z :=
  match xs, ys with
  | x :: xr, y :: yr => (x + y) :: zip_add xr yr
  | _, _ => []
  end.

Theorem swar_add_exact : forall B xs ys,
  length xs = length ys ->
  swar_pack B xs + swar_pack B ys = swar_pack B (zip_add xs ys).
Proof.
  intros B xs. induction xs as [| x xr IH]; intros ys Hlen;
    destruct ys as [| y yr]; simpl in *; try discriminate.
  - ring.
  - injection Hlen as Hlen'. rewrite <- IH by exact Hlen'. ring.
Qed.

Theorem swar_add_lane_exact : forall B xs ys i,
  0 < B ->
  length xs = length ys ->
  Forall (fun z => 0 <= z < B) (zip_add xs ys) ->
  (i < length xs)%nat ->
  swar_lane B i (swar_pack B xs + swar_pack B ys) = nth i (zip_add xs ys) 0.
Proof.
  intros B xs ys i HB Hlen Hall Hi.
  rewrite swar_add_exact by exact Hlen.
  apply swar_lane_exact; [exact HB | exact Hall |].
  clear Hall. revert ys i Hlen Hi.
  induction xs as [| x xr IH]; intros [| y yr] i Hlen Hi; simpl in *; try discriminate; try lia.
  destruct i; [lia |].
  injection Hlen as Hlen'.
  assert (Hsub : (i < length (zip_add xr yr))%nat) by (apply IH; lia).
  lia.
Qed.

Theorem swar_scale_exact : forall B c xs,
  c * swar_pack B xs = swar_pack B (map (fun x => c * x) xs).
Proof.
  intros B c xs. induction xs as [| x xr IH]; simpl.
  - ring.
  - rewrite <- IH. ring.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Single-multiply SWAR dot product (K = 2 and K = 3)                 *)
(* --------------------------------------------------------------------- *)

Definition swar2_pack (B a0 a1 : Z) : Z := a0 + B * a1.

(* Pack weights reversed (u1 + B*u0) and activations forward (v0 + B*v1):
   product = (u1*v0) + B*(u0*v0 + u1*v1) + B^2*(u0*v1).
   Lane 1 holds the exact dot product u0*v0 + u1*v1 with zero unpacking! *)
Definition swar2_dot_packed (B u0 u1 v0 v1 : Z) : Z :=
  ((swar2_pack B u1 u0 * swar2_pack B v0 v1) / B) mod B.

Theorem swar2_dot_exact : forall B u0 u1 v0 v1,
  0 < B ->
  0 <= u0 -> 0 <= u1 -> 0 <= v0 -> 0 <= v1 ->
  u1 * v0 < B ->
  u0 * v0 + u1 * v1 < B ->
  swar2_dot_packed B u0 u1 v0 v1 = u0 * v0 + u1 * v1.
Proof.
  intros B u0 u1 v0 v1 HB Hu0 Hu1 Hv0 Hv1 Hc0 Hc1.
  unfold swar2_dot_packed, swar2_pack.
  replace ((u1 + B * u0) * (v0 + B * v1))
     with (u1 * v0 + B * (u0 * v0 + u1 * v1 + B * (u0 * v1))) by ring.
  rewrite Z.add_comm, Z.mul_comm, Z.div_add_l by lia.
  rewrite Z.div_small by nia.
  rewrite Z.add_0_r.
  replace (u0 * v0 + u1 * v1 + B * (u0 * v1))
     with ((u0 * v0 + u1 * v1) + (u0 * v1) * B) by ring.
  rewrite Z.mod_add by lia.
  apply Z.mod_small. nia.
Qed.

Definition swar3_pack (B a0 a1 a2 : Z) : Z := a0 + B * (a1 + B * a2).

(* K = 3 single-multiply SWAR dot product: lane 2 holds u0*v0 + u1*v1 + u2*v2. *)
Definition swar3_dot_packed (B u0 u1 u2 v0 v1 v2 : Z) : Z :=
  ((swar3_pack B u2 u1 u0 * swar3_pack B v0 v1 v2) / (B * B)) mod B.

Theorem swar3_dot_exact : forall B u0 u1 u2 v0 v1 v2,
  0 < B ->
  0 <= u0 -> 0 <= u1 -> 0 <= u2 ->
  0 <= v0 -> 0 <= v1 -> 0 <= v2 ->
  u2 * v0 < B ->
  u1 * v0 + u2 * v1 < B ->
  u0 * v0 + u1 * v1 + u2 * v2 < B ->
  swar3_dot_packed B u0 u1 u2 v0 v1 v2 = u0 * v0 + u1 * v1 + u2 * v2.
Proof.
  intros B u0 u1 u2 v0 v1 v2 HB Hu0 Hu1 Hu2 Hv0 Hv1 Hv2 Hc0 Hc1 Hc2.
  unfold swar3_dot_packed, swar3_pack.
  set (c0 := u2 * v0).
  set (c1 := u1 * v0 + u2 * v1).
  set (c2 := u0 * v0 + u1 * v1 + u2 * v2).
  set (hi := u0 * v1 + u1 * v2 + B * (u0 * v2)).
  assert (Hexp : (u2 + B * (u1 + B * u0)) * (v0 + B * (v1 + B * v2)) =
                 (c0 + B * c1) + (c2 + B * hi) * (B * B)).
  { unfold c0, c1, c2, hi. ring. }
  rewrite Hexp.
  assert (Hlo : 0 <= c0 + B * c1 < B * B) by (unfold c0, c1; nia).
  rewrite Z.div_add by nia.
  rewrite Z.div_small by exact Hlo.
  rewrite Z.add_0_l.
  rewrite Z.mul_comm, Z.mod_add by lia.
  apply Z.mod_small. unfold c2. nia.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Exact signed offset-binary SWAR dot & PTLF guard-bit instantiations*)
(* --------------------------------------------------------------------- *)

Definition swar2_signed_dot (B Mw Mx w0 w1 x0 x1 : Z) : Z :=
  let u0 := w0 + Mw in
  let u1 := w1 + Mw in
  let v0 := x0 + Mx in
  let v1 := x1 + Mx in
  swar2_dot_packed B u0 u1 v0 v1 - Mx * (u0 + u1) - Mw * (v0 + v1) + 2 * Mw * Mx.

Theorem swar2_signed_dot_exact : forall B Mw Mx w0 w1 x0 x1,
  0 <= Mw -> 0 <= Mx ->
  -Mw <= w0 <= Mw -> -Mw <= w1 <= Mw ->
  -Mx <= x0 <= Mx -> -Mx <= x1 <= Mx ->
  8 * Mw * Mx < B ->
  swar2_signed_dot B Mw Mx w0 w1 x0 x1 = w0 * x0 + w1 * x1.
Proof.
  intros B Mw Mx w0 w1 x0 x1 HMw HMx Hw0 Hw1 Hx0 Hx1 HB.
  unfold swar2_signed_dot.
  rewrite swar2_dot_exact by nia.
  ring.
Qed.

(* Concrete proved PTLF guard-bit widths (B = 2^g) for rotated m7/m9 activations: *)

(* m2 weights (Mw=3) x rotated m7 activations (Mx=127): g=12 (B=4096), 36-bit product -> 1x 32x32->64 mul *)
Theorem ptlf_m2_m7_swar2_guard :
  8 * 3 * 127 < 4096 /\ 4096 = 2 ^ 12.
Proof. split; lia. Qed.

(* m3 weights (Mw=7) x rotated m7 activations (Mx=127): g=13 (B=8192), 39-bit product -> 1x 32x32->64 mul *)
Theorem ptlf_m3_m7_swar2_guard :
  8 * 7 * 127 < 8192 /\ 8192 = 2 ^ 13.
Proof. split; lia. Qed.

(* m5 weights (Mw=31) x rotated m7 activations (Mx=127): g=15 (B=32768), 45-bit product -> 1x 32x32->64 mul *)
Theorem ptlf_m5_m7_swar2_guard :
  8 * 31 * 127 < 32768 /\ 32768 = 2 ^ 15.
Proof. split; lia. Qed.

(* m7 weights (Mw=127) x rotated m7 activations (Mx=127): g=17 (B=131072), 51-bit product -> 1x 32x32->64 mul *)
Theorem ptlf_m7_m7_swar2_guard :
  8 * 127 * 127 < 131072 /\ 131072 = 2 ^ 17 /\ 254 + 131072 * 254 < 2 ^ 32.
Proof. repeat split; lia. Qed.

(* m9 weights (Mw=511) x rotated m9 activations (Mx=511): g=21 (B=2097152), 62-bit product -> 1x 32x32->64 mul *)
Theorem ptlf_m9_m9_swar2_guard :
  8 * 511 * 511 < 2097152 /\ 2097152 = 2 ^ 21 /\ 1022 + 2097152 * 1022 < 2 ^ 32.
Proof. repeat split; lia. Qed.

(* m2 weights (Mw=3) x m3 activations (Mx=7): g=8 (B=256), 24-bit product -> 1x 32-bit mul! *)
Theorem ptlf_m2_m3_swar2_guard_u32 :
  8 * 3 * 7 < 256 /\ 256 = 2 ^ 8.
Proof. split; lia. Qed.

(* Pure-integer shift-based SWAR2 dot kernel for extraction (B = 2^g) *)
Definition swar2_pack_sh (g a0 a1 : Z) : Z :=
  Z.lor a0 (Z.shiftl a1 g).

Definition swar2_dot_sh (g w_rev_packed x_packed : Z) : Z :=
  Z.land (Z.shiftr (w_rev_packed * x_packed) g) (Z.shiftl 1 g - 1).

(* --------------------------------------------------------------------- *)
(* 5. AMX tdpbusd / ARMv8.6 i8mm smmla 8-bit tile SWAR bounds            *)
(* --------------------------------------------------------------------- *)

(* Packing 2 rows (ua, ub) into one 8-bit tile byte gives at most a 4-bit
   guard (B = 16). For full K = 32 q8 activations (|x| <= 127) and m2 weights
   (|w| <= 3), the dot product exceeds 16, so nibble SWAR overflows inside
   an 8-bit tile byte. *)
Theorem amx_byte_swar_overflow_k32 :
  16 <= 32 * 127 * 3.
Proof. lia. Qed.

(* Recursive dot product for bit-serial tile proof *)
Fixpoint z_dot (xs ys : list Z) : Z :=
  match xs, ys with
  | x :: xr, y :: yr => x * y + z_dot xr yr
  | _, _ => 0
  end.

Fixpoint zip_pack_byte (ua ub : list Z) : list Z :=
  match ua, ub with
  | a :: ar, b :: br => (a + 16 * b) :: zip_pack_byte ar br
  | _, _ => []
  end.

Lemma z_dot_pack_byte : forall ua ub xs,
  length ua = length ub ->
  length ua = length xs ->
  z_dot (zip_pack_byte ua ub) xs = z_dot ua xs + 16 * z_dot ub xs.
Proof.
  induction ua as [| a ar IH]; intros [| b br] [| x xr] H1 H2;
    cbn [zip_pack_byte z_dot length] in *; try discriminate.
  - ring.
  - injection H1 as H1'. injection H2 as H2'.
    rewrite (IH br xr H1' H2'). ring.
Qed.

Lemma z_dot_nonneg_bound : forall us xs Umax,
  0 <= Umax ->
  Forall (fun u => 0 <= u <= Umax) us ->
  Forall (fun x => 0 <= x <= 1) xs ->
  length us = length xs ->
  0 <= z_dot us xs <= Z.of_nat (length us) * Umax.
Proof.
  intros us xs Umax HU Hallu Hallx Hlen.
  revert xs Hallx Hlen.
  induction us as [| u ur IH]; intros [| x xr] Hallx Hlen;
    cbn [z_dot length] in *; try discriminate.
  - lia.
  - inversion Hallu as [| ? ? Hu Hur]; subst.
    inversion Hallx as [| ? ? Hx Hxr]; subst.
    injection Hlen as Hlen'.
    specialize (IH Hur xr Hxr Hlen').
    rewrite Nat2Z.inj_succ. nia.
Qed.

(* Bit-serial 2-row guarded SWAR inside AMX tdpbusd / i8mm smmla 8-bit tiles:
   when activations are 1-bit planes (x_k in {0, 1}) and K * Umax < 16,
   one 8-bit tile dot product yields BOTH row dot products with zero carry
   (2x tile throughput: lo nibble = row a, hi nibble = row b). *)
Theorem amx_byte_swar_bitserial_exact : forall ua ub xs Umax,
  0 <= Umax ->
  Forall (fun u => 0 <= u <= Umax) ua ->
  Forall (fun u => 0 <= u <= Umax) ub ->
  Forall (fun x => 0 <= x <= 1) xs ->
  length ua = length ub ->
  length ua = length xs ->
  Z.of_nat (length ua) * Umax < 16 ->
  let acc := z_dot (zip_pack_byte ua ub) xs in
  acc mod 16 = z_dot ua xs /\ acc / 16 = z_dot ub xs.
Proof.
  intros ua ub xs Umax HU Ha Hb Hx H1 H2 Hbound acc.
  unfold acc. rewrite z_dot_pack_byte by assumption.
  pose proof (z_dot_nonneg_bound ua xs Umax HU Ha Hx H2) as Hba.
  assert (Hlo : 0 <= z_dot ua xs < 16) by lia.
  split.
  - rewrite Z.mul_comm, Z.mod_add by lia.
    apply Z.mod_small. exact Hlo.
  - rewrite Z.add_comm, Z.mul_comm, Z.div_add_l by lia.
    rewrite Z.div_small by exact Hlo. lia.
Qed.

(* Concrete bit-serial tile packing capacities for 4-bit nibble guard (B = 16): *)

(* ARMv8.6 i8mm smmla (K = 8 bytes): binary weights (Umax = 1) -> exact 2x tile throughput *)
Theorem i8mm_smmla_bitserial_binary_k8 : 8 * 1 < 16.
Proof. lia. Qed.

(* Binary weights (Umax = 1): up to K = 15 active elements per nibble-guarded tile *)
Theorem amx_byte_swar_binary_k15 : 15 * 1 < 16.
Proof. lia. Qed.

(* Ternary weights (Umax = 2): up to K = 7 active elements per nibble-guarded tile *)
Theorem amx_byte_swar_ternary_k7 : 7 * 2 < 16.
Proof. lia. Qed.

(* m2 weights (Umax = 6, offset-binary w + 3): up to K = 2 elements per nibble-guarded tile *)
Theorem amx_byte_swar_m2_k2 : 2 * 6 < 16.
Proof. lia. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Proved portable SIMD ISA guarded SWAR kernels (v32)                *)
(*    Extracted directly from Coq to AVX-512 / AVX2 / NEON / scalar C99. *)
(* --------------------------------------------------------------------- *)

(* 8-bit guarded SWAR2 pack & single-multiply dot (B = 256, fits in 32-bit v32_mullo):
   exact for m2 weights (Mw = 3) x m3 activations (Mx = 7). *)
Definition isa_swar2_pack8_v32 (a0 a1 : Z) : Z :=
  v32_or a0 (v32_slli a1 8).

Definition isa_swar2_dot8_v32 (w_rev x_pack : Z) : Z :=
  v32_and (v32_srli (v32_mullo w_rev x_pack) 8) (v32_set1 255).

Definition isa_swar2_signed_dot8_m2_m3_v32 (w0 w1 x0 x1 : Z) : Z :=
  let mw  := v32_set1 3 in
  let mx  := v32_set1 7 in
  let u0  := v32_add w0 mw in
  let u1  := v32_add w1 mw in
  let v0  := v32_add x0 mx in
  let v1  := v32_add x1 mx in
  let wp  := isa_swar2_pack8_v32 u1 u0 in
  let xp  := isa_swar2_pack8_v32 v0 v1 in
  let raw := isa_swar2_dot8_v32 wp xp in
  let cu  := v32_mullo mx (v32_add u0 u1) in
  let cv  := v32_mullo mw (v32_add v0 v1) in
  v32_add (v32_sub (v32_sub raw cu) cv) (v32_set1 42).

(* 4-bit nibble-guarded 2-row tile byte pack & accumulator split
   for bit-serial AMX tdpbusd / ARMv8.6 i8mm smmla tiles. *)
Definition isa_swar_byte_pack4_v32 (ua ub : Z) : Z :=
  v32_or ua (v32_slli ub 4).

Definition isa_swar_byte_lo4_v32 (acc : Z) : Z :=
  v32_and acc (v32_set1 15).

Definition isa_swar_byte_hi4_v32 (acc : Z) : Z :=
  v32_srli acc 4.

Lemma z_lor_shiftl_add : forall g a0 a1,
  0 <= g ->
  0 <= a0 < 2 ^ g ->
  0 <= a1 ->
  Z.lor a0 (Z.shiftl a1 g) = a0 + 2 ^ g * a1.
Proof.
  intros g a0 a1 Hg Ha0 Ha1.
  rewrite Z.shiftl_mul_pow2 by exact Hg.
  replace (2 ^ g * a1) with (a1 * 2 ^ g) by ring.
  rewrite Z.add_nocarry_lxor.
  - apply Z.bits_inj'. intros n Hn.
    rewrite Z.lor_spec, Z.lxor_spec.
    destruct (Z_lt_ge_dec n g).
    + rewrite Z.mul_pow2_bits_low by lia.
      destruct (Z.testbit a0 n); reflexivity.
    + assert (H0 : Z.testbit a0 n = false).
      { destruct (Z.eq_dec a0 0); [subst; apply Z.bits_0 |].
        apply Z.bits_above_log2; [lia |].
        assert (Hlt : Z.log2 a0 < g) by (apply Z.log2_lt_pow2; lia).
        lia. }
      rewrite H0. destruct (Z.testbit (a1 * 2 ^ g) n); reflexivity.
  - apply Z.bits_inj'. intros n Hn.
    rewrite Z.land_spec, Z.bits_0.
    destruct (Z_lt_ge_dec n g).
    + rewrite Z.mul_pow2_bits_low by lia.
      apply Bool.andb_false_r.
    + assert (H0 : Z.testbit a0 n = false).
      { destruct (Z.eq_dec a0 0); [subst; apply Z.bits_0 |].
        apply Z.bits_above_log2; [lia |].
        assert (Hlt : Z.log2 a0 < g) by (apply Z.log2_lt_pow2; lia).
        lia. }
      rewrite H0. reflexivity.
Qed.

Theorem isa_swar2_pack8_exact : forall a0 a1,
  0 <= a0 < 256 ->
  0 <= a1 ->
  isa_swar2_pack8_v32 a0 a1 = swar2_pack 256 a0 a1.
Proof.
  intros a0 a1 Ha0 Ha1.
  unfold isa_swar2_pack8_v32, swar2_pack, v32_or, v32_slli.
  replace 256 with (2 ^ 8) by reflexivity.
  apply z_lor_shiftl_add; lia.
Qed.

Theorem isa_swar2_dot8_exact : forall u0 u1 v0 v1,
  0 <= u0 < 256 -> 0 <= u1 < 256 ->
  0 <= v0 < 256 -> 0 <= v1 < 256 ->
  u1 * v0 < 256 ->
  u0 * v0 + u1 * v1 < 256 ->
  u0 * v1 < 65536 ->
  isa_swar2_dot8_v32 (isa_swar2_pack8_v32 u1 u0) (isa_swar2_pack8_v32 v0 v1) =
  u0 * v0 + u1 * v1.
Proof.
  intros u0 u1 v0 v1 Hu0 Hu1 Hv0 Hv1 Hc0 Hc1 Hhi.
  rewrite !isa_swar2_pack8_exact by lia.
  unfold isa_swar2_dot8_v32, v32_and, v32_srli, v32_mullo, v32_set1, u32_shr, u32_mask.
  set (p := swar2_pack 256 u1 u0 * swar2_pack 256 v0 v1).
  assert (Hp : 0 <= p < 4294967296).
  { unfold p, swar2_pack. nia. }
  rewrite Z.land_ones by lia.
  rewrite Z.mod_small by (change (2 ^ 32) with 4294967296; lia).
  rewrite Z.shiftr_div_pow2 by lia.
  replace 255 with (Z.ones 8) by reflexivity.
  rewrite Z.land_ones by lia.
  change (2 ^ 8) with 256.
  exact (swar2_dot_exact 256 u0 u1 v0 v1 ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia) ltac:(lia) Hc0 Hc1).
Qed.

Theorem isa_swar2_signed_dot8_m2_m3_exact : forall w0 w1 x0 x1,
  -3 <= w0 <= 3 -> -3 <= w1 <= 3 ->
  -7 <= x0 <= 7 -> -7 <= x1 <= 7 ->
  isa_swar2_signed_dot8_m2_m3_v32 w0 w1 x0 x1 = w0 * x0 + w1 * x1.
Proof.
  intros w0 w1 x0 x1 Hw0 Hw1 Hx0 Hx1.
  unfold isa_swar2_signed_dot8_m2_m3_v32, v32_set1, v32_add, v32_sub, v32_mullo.
  rewrite isa_swar2_dot8_exact by nia.
  ring.
Qed.

Theorem isa_swar_byte_pack4_exact : forall ua ub,
  0 <= ua < 16 ->
  0 <= ub ->
  isa_swar_byte_pack4_v32 ua ub = ua + 16 * ub.
Proof.
  intros ua ub Hua Hub.
  unfold isa_swar_byte_pack4_v32, v32_or, v32_slli.
  replace 16 with (2 ^ 4) by reflexivity.
  apply z_lor_shiftl_add; lia.
Qed.

Theorem isa_swar_byte_split4_exact : forall lo hi,
  0 <= lo < 16 ->
  0 <= hi < 268435456 ->
  isa_swar_byte_lo4_v32 (lo + 16 * hi) = lo /\
  isa_swar_byte_hi4_v32 (lo + 16 * hi) = hi.
Proof.
  intros lo hi Hlo Hhi.
  unfold isa_swar_byte_lo4_v32, isa_swar_byte_hi4_v32,
         v32_and, v32_srli, v32_set1, u32_shr, u32_mask.
  split.
  - replace 15 with (Z.ones 4) by reflexivity.
    rewrite Z.land_ones by lia.
    change (2 ^ 4) with 16.
    rewrite Z.mul_comm, Z.mod_add by lia.
    apply Z.mod_small. exact Hlo.
  - rewrite Z.land_ones by lia.
    rewrite Z.mod_small by (change (2 ^ 32) with 4294967296; lia).
    rewrite Z.shiftr_div_pow2 by lia.
    change (2 ^ 4) with 16.
    rewrite Z.add_comm, Z.mul_comm, Z.div_add_l by lia.
    rewrite Z.div_small by exact Hlo. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 7. Proved 32-element block-SIMD guarded SWAR2 MAC ISA ops             *)
(*    (m7 x m7 with g = 17, m9 x m9 with g = 21)                         *)
(* --------------------------------------------------------------------- *)

Definition b8_in_range (M : Z) (v : b8_t) : Prop :=
  -M <= b8_0 v <= M /\ -M <= b8_1 v <= M /\ -M <= b8_2 v <= M /\ -M <= b8_3 v <= M /\
  -M <= b8_4 v <= M /\ -M <= b8_5 v <= M /\ -M <= b8_6 v <= M /\ -M <= b8_7 v <= M.

Definition b32_in_range (M : Z) (v : b32_t) : Prop :=
  b8_in_range M (b16_lo (b32_lo v)) /\ b8_in_range M (b16_hi (b32_lo v)) /\
  b8_in_range M (b16_lo (b32_hi v)) /\ b8_in_range M (b16_hi (b32_hi v)).

Definition b32_i16_in_range (M : Z) (v : b32_i16_t) : Prop :=
  b8_in_range M (b16_lo (b32_i16_lo v)) /\ b8_in_range M (b16_hi (b32_i16_lo v)) /\
  b8_in_range M (b16_lo (b32_i16_hi v)) /\ b8_in_range M (b16_hi (b32_i16_hi v)).

Definition b8_swar2_quad_m7 (x w : b8_t) : Z * Z :=
  (swar2_signed_dot 131072 127 127 (b8_0 w) (b8_1 w) (b8_0 x) (b8_1 x) +
   swar2_signed_dot 131072 127 127 (b8_2 w) (b8_3 w) (b8_2 x) (b8_3 x),
   swar2_signed_dot 131072 127 127 (b8_4 w) (b8_5 w) (b8_4 x) (b8_5 x) +
   swar2_signed_dot 131072 127 127 (b8_6 w) (b8_7 w) (b8_6 x) (b8_7 x)).

Definition b8_swar2_dot_m7_quads (vx w : b32_t) : b8_t :=
  let '(q0, q1) := b8_swar2_quad_m7 (b16_lo (b32_lo vx)) (b16_lo (b32_lo w)) in
  let '(q2, q3) := b8_swar2_quad_m7 (b16_hi (b32_lo vx)) (b16_hi (b32_lo w)) in
  let '(q4, q5) := b8_swar2_quad_m7 (b16_lo (b32_hi vx)) (b16_lo (b32_hi w)) in
  let '(q6, q7) := b8_swar2_quad_m7 (b16_hi (b32_hi vx)) (b16_hi (b32_hi w)) in
  mk_b8 q0 q1 q2 q3 q4 q5 q6 q7.

Definition b8_swar2_mac_m7 (acc : b8_t) (vx w : b32_t) (sc : Z) : b8_t :=
  b8_add acc (b8_mullo (b8_swar2_dot_m7_quads vx w) (b8_set1 sc)).

Definition b8_swar2_dot_m9_quads (x w : b32_i16_t) : b8_t :=
  let xl0 := b16_lo (b32_i16_lo x) in let xl1 := b16_hi (b32_i16_lo x) in
  let xh0 := b16_lo (b32_i16_hi x) in let xh1 := b16_hi (b32_i16_hi x) in
  let wl0 := b16_lo (b32_i16_lo w) in let wl1 := b16_hi (b32_i16_lo w) in
  let wh0 := b16_lo (b32_i16_hi w) in let wh1 := b16_hi (b32_i16_hi w) in
  mk_b8
    (swar2_signed_dot 2097152 511 511 (b8_0 wl0) (b8_1 wl0) (b8_0 xl0) (b8_1 xl0) +
     swar2_signed_dot 2097152 511 511 (b8_0 wh0) (b8_1 wh0) (b8_0 xh0) (b8_1 xh0))
    (swar2_signed_dot 2097152 511 511 (b8_2 wl0) (b8_3 wl0) (b8_2 xl0) (b8_3 xl0) +
     swar2_signed_dot 2097152 511 511 (b8_2 wh0) (b8_3 wh0) (b8_2 xh0) (b8_3 xh0))
    (swar2_signed_dot 2097152 511 511 (b8_4 wl0) (b8_5 wl0) (b8_4 xl0) (b8_5 xl0) +
     swar2_signed_dot 2097152 511 511 (b8_4 wh0) (b8_5 wh0) (b8_4 xh0) (b8_5 xh0))
    (swar2_signed_dot 2097152 511 511 (b8_6 wl0) (b8_7 wl0) (b8_6 xl0) (b8_7 xl0) +
     swar2_signed_dot 2097152 511 511 (b8_6 wh0) (b8_7 wh0) (b8_6 xh0) (b8_7 xh0))
    (swar2_signed_dot 2097152 511 511 (b8_0 wl1) (b8_1 wl1) (b8_0 xl1) (b8_1 xl1) +
     swar2_signed_dot 2097152 511 511 (b8_0 wh1) (b8_1 wh1) (b8_0 xh1) (b8_1 xh1))
    (swar2_signed_dot 2097152 511 511 (b8_2 wl1) (b8_3 wl1) (b8_2 xl1) (b8_3 xl1) +
     swar2_signed_dot 2097152 511 511 (b8_2 wh1) (b8_3 wh1) (b8_2 xh1) (b8_3 xh1))
    (swar2_signed_dot 2097152 511 511 (b8_4 wl1) (b8_5 wl1) (b8_4 xl1) (b8_5 xl1) +
     swar2_signed_dot 2097152 511 511 (b8_4 wh1) (b8_5 wh1) (b8_4 xh1) (b8_5 xh1))
    (swar2_signed_dot 2097152 511 511 (b8_6 wl1) (b8_7 wl1) (b8_6 xl1) (b8_7 xl1) +
     swar2_signed_dot 2097152 511 511 (b8_6 wh1) (b8_7 wh1) (b8_6 xh1) (b8_7 xh1)).

Definition b8_swar2_mac_m9 (acc : b8_t) (x w : b32_i16_t) (sc : Z) : b8_t :=
  b8_add acc (b8_mullo (b8_srai (b8_swar2_dot_m9_quads x w) 1) (b8_set1 sc)).

Lemma b8_swar2_quad_m7_exact : forall x w,
  b8_in_range 127 x ->
  b8_in_range 127 w ->
  b8_swar2_quad_m7 x w = quad4_b8 x w.
Proof.
  intros x w Hx Hw.
  destruct Hx as [Hx0 [Hx1 [Hx2 [Hx3 [Hx4 [Hx5 [Hx6 Hx7]]]]]]].
  destruct Hw as [Hw0 [Hw1 [Hw2 [Hw3 [Hw4 [Hw5 [Hw6 Hw7]]]]]]].
  unfold b8_swar2_quad_m7, quad4_b8.
  rewrite !swar2_signed_dot_exact by lia.
  f_equal; ring.
Qed.

Theorem b8_swar2_mac_m7_exact : forall acc vx w sc,
  b32_in_range 127 vx ->
  b32_in_range 127 w ->
  b8_swar2_mac_m7 acc vx w sc = b8_mac_i8 acc vx w sc.
Proof.
  intros acc vx w sc Hx Hw.
  destruct Hx as [Hx0 [Hx1 [Hx2 Hx3]]].
  destruct Hw as [Hw0 [Hw1 [Hw2 Hw3]]].
  unfold b8_swar2_mac_m7, b8_mac_i8, b8_swar2_dot_m7_quads, b8_dot_i8_quads.
  rewrite (b8_swar2_quad_m7_exact _ _ Hx0 Hw0).
  rewrite (b8_swar2_quad_m7_exact _ _ Hx1 Hw1).
  rewrite (b8_swar2_quad_m7_exact _ _ Hx2 Hw2).
  rewrite (b8_swar2_quad_m7_exact _ _ Hx3 Hw3).
  reflexivity.
Qed.

Theorem b8_swar2_mac_m9_exact : forall acc x w sc,
  b32_i16_in_range 511 x ->
  b32_i16_in_range 511 w ->
  b8_swar2_mac_m9 acc x w sc = b8_mac_m9 acc x w sc.
Proof.
  intros acc x w sc Hx Hw.
  destruct Hx as [Hxl0 [Hxl1 [Hxh0 Hxh1]]].
  destruct Hw as [Hwl0 [Hwl1 [Hwh0 Hwh1]]].
  destruct Hxl0 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hxl1 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hxh0 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hxh1 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hwl0 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hwl1 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hwh0 as [? [? [? [? [? [? [? ?]]]]]]].
  destruct Hwh1 as [? [? [? [? [? [? [? ?]]]]]]].
  unfold b8_swar2_mac_m9, b8_mac_m9, b8_swar2_dot_m9_quads, b8_dot_i16_quads.
  f_equal. f_equal. f_equal.
  rewrite !swar2_signed_dot_exact by lia.
  f_equal; ring.
Qed.

(* Exported portable block-SIMD SWAR2 MAC kernels *)
Definition isa_swar2_mac_m7_b8 (acc : b8_t) (vx w : b32_t) (sc : Z) : b8_t :=
  b8_swar2_mac_m7 acc vx w sc.

Definition isa_swar2_mac_m9_b8 (acc : b8_t) (x w : b32_i16_t) (sc : Z) : b8_t :=
  b8_swar2_mac_m9 acc x w sc.

(* --------------------------------------------------------------------- *)
(* 8. Signed 2-row guarded SWAR for vpmaddwd / vpdpwssd / vpmulld        *)
(*    and VNNI vpdpbusd bit-serial bounds                                *)
(* --------------------------------------------------------------------- *)

Definition swar2_row_pack (g wa wb : Z) : Z :=
  wa + Z.shiftl wb g.

Definition swar2_row_hi (g acc : Z) : Z :=
  Z.shiftr (acc + Z.shiftl 1 (g - 1)) g.

Definition swar2_row_lo (g acc : Z) : Z :=
  acc - Z.shiftl (swar2_row_hi g acc) g.

Theorem swar2_row_split_exact : forall g da db,
  1 <= g ->
  -(2 ^ (g - 1)) <= da < 2 ^ (g - 1) ->
  let acc := da + 2 ^ g * db in
  swar2_row_lo g acc = da /\ swar2_row_hi g acc = db.
Proof.
  intros g da db Hg Hda acc.
  assert (Hpow : 2 ^ g = 2 * 2 ^ (g - 1)).
  { replace g with (Z.succ (g - 1)) at 1 by lia.
    rewrite Z.pow_succ_r by lia. lia. }
  assert (Hpos : 0 < 2 ^ (g - 1)) by (apply Z.pow_pos_nonneg; lia).
  unfold swar2_row_lo, swar2_row_hi, acc.
  rewrite !Z.shiftl_mul_pow2 by lia.
  rewrite Z.shiftr_div_pow2 by lia.
  rewrite Z.mul_1_l.
  assert (Hhi : (da + 2 ^ g * db + 2 ^ (g - 1)) / 2 ^ g = db).
  { replace (da + 2 ^ g * db + 2 ^ (g - 1))
       with ((da + 2 ^ (g - 1)) + db * 2 ^ g) by ring.
    rewrite Z.div_add by lia.
    rewrite Z.div_small by lia. lia. }
  rewrite Hhi. split; [ring | reflexivity].
Qed.

Theorem swar2_row_maddwd_exact : forall g wa0 wa1 wb0 wb1 x0 x1,
  1 <= g ->
  -(2 ^ (g - 1)) <= wa0 * x0 + wa1 * x1 < 2 ^ (g - 1) ->
  let acc := swar2_row_pack g wa0 wb0 * x0 + swar2_row_pack g wa1 wb1 * x1 in
  swar2_row_lo g acc = wa0 * x0 + wa1 * x1 /\
  swar2_row_hi g acc = wb0 * x0 + wb1 * x1.
Proof.
  intros g wa0 wa1 wb0 wb1 x0 x1 Hg Hbound acc.
  unfold acc, swar2_row_pack.
  rewrite !Z.shiftl_mul_pow2 by lia.
  replace ((wa0 + wb0 * 2 ^ g) * x0 + (wa1 + wb1 * 2 ^ g) * x1)
     with ((wa0 * x0 + wa1 * x1) + 2 ^ g * (wb0 * x0 + wb1 * x1)) by ring.
  apply swar2_row_split_exact; assumption.
Qed.

(* Concrete proved 2-row guarded SWAR bounds for vpmaddwd / vpdpwssd / vpmulld: *)

(* m2 (|w| <= 3) x rotated m7 (|x| <= 127): g = 11 fits in signed int16_t for vpmaddwd/vpdpwssd *)
Theorem ptlf_m2_vpmaddwd_swar2_guard :
  3 + 2048 * 3 < 32768 /\ 2 * 3 * 127 < 1024 /\ 2048 = 2 ^ 11 /\ 1024 = 2 ^ 10.
Proof. repeat split; lia. Qed.

(* m3 (|w| <= 7) x rotated m7 (|x| <= 127): g = 12 fits in signed int16_t for vpmaddwd/vpdpwssd *)
Theorem ptlf_m3_vpmaddwd_swar2_guard :
  7 + 4096 * 7 < 32768 /\ 2 * 7 * 127 < 2048 /\ 4096 = 2 ^ 12 /\ 2048 = 2 ^ 11.
Proof. repeat split; lia. Qed.

(* m5 (|w| <= 31) x rotated m7 (|x| <= 127): g = 14 fits in signed int32_t for vpmulld *)
Theorem ptlf_m5_vpmulld_swar2_guard :
  (31 + 16384 * 31) * 127 * 2 < 2 ^ 31 /\ 2 * 31 * 127 < 8192 /\ 16384 = 2 ^ 14 /\ 8192 = 2 ^ 13.
Proof. repeat split; lia. Qed.

(* VNNI vpdpbusd (K = 4 bytes per lane) bit-serial 4-bit nibble guard (B = 16): *)
Theorem vnni_vpdpbusd_bitserial_binary_k4 : 4 * 1 < 16.
Proof. lia. Qed.

Theorem vnni_vpdpbusd_bitserial_ternary_k4 : 4 * 2 < 16.
Proof. lia. Qed.

(* Portable 32-element block-SIMD 2-row guarded SWAR MAC for vpmaddwd/vpdpwssd (m2 g=11, m3 g=12):
   processes 2 output rows simultaneously from a single pre-packed int16_t weight block. *)
Definition b8_swar2_row2_i16_quads (x w_ab : b32_i16_t) (g : Z) : b8_t * b8_t :=
  let xl0 := b16_lo (b32_i16_lo x) in let xl1 := b16_hi (b32_i16_lo x) in
  let xh0 := b16_lo (b32_i16_hi x) in let xh1 := b16_hi (b32_i16_hi x) in
  let wl0 := b16_lo (b32_i16_lo w_ab) in let wl1 := b16_hi (b32_i16_lo w_ab) in
  let wh0 := b16_lo (b32_i16_hi w_ab) in let wh1 := b16_hi (b32_i16_hi w_ab) in
  let pl0_0 := b8_0 xl0 * b8_0 wl0 + b8_1 xl0 * b8_1 wl0 in
  let ph0_0 := b8_0 xh0 * b8_0 wh0 + b8_1 xh0 * b8_1 wh0 in
  let pl0_1 := b8_2 xl0 * b8_2 wl0 + b8_3 xl0 * b8_3 wl0 in
  let ph0_1 := b8_2 xh0 * b8_2 wh0 + b8_3 xh0 * b8_3 wh0 in
  let pl0_2 := b8_4 xl0 * b8_4 wl0 + b8_5 xl0 * b8_5 wl0 in
  let ph0_2 := b8_4 xh0 * b8_4 wh0 + b8_5 xh0 * b8_5 wh0 in
  let pl0_3 := b8_6 xl0 * b8_6 wl0 + b8_7 xl0 * b8_7 wl0 in
  let ph0_3 := b8_6 xh0 * b8_6 wh0 + b8_7 xh0 * b8_7 wh0 in
  let pl1_0 := b8_0 xl1 * b8_0 wl1 + b8_1 xl1 * b8_1 wl1 in
  let ph1_0 := b8_0 xh1 * b8_0 wh1 + b8_1 xh1 * b8_1 wh1 in
  let pl1_1 := b8_2 xl1 * b8_2 wl1 + b8_3 xl1 * b8_3 wl1 in
  let ph1_1 := b8_2 xh1 * b8_2 wh1 + b8_3 xh1 * b8_3 wh1 in
  let pl1_2 := b8_4 xl1 * b8_4 wl1 + b8_5 xl1 * b8_5 wl1 in
  let ph1_2 := b8_4 xh1 * b8_4 wh1 + b8_5 xh1 * b8_5 wh1 in
  let pl1_3 := b8_6 xl1 * b8_6 wl1 + b8_7 xl1 * b8_7 wl1 in
  let ph1_3 := b8_6 xh1 * b8_6 wh1 + b8_7 xh1 * b8_7 wh1 in
  (mk_b8 (swar2_row_lo g pl0_0 + swar2_row_lo g ph0_0)
         (swar2_row_lo g pl0_1 + swar2_row_lo g ph0_1)
         (swar2_row_lo g pl0_2 + swar2_row_lo g ph0_2)
         (swar2_row_lo g pl0_3 + swar2_row_lo g ph0_3)
         (swar2_row_lo g pl1_0 + swar2_row_lo g ph1_0)
         (swar2_row_lo g pl1_1 + swar2_row_lo g ph1_1)
         (swar2_row_lo g pl1_2 + swar2_row_lo g ph1_2)
         (swar2_row_lo g pl1_3 + swar2_row_lo g ph1_3),
   mk_b8 (swar2_row_hi g pl0_0 + swar2_row_hi g ph0_0)
         (swar2_row_hi g pl0_1 + swar2_row_hi g ph0_1)
         (swar2_row_hi g pl0_2 + swar2_row_hi g ph0_2)
         (swar2_row_hi g pl0_3 + swar2_row_hi g ph0_3)
         (swar2_row_hi g pl1_0 + swar2_row_hi g ph1_0)
         (swar2_row_hi g pl1_1 + swar2_row_hi g ph1_1)
         (swar2_row_hi g pl1_2 + swar2_row_hi g ph1_2)
         (swar2_row_hi g pl1_3 + swar2_row_hi g ph1_3)).

Definition b8_swar2_mac2_m2 (acc : b8_t * b8_t) (x w_ab : b32_i16_t) (sca scb : Z) : b8_t * b8_t :=
  let '(acc_a, acc_b) := acc in
  let '(qa, qb) := b8_swar2_row2_i16_quads x w_ab 11 in
  (b8_add acc_a (b8_mullo qa (b8_set1 sca)),
   b8_add acc_b (b8_mullo qb (b8_set1 scb))).

Definition b8_swar2_mac2_m3 (acc : b8_t * b8_t) (x w_ab : b32_i16_t) (sca scb : Z) : b8_t * b8_t :=
  let '(acc_a, acc_b) := acc in
  let '(qa, qb) := b8_swar2_row2_i16_quads x w_ab 12 in
  (b8_add acc_a (b8_mullo qa (b8_set1 sca)),
   b8_add acc_b (b8_mullo qb (b8_set1 scb))).

(* Portable 32-element block-SIMD 2-row guarded SWAR MAC for vpmulld (m5 g=14):
   w_ab holds 32 pre-packed int32_t values wa + 16384 * wb in a b32_i32_t. *)
Definition b8_swar2_mac2_m5 (acc : b8_t * b8_t) (x : b32_i16_t) (w_ab : b32_i32_t) (sca scb : Z) : b8_t * b8_t :=
  let '(acc_a, acc_b) := acc in
  let w_as_i16 := mk_b32_i16 (mk_b16 (b32_i32_0 w_ab) (b32_i32_1 w_ab))
                             (mk_b16 (b32_i32_2 w_ab) (b32_i32_3 w_ab)) in
  let '(qa, qb) := b8_swar2_row2_i16_quads x w_as_i16 14 in
  (b8_add acc_a (b8_mullo qa (b8_set1 sca)),
   b8_add acc_b (b8_mullo qb (b8_set1 scb))).

Definition isa_swar2_mac2_m2_b8 (acc : b8_t * b8_t) (x w_ab : b32_i16_t) (sca scb : Z) : b8_t * b8_t :=
  b8_swar2_mac2_m2 acc x w_ab sca scb.

Definition isa_swar2_mac2_m3_b8 (acc : b8_t * b8_t) (x w_ab : b32_i16_t) (sca scb : Z) : b8_t * b8_t :=
  b8_swar2_mac2_m3 acc x w_ab sca scb.

Definition isa_swar2_mac2_m5_b8 (acc : b8_t * b8_t) (x : b32_i16_t) (w_ab : b32_i32_t) (sca scb : Z) : b8_t * b8_t :=
  b8_swar2_mac2_m5 acc x w_ab sca scb.
