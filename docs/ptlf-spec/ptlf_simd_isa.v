(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_simd_isa.v -- ISA instruction-order proofs for SIMD lane ops     *)
(*                                                                       *)
(*   Models exact 16-bit unsigned/signed saturating SIMD instructions:   *)
(*     u16_adds : _mm512_adds_epu16 / _mm256_adds_epu16 / vqaddq_u16     *)
(*     u16_subs : _mm512_subs_epu16 / _mm256_subs_epu16 / vqsubq_u16     *)
(*     u16_min  : _mm512_min_epu16  / _mm256_min_epu16  / vminq_u16      *)
(*     u16_max  : _mm512_max_epu16  / _mm256_max_epu16  / vmaxq_u16      *)
(*                                                                       *)
(*   Proves exact equivalence of the ISA instruction order for           *)
(*   ptlf_p16_mul_vec and ptlf_p16_div_vec with scalar p16_mul/p16_div   *)
(*   over all 1 <= ra, rb <= 32767.                                      *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Lia.

Open Scope Z_scope.

Definition U16_MAX : Z := 65535.
Definition P16_BIAS : Z := 16384.
Definition P16_CMAX : Z := 32767.

Definition u16_adds (a b : Z) : Z := Z.min U16_MAX (a + b).
Definition u16_subs (a b : Z) : Z := Z.max 0 (a - b).
Definition u16_min  (a b : Z) : Z := Z.min a b.
Definition u16_max  (a b : Z) : Z := Z.max a b.

Definition p16_clamp (x : Z) : Z := Z.min P16_CMAX (Z.max 1 x).

(* Exact ISA order for ptlf_p16_mul_vec:
     adds_epu16(ra, rb) -> subs_epu16(_, BIAS) -> max_epu16(1, _) -> min_epu16(CMAX, _)
   Note: min_epu16/max_epu16 (UNSIGNED) are required because ra + rb - BIAS can reach 49150 > 32767. *)
Theorem isa_p16_mul_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  u16_min P16_CMAX (u16_max 1 (u16_subs (u16_adds ra rb) P16_BIAS)) =
  p16_clamp (ra + rb - P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold u16_min, u16_max, u16_subs, u16_adds, p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

(* Intermediate range proof: no unsigned 16-bit saturation loss in u16_adds ra rb *)
Lemma isa_p16_mul_adds_no_sat : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  u16_adds ra rb = ra + rb /\ 0 <= u16_adds ra rb <= U16_MAX.
Proof.
  intros ra rb Hra Hrb.
  unfold u16_adds, U16_MAX, P16_CMAX in *. lia.
Qed.

(* Exact ISA order for ptlf_p16_div_vec:
     adds_epu16(ra, BIAS) -> subs_epu16(_, rb) -> max_epu16(1, _) -> min_epu16(CMAX, _)
   Note: BIAS must be added BEFORE subtracting rb, so ra < rb never wraps negative. *)
Theorem isa_p16_div_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  u16_min P16_CMAX (u16_max 1 (u16_subs (u16_adds ra P16_BIAS) rb)) =
  p16_clamp (ra - rb + P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold u16_min, u16_max, u16_subs, u16_adds, p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

(* Intermediate range proof: ra + BIAS <= 49151 <= 65535 (no unsigned saturation) *)
Lemma isa_p16_div_adds_no_sat : forall ra,
  1 <= ra <= P16_CMAX ->
  u16_adds ra P16_BIAS = ra + P16_BIAS /\ 0 <= u16_adds ra P16_BIAS <= U16_MAX.
Proof.
  intros ra Hra.
  unfold u16_adds, U16_MAX, P16_BIAS, P16_CMAX in *. lia.
Qed.

(* Result always lies in [1, P16_CMAX] *)
Lemma isa_p16_mul_bounds : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  1 <= u16_min P16_CMAX (u16_max 1 (u16_subs (u16_adds ra rb) P16_BIAS)) <= P16_CMAX.
Proof.
  intros ra rb Hra Hrb.
  rewrite isa_p16_mul_order by assumption.
  unfold p16_clamp, P16_CMAX in *. lia.
Qed.

Lemma isa_p16_div_bounds : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  1 <= u16_min P16_CMAX (u16_max 1 (u16_subs (u16_adds ra P16_BIAS) rb)) <= P16_CMAX.
Proof.
  intros ra rb Hra Hrb.
  rewrite isa_p16_div_order by assumption.
  unfold p16_clamp, P16_CMAX in *. lia.
Qed.
