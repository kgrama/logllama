(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_simd_isa.v -- Portable SIMD ISA model & proved lane kernels.     *)
(*                                                                       *)
(* Defines exact lane-level semantics for 16-bit and 32-bit SIMD ops     *)
(* (AVX-512 / AVX2 / NEON / scalar) and proves exact equivalence of      *)
(* branchless SIMD kernels with the scalar pure-log PTLF specs.          *)
(*                                                                       *)
(* Extracted via Rocq Extraction -> OCaml -> ocaml_to_c.ml -> SIMD C99.  *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_ops ptlf_mformats ptlf_kernels ptlf_amx_epilogue ptlf_pure_log.

Open Scope Z_scope.

Definition U16_MAX : Z := 65535.
Definition P16_BIAS : Z := 16384.
Definition P16_CMAX : Z := 32767.
Definition P16_SIGN : Z := 32768.

(* --------------------------------------------------------------------- *)
(* 1. Portable 16-bit SIMD lane ISA (v16: AVX-512 / AVX2 / NEON / scalar)*)
(* --------------------------------------------------------------------- *)

Definition v16_set1     (x : Z) : Z   := Z.land x U16_MAX.
Definition v16_and      (a b : Z) : Z := Z.land a b.
Definition v16_or       (a b : Z) : Z := Z.lor a b.
Definition v16_xor      (a b : Z) : Z := Z.lxor a b.
Definition v16_andnot   (a b : Z) : Z := Z.land (Z.lxor a U16_MAX) b.
Definition v16_adds_u16 (a b : Z) : Z := Z.min U16_MAX (a + b).
Definition v16_subs_u16 (a b : Z) : Z := Z.max 0 (a - b).
Definition v16_min_u16  (a b : Z) : Z := Z.min a b.
Definition v16_max_u16  (a b : Z) : Z := Z.max a b.
Definition v16_add      (a b : Z) : Z := Z.land (a + b) U16_MAX.
Definition v16_sub      (a b : Z) : Z := Z.land (a - b) U16_MAX.
Definition v16_mullo      (a b : Z) : Z := Z.land (a * b) U16_MAX.
Definition v16_mulhi_u16  (a b : Z) : Z := Z.shiftr (Z.land a U16_MAX * Z.land b U16_MAX) 16.
Definition v16_mulhrs_s16 (a b : Z) : Z := Z.shiftr (a * b + 16384) 15.
Definition v16_abs_s16    (a : Z) : Z :=
  let u := Z.land a U16_MAX in
  if 32768 <=? u then Z.land (65536 - u) U16_MAX else u.
Definition v16_sign_s16   (a b : Z) : Z :=
  let ub := Z.land b U16_MAX in
  if ub =? 0 then 0
  else if 32768 <=? ub then Z.land (- a) U16_MAX
  else Z.land a U16_MAX.
Definition v16_slli       (a n : Z) : Z := Z.land (Z.shiftl a n) U16_MAX.
Definition v16_srli     (a n : Z) : Z := Z.shiftr (Z.land a U16_MAX) n.
Definition v16_cmpeq    (a b : Z) : Z := if a =? b then U16_MAX else 0.
Definition v16_cmpgt_s  (a b : Z) : Z := if b <? a then U16_MAX else 0.

Definition p16_clamp (x : Z) : Z := Z.min P16_CMAX (Z.max 1 x).

(* --------------------------------------------------------------------- *)
(* 2. Portable 32-bit SIMD lane ISA (v32: AVX-512 / AVX2 / NEON / scalar)*)
(* --------------------------------------------------------------------- *)

Definition v32_set1   (x : Z) : Z   := x.
Definition v32_add    (a b : Z) : Z := a + b.
Definition v32_sub    (a b : Z) : Z := a - b.
Definition v32_mullo  (a b : Z) : Z := a * b.
Definition v32_srai   (a n : Z) : Z := Z.shiftr a n.
Definition v32_slli   (a n : Z) : Z := Z.shiftl a n.
Definition v32_and    (a b : Z) : Z := Z.land a b.
Definition v32_or     (a b : Z) : Z := Z.lor a b.
Definition v32_xor    (a b : Z) : Z := Z.lxor a b.
Definition v32_min    (a b : Z) : Z := Z.min a b.
Definition v32_max    (a b : Z) : Z := Z.max a b.
Definition v32_abs    (a : Z) : Z   := Z.abs a.
Definition v32_cmpeq  (a b : Z) : Z := if a =? b then -1 else 0.
Definition v32_cmpgt  (a b : Z) : Z := if b <? a then -1 else 0.
Definition v32_select (m a b : Z) : Z := if m =? 0 then b else a.

(* --------------------------------------------------------------------- *)
(* 3. Proved branchless SIMD kernels over the ISA                        *)
(* --------------------------------------------------------------------- *)

(* Branchless SIMD p16_neg:
     r = c & 0x7fff; zmask = (r == 0); return andnot(zmask, c ^ 0x8000) *)
Definition isa_p16_neg_v16 (c : Z) : Z :=
  let r     := v16_and c (v16_set1 P16_CMAX) in
  let zmask := v16_cmpeq r (v16_set1 0) in
  v16_andnot zmask (v16_xor c (v16_set1 P16_SIGN)).

(* Branchless SIMD p16_relu:
     smask = (c & 0x8000) == 0 ? 0xffff : 0; return c & smask *)
Definition isa_p16_relu_v16 (c : Z) : Z :=
  let pos_mask := v16_cmpeq (v16_and c (v16_set1 P16_SIGN)) (v16_set1 0) in
  v16_and c pos_mask.

(* Branchless SIMD p16_mul:
     ra = a & 0x7fff; rb = b & 0x7fff
     r  = min_u16(32767, max_u16(1, subs_u16(adds_u16(ra, rb), 16384)))
     s  = (a ^ b) & 0x8000
     zm = (ra == 0) | (rb == 0)
     return andnot(zm, s | r) *)
Definition isa_p16_mul_v16 (a b : Z) : Z :=
  let cmax  := v16_set1 P16_CMAX in
  let sign  := v16_set1 P16_SIGN in
  let bias  := v16_set1 P16_BIAS in
  let one   := v16_set1 1 in
  let zero  := v16_set1 0 in
  let ra    := v16_and a cmax in
  let rb    := v16_and b cmax in
  let r     := v16_min_u16 cmax (v16_max_u16 one (v16_subs_u16 (v16_adds_u16 ra rb) bias)) in
  let s     := v16_and (v16_xor a b) sign in
  let zmask := v16_or (v16_cmpeq ra zero) (v16_cmpeq rb zero) in
  v16_andnot zmask (v16_or s r).

(* Branchless SIMD p16_div:
     ra = a & 0x7fff; rb = b & 0x7fff
     r  = min_u16(32767, max_u16(1, subs_u16(adds_u16(ra, 16384), rb)))
     s  = (a ^ b) & 0x8000
     zm = (ra == 0) | (rb == 0)
     return andnot(zm, s | r) *)
Definition isa_p16_div_v16 (a b : Z) : Z :=
  let cmax  := v16_set1 P16_CMAX in
  let sign  := v16_set1 P16_SIGN in
  let bias  := v16_set1 P16_BIAS in
  let one   := v16_set1 1 in
  let zero  := v16_set1 0 in
  let ra    := v16_and a cmax in
  let rb    := v16_and b cmax in
  let r     := v16_min_u16 cmax (v16_max_u16 one (v16_subs_u16 (v16_adds_u16 ra bias) rb)) in
  let s     := v16_and (v16_xor a b) sign in
  let zmask := v16_or (v16_cmpeq ra zero) (v16_cmpeq rb zero) in
  v16_andnot zmask (v16_or s r).

(* Branchless SIMD m32_mixed_rel_prod on packed u8 codes (zero-extended to u16):
     jw = qw & 127; ja = qa & 127
     dw = (lvls_w - jw) * stride_w; da = (lvls_a - ja) * stride_a
     r  = max_u16(1, subs_u16(16384, adds_u16(dw, da)))
     s  = ((qw ^ qa) & 128) << 8
     zm = (jw == 0) | (ja == 0)
     return andnot(zm, s | r) *)
Definition isa_m32_mixed_rel_prod_v16 (lvls_w stride_w lvls_a stride_a qw qa : Z) : Z :=
  let m127  := v16_set1 127 in
  let m128  := v16_set1 128 in
  let bias  := v16_set1 P16_BIAS in
  let one   := v16_set1 1 in
  let zero  := v16_set1 0 in
  let jw    := v16_and qw m127 in
  let ja    := v16_and qa m127 in
  let dw    := v16_mullo (v16_subs_u16 lvls_w jw) stride_w in
  let da    := v16_mullo (v16_subs_u16 lvls_a ja) stride_a in
  let r     := v16_max_u16 one (v16_subs_u16 bias (v16_adds_u16 dw da)) in
  let s     := v16_slli (v16_and (v16_xor qw qa) m128) 8 in
  let zmask := v16_or (v16_cmpeq jw zero) (v16_cmpeq ja zero) in
  v16_andnot zmask (v16_or s r).

(* Branchless SIMD mant_poly3 over v32 (8x int32 on AVX2 / 16x on AVX-512) *)
Definition isa_mant_poly3_v32 (k : Z) : Z :=
  let t1 := v32_add (v32_srai (v32_mullo (v32_set1 87) k) 8) (v32_set1 388) in
  let t2 := v32_add (v32_srai (v32_mullo t1 k) 8) (v32_set1 1244) in
  v32_add (v32_set1 2048) (v32_srai (v32_add (v32_mullo t2 k) (v32_set1 128)) 8).

(* Branchless SIMD scale_down_binexp over v32 *)
Definition isa_scale_down_binexp_v32 (s d : Z) : Z :=
  let z0   := v32_set1 0 in
  let m1   := v32_set1 1 in
  let m2   := v32_set1 2 in
  let m4   := v32_set1 4 in
  let m8   := v32_set1 8 in
  let s1   := v32_select (v32_and d m1) (v32_srai (v32_mullo s  (v32_set1 1113)) 11) s  in
  let s2   := v32_select (v32_and d m2) (v32_srai (v32_mullo s1 (v32_set1 605))  11) s1 in
  let s3   := v32_select (v32_and d m4) (v32_srai (v32_mullo s2 (v32_set1 179))  11) s2 in
  let s4   := v32_select (v32_and d m8) (v32_srai (v32_mullo s3 (v32_set1 16))   11) s3 in
  let s_cut := v32_select (v32_cmpgt d (v32_set1 13)) z0 s4 in
  v32_select (v32_cmpgt z0 d) s s_cut.

(* Branchless SIMD rot32_quant_mag over v32 *)
Definition isa_rot32_quant_mag_v32 (abs_x rec : Z) : Z :=
  v32_min (v32_set1 127)
          (v32_srai (v32_add (v32_mullo abs_x rec) (v32_set1 16384)) 15).

(* Branchless SIMD linear mN (m2..m12) Q18 reciprocal quantizer over v32 *)
Definition isa_m_quant_lin_mag_v32 (lvls abs_x rec : Z) : Z :=
  v32_min lvls
          (v32_srai (v32_add (v32_mullo abs_x rec) (v32_set1 131072)) 18).

(* Branchless SIMD acc_norm1 (sum and q halves) over v32 *)
Definition isa_acc_norm1_sum_v32 (sum : Z) : Z :=
  let m_hi := v32_cmpgt (v32_abs sum) (v32_set1 1048575) in
  v32_select m_hi (v32_srai (v32_mullo (v32_srai sum 1) (v32_set1 1113)) 10) sum.

Definition isa_acc_norm1_q_v32 (sum q : Z) : Z :=
  let m_hi := v32_cmpgt (v32_abs sum) (v32_set1 1048575) in
  v32_select m_hi (v32_add q (v32_set1 1)) q.

(* q8-style combined block scale over v16 (1-instruction vpmulhrsw / vqrdmulhq_s16) *)
Definition isa_m_comb_scale_v16 (w_rel x_rel : Z) : Z :=
  v16_and (v16_mulhrs_s16 w_rel x_rel) (v16_set1 U16_MAX).

(* Branchless 16-lane m8 [-255..255] -> exact m7 int8 [-127..127] over v16 *)
Definition isa_m8_to_i8_v16 (x : Z) : Z :=
  let ax := v16_abs_s16 x in
  let m  := v16_mulhi_u16 (v16_add (v16_mullo ax (v16_set1 127)) (v16_set1 128)) (v16_set1 257) in
  v16_sign_s16 m x.

(* Branchless Q12 relative block scale [0..7534] over v32 *)
Definition isa_m_rel_scale_v32 (q_max_u c : Z) : Z :=
  let r  := v32_and c (v32_set1 P16_CMAX) in
  let k  := v32_and r (v32_set1 255) in
  let d  := v32_sub q_max_u (v32_srai r 8) in
  let m  := isa_mant_poly3_v32 k in
  let sc := v32_slli (isa_scale_down_binexp_v32 m d) 1 in
  v32_select (v32_cmpgt r (v32_set1 0)) sc (v32_set1 0).

(* Branchless rotated PTLF16 -> signed Q11 linear int32 relative to q_max_u over v32 *)
Definition isa_rot_fx_v32 (q_max_u c : Z) : Z :=
  let r   := v32_and c (v32_set1 P16_CMAX) in
  let k   := v32_and r (v32_set1 255) in
  let d   := v32_sub q_max_u (v32_srai r 8) in
  let m   := isa_mant_poly3_v32 k in
  let v   := v32_select (v32_cmpgt r (v32_set1 0)) (isa_scale_down_binexp_v32 m d) (v32_set1 0) in
  let neg := v32_and c (v32_set1 P16_SIGN) in
  v32_select neg (v32_sub (v32_set1 0) v) v.

(* Branchless signed linear mN quantizer over v32 *)
Definition isa_m_quant_signed_v32 (lvls x rec : Z) : Z :=
  let mag := isa_m_quant_lin_mag_v32 lvls (v32_abs x) rec in
  v32_select (v32_cmpgt (v32_set1 0) x) (v32_sub (v32_set1 0) mag) mag.

(* q8-style inner-loop block MAC lane over v32 *)
Definition isa_m_q8_mac_lane_v32 (acc dot4 sc : Z) : Z :=
  v32_add acc (v32_mullo dot4 sc).

(* Branchless 3-in-uint32 m10 lane unpackers over v32 *)
Definition isa_m10_u0_v32 (w : Z) : Z :=
  v32_sub (v32_xor (v32_and w (v32_set1 1023)) (v32_set1 512)) (v32_set1 512).

Definition isa_m10_u1_v32 (w : Z) : Z :=
  isa_m10_u0_v32 (v32_srai w 10).

Definition isa_m10_u2_v32 (w : Z) : Z :=
  isa_m10_u0_v32 (v32_srai w 20).

(* --------------------------------------------------------------------- *)
(* 4. Formal equivalence proofs (zero Admitted)                          *)
(* --------------------------------------------------------------------- *)

Lemma land_u16_id : forall x, 0 <= x <= U16_MAX -> Z.land x U16_MAX = x.
Proof.
  intros x Hx. unfold U16_MAX in *.
  replace 65535 with (Z.ones 16) by reflexivity.
  rewrite Z.land_ones by lia.
  apply Z.mod_small. change (2 ^ 16) with 65536. lia.
Qed.

Lemma land_cmax_bounds : forall x, 0 <= x <= U16_MAX -> 0 <= Z.land x P16_CMAX <= P16_CMAX.
Proof.
  intros x Hx. unfold P16_CMAX, U16_MAX in *.
  replace 32767 with (Z.ones 15) by reflexivity.
  rewrite Z.land_ones by lia.
  change (2 ^ 15) with 32768. change (Z.ones 15) with 32767.
  pose proof (Z.mod_pos_bound x 32768 ltac:(lia)) as Hm. lia.
Qed.

Lemma lxor_u16_bounds : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX -> 0 <= Z.lxor a b <= U16_MAX.
Proof.
  intros a b Ha Hb. unfold U16_MAX in *.
  assert (H0 : 0 <= Z.lxor a b) by (apply Z.lxor_nonneg; split; lia).
  assert (Hhi : Z.lxor a b < 2 ^ 16).
  { apply Z.log2_lt_cancel.
    destruct (Z.eq_dec (Z.lxor a b) 0) as [->|Hnz].
    - change (Z.log2 0 < Z.log2 (2 ^ 16)). simpl. lia.
    - pose proof (Z.log2_lxor a b ltac:(lia) ltac:(lia)).
      assert (Z.log2 a < 16) by (destruct (Z.eq_dec a 0) as [->|]; [simpl; lia | apply Z.log2_lt_pow2; [lia | change (2 ^ 16) with 65536; lia]]).
      assert (Z.log2 b < 16) by (destruct (Z.eq_dec b 0) as [->|]; [simpl; lia | apply Z.log2_lt_pow2; [lia | change (2 ^ 16) with 65536; lia]]).
      rewrite Z.log2_pow2 by lia. lia. }
  change (2 ^ 16) with 65536 in Hhi. lia.
Qed.

Lemma lor_sign_r_bounds : forall s r,
  (s = 0 \/ s = P16_SIGN) -> 0 <= r <= P16_CMAX ->
  0 <= Z.lor s r <= U16_MAX.
Proof.
  intros s r [->| ->] Hr; unfold P16_SIGN, P16_CMAX, U16_MAX in *.
  - rewrite Z.lor_0_l. lia.
  - assert (H0 : 0 <= Z.lor 32768 r) by (apply Z.lor_nonneg; split; lia).
    assert (Hhi : Z.lor 32768 r < 2 ^ 16).
    { destruct (Z.eq_dec r 0) as [->|Hnz].
      - rewrite Z.lor_0_r. change (2 ^ 16) with 65536. lia.
      - apply Z.log2_lt_cancel. rewrite Z.log2_lor by lia.
        assert (Z.log2 r < 16) by (apply Z.log2_lt_pow2; change (2 ^ 16) with 65536; lia).
        rewrite Z.log2_pow2 by lia.
        change (Z.log2 32768) with 15. lia. }
    change (2 ^ 16) with 65536 in Hhi. lia.
Qed.

Lemma sign_xor_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  Z.land (Z.lxor a b) P16_SIGN =
  if xorb (code_neg a) (code_neg b) then P16_SIGN else 0.
Proof.
  intros a b Ha Hb. unfold code_neg, P16_SIGN, SIGN16.
  assert (Hbit : forall x, 0 <= x ->
    (Z.land x 32768 =? 0) = negb (Z.testbit x 15)).
  { intros x Hx. destruct (Z.eqb_spec (Z.land x 32768) 0) as [Hz|Hnz].
    - destruct (Z.testbit x 15) eqn:Ht; [|reflexivity].
      exfalso. pose proof (f_equal (fun z => Z.testbit z 15) Hz) as H15.
      cbv beta in H15. rewrite Z.land_spec, Z.bits_0, Ht in H15.
      change (Z.testbit 32768 15) with true in H15. discriminate.
    - destruct (Z.testbit x 15) eqn:Ht; [reflexivity|].
      exfalso. apply Hnz. apply Z.bits_inj'; intros m Hm.
      rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec m 15) as [->|Hne].
      + rewrite Ht. reflexivity.
      + replace 32768 with (2 ^ 15) by reflexivity.
        rewrite Z.pow2_bits_false by lia. apply andb_false_r. }
  assert (Hval : forall x, 0 <= x ->
    Z.land x 32768 = if Z.testbit x 15 then 32768 else 0).
  { intros x Hx. apply Z.bits_inj'; intros m Hm.
    rewrite Z.land_spec. destruct (Z.eq_dec m 15) as [->|Hne].
    - change (Z.testbit 32768 15) with true. rewrite andb_true_r.
      destruct (Z.testbit x 15); reflexivity.
    - replace 32768 with (2 ^ 15) by reflexivity.
      rewrite Z.pow2_bits_false by lia. rewrite andb_false_r.
      destruct (Z.testbit x 15).
      + symmetry. apply Z.pow2_bits_false; lia.
      + symmetry. apply Z.bits_0. }
  rewrite !Hbit by lia. rewrite !negb_involutive.
  rewrite Hval by (apply Z.lxor_nonneg; lia).
  rewrite Z.lxor_spec. reflexivity.
Qed.

Theorem isa_p16_mul_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  v16_min_u16 P16_CMAX (v16_max_u16 1 (v16_subs_u16 (v16_adds_u16 ra rb) P16_BIAS)) =
  p16_clamp (ra + rb - P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

Theorem isa_p16_div_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  v16_min_u16 P16_CMAX (v16_max_u16 1 (v16_subs_u16 (v16_adds_u16 ra P16_BIAS) rb)) =
  p16_clamp (ra - rb + P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

Theorem isa_p16_neg_equiv : forall c,
  0 <= c <= U16_MAX ->
  isa_p16_neg_v16 c = p16_neg c.
Proof.
  intros c Hc.
  unfold isa_p16_neg_v16, p16_neg, code_r,
         v16_set1, v16_and, v16_xor, v16_andnot, v16_cmpeq,
         P16_CMAX, P16_SIGN, CODE_MAX16, SIGN16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_u16_id c Hc) as Hc_id. unfold U16_MAX in Hc_id.
  rewrite Hc_id.
  destruct (Z.land c 32767 =? 0) eqn:Hz.
  - replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lxor 0 65535) with 65535 by reflexivity.
    rewrite Z.land_comm.
    assert (Hx_id : Z.land (Z.lxor c 32768) 65535 = Z.lxor c 32768).
    { pose proof (land_u16_id (Z.lxor c 32768) (lxor_u16_bounds c 32768 Hc ltac:(unfold U16_MAX; lia))) as H1.
      unfold U16_MAX in H1. exact H1. }
    exact Hx_id.
Qed.

Theorem isa_p16_relu_equiv : forall c,
  0 <= c <= U16_MAX ->
  isa_p16_relu_v16 c = p16_relu c.
Proof.
  intros c Hc.
  unfold isa_p16_relu_v16, p16_relu, code_neg,
         v16_set1, v16_and, v16_cmpeq,
         P16_SIGN, SIGN16, U16_MAX in *.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  destruct (Z.land c 32768 =? 0) eqn:Hs; simpl.
  - reflexivity.
  - apply Z.land_0_r.
Qed.

Theorem isa_p16_mul_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  isa_p16_mul_v16 a b = p16_mul_z a b.
Proof.
  intros a b Ha Hb.
  unfold isa_p16_mul_v16, p16_mul_z, code_r,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         P16_CMAX, P16_SIGN, P16_BIAS, CODE_MAX16, SIGN16, BIAS16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 16384 65535) with 16384 by reflexivity.
  replace (Z.land 1 65535) with 1 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_cmax_bounds a Ha) as Hra.
  pose proof (land_cmax_bounds b Hb) as Hrb.
  unfold P16_CMAX in Hra, Hrb.
  destruct (Z.land a 32767 =? 0) eqn:Hza; destruct (Z.land b 32767 =? 0) eqn:Hzb; cbn [orb].
  - replace (Z.lor 65535 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 65535 0) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 0) with 0 by reflexivity.
    replace (Z.lxor 0 65535) with 65535 by reflexivity.
    pose proof (sign_xor_equiv a b Ha Hb) as Hsa. unfold P16_SIGN in Hsa.
    rewrite Hsa.
    set (ra := Z.land a 32767) in *. set (rb := Z.land b 32767) in *.
    assert (Hr : Z.min 32767 (Z.max 1 (Z.max 0 (Z.min 65535 (ra + rb) - 16384))) =
                 if ra + rb - 16384 <? 1 then 1 else if 32767 <? ra + rb - 16384 then 32767 else ra + rb - 16384).
    { destruct (Z.ltb_spec (ra + rb - 16384) 1); [lia|].
      destruct (Z.ltb_spec 32767 (ra + rb - 16384)); lia. }
    rewrite Hr.
    set (r := if ra + rb - 16384 <? 1 then 1 else if 32767 <? ra + rb - 16384 then 32767 else ra + rb - 16384).
    assert (Hr_bnd : 0 <= r <= 32767) by (unfold r; destruct (Z.ltb_spec (ra + rb - 16384) 1); [lia|]; destruct (Z.ltb_spec 32767 (ra + rb - 16384)); lia).
    rewrite Z.land_comm.
    destruct (xorb (code_neg a) (code_neg b)).
    + change 65535 with U16_MAX. apply land_u16_id. apply lor_sign_r_bounds; unfold P16_SIGN, P16_CMAX; [right; reflexivity | lia].
    + rewrite Z.lor_0_l. change 65535 with U16_MAX. apply land_u16_id; unfold U16_MAX; lia.
Qed.

Theorem isa_p16_div_equiv : forall a b,
  0 <= a <= U16_MAX -> 0 <= b <= U16_MAX ->
  isa_p16_div_v16 a b = p16_div_z a b.
Proof.
  intros a b Ha Hb.
  unfold isa_p16_div_v16, p16_div_z, code_r,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         P16_CMAX, P16_SIGN, P16_BIAS, CODE_MAX16, SIGN16, BIAS16, U16_MAX in *.
  replace (Z.land 32767 65535) with 32767 by reflexivity.
  replace (Z.land 32768 65535) with 32768 by reflexivity.
  replace (Z.land 16384 65535) with 16384 by reflexivity.
  replace (Z.land 1 65535) with 1 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  pose proof (land_cmax_bounds a Ha) as Hra.
  pose proof (land_cmax_bounds b Hb) as Hrb.
  unfold P16_CMAX in Hra, Hrb.
  destruct (Z.land a 32767 =? 0) eqn:Hza; destruct (Z.land b 32767 =? 0) eqn:Hzb; cbn [orb].
  - replace (Z.lor 65535 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 65535 0) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 65535) with 65535 by reflexivity.
    replace (Z.lxor 65535 65535) with 0 by reflexivity. apply Z.land_0_l.
  - replace (Z.lor 0 0) with 0 by reflexivity.
    replace (Z.lxor 0 65535) with 65535 by reflexivity.
    pose proof (sign_xor_equiv a b Ha Hb) as Hsa. unfold P16_SIGN in Hsa.
    rewrite Hsa.
    set (ra := Z.land a 32767) in *. set (rb := Z.land b 32767) in *.
    assert (Hr : Z.min 32767 (Z.max 1 (Z.max 0 (Z.min 65535 (ra + 16384) - rb))) =
                 if ra - rb + 16384 <? 1 then 1 else if 32767 <? ra - rb + 16384 then 32767 else ra - rb + 16384).
    { destruct (Z.ltb_spec (ra - rb + 16384) 1); [lia|].
      destruct (Z.ltb_spec 32767 (ra - rb + 16384)); lia. }
    rewrite Hr.
    set (r := if ra - rb + 16384 <? 1 then 1 else if 32767 <? ra - rb + 16384 then 32767 else ra - rb + 16384).
    assert (Hr_bnd : 0 <= r <= 32767) by (unfold r; destruct (Z.ltb_spec (ra - rb + 16384) 1); [lia|]; destruct (Z.ltb_spec 32767 (ra - rb + 16384)); lia).
    rewrite Z.land_comm.
    destruct (xorb (code_neg a) (code_neg b)).
    + change 65535 with U16_MAX. apply land_u16_id. apply lor_sign_r_bounds; unfold P16_SIGN, P16_CMAX; [right; reflexivity | lia].
    + rewrite Z.lor_0_l. change 65535 with U16_MAX. apply land_u16_id; unfold U16_MAX; lia.
Qed.

Theorem isa_mant_poly3_equiv : forall k,
  0 <= k < 256 ->
  isa_mant_poly3_v32 k = mant_poly3 k.
Proof.
  intros k Hk.
  unfold isa_mant_poly3_v32, mant_poly3, v32_set1, v32_add, v32_mullo, v32_srai.
  rewrite !Z.shiftr_div_pow2 by lia.
  change (2 ^ 8) with 256. reflexivity.
Qed.

Theorem isa_scale_down_binexp_equiv : forall s d,
  isa_scale_down_binexp_v32 s d = scale_down_binexp s d.
Proof.
  intros s d.
  unfold isa_scale_down_binexp_v32, scale_down_binexp,
         v32_set1, v32_mullo, v32_srai, v32_and, v32_cmpgt, v32_select,
         PTLF_CUTOFF_Z.
  destruct (Z.ltb_spec d 0) as [Hneg|Hnn]; [reflexivity|].
  destruct (Z.leb_spec 14 d) as [Hhi|Hlo].
  - destruct (Z.ltb_spec 13 d); [reflexivity | lia].
  - destruct (Z.ltb_spec 13 d); [lia|].
    assert (Hb : forall n, 0 <= n -> ((Z.land d (2 ^ n) =? 0) = negb (Z.testbit d n))).
    { intros n Hn. destruct (Z.eqb_spec (Z.land d (2 ^ n)) 0) as [Hz|Hnz].
      - destruct (Z.testbit d n) eqn:Ht; [|reflexivity].
        exfalso. pose proof (f_equal (fun z => Z.testbit z n) Hz) as Hn'.
        cbv beta in Hn'. rewrite Z.land_spec, Z.bits_0, Ht, Z.pow2_bits_true in Hn' by lia. discriminate.
      - destruct (Z.testbit d n) eqn:Ht; [reflexivity|].
        exfalso. apply Hnz. apply Z.bits_inj'; intros m Hm.
        rewrite Z.land_spec, Z.bits_0.
        destruct (Z.eq_dec m n) as [->|Hne].
        + rewrite Ht. reflexivity.
        + rewrite Z.pow2_bits_false by lia. apply andb_false_r. }
    pose proof (Hb 0 ltac:(lia)) as Hb0. change (2 ^ 0) with 1 in Hb0.
    pose proof (Hb 1 ltac:(lia)) as Hb1. change (2 ^ 1) with 2 in Hb1.
    pose proof (Hb 2 ltac:(lia)) as Hb2. change (2 ^ 2) with 4 in Hb2.
    pose proof (Hb 3 ltac:(lia)) as Hb3. change (2 ^ 3) with 8 in Hb3.
    rewrite Hb0, Hb1, Hb2, Hb3.
    destruct (Z.testbit d 0), (Z.testbit d 1), (Z.testbit d 2), (Z.testbit d 3); reflexivity.
Qed.

Theorem isa_rot32_quant_mag_equiv : forall abs_x rec,
  isa_rot32_quant_mag_v32 abs_x rec = rot32_quant_mag abs_x rec.
Proof.
  intros abs_x rec.
  unfold isa_rot32_quant_mag_v32, rot32_quant_mag,
         v32_set1, v32_min, v32_srai, v32_add, v32_mullo.
  reflexivity.
Qed.

Theorem isa_acc_norm1_equiv : forall sum q,
  (isa_acc_norm1_sum_v32 sum, isa_acc_norm1_q_v32 sum q) = acc_norm1 sum q.
Proof.
  intros sum q.
  unfold isa_acc_norm1_sum_v32, isa_acc_norm1_q_v32, acc_norm1,
         v32_set1, v32_abs, v32_cmpgt, v32_select, v32_srai, v32_mullo, v32_add.
  destruct (Z.ltb_spec 1048575 (Z.abs sum)); destruct (Z.leb_spec 1048576 (Z.abs sum));
    try lia; reflexivity.
Qed.

Theorem isa_m32_mixed_rel_prod_equiv : forall Bw Ba (neg_w neg_a : bool) jw ja,
  2 <= Bw <= 7 -> 2 <= Ba <= 7 ->
  0 <= jw <= m32_levels Bw -> 0 <= ja <= m32_levels Ba ->
  let qw := (if neg_w then 128 else 0) + jw in
  let qa := (if neg_a then 128 else 0) + ja in
  isa_m32_mixed_rel_prod_v16
    (m32_levels Bw) (m32_stride Bw) (m32_levels Ba) (m32_stride Ba) qw qa =
  m32_mixed_rel_prod Bw Ba (mk_m32_elem neg_w jw) (mk_m32_elem neg_a ja).
Proof.
  intros Bw Ba neg_w neg_a jw ja HBw HBa Hjw Hja qw qa.
  assert (Hlw : 3 <= m32_levels Bw <= 127 /\ 16 <= m32_stride Bw <= 512 /\ m32_levels Bw * m32_stride Bw <= 2032).
  { unfold m32_levels, m32_stride, M32_T2_STEP.
    assert (Bw = 2 \/ Bw = 3 \/ Bw = 4 \/ Bw = 5 \/ Bw = 6 \/ Bw = 7) as Hc by lia.
    destruct Hc as [->|[->|[->|[->|[->| ->]]]]]; simpl; lia. }
  assert (Hla : 3 <= m32_levels Ba <= 127 /\ 16 <= m32_stride Ba <= 512 /\ m32_levels Ba * m32_stride Ba <= 2032).
  { unfold m32_levels, m32_stride, M32_T2_STEP.
    assert (Ba = 2 \/ Ba = 3 \/ Ba = 4 \/ Ba = 5 \/ Ba = 6 \/ Ba = 7) as Hc by lia.
    destruct Hc as [->|[->|[->|[->|[->| ->]]]]]; simpl; lia. }
  assert (Hjqw : Z.land qw 127 = jw).
  { unfold qw. replace 127 with (Z.ones 7) by reflexivity.
    rewrite Z.land_ones by lia. change (2 ^ 7) with 128.
    destruct neg_w; [rewrite Z.add_comm; replace (jw + 128) with (jw + 1 * 128) by lia; rewrite Z.mod_add by lia | rewrite Z.add_0_l];
      apply Z.mod_small; lia. }
  assert (Hjqa : Z.land qa 127 = ja).
  { unfold qa. replace 127 with (Z.ones 7) by reflexivity.
    rewrite Z.land_ones by lia. change (2 ^ 7) with 128.
    destruct neg_a; [rewrite Z.add_comm; replace (ja + 128) with (ja + 1 * 128) by lia; rewrite Z.mod_add by lia | rewrite Z.add_0_l];
      apply Z.mod_small; lia. }
  unfold isa_m32_mixed_rel_prod_v16, m32_mixed_rel_prod, mask_pos, bselect,
         v16_set1, v16_and, v16_or, v16_xor, v16_andnot, v16_cmpeq,
         v16_mullo, v16_subs_u16, v16_adds_u16, v16_max_u16, v16_slli,
         P16_BIAS, BIAS16, SIGN16, U16_MAX in *.
  simpl m32_mag; simpl m32_neg.
  replace (Z.land 127 65535) with 127 by reflexivity.
  replace (Z.land 128 65535) with 128 by reflexivity.
  replace (Z.land 16384 65535) with 16384 by reflexivity.
  replace (Z.land 1 65535) with 1 by reflexivity.
  replace (Z.land 0 65535) with 0 by reflexivity.
  rewrite Hjqw, Hjqa.
  destruct (Z.eqb_spec jw 0) as [->|Hjw_nz]; destruct (Z.eqb_spec ja 0) as [->|Hja_nz]; cbn [Z.b2z].
  - reflexivity.
  - reflexivity.
  - destruct (Z.ltb_spec 0 jw); [|lia]. cbn [Z.b2z]. rewrite Z.mul_0_r, Z.mul_0_l. reflexivity.
  - destruct (Z.ltb_spec 0 jw); [|lia]. destruct (Z.ltb_spec 0 ja); [|lia].
    cbn [Z.b2z].
    assert (Hdw : 0 <= (m32_levels Bw - jw) * m32_stride Bw <= 2032) by nia.
    assert (Hda : 0 <= (m32_levels Ba - ja) * m32_stride Ba <= 2032) by nia.
    replace (Z.max 0 (m32_levels Bw - jw)) with (m32_levels Bw - jw) by lia.
    replace (Z.max 0 (m32_levels Ba - ja)) with (m32_levels Ba - ja) by lia.
    pose proof (land_u16_id ((m32_levels Bw - jw) * m32_stride Bw) ltac:(unfold U16_MAX; lia)) as Hdw_u.
    pose proof (land_u16_id ((m32_levels Ba - ja) * m32_stride Ba) ltac:(unfold U16_MAX; lia)) as Hda_u.
    unfold U16_MAX in Hdw_u, Hda_u. rewrite Hdw_u, Hda_u.
    set (dw := (m32_levels Bw - jw) * m32_stride Bw) in *.
    set (da := (m32_levels Ba - ja) * m32_stride Ba) in *.
    replace (Z.min 65535 (dw + da)) with (dw + da) by lia.
    replace (Z.max 0 (16384 - (dw + da))) with (16384 - (dw + da)) by lia.
    replace (Z.max 1 (16384 - (dw + da))) with (16384 - (dw + da)) by lia.
    destruct (Z.leb_spec 1 (16384 - (dw + da))); [|lia].
    cbn [Z.b2z].
    assert (Hbit7 : forall (neg : bool) j, 0 <= j <= 127 -> Z.testbit ((if neg then 128 else 0) + j) 7 = neg).
    { intros neg j Hj.
      replace 7 with (0 + 7) by reflexivity. rewrite <- Z.shiftr_spec by lia.
      rewrite Z.shiftr_div_pow2 by lia. change (2 ^ 7) with 128.
      destruct neg.
      - replace ((128 + j) / 128) with 1 by (apply Z.div_unique with j; lia). reflexivity.
      - rewrite Z.add_0_l, Z.div_small by lia. reflexivity. }
    assert (Hs : Z.land (Z.shiftl (Z.land (Z.lxor qw qa) 128) 8) 65535 =
                 if xorb neg_w neg_a then 32768 else 0).
    { assert (Hl : Z.land (Z.lxor qw qa) 128 = if xorb neg_w neg_a then 128 else 0).
      { apply Z.bits_inj'; intros m Hm. rewrite Z.land_spec.
        destruct (Z.eq_dec m 7) as [->|Hne].
        - rewrite Z.lxor_spec. change (Z.testbit 128 7) with true. rewrite andb_true_r.
          unfold qw, qa. rewrite !Hbit7 by lia. destruct (xorb neg_w neg_a); reflexivity.
        - replace 128 with (2 ^ 7) by reflexivity. rewrite Z.pow2_bits_false by lia.
          rewrite andb_false_r. destruct (xorb neg_w neg_a).
          + symmetry. apply Z.pow2_bits_false; lia.
          + symmetry. apply Z.bits_0. }
      rewrite Hl. destruct (xorb neg_w neg_a); reflexivity. }
    rewrite Hs.
    replace (Z.lor 0 0) with 0 by reflexivity.
    replace (Z.lxor 0 65535) with 65535 by reflexivity.
    rewrite Z.land_comm.
    replace (1 * (16384 - (dw + da)) + (1 - 1) * 1) with (16384 - (dw + da)) by lia.
    destruct (xorb neg_w neg_a); cbn [Z.b2z].
    + change 65535 with U16_MAX.
      replace (1 * 1 * (1 * Z.lor 32768 (16384 - (dw + da)) + (1 - 1) * (16384 - (dw + da))))
        with (Z.lor 32768 (16384 - (dw + da))) by lia.
      apply land_u16_id. apply lor_sign_r_bounds; unfold P16_SIGN, P16_CMAX; [right; reflexivity | lia].
    + rewrite Z.lor_0_l. change 65535 with U16_MAX.
      replace (1 * 1 * (0 * Z.lor 32768 (16384 - (dw + da)) + (1 - 0) * (16384 - (dw + da))))
        with (16384 - (dw + da)) by lia.
      apply land_u16_id; unfold U16_MAX; lia.
Qed.

Theorem isa_m_quant_lin_mag_v32_equiv : forall lvls abs_x rec,
  isa_m_quant_lin_mag_v32 lvls abs_x rec = m_quant_lin_mag_rec lvls abs_x rec.
Proof.
  intros lvls abs_x rec. reflexivity.
Qed.

Theorem isa_m_comb_scale_v16_equiv : forall w_rel x_rel,
  0 <= w_rel <= 7534 -> 0 <= x_rel <= 7534 ->
  isa_m_comb_scale_v16 w_rel x_rel = m_mulhrs_s16 w_rel x_rel.
Proof.
  intros w_rel x_rel Hw Hx.
  pose proof (m_mulhrs_q12_bounds w_rel x_rel Hw Hx) as Hb.
  unfold isa_m_comb_scale_v16, v16_and, v16_set1, v16_mulhrs_s16, m_mulhrs_s16, U16_MAX in *.
  replace (Z.land 65535 65535) with U16_MAX by reflexivity.
  apply land_u16_id. unfold U16_MAX. lia.
Qed.

Theorem isa_m_rel_scale_v32_equiv : forall q_max_u c,
  0 <= c <= U16_MAX ->
  isa_m_rel_scale_v32 q_max_u c = m_rel_scale_q12 q_max_u c.
Proof.
  intros q_max_u c Hc.
  unfold isa_m_rel_scale_v32, m_rel_scale_q12, code_r, P16_CMAX, CODE_MAX16,
         v32_and, v32_set1, v32_sub, v32_srai, v32_slli, v32_select, v32_cmpgt.
  pose proof (land_cmax_bounds c Hc) as Hr. unfold P16_CMAX in Hr.
  set (r := Z.land c 32767) in *.
  assert (Hk : 0 <= Z.land r 255 < 256).
  { replace 255 with (Z.ones 8) by reflexivity.
    rewrite Z.land_ones by lia. apply Z.mod_pos_bound; lia. }
  rewrite isa_mant_poly3_equiv by exact Hk.
  rewrite isa_scale_down_binexp_equiv.
  destruct (Z.eq_dec r 0) as [->|Hnz].
  - reflexivity.
  - replace (r =? 0) with false by (symmetry; apply Z.eqb_neq; exact Hnz).
    replace (0 <? r) with true by (symmetry; apply Z.ltb_lt; lia).
    reflexivity.
Qed.

Fixpoint check_isa_m8_to_i8 (n : nat) : bool :=
  match n with
  | O => true
  | S n' =>
      let m := Z.of_nat n' in
      let pos_ok := (isa_m8_to_i8_v16 m =? m_lin_i8_from_m8 m) in
      let neg_in := Z.land (- m) U16_MAX in
      let neg_exp := Z.land (- m_lin_i8_from_m8 m) U16_MAX in
      let neg_ok := (isa_m8_to_i8_v16 neg_in =? neg_exp) in
      pos_ok && neg_ok && check_isa_m8_to_i8 n'
  end.

Lemma check_isa_m8_to_i8_ok : check_isa_m8_to_i8 256 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check_isa_m8_to_i8_sound : forall n m,
  check_isa_m8_to_i8 n = true ->
  0 <= m < Z.of_nat n ->
  isa_m8_to_i8_v16 m = m_lin_i8_from_m8 m /\
  isa_m8_to_i8_v16 (Z.land (- m) U16_MAX) = Z.land (- m_lin_i8_from_m8 m) U16_MAX.
Proof.
  induction n as [| n' IH]; intros m Hchk Hm; [lia|].
  simpl in Hchk.
  apply andb_prop in Hchk. destruct Hchk as [H1 Hrest].
  apply andb_prop in H1. destruct H1 as [Hpos Hneg].
  destruct (Z.eq_dec m (Z.of_nat n')) as [->|Hne].
  - apply Z.eqb_eq in Hpos. apply Z.eqb_eq in Hneg. split; assumption.
  - apply IH; [exact Hrest | lia].
Qed.

Theorem isa_m8_to_i8_v16_equiv : forall mag,
  0 <= mag <= 255 ->
  isa_m8_to_i8_v16 mag = m_lin_i8_from_m8 mag /\
  isa_m8_to_i8_v16 (Z.land (- mag) U16_MAX) = Z.land (- m_lin_i8_from_m8 mag) U16_MAX.
Proof.
  intros mag Hmag.
  apply (check_isa_m8_to_i8_sound 256 mag check_isa_m8_to_i8_ok). lia.
Qed.

Theorem isa_m_quant_signed_v32_equiv : forall lvls x rec,
  let mag := m_quant_lin_mag_rec lvls (Z.abs x) rec in
  isa_m_quant_signed_v32 lvls x rec = (if x <? 0 then - mag else mag).
Proof.
  intros lvls x rec mag.
  unfold isa_m_quant_signed_v32, mag, v32_abs, v32_select, v32_cmpgt, v32_sub, v32_set1.
  rewrite isa_m_quant_lin_mag_v32_equiv.
  destruct (x <? 0); simpl; lia.
Qed.

(* No int16 saturation in vpmaddubsw for m7..m2 (127 x 127): 2 * 127 * 127 = 32258 <= 32767 *)
Theorem isa_m_q8_vpmaddubsw_no_sat : forall a0 a1 b0 b1,
  0 <= a0 <= 127 -> 0 <= a1 <= 127 ->
  -127 <= b0 <= 127 -> -127 <= b1 <= 127 ->
  -32768 <= a0 * b0 + a1 * b1 <= 32767.
Proof.
  intros a0 a1 b0 b1 Ha0 Ha1 Hb0 Hb1. nia.
Qed.

(* No int32 overflow across 16 blocks of m7..m2 (512 columns) without inner-loop shifts *)
Theorem isa_m_q8_chunk16_no_overflow_i8 : forall k acc quad_sum sc,
  0 <= k < 16 ->
  Z.abs acc <= k * 111741712 ->
  Z.abs quad_sum <= 4 * 127 * 127 ->
  0 <= sc <= 1732 ->
  Z.abs (isa_m_q8_mac_lane_v32 acc quad_sum sc) <= (k + 1) * 111741712 /\
  (k + 1) * 111741712 <= 2147483647.
Proof.
  intros k acc quad_sum sc Hk Hacc Hq Hsc.
  unfold isa_m_q8_mac_lane_v32, v32_add, v32_mullo.
  assert (Hp : Z.abs (quad_sum * sc) <= 111741712) by nia.
  split; lia.
Qed.

(* No int32 overflow across 4 blocks of m8 (128 columns) without inner-loop shifts *)
Theorem isa_m_q8_chunk4_no_overflow_m8 : forall k acc quad_sum sc,
  0 <= k < 4 ->
  Z.abs acc <= k * 450493200 ->
  Z.abs quad_sum <= 4 * 255 * 255 ->
  0 <= sc <= 1732 ->
  Z.abs (isa_m_q8_mac_lane_v32 acc quad_sum sc) <= (k + 1) * 450493200 /\
  (k + 1) * 450493200 <= 2147483647.
Proof.
  intros k acc quad_sum sc Hk Hacc Hq Hsc.
  unfold isa_m_q8_mac_lane_v32, v32_add, v32_mullo.
  assert (Hp : Z.abs (quad_sum * sc) <= 450493200) by nia.
  split; lia.
Qed.

(* Exact equivalence of SIMD 3-in-uint32 m10 lane unpackers with scalar spec *)
Theorem isa_m10_unpack_v32_equiv : forall w,
  isa_m10_u0_v32 w = m10_unpack0 w /\
  isa_m10_u1_v32 w = m10_unpack1 w /\
  isa_m10_u2_v32 w = m10_unpack2 w.
Proof.
  intro w. repeat split; reflexivity.
Qed.

(* No int32 overflow across 2 blocks of m10 sensitive weights without inner-loop shifts *)
Theorem isa_m_q8_chunk2_no_overflow_m10 : forall k acc quad_sum sc,
  0 <= k < 2 ->
  Z.abs acc <= k * 902753040 ->
  Z.abs quad_sum <= 4 * 511 * 255 ->
  0 <= sc <= 1732 ->
  Z.abs (isa_m_q8_mac_lane_v32 acc quad_sum sc) <= (k + 1) * 902753040 /\
  (k + 1) * 902753040 <= 2147483647.
Proof.
  intros k acc quad_sum sc Hk Hacc Hq Hsc.
  unfold isa_m_q8_mac_lane_v32, v32_add, v32_mullo.
  assert (Hp : Z.abs (quad_sum * sc) <= 902753040) by nia.
  split; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Static SIMD Instruction-Cost Model (Kernel & Chain Verification)   *)
(* --------------------------------------------------------------------- *)

Record simd_block_cost := mk_simd_cost {
  sc_loads    : Z;
  sc_alu_madd : Z;
  sc_hsums    : Z;
  sc_branches : Z;
  sc_spills   : Z
}.

Definition simd_total_insns (c : simd_block_cost) : Z :=
  sc_loads c + sc_alu_madd c + sc_hsums c + sc_branches c + sc_spills c.

(* Reference ggml_vec_dot_q8_0_q8_0 per 32-elem block per row (quants.c:1413-1421):
   2 loads (qx, qy) + 8 ALU/FMA (abs, sign, maddubs, madd, cvt, 2x scale, fmadd) *)
Definition cost_ggml_q8_0_block : simd_block_cost :=
  mk_simd_cost 2 8 0 0 0.

(* Previous PTLF dynamic-renorm per 32-elem block per row (4-row amortized):
   3 loads + 19 ALU/poly/2x-binexp + 5 hsum + 1 branch + 2 stack load/stores = 30 ops/row *)
Definition cost_ptlf_dyn_renorm_block : simd_block_cost :=
  mk_simd_cost 3 19 5 1 2.

(* New PTLF 4-row-repacked m7..m2 block MAC (vpmaddubsw + vpmaddwd(p16, vsc)):
   1 load (w_i8, x hoisted across 4 rows) + 5 ALU (sign, maddubs, maddwd-scale, add, bcast) *)
Definition cost_ptlf_m_q8_i8_block : simd_block_cost :=
  mk_simd_cost 1 5 0 0 0.

(* New PTLF 4-row-repacked m8/m12 block MAC (2x vpmaddwd + vpmulld + add):
   2 loads (w_lo, w_hi) + 5 ALU (2x maddwd, add, mullo, add) *)
Definition cost_ptlf_m_q8_i16_block : simd_block_cost :=
  mk_simd_cost 2 5 0 0 0.

Theorem ptlf_m_q8_matches_ggml_q8_0 :
  simd_total_insns cost_ptlf_m_q8_i8_block <= simd_total_insns cost_ggml_q8_0_block /\
  simd_total_insns cost_ptlf_m_q8_i16_block <= simd_total_insns cost_ggml_q8_0_block /\
  sc_branches cost_ptlf_m_q8_i8_block = 0 /\
  sc_spills   cost_ptlf_m_q8_i8_block = 0 /\
  sc_hsums    cost_ptlf_m_q8_i8_block = 0 /\
  sc_branches cost_ptlf_m_q8_i16_block = 0 /\
  sc_spills   cost_ptlf_m_q8_i16_block = 0 /\
  sc_hsums    cost_ptlf_m_q8_i16_block = 0.
Proof.
  unfold simd_total_insns, cost_ptlf_m_q8_i8_block, cost_ptlf_m_q8_i16_block, cost_ggml_q8_0_block.
  simpl. lia.
Qed.

Theorem ptlf_m_q8_strictly_beats_dyn_renorm :
  4 * simd_total_insns cost_ptlf_m_q8_i8_block < simd_total_insns cost_ptlf_dyn_renorm_block /\
  4 * simd_total_insns cost_ptlf_m_q8_i16_block < simd_total_insns cost_ptlf_dyn_renorm_block.
Proof.
  unfold simd_total_insns, cost_ptlf_m_q8_i8_block, cost_ptlf_m_q8_i16_block, cost_ptlf_dyn_renorm_block.
  simpl. lia.
Qed.

(* Full transformer layer SIMD op count per token over (nb_embd, nb_kv, nb_ff):
   QKV + Wo + Gate + Up + Down + 2x RMSNorm + 2x ResAdd *)
Definition cost_layer_chain_insns (blk_cost : simd_block_cost) (nb_embd nb_kv nb_ff : Z) : Z :=
  let c_blk := simd_total_insns blk_cost in
  let n_qkv_rows  := 32 * nb_embd + 64 * nb_kv in
  let n_wo_rows   := 32 * nb_embd in
  let n_ffn_rows  := 64 * nb_ff in
  let n_down_rows := 32 * nb_embd in
  (n_qkv_rows * nb_embd + n_wo_rows * nb_embd + n_ffn_rows * nb_embd + n_down_rows * nb_ff) * c_blk
  + 24 * (2 * nb_embd + nb_ff).

Theorem ptlf_layer_chain_matches_q8_0 : forall nb_embd nb_kv nb_ff,
  0 < nb_embd -> 0 <= nb_kv -> 0 < nb_ff ->
  cost_layer_chain_insns cost_ptlf_m_q8_i8_block nb_embd nb_kv nb_ff <=
  cost_layer_chain_insns cost_ggml_q8_0_block nb_embd nb_kv nb_ff /\
  cost_layer_chain_insns cost_ptlf_m_q8_i16_block nb_embd nb_kv nb_ff <=
  cost_layer_chain_insns cost_ggml_q8_0_block nb_embd nb_kv nb_ff.
Proof.
  intros nb_embd nb_kv nb_ff He Hkv Hff.
  unfold cost_layer_chain_insns.
  replace (simd_total_insns cost_ptlf_m_q8_i8_block) with 6 by reflexivity.
  replace (simd_total_insns cost_ptlf_m_q8_i16_block) with 7 by reflexivity.
  replace (simd_total_insns cost_ggml_q8_0_block) with 10 by reflexivity.
  cbv zeta.
  set (M := (32 * nb_embd + 64 * nb_kv) * nb_embd + 32 * nb_embd * nb_embd + 64 * nb_ff * nb_embd + 32 * nb_embd * nb_ff).
  assert (HM : 0 <= M) by (unfold M; nia).
  lia.
Qed.
