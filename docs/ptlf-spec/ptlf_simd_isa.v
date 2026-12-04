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
Definition v16_mullo    (a b : Z) : Z := Z.land (a * b) U16_MAX.
Definition v16_slli     (a n : Z) : Z := Z.land (Z.shiftl a n) U16_MAX.
Definition v16_srli     (a n : Z) : Z := Z.shiftr (Z.land a U16_MAX) n.
Definition v16_cmpeq    (a b : Z) : Z := if a =? b then U16_MAX else 0.
Definition v16_cmpgt_s  (a b : Z) : Z := if b <? a then U16_MAX else 0.

(* Legacy aliases kept for backwards compatibility *)
Definition u16_adds := v16_adds_u16.
Definition u16_subs := v16_subs_u16.
Definition u16_min  := v16_min_u16.
Definition u16_max  := v16_max_u16.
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
  u16_min P16_CMAX (u16_max 1 (u16_subs (u16_adds ra rb) P16_BIAS)) =
  p16_clamp (ra + rb - P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold u16_min, u16_max, u16_subs, u16_adds,
         v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
         p16_clamp, U16_MAX, P16_BIAS, P16_CMAX in *.
  lia.
Qed.

Theorem isa_p16_div_order : forall ra rb,
  1 <= ra <= P16_CMAX ->
  1 <= rb <= P16_CMAX ->
  u16_min P16_CMAX (u16_max 1 (u16_subs (u16_adds ra P16_BIAS) rb)) =
  p16_clamp (ra - rb + P16_BIAS).
Proof.
  intros ra rb Hra Hrb.
  unfold u16_min, u16_max, u16_subs, u16_adds,
         v16_min_u16, v16_max_u16, v16_subs_u16, v16_adds_u16,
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
