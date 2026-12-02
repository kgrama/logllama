(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf16.v -- PTLF16, the 16-bit source code.                           *)
(*                                                                       *)
(* A tribonacci exponent with a linear mantissa, no blocks and no scale. *)
(* Splitting the biased code as e = q*RUNGS + k:                         *)
(*                                                                       *)
(*   code 0     exact zero                                               *)
(*   otherwise  sign * T^q * (1 + k*(T-1)/RUNGS)                         *)
(*                                                                       *)
(* Results:                                                              *)
(*   - q is the floor of e / RUNGS for every e, and k = e mod RUNGS;     *)
(*   - the magnitude is positive and monotone in the code;               *)
(*   - a nonzero input never encodes to the zero code;                   *)
(*   - an unclamped round trip lands within half a mantissa step,        *)
(*     (T-1)/(2*RUNGS) relative;                                         *)
(*   - the representable span keeps the rung of any magnitude in         *)
(*     [-64, 63], inside an int8, with no shift needed;                  *)
(*   - integer-only add, sub, mul, and div in Z[T] without dropping out  *)
(*     to float: mantissas, rung shifts, products, and reciprocals stay  *)
(*     exact in Z[T], and re-packing uses Q30 fixed-point T and T^2.     *)
(*                                                                       *)
(* Out of scope: float rounding of the mantissa table and the literal    *)
(* used for ln T when encoding from external floats.                     *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib.

Open Scope Z_scope.

Definition RUNGS16    : Z := 256.
Definition BIAS16     : Z := 16384.
Definition SIGN16     : Z := 32768.     (* 0x8000 *)
Definition CODE_MAX16 : Z := 32767.     (* 0x7fff *)

Definition INT8_MIN : Z := -128.
Definition INT8_MAX : Z := 127.
Definition DMAX     : Z := 255.         (* largest block delta, one byte *)

(* --------------------------------------------------------------------- *)
(* 1. The floor split                                                    *)
(* --------------------------------------------------------------------- *)

(* q is computed as (e + BIAS) / RUNGS - BIAS / RUNGS on unsigned values.
   BIAS is a whole number of rungs, so this is the floor of e / RUNGS at
   every e, negative included. *)
Definition p16_q (e : Z) : Z := (e + BIAS16) / RUNGS16 - BIAS16 / RUNGS16.
Definition p16_k (e : Z) : Z := e - p16_q e * RUNGS16.

Theorem p16_q_is_floor : forall e, p16_q e = e / RUNGS16.
Proof.
  intro e. unfold p16_q, BIAS16, RUNGS16.
  replace 16384 with (64 * 256) by reflexivity.
  rewrite Z.div_add by lia.
  replace (64 * 256 / 256) with 64 by reflexivity.
  lia.
Qed.

Theorem p16_k_is_mod : forall e, p16_k e = e mod RUNGS16.
Proof.
  intro e. unfold p16_k. rewrite p16_q_is_floor.
  rewrite (Z.mod_eq e RUNGS16) by (unfold RUNGS16; lia). ring.
Qed.

Theorem p16_k_range : forall e, 0 <= p16_k e < RUNGS16.
Proof.
  intro e. rewrite p16_k_is_mod.
  apply Z.mod_pos_bound. unfold RUNGS16; lia.
Qed.

Theorem p16_split : forall e, e = p16_q e * RUNGS16 + p16_k e.
Proof. intro e. unfold p16_k. ring. Qed.

Open Scope R_scope.

(* --------------------------------------------------------------------- *)
(* 2. The decode                                                         *)
(* --------------------------------------------------------------------- *)

(* The mantissa 1 + k*(T-1)/RUNGS is an even subdivision of [1, T). *)
Definition step16 : R := (TR - 1) / IZR RUNGS16.
Definition frac16 (k : Z) : R := 1 + IZR k * step16.

Lemma RUNGS16_pos_R : 0 < IZR RUNGS16.
Proof. unfold RUNGS16. apply IZR_lt. lia. Qed.

Lemma step16_pos : 0 < step16.
Proof.
  unfold step16. apply Rdiv_lt_0_compat; [pose proof TR_gt_1; lra|].
  exact RUNGS16_pos_R.
Qed.

Lemma frac16_ge_1 : forall k, (0 <= k)%Z -> 1 <= frac16 k.
Proof.
  intros k Hk. unfold frac16. pose proof step16_pos.
  apply IZR_le in Hk. simpl in Hk. nra.
Qed.

Lemma frac16_gt_1 : forall k, (0 < k)%Z -> 1 < frac16 k.
Proof.
  intros k Hk. unfold frac16. pose proof step16_pos.
  apply IZR_lt in Hk. simpl in Hk. nra.
Qed.

(* k <= RUNGS-1 keeps the mantissa under T. *)
Lemma frac16_lt_T : forall k, (k < RUNGS16)%Z -> frac16 k < TR.
Proof.
  intros k Hk. unfold frac16, step16.
  assert (Hk1 : (k <= RUNGS16 - 1)%Z) by lia.
  assert (Hk' : IZR k <= IZR RUNGS16 - 1).
  { apply IZR_le in Hk1. rewrite minus_IZR in Hk1. lra. }
  pose proof RUNGS16_pos_R as Hr. pose proof TR_gt_1 as HT.
  assert (Hle : IZR k * ((TR - 1) / IZR RUNGS16)
                <= (IZR RUNGS16 - 1) * ((TR - 1) / IZR RUNGS16)).
  { apply Rmult_le_compat_r; [apply Rlt_le, Rdiv_lt_0_compat; lra | exact Hk']. }
  assert (Hpos : 0 < (TR - 1) / IZR RUNGS16)
    by (apply Rdiv_lt_0_compat; lra).
  assert (Hid : (IZR RUNGS16 - 1) * ((TR - 1) / IZR RUNGS16)
                = (TR - 1) - (TR - 1) / IZR RUNGS16) by (field; lra).
  lra.
Qed.

Lemma pw_succ : forall q, pw (q + 1) = pw q * TR.
Proof. intro q. rewrite pw_add, pw_1. reflexivity. Qed.

(* One power-table read times one mantissa read. *)
Definition p16_mag (e : Z) : R := pw (p16_q e) * frac16 (p16_k e).

Theorem p16_mag_pos : forall e, 0 < p16_mag e.
Proof.
  intro e. unfold p16_mag.
  pose proof (pw_pos (p16_q e)).
  pose proof (p16_k_range e) as Hk.
  pose proof (frac16_ge_1 (p16_k e) (proj1 Hk)).
  nra.
Qed.

(* Inside a rung the mantissa carries the order; across a rung boundary
   the exponent does, since the top mantissa stays under T (frac16_lt_T). *)
Theorem p16_mag_mono : forall d e, (d <= e)%Z -> p16_mag d <= p16_mag e.
Proof.
  intros d e H. unfold p16_mag.
  pose proof (p16_k_range d) as Hkd. pose proof (p16_k_range e) as Hke.
  pose proof (pw_pos (p16_q d)) as Hpd. pose proof (pw_pos (p16_q e)) as Hpe.
  pose proof (frac16_ge_1 (p16_k d) (proj1 Hkd)) as Hfd.
  pose proof (frac16_ge_1 (p16_k e) (proj1 Hke)) as Hfe.
  assert (Hq : (p16_q d <= p16_q e)%Z).
  { rewrite !p16_q_is_floor. apply Z.div_le_mono; [unfold RUNGS16; lia | exact H]. }
  destruct (Z.eq_dec (p16_q d) (p16_q e)) as [Heq|Hne].
  - (* same rung: the mantissa indices are ordered with the codes *)
    assert (Hk : (p16_k d <= p16_k e)%Z).
    { pose proof (p16_split d). pose proof (p16_split e). rewrite Heq in *. lia. }
    rewrite Heq. apply Rmult_le_compat_l; [lra|].
    unfold frac16. apply IZR_le in Hk. pose proof step16_pos. nra.
  - (* higher rung: frac16 (p16_k d) < TR closes the gap *)
    assert (Hlt : (p16_q d + 1 <= p16_q e)%Z) by lia.
    apply Rle_trans with (pw (p16_q d + 1)).
    + rewrite pw_succ. apply Rmult_le_compat_l; [lra|].
      apply Rlt_le, frac16_lt_T. apply (proj2 Hkd).
    + apply Rle_trans with (pw (p16_q e)); [apply pw_mono; exact Hlt|].
      nra.
Qed.

Open Scope Z_scope.

Definition code_r   (c : Z) : Z    := Z.land c CODE_MAX16.
Definition code_neg (c : Z) : bool := negb (Z.land c SIGN16 =? 0).

Definition decode (c : Z) : R :=
  if code_r c =? 0 then 0%R
  else let v := p16_mag (code_r c - BIAS16) in
       if code_neg c then (- v)%R else v.

(* Code 0 is the exact zero; so is 0x8000, the sign bit alone. *)
Theorem decode_zero : decode 0 = 0%R.
Proof. reflexivity. Qed.

Theorem decode_signed_zero : decode SIGN16 = 0%R.
Proof. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 3. The encode                                                         *)
(* --------------------------------------------------------------------- *)

Section Encode.

(* Round to nearest; only the half-ulp bound is used. *)
Variable  Zrnd      : R -> Z.
Hypothesis Zrnd_spec : forall x, (Rabs (IZR (Zrnd x) - x) <= 1/2)%R.

(* The whole power of T is taken first, leaving a ratio in [1, T); the
   mantissa index is the rounded number of steps into that interval. *)
Definition mant_index (t : R) : Z := Zrnd ((t - 1) / step16).

(* The round-trip error is at most half a mantissa step, scaled by the
   rung the value sits in. *)
Theorem roundtrip_half_step : forall (x : R) (q : Z),
  (0 < x)%R ->
  (1 <= x / pw q < TR)%R ->
  (Rabs (pw q * frac16 (mant_index (x / pw q)) - x) <= pw q * step16 / 2)%R.
Proof.
  intros x q Hx Ht.
  pose proof (pw_pos q) as Hp.
  pose proof step16_pos as Hs.
  set (t := (x / pw q)%R).
  set (y := ((t - 1) / step16)%R).
  (* x = pw q * (1 + y * step16) *)
  assert (Ht' : (t = 1 + y * step16)%R).
  { unfold y. field. lra. }
  assert (Hxe : (x = pw q * (1 + y * step16))%R).
  { rewrite <- Ht'. unfold t. field. lra. }
  unfold frac16, mant_index.
  fold y.
  replace (pw q * (1 + IZR (Zrnd y) * step16) - x)%R
     with (pw q * step16 * (IZR (Zrnd y) - y))%R
     by (rewrite Hxe; ring).
  rewrite Rabs_mult.
  rewrite (Rabs_right (pw q * step16)) by (apply Rle_ge; nra).
  assert (Hb : (Rabs (IZR (Zrnd y) - y) <= 1/2)%R) by apply Zrnd_spec.
  assert (Hnn : (0 <= pw q * step16)%R) by nra.
  apply Rle_trans with (pw q * step16 * (1/2))%R.
  - apply Rmult_le_compat_l; assumption.
  - lra.
Qed.

(* Relative form: the value is at least pw q, so the rung divides out. *)
Theorem roundtrip_half_step_rel : forall (x : R) (q : Z),
  (0 < x)%R ->
  (1 <= x / pw q < TR)%R ->
  (Rabs (pw q * frac16 (mant_index (x / pw q)) - x) <= x * step16 / 2)%R.
Proof.
  intros x q Hx Ht.
  pose proof (pw_pos q) as Hp. pose proof step16_pos as Hs.
  apply Rle_trans with (pw q * step16 / 2)%R;
    [apply roundtrip_half_step; assumption|].
  assert (Hge : (pw q <= x)%R).
  { destruct Ht as [H1 _].
    apply Rmult_le_reg_r with (/ pw q)%R; [apply Rinv_0_lt_compat; lra|].
    rewrite Rinv_r by lra. unfold Rdiv in H1. lra. }
  nra.
Qed.

Definition encode_r (x : R) (q : Z) : Z :=
  let r := q * RUNGS16 + mant_index (x / pw q) + BIAS16 in
  if r <? 1 then 1 else if CODE_MAX16 <? r then CODE_MAX16 else r.

(* The clamp keeps the code off the zero sentinel, so a nonzero input
   never encodes to zero; the sign bit is set separately. *)
Theorem encode_r_range : forall x q, 1 <= encode_r x q <= CODE_MAX16.
Proof.
  intros x q. unfold encode_r, CODE_MAX16.
  destruct (Z.ltb_spec (q * RUNGS16 + mant_index (x / pw q) + BIAS16) 1); [lia|].
  destruct (Z.ltb_spec 32767 (q * RUNGS16 + mant_index (x / pw q) + BIAS16)); lia.
Qed.

Theorem encode_r_never_zero : forall x q, encode_r x q <> 0.
Proof. intros x q. pose proof (encode_r_range x q). lia. Qed.

End Encode.

(* --------------------------------------------------------------------- *)
(* 4. Span                                                               *)
(* --------------------------------------------------------------------- *)

(* r in [1, 0x7fff] puts e in [-16383, 16383], so e / RUNGS stays strictly
   inside +-64: the representable magnitudes span T^+-64. *)
Theorem span_exponent_range : forall r,
  1 <= r <= CODE_MAX16 ->
  -16383 <= r - BIAS16 <= 16383.
Proof. unfold CODE_MAX16, BIAS16. lia. Qed.

Theorem span_bound : forall r,
  1 <= r <= CODE_MAX16 ->
  (p16_mag (-16383) <= p16_mag (r - BIAS16) <= p16_mag 16383)%R.
Proof.
  intros r Hr. pose proof (span_exponent_range r Hr).
  split; apply p16_mag_mono; lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. The span's rungs fit an int8 row anchor                            *)
(* --------------------------------------------------------------------- *)

(* A block max clamped to the source span has its rung in [-64, 63], so
   an int8 field holds the anchor. *)

(* -16383 splits as q = -64, k = 1: one mantissa step above the rung. *)
Lemma p16_lo_above_pw64 : (pw (-64) < p16_mag (-16383))%R.
Proof.
  unfold p16_mag.
  replace (p16_q (-16383)) with (-64)%Z by reflexivity.
  replace (p16_k (-16383)) with 1%Z by reflexivity.
  pose proof (pw_pos (-64)) as Hp. pose proof step16_pos as Hs.
  pose proof (frac16_gt_1 1 ltac:(lia)) as Hf. nra.
Qed.

(* 16383 splits as q = 63, k = 255: the top mantissa of the rung, which
   frac16_lt_T keeps under the next whole power. *)
Lemma p16_hi_below_pw64 : (p16_mag 16383 < pw 64)%R.
Proof.
  unfold p16_mag.
  replace (p16_q 16383) with 63%Z by reflexivity.
  replace (p16_k 16383) with 255%Z by reflexivity.
  replace 64%Z with (63 + 1)%Z by reflexivity.
  rewrite pw_succ.
  pose proof (pw_pos 63) as Hp.
  assert (H : (frac16 255 < TR)%R) by (apply frac16_lt_T; unfold RUNGS16; lia).
  nra.
Qed.

(* A magnitude inside the source span has its rung inside the int8 field. *)
Theorem src_span_rung_fits_int8 : forall (a : R) (k : Z),
  (p16_mag (-16383) <= a <= p16_mag 16383)%R ->
  (pw k <= a < pw (k + 1))%R ->
  INT8_MIN <= k <= INT8_MAX.
Proof.
  intros a k [Hlo Hhi] [Hk1 Hk2].
  pose proof p16_lo_above_pw64 as Hl.
  pose proof p16_hi_below_pw64 as Hh.
  unfold INT8_MIN, INT8_MAX.
  split.
  - destruct (Z_le_gt_dec (-128) k) as [H|H]; [exact H|].
    exfalso. assert (Hle : (k + 1 <= -64)%Z) by lia.
    pose proof (pw_mono _ _ Hle). lra.
  - destruct (Z_le_gt_dec k 127) as [H|H]; [exact H|].
    exfalso. assert (Hle : (64 <= k)%Z) by lia.
    pose proof (pw_mono _ _ Hle). lra.
Qed.

(* The sharper range the encoder reaches. *)
Theorem src_span_rung_range : forall (a : R) (k : Z),
  (p16_mag (-16383) <= a <= p16_mag 16383)%R ->
  (pw k <= a < pw (k + 1))%R ->
  -64 <= k <= 63.
Proof.
  intros a k [Hlo Hhi] [Hk1 Hk2].
  pose proof p16_lo_above_pw64 as Hl.
  pose proof p16_hi_below_pw64 as Hh.
  split.
  - destruct (Z_le_gt_dec (-64) k) as [H|H]; [exact H|].
    exfalso. assert (Hle : (k + 1 <= -64)%Z) by lia.
    pose proof (pw_mono _ _ Hle). lra.
  - destruct (Z_le_gt_dec k 63) as [H|H]; [exact H|].
    exfalso. assert (Hle : (64 <= k)%Z) by lia.
    pose proof (pw_mono _ _ Hle). lra.
Qed.

(* With every block rung in [-64, 63] the row span is at most 127, which
   a one-byte delta (DMAX = 255) covers without a shift. *)
Theorem src_span_needs_no_shift : forall span,
  0 <= span <= 127 -> span <= DMAX.
Proof. intros span [H0 H1]. unfold DMAX. lia. Qed.


(* --------------------------------------------------------------------- *)
(* 6. Z[T] ring arithmetic and integer-only PTLF16 ops                   *)
(* --------------------------------------------------------------------- *)

Definition zt_zero : Z * Z * Z := (0, 0, 0).

Definition zt_add (u v : Z * Z * Z) : Z * Z * Z :=
  let '(a1, b1, c1) := u in
  let '(a2, b2, c2) := v in
  (a1 + a2, b1 + b2, c1 + c2).

Definition zt_sub (u v : Z * Z * Z) : Z * Z * Z :=
  let '(a1, b1, c1) := u in
  let '(a2, b2, c2) := v in
  (a1 - a2, b1 - b2, c1 - c2).

Definition zt_scale (s : Z) (u : Z * Z * Z) : Z * Z * Z :=
  let '(a, b, c) := u in (s * a, s * b, s * c).

(* u * v = a*(T^2*v) + b*(T*v) + c*v, built with zt_up. *)
Definition zt_mul (u v : Z * Z * Z) : Z * Z * Z :=
  let '(a, b, c) := u in
  zt_add (zt_add (zt_up (zt_up (zt_scale a v))) (zt_up (zt_scale b v)))
         (zt_scale c v).

Definition zt_abs_sum (u : Z * Z * Z) : Z :=
  let '(a, b, c) := u in Z.abs a + Z.abs b + Z.abs c.

(* Scaled mantissa in Z[T]: RUNGS16 * frac16 k = k*T + (RUNGS16 - k). *)
Definition p16_mant_zt (k : Z) : Z * Z * Z := (0, k, RUNGS16 - k).

(* Exact algebraic inverse numerator and positive norm of p16_mant_zt k:
   (k*T + c) * (k^2*T^2 - 256*k*T + (256*c - k^2)) = k^3 - k^2*c + 256*c^2. *)
Definition p16_mant_adj (k : Z) : Z * Z * Z :=
  let c := RUNGS16 - k in
  (k * k, - RUNGS16 * k, RUNGS16 * c - k * k).

Definition p16_mant_norm (k : Z) : Z :=
  let c := RUNGS16 - k in
  k * k * k - k * k * c + RUNGS16 * c * c.

Theorem p16_mant_adj_spec : forall k,
  zt_mul (p16_mant_zt k) (p16_mant_adj k) = (0, 0, p16_mant_norm k).
Proof.
  intro k. unfold p16_mant_zt, p16_mant_adj, p16_mant_norm, zt_mul,
    zt_add, zt_up, zt_scale, RUNGS16.
  f_equal; [f_equal |]; ring.
Qed.

Theorem p16_mant_norm_pos : forall k, 0 <= k < RUNGS16 -> 0 < p16_mant_norm k.
Proof.
  intros k Hk. unfold p16_mant_norm, RUNGS16 in *.
  set (c := 256 - k).
  assert (Hc : 1 <= c <= 256) by (unfold c; lia).
  destruct (Z_le_gt_dec k c) as [Hle|Hgt].
  - assert (k * k <= c * c) by nia.
    assert (c * c <= 256 * c) by nia.
    nia.
  - assert (0 < k * k * (k - c)) by nia.
    assert (0 < 256 * c * c) by nia.
    nia.
Qed.

(* (T - 1) * (T^2 - 1) = 2, so 1 / (T - 1) = (T^2 - 1) / 2 in Z[T]. *)
Definition zt_inv_t_minus_1_x2 : Z * Z * Z := (1, 0, -1).

(* Q30 fixed-point constants for T and T^2, integer-only evaluation. *)
Definition FP_ONE : Z := 1073741824.    (* 2^30 *)
Definition TR_FP  : Z := 1974919115.    (* round(T * 2^30) *)
Definition TR2_FP : Z := 3632442572.    (* round(T^2 * 2^30) *)

Definition zt_fp (u : Z * Z * Z) : Z :=
  let '(a, b, c) := u in a * TR2_FP + b * TR_FP + c * FP_ONE.

(* Round-to-nearest integer quotient num / den for den > 0. *)
Definition div_rnd (num den : Z) : Z := (2 * num + den) / (2 * den).

Lemma div_rnd_spec : forall num den, 0 < den ->
  (Rabs (IZR (div_rnd num den) - IZR num / IZR den) <= 1 / 2)%R.
Proof.
  intros num den Hd. unfold div_rnd.
  pose proof (Z.div_mod (2 * num + den) (2 * den) ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound (2 * num + den) (2 * den) ltac:(lia)) as Hm.
  set (q := (2 * num + den) / (2 * den)) in *.
  set (r := (2 * num + den) mod (2 * den)) in *.
  assert (HdR : (0 < IZR den)%R) by (apply IZR_lt; lia).
  assert (Heq : (2 * IZR num + IZR den = 2 * IZR den * IZR q + IZR r)%R).
  { apply (f_equal IZR) in Hdm.
    rewrite !plus_IZR, !mult_IZR in Hdm. simpl in Hdm. lra. }
  assert (Hr0 : (0 <= IZR r)%R) by (apply IZR_le; lia).
  assert (Hr1 : (IZR r < 2 * IZR den)%R).
  { replace (2 * IZR den)%R with (IZR (2 * den)) by (rewrite mult_IZR; simpl; ring).
    apply IZR_lt; lia. }
  apply Rabs_le. split.
  - apply Rmult_le_reg_r with (2 * IZR den)%R; [lra|].
    replace (- (1 / 2) * (2 * IZR den))%R with (- IZR den)%R by field.
    replace ((IZR q - IZR num / IZR den) * (2 * IZR den))%R
       with (2 * IZR den * IZR q - 2 * IZR num)%R by (field; lra).
    lra.
  - apply Rmult_le_reg_r with (2 * IZR den)%R; [lra|].
    replace ((1 / 2) * (2 * IZR den))%R with (IZR den)%R by field.
    replace ((IZR q - IZR num / IZR den) * (2 * IZR den))%R
       with (2 * IZR den * IZR q - 2 * IZR num)%R by (field; lra).
    lra.
Qed.

(* Stepwise rung normalization on (q, u) representing T^q * (ztv u / D). *)
Fixpoint zt_norm_hi (fuel : nat) (q : Z) (u : Z * Z * Z) (D : Z) : Z * (Z * Z * Z) :=
  match fuel with
  | O => (q, u)
  | S f' =>
      if D * TR_FP <=? zt_fp u
      then zt_norm_hi f' (q + 1) (zt_dn u) D
      else (q, u)
  end.

Fixpoint zt_norm_lo (fuel : nat) (q : Z) (u : Z * Z * Z) (D : Z) : Z * (Z * Z * Z) :=
  match fuel with
  | O => (q, u)
  | S f' =>
      if zt_fp u <? D * FP_ONE
      then zt_norm_lo f' (q - 1) (zt_up u) D
      else (q, u)
  end.

Definition zt_norm (q : Z) (u : Z * Z * Z) (D : Z) : Z * (Z * Z * Z) :=
  let '(q1, u1) := zt_norm_hi 2 q u D in
  zt_norm_lo 12 q1 u1 D.

(* Numerator of (ztv u / D - 1) / step16 in Z[T]: (RUNGS16 / 2) * (T^2 - 1) * (u - D). *)
Definition zt_mant_step_num (u : Z * Z * Z) (D : Z) : Z * Z * Z :=
  zt_scale (RUNGS16 / 2) (zt_mul zt_inv_t_minus_1_x2 (zt_sub u (0, 0, D))).

Definition zt_pack_pos (neg : bool) (q : Z) (u : Z * Z * Z) (D : Z) : Z :=
  let '(qn, un) := zt_norm q u D in
  let w := zt_mant_step_num un D in
  let k_raw := div_rnd (zt_fp w) (D * FP_ONE) in
  let k := if k_raw <? 0 then 0 else if RUNGS16 <? k_raw then RUNGS16 else k_raw in
  let r_raw := qn * RUNGS16 + k + BIAS16 in
  let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
  if neg then Z.lor SIGN16 r else r.

(* Sign flip on a PTLF16 code via sign-bit xor. *)
Definition p16_neg (c : Z) : Z :=
  if code_r c =? 0 then 0 else Z.lxor (Z.land c 65535) SIGN16.

(* Rung cutoff for add/sub: for d >= 14, T^(1-d) is below half a mantissa step. *)
Definition ADD_CUTOFF : Z := 14.

(* Tribonacci integer sequence: t_0 = 0, t_1 = 0, t_2 = 1, t_n = t_{n-1}+t_{n-2}+t_{n-3}.
   At base index M = 18 (t_18 = 10609), t_{m+1}/t_m approximates T to ~1e-6,
   so add/sub needs only small integer tribonacci weights and zero Q30/Z[T] muls. *)
Fixpoint trib_int_triple (n : nat) : Z * Z * Z :=
  match n with
  | O => (0, 0, 1)
  | S n' =>
      let '(a, b, c) := trib_int_triple n' in
      (b, c, a + b + c)
  end.

Definition trib_int (n : Z) : Z :=
  if n <? 2 then 0 else let '(a, _, _) := trib_int_triple (Z.to_nat (n - 2)) in a.

Definition TRIB_BASE_M : Z := 18.

Definition trib_mant_val (d k : Z) : Z :=
  let tm  := trib_int (TRIB_BASE_M - d) in
  let tm1 := trib_int (TRIB_BASE_M + 1 - d) in
  RUNGS16 * tm + k * (tm1 - tm).

Fixpoint trib_norm_hi (fuel : nat) (m q s : Z) : Z * Z :=
  match fuel with
  | O => (m, q)
  | S f' =>
      if RUNGS16 * trib_int (m + 1) <=? s
      then trib_norm_hi f' (m + 1) (q + 1) s
      else (m, q)
  end.

Fixpoint trib_norm_lo (fuel : nat) (m q s : Z) : Z * Z :=
  match fuel with
  | O => (m, q)
  | S f' =>
      if s <? RUNGS16 * trib_int m
      then trib_norm_lo f' (m - 1) (q - 1) s
      else (m, q)
  end.

Definition trib_pack (neg : bool) (q1 s : Z) : Z :=
  let '(m1, q_hi) := trib_norm_hi 2 TRIB_BASE_M q1 s in
  let '(mn, qn)   := trib_norm_lo 14 m1 q_hi s in
  let tm   := trib_int mn in
  let step := trib_int (mn + 1) - tm in
  let k_raw := if step <=? 0 then 0 else div_rnd (s - RUNGS16 * tm) step in
  let k := if k_raw <? 0 then 0 else if RUNGS16 <? k_raw then RUNGS16 else k_raw in
  let r_raw := qn * RUNGS16 + k + BIAS16 in
  let r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw in
  if neg then Z.lor SIGN16 r else r.

Definition p16_combine_ge (neg1 : bool) (r1 : Z) (same_sign : bool) (r2 : Z) : Z :=
  if andb (negb same_sign) (r1 =? r2) then 0
  else
    let e1 := r1 - BIAS16 in
    let e2 := r2 - BIAS16 in
    let q1 := p16_q e1 in
    let k1 := p16_k e1 in
    let q2 := p16_q e2 in
    let k2 := p16_k e2 in
    let d  := q1 - q2 in
    if ADD_CUTOFF <=? d then
      if neg1 then Z.lor SIGN16 r1 else r1
    else
      let v1 := trib_mant_val 0 k1 in
      let v2 := trib_mant_val d k2 in
      let s  := if same_sign then v1 + v2 else v1 - v2 in
      trib_pack neg1 q1 s.

Definition p16_add (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if r1 =? 0 then (if r2 =? 0 then 0 else Z.land c2 65535)
  else if r2 =? 0 then Z.land c1 65535
  else
    let n1 := code_neg c1 in
    let n2 := code_neg c2 in
    let same := Bool.eqb n1 n2 in
    if r2 <=? r1
    then p16_combine_ge n1 r1 same r2
    else p16_combine_ge n2 r2 same r1.

Definition p16_sub (c1 c2 : Z) : Z :=
  p16_add c1 (p16_neg c2).

Definition p16_mul (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let e1 := r1 - BIAS16 in
    let e2 := r2 - BIAS16 in
    let u  := zt_mul (p16_mant_zt (p16_k e1)) (p16_mant_zt (p16_k e2)) in
    zt_pack_pos neg (p16_q e1 + p16_q e2) u (RUNGS16 * RUNGS16).

(* Division by zero maps to code 0 (PTLF16 has no NaN or Inf sentinel). *)
Definition p16_div (c1 c2 : Z) : Z :=
  let r1 := code_r c1 in
  let r2 := code_r c2 in
  if orb (r1 =? 0) (r2 =? 0) then 0
  else
    let neg := xorb (code_neg c1) (code_neg c2) in
    let e1 := r1 - BIAS16 in
    let e2 := r2 - BIAS16 in
    let k2 := p16_k e2 in
    let u  := zt_mul (p16_mant_zt (p16_k e1)) (p16_mant_adj k2) in
    let D  := p16_mant_norm k2 in
    zt_pack_pos neg (p16_q e1 - p16_q e2) u D.

Open Scope R_scope.

(* --------------------------------------------------------------------- *)
(* 7. Algebraic exactness, error bounds, and code invariants             *)
(* --------------------------------------------------------------------- *)

Lemma ztv_add : forall u v, ztv (zt_add u v) = ztv u + ztv v.
Proof.
  intros [[a1 b1] c1] [[a2 b2] c2]. unfold zt_add, ztv.
  rewrite !plus_IZR. ring.
Qed.

Lemma ztv_sub : forall u v, ztv (zt_sub u v) = ztv u - ztv v.
Proof.
  intros [[a1 b1] c1] [[a2 b2] c2]. unfold zt_sub, ztv.
  rewrite !minus_IZR. ring.
Qed.

Lemma ztv_scale : forall s u, ztv (zt_scale s u) = IZR s * ztv u.
Proof.
  intros s [[a b] c]. unfold zt_scale, ztv.
  rewrite !mult_IZR. ring.
Qed.

Theorem ztv_mul : forall u v, ztv (zt_mul u v) = ztv u * ztv v.
Proof.
  intros [[a b] c] v. unfold zt_mul.
  rewrite !ztv_add, !zt_up_mul, !ztv_scale.
  cbn [ztv]. ring.
Qed.

Theorem p16_mant_zt_val : forall k, ztv (p16_mant_zt k) = IZR RUNGS16 * frac16 k.
Proof.
  intro k. unfold p16_mant_zt, ztv, frac16, step16.
  pose proof RUNGS16_pos_R as Hr.
  rewrite minus_IZR. field. lra.
Qed.

Lemma TR_minus_1_inv : (TR - 1) * ztv zt_inv_t_minus_1_x2 = 2.
Proof.
  unfold zt_inv_t_minus_1_x2, ztv. pose proof TR_cubic as Hc. simpl. lra.
Qed.

Lemma zt_norm_hi_val : forall fuel q u D,
  (0 < IZR D)%R ->
  (let '(q', u') := zt_norm_hi fuel q u D in
   pw q' * (ztv u' / IZR D)) = pw q * (ztv u / IZR D).
Proof.
  induction fuel as [|f IH]; intros q u D HD; simpl; [reflexivity|].
  destruct (D * TR_FP <=? zt_fp u)%Z.
  - rewrite IH by exact HD.
    rewrite pw_succ. pose proof (zt_dn_mul u) as Hdn.
    pose proof TR_neq_0.
    replace (pw q * TR * (ztv (zt_dn u) / IZR D))
       with (pw q * (TR * ztv (zt_dn u)) / IZR D) by (field; lra).
    rewrite Hdn. field; lra.
  - reflexivity.
Qed.

Lemma zt_norm_lo_val : forall fuel q u D,
  (0 < IZR D)%R ->
  (let '(q', u') := zt_norm_lo fuel q u D in
   pw q' * (ztv u' / IZR D)) = pw q * (ztv u / IZR D).
Proof.
  induction fuel as [|f IH]; intros q u D HD; simpl; [reflexivity|].
  destruct (zt_fp u <? D * FP_ONE)%Z.
  - rewrite IH by exact HD.
    replace q with ((q - 1) + 1)%Z at 2 by lia.
    rewrite pw_succ, zt_up_mul. field; lra.
  - reflexivity.
Qed.

Theorem zt_norm_preserves_val : forall q u D,
  (0 < IZR D)%R ->
  (let '(q', u') := zt_norm q u D in
   pw q' * (ztv u' / IZR D)) = pw q * (ztv u / IZR D).
Proof.
  intros q u D HD. unfold zt_norm.
  pose proof (zt_norm_hi_val 2 q u D HD) as Hhi.
  destruct (zt_norm_hi 2 q u D) as [q1 u1].
  rewrite zt_norm_lo_val by exact HD. exact Hhi.
Qed.

Theorem zt_mant_step_num_val : forall u D,
  (0 < IZR D)%R ->
  ztv (zt_mant_step_num u D) / IZR D = ((ztv u / IZR D) - 1) / step16.
Proof.
  intros u D HD. unfold zt_mant_step_num, step16.
  rewrite ztv_scale, ztv_mul, ztv_sub.
  pose proof TR_minus_1_inv as Hinv.
  pose proof TR_gt_1 as HT.
  unfold RUNGS16.
  replace (IZR (256 / 2)) with 128 by reflexivity.
  change (IZR 256) with 256.
  cbn [ztv].
  apply Rmult_eq_reg_l with (TR - 1); [|lra].
  replace ((TR - 1) * (128 * (ztv zt_inv_t_minus_1_x2 * (ztv u - (0 * (TR * TR) + 0 * TR + IZR D))) / IZR D))
     with (128 * ((TR - 1) * ztv zt_inv_t_minus_1_x2) * (ztv u - IZR D) / IZR D) by (field; lra).
  rewrite Hinv. field; lra.
Qed.

Theorem p16_mul_zt_exact : forall e1 e2,
  let u := zt_mul (p16_mant_zt (p16_k e1)) (p16_mant_zt (p16_k e2)) in
  pw (p16_q e1 + p16_q e2) * (ztv u / IZR (RUNGS16 * RUNGS16)%Z)
  = p16_mag e1 * p16_mag e2.
Proof.
  intros e1 e2. cbn zeta.
  unfold p16_mag. rewrite pw_add, ztv_mul, !p16_mant_zt_val, mult_IZR.
  pose proof RUNGS16_pos_R. field; lra.
Qed.

Theorem p16_div_zt_exact : forall e1 e2,
  let k2 := p16_k e2 in
  let u  := zt_mul (p16_mant_zt (p16_k e1)) (p16_mant_adj k2) in
  let D  := p16_mant_norm k2 in
  pw (p16_q e1 - p16_q e2) * (ztv u / IZR D)
  = p16_mag e1 / p16_mag e2.
Proof.
  intros e1 e2. cbn zeta.
  pose proof (p16_k_range e2) as Hk2.
  pose proof (p16_mant_norm_pos (p16_k e2) Hk2) as Hnorm.
  assert (HN : 0 < IZR (p16_mant_norm (p16_k e2))) by (apply IZR_lt; exact Hnorm).
  pose proof (p16_mant_adj_spec (p16_k e2)) as Hadj.
  apply (f_equal ztv) in Hadj.
  rewrite ztv_mul, p16_mant_zt_val in Hadj.
  cbn [ztv] in Hadj.
  replace (0 * (TR * TR) + 0 * TR + IZR (p16_mant_norm (p16_k e2)))
     with (IZR (p16_mant_norm (p16_k e2))) in Hadj by ring.
  unfold p16_mag.
  replace (p16_q e1 - p16_q e2)%Z with (p16_q e1 + (- p16_q e2))%Z by lia.
  rewrite pw_add.
  assert (Hpw_neg : pw (- p16_q e2) = / pw (p16_q e2)).
  { pose proof (pw_pos (p16_q e2)).
    apply Rmult_eq_reg_l with (pw (p16_q e2)); [|lra].
    rewrite <- pw_add, Rinv_r by lra.
    replace (p16_q e2 + - p16_q e2)%Z with 0%Z by lia.
    unfold pw. simpl. reflexivity. }
  rewrite Hpw_neg, ztv_mul, p16_mant_zt_val.
  pose proof RUNGS16_pos_R as Hr.
  pose proof (pw_pos (p16_q e2)) as Hp2.
  pose proof (frac16_ge_1 (p16_k e2) (proj1 Hk2)) as Hf2.
  apply Rmult_eq_reg_r with (frac16 (p16_k e2)); [|lra].
  replace (pw (p16_q e1) * / pw (p16_q e2) *
           (IZR RUNGS16 * frac16 (p16_k e1) * ztv (p16_mant_adj (p16_k e2)) /
            IZR (p16_mant_norm (p16_k e2))) * frac16 (p16_k e2))
     with (pw (p16_q e1) * / pw (p16_q e2) * frac16 (p16_k e1) *
           (IZR RUNGS16 * frac16 (p16_k e2) * ztv (p16_mant_adj (p16_k e2))) /
           IZR (p16_mant_norm (p16_k e2))) by (field; lra).
  rewrite Hadj. field; lra.
Qed.

Theorem p16_add_zt_exact : forall e1 e2,
  (p16_q e2 <= p16_q e1)%Z ->
  let d  := (p16_q e1 - p16_q e2)%Z in
  let m1 := p16_mant_zt (p16_k e1) in
  let m2 := zt_dnn (Z.to_nat d) (p16_mant_zt (p16_k e2)) in
  pw (p16_q e1) * (ztv (zt_add m1 m2) / IZR RUNGS16)
  = p16_mag e1 + p16_mag e2.
Proof.
  intros e1 e2 Hq. cbn zeta.
  set (d := (p16_q e1 - p16_q e2)%Z).
  assert (Hd : (0 <= d)%Z) by (unfold d; lia).
  pose proof (zt_dnn_val (Z.to_nat d) (p16_mant_zt (p16_k e2))) as Hdn.
  assert (Hpow : TR ^ Z.to_nat d = pw d).
  { unfold pw. rewrite pow_powerRZ, Z2Nat.id by lia. reflexivity. }
  rewrite Hpow in Hdn.
  assert (Hpw1 : pw (p16_q e1) = pw (p16_q e2) * pw d).
  { replace (p16_q e1) with (p16_q e2 + d)%Z by (unfold d; lia).
    apply pw_add. }
  unfold p16_mag. rewrite ztv_add, p16_mant_zt_val.
  rewrite p16_mant_zt_val in Hdn.
  pose proof RUNGS16_pos_R. pose proof (pw_pos d).
  rewrite Hpw1.
  apply Rmult_eq_reg_l with (IZR RUNGS16); [|lra].
  replace (IZR RUNGS16 * (pw (p16_q e2) * pw d *
           ((IZR RUNGS16 * frac16 (p16_k e1) + ztv (zt_dnn (Z.to_nat d) (p16_mant_zt (p16_k e2)))) / IZR RUNGS16)))
     with (pw (p16_q e2) * pw d * IZR RUNGS16 * frac16 (p16_k e1) +
           pw (p16_q e2) * (pw d * ztv (zt_dnn (Z.to_nat d) (p16_mant_zt (p16_k e2)))))
     by (field; lra).
  rewrite Hdn. ring.
Qed.

Theorem p16_sub_zt_exact : forall e1 e2,
  (p16_q e2 <= p16_q e1)%Z ->
  let d  := (p16_q e1 - p16_q e2)%Z in
  let m1 := p16_mant_zt (p16_k e1) in
  let m2 := zt_dnn (Z.to_nat d) (p16_mant_zt (p16_k e2)) in
  pw (p16_q e1) * (ztv (zt_sub m1 m2) / IZR RUNGS16)
  = p16_mag e1 - p16_mag e2.
Proof.
  intros e1 e2 Hq. cbn zeta.
  set (d := (p16_q e1 - p16_q e2)%Z).
  assert (Hd : (0 <= d)%Z) by (unfold d; lia).
  pose proof (zt_dnn_val (Z.to_nat d) (p16_mant_zt (p16_k e2))) as Hdn.
  assert (Hpow : TR ^ Z.to_nat d = pw d).
  { unfold pw. rewrite pow_powerRZ, Z2Nat.id by lia. reflexivity. }
  rewrite Hpow in Hdn.
  assert (Hpw1 : pw (p16_q e1) = pw (p16_q e2) * pw d).
  { replace (p16_q e1) with (p16_q e2 + d)%Z by (unfold d; lia).
    apply pw_add. }
  unfold p16_mag. rewrite ztv_sub, p16_mant_zt_val.
  rewrite p16_mant_zt_val in Hdn.
  pose proof RUNGS16_pos_R. pose proof (pw_pos d).
  rewrite Hpw1.
  apply Rmult_eq_reg_l with (IZR RUNGS16); [|lra].
  replace (IZR RUNGS16 * (pw (p16_q e2) * pw d *
           ((IZR RUNGS16 * frac16 (p16_k e1) - ztv (zt_dnn (Z.to_nat d) (p16_mant_zt (p16_k e2)))) / IZR RUNGS16)))
     with (pw (p16_q e2) * pw d * IZR RUNGS16 * frac16 (p16_k e1) -
           pw (p16_q e2) * (pw d * ztv (zt_dnn (Z.to_nat d) (p16_mant_zt (p16_k e2)))))
     by (field; lra).
  rewrite Hdn. ring.
Qed.

Lemma TR_fp_bracket :
  1974919115 / 1073741824 < TR < 1974919116 / 1073741824.
Proof.
  split.
  - apply TR_lower; unfold trib_poly; lra.
  - apply TR_upper; unfold trib_poly; lra.
Qed.

Lemma TR_fp_err : Rabs (IZR TR_FP / IZR FP_ONE - TR) < / IZR FP_ONE.
Proof.
  pose proof TR_fp_bracket as [H1 H2].
  unfold TR_FP, FP_ONE.
  change (IZR 1974919115) with 1974919115.
  change (IZR 1073741824) with 1073741824.
  apply Rabs_def1; lra.
Qed.

Lemma TR2_fp_err : Rabs (IZR TR2_FP / IZR FP_ONE - TR * TR) < 2 / IZR FP_ONE.
Proof.
  pose proof TR_fp_bracket as [H1 H2].
  unfold TR2_FP, FP_ONE.
  change (IZR 3632442572) with 3632442572.
  change (IZR 1073741824) with 1073741824.
  apply Rabs_def1.
  - assert (TR * TR > (1974919115 / 1073741824) * (1974919115 / 1073741824)) by nra.
    lra.
  - assert (TR * TR < (1974919116 / 1073741824) * (1974919116 / 1073741824)) by nra.
    lra.
Qed.

Theorem zt_fp_approx_err : forall u,
  Rabs (IZR (zt_fp u) / IZR FP_ONE - ztv u) <= 2 * IZR (zt_abs_sum u) / IZR FP_ONE.
Proof.
  intros [[a b] c]. unfold zt_fp, ztv, zt_abs_sum.
  pose proof TR_fp_err as He1.
  pose proof TR2_fp_err as He2.
  assert (Hpos : 0 < IZR FP_ONE) by (unfold FP_ONE; apply IZR_lt; lia).
  rewrite !plus_IZR, !mult_IZR, !abs_IZR.
  replace ((IZR a * IZR TR2_FP + IZR b * IZR TR_FP + IZR c * IZR FP_ONE) / IZR FP_ONE -
           (IZR a * (TR * TR) + IZR b * TR + IZR c))
     with (IZR a * (IZR TR2_FP / IZR FP_ONE - TR * TR) +
           IZR b * (IZR TR_FP / IZR FP_ONE - TR)) by (field; lra).
  apply Rle_trans with (Rabs (IZR a * (IZR TR2_FP / IZR FP_ONE - TR * TR)) +
                        Rabs (IZR b * (IZR TR_FP / IZR FP_ONE - TR)));
    [apply Rabs_triang|].
  rewrite !Rabs_mult.
  pose proof (Rabs_pos (IZR a)). pose proof (Rabs_pos (IZR b)).
  pose proof (Rabs_pos (IZR c)).
  assert (Ha : Rabs (IZR a) * Rabs (IZR TR2_FP / IZR FP_ONE - TR * TR)
               <= Rabs (IZR a) * (2 / IZR FP_ONE)) by nra.
  assert (Hb : Rabs (IZR b) * Rabs (IZR TR_FP / IZR FP_ONE - TR)
               <= Rabs (IZR b) * (1 / IZR FP_ONE)) by nra.
  assert (Hc : 0 <= Rabs (IZR c) * (2 / IZR FP_ONE)).
  { apply Rmult_le_pos; [lra | apply Rlt_le, Rdiv_lt_0_compat; lra]. }
  assert (Hb2 : Rabs (IZR b) * (1 / IZR FP_ONE) <= Rabs (IZR b) * (2 / IZR FP_ONE)).
  { apply Rmult_le_compat_l; [lra|]. unfold Rdiv. apply Rmult_le_compat_r; [|lra].
    apply Rlt_le, Rinv_0_lt_compat; lra. }
  replace (2 * (Rabs (IZR a) + Rabs (IZR b) + Rabs (IZR c)) / IZR FP_ONE)
     with ((Rabs (IZR a) + Rabs (IZR b) + Rabs (IZR c)) * (2 / IZR FP_ONE))
     by (field; lra).
  lra.
Qed.

Open Scope Z_scope.

Lemma bit16_lor_sign : forall r, 1 <= r <= CODE_MAX16 ->
  code_r (Z.lor SIGN16 r) = r /\ code_neg (Z.lor SIGN16 r) = true.
Proof.
  intros r Hr. unfold code_r, code_neg, SIGN16, CODE_MAX16 in *.
  assert (Hr2 : 1 <= r < 32768) by lia.
  replace 32767 with (Z.ones 15) in * by reflexivity.
  replace 32768 with (2 ^ 15) in * by reflexivity.
  split.
  - rewrite Z.land_lor_distr_l.
    replace (Z.land (2 ^ 15) (Z.ones 15)) with 0 by reflexivity.
    rewrite Z.lor_0_l. rewrite Z.land_ones by lia.
    apply Z.mod_small. lia.
  - rewrite Z.land_lor_distr_l.
    replace (Z.land (2 ^ 15) (2 ^ 15)) with 32768 by reflexivity.
    assert (H0 : Z.land r (2 ^ 15) = 0).
    { apply Z.bits_inj. intro n. rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec n 15) as [->|Hne].
      - assert (Z.testbit r 15 = false).
        { apply Z.bits_above_log2; [lia|]. apply Z.log2_lt_pow2; lia. }
        rewrite H. reflexivity.
      - rewrite Z.pow2_bits_false by lia. apply Bool.andb_false_r. }
    rewrite H0, Z.lor_0_r. reflexivity.
Qed.

Theorem trib_pack_nonzero : forall neg q1 s,
  1 <= code_r (trib_pack neg q1 s) <= CODE_MAX16.
Proof.
  intros neg q1 s. unfold trib_pack.
  destruct (trib_norm_hi 2 TRIB_BASE_M q1 s) as [m1 q_hi].
  destruct (trib_norm_lo 14 m1 q_hi s) as [mn qn].
  set (tm := trib_int mn).
  set (step := trib_int (mn + 1) - tm).
  set (k_raw := if step <=? 0 then 0 else div_rnd (s - RUNGS16 * tm) step).
  set (k := if k_raw <? 0 then 0 else if RUNGS16 <? k_raw then RUNGS16 else k_raw).
  set (r_raw := qn * RUNGS16 + k + BIAS16).
  set (r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw).
  assert (Hr : 1 <= r <= CODE_MAX16).
  { unfold r, CODE_MAX16.
    destruct (Z.ltb_spec r_raw 1); [lia|].
    destruct (Z.ltb_spec 32767 r_raw); lia. }
  destruct neg.
  - pose proof (proj1 (bit16_lor_sign r Hr)) as Hc. rewrite Hc. exact Hr.
  - unfold code_r, CODE_MAX16 in *.
    assert (Hr2 : 1 <= r < 32768) by lia.
    replace 32767 with (Z.ones 15) in * by reflexivity.
    rewrite Z.land_ones by lia.
    rewrite Z.mod_small by (change (2 ^ 15) with 32768; lia).
    exact Hr.
Qed.

Theorem zt_pack_pos_nonzero : forall neg q u D,
  1 <= code_r (zt_pack_pos neg q u D) <= CODE_MAX16.
Proof.
  intros neg q u D. unfold zt_pack_pos.
  destruct (zt_norm q u D) as [qn un].
  set (w := zt_mant_step_num un D).
  set (k_raw := div_rnd (zt_fp w) (D * FP_ONE)).
  set (k := if k_raw <? 0 then 0 else if RUNGS16 <? k_raw then RUNGS16 else k_raw).
  set (r_raw := qn * RUNGS16 + k + BIAS16).
  set (r := if r_raw <? 1 then 1 else if CODE_MAX16 <? r_raw then CODE_MAX16 else r_raw).
  assert (Hr : 1 <= r <= CODE_MAX16).
  { unfold r, CODE_MAX16.
    destruct (Z.ltb_spec r_raw 1); [lia|].
    destruct (Z.ltb_spec 32767 r_raw); lia. }
  destruct neg.
  - pose proof (proj1 (bit16_lor_sign r Hr)) as Hc. rewrite Hc. exact Hr.
  - unfold code_r, CODE_MAX16 in *.
    assert (Hr2 : 1 <= r < 32768) by lia.
    replace 32767 with (Z.ones 15) in * by reflexivity.
    rewrite Z.land_ones by lia.
    rewrite Z.mod_small by (change (2 ^ 15) with 32768; lia).
    exact Hr.
Qed.

Theorem p16_neg_decode : forall c, decode (p16_neg c) = (- decode c)%R.
Proof.
  intro c. unfold p16_neg.
  destruct (Z.eqb_spec (code_r c) 0) as [Hz|Hnz].
  - unfold decode. rewrite Hz. simpl. lra.
  - unfold decode. unfold code_r, code_neg, CODE_MAX16, SIGN16 in *.
    assert (Hr : Z.land (Z.lxor (Z.land c 65535) 32768) 32767 = Z.land c 32767).
    { apply Z.bits_inj. intro n.
      rewrite !Z.land_spec, Z.lxor_spec, Z.land_spec.
      replace 32767 with (Z.ones 15) by reflexivity.
      replace 65535 with (Z.ones 16) by reflexivity.
      replace 32768 with (2 ^ 15) by reflexivity.
      destruct (Z.lt_ge_cases n 0) as [Hn|Hn].
      - rewrite !Z.testbit_neg_r by lia. reflexivity.
      - destruct (Z.lt_ge_cases n 15) as [H15|H15].
        + rewrite !Z.ones_spec_low by lia.
          rewrite Z.pow2_bits_false by lia.
          rewrite Bool.xorb_false_r, !Bool.andb_true_r. reflexivity.
        + rewrite (Z.ones_spec_high 15 n) by lia.
          rewrite !Bool.andb_false_r. reflexivity. }
    rewrite Hr.
    destruct (Z.eqb_spec (Z.land c 32767) 0) as [|Hnz']; [lia|].
    assert (Hs : (Z.land (Z.lxor (Z.land c 65535) 32768) 32768 =? 0)
                 = negb (Z.land c 32768 =? 0)).
    { replace 32768 with (2 ^ 15) by reflexivity.
      replace 65535 with (Z.ones 16) by reflexivity.
      assert (Hbit : forall x, (Z.land x (2 ^ 15) =? 0) = negb (Z.testbit x 15)).
      { intro x. destruct (Z.testbit x 15) eqn:Hb.
        - assert (Z.land x (2 ^ 15) = 2 ^ 15).
          { apply Z.bits_inj. intro m. rewrite Z.land_spec.
            destruct (Z.eq_dec m 15) as [->|Hne].
            - rewrite Hb, Z.pow2_bits_true by lia. reflexivity.
            - rewrite Z.pow2_bits_false by lia. apply Bool.andb_false_r. }
          rewrite H. reflexivity.
        - assert (Z.land x (2 ^ 15) = 0).
          { apply Z.bits_inj. intro m. rewrite Z.land_spec, Z.bits_0.
            destruct (Z.eq_dec m 15) as [->|Hne].
            - rewrite Hb. reflexivity.
            - rewrite Z.pow2_bits_false by lia. apply Bool.andb_false_r. }
          rewrite H. reflexivity. }
      rewrite !Hbit, Z.lxor_spec, Z.land_spec, Z.ones_spec_low, Z.pow2_bits_true by lia.
      rewrite Bool.andb_true_r, Bool.xorb_true_r, Bool.negb_involutive.
      reflexivity. }
    rewrite Hs, Bool.negb_involutive.
    destruct (Z.land c 32768 =? 0); simpl; lra.
Qed.

Theorem p16_add_zero_l : forall c, decode (p16_add 0 c) = decode c.
Proof.
  intro c. unfold p16_add.
  replace (code_r 0 =? 0) with true by reflexivity.
  destruct (Z.eqb_spec (code_r c) 0) as [Hz|Hnz].
  - unfold decode. rewrite Hz. reflexivity.
  - unfold decode, code_r, code_neg, CODE_MAX16, SIGN16 in *.
    assert (Hr : Z.land (Z.land c 65535) 32767 = Z.land c 32767).
    { rewrite <- Z.land_assoc. replace (Z.land 65535 32767) with 32767 by reflexivity.
      reflexivity. }
    assert (Hs : Z.land (Z.land c 65535) 32768 = Z.land c 32768).
    { rewrite <- Z.land_assoc. replace (Z.land 65535 32768) with 32768 by reflexivity.
      reflexivity. }
    rewrite Hr, Hs. reflexivity.
Qed.

Theorem p16_add_zero_r : forall c, decode (p16_add c 0) = decode c.
Proof.
  intro c. unfold p16_add.
  replace (code_r 0 =? 0) with true by reflexivity.
  destruct (Z.eqb_spec (code_r c) 0) as [Hz|Hnz].
  - unfold decode. rewrite Hz. reflexivity.
  - unfold decode, code_r, code_neg, CODE_MAX16, SIGN16 in *.
    assert (Hr : Z.land (Z.land c 65535) 32767 = Z.land c 32767).
    { rewrite <- Z.land_assoc. replace (Z.land 65535 32767) with 32767 by reflexivity.
      reflexivity. }
    assert (Hs : Z.land (Z.land c 65535) 32768 = Z.land c 32768).
    { rewrite <- Z.land_assoc. replace (Z.land 65535 32768) with 32768 by reflexivity.
      reflexivity. }
    rewrite Hr, Hs. reflexivity.
Qed.

Theorem p16_sub_self : forall c, p16_sub c c = 0.
Proof.
  intro c. unfold p16_sub, p16_neg.
  destruct (Z.eqb_spec (code_r c) 0) as [Hz|Hnz].
  - unfold p16_add. rewrite Hz. simpl. reflexivity.
  - unfold p16_add.
    assert (Hr : code_r (Z.lxor (Z.land c 65535) SIGN16) = code_r c).
    { unfold code_r, CODE_MAX16, SIGN16.
      apply Z.bits_inj. intro n.
      rewrite !Z.land_spec, Z.lxor_spec, Z.land_spec.
      replace 32767 with (Z.ones 15) by reflexivity.
      replace 65535 with (Z.ones 16) by reflexivity.
      replace 32768 with (2 ^ 15) by reflexivity.
      destruct (Z.lt_ge_cases n 0); [rewrite !Z.testbit_neg_r by lia; reflexivity|].
      destruct (Z.lt_ge_cases n 15).
      - rewrite !Z.ones_spec_low, Z.pow2_bits_false by lia.
        rewrite Bool.xorb_false_r, !Bool.andb_true_r. reflexivity.
      - rewrite (Z.ones_spec_high 15 n) by lia. rewrite !Bool.andb_false_r. reflexivity. }
    assert (Hs : code_neg (Z.lxor (Z.land c 65535) SIGN16) = negb (code_neg c)).
    { unfold code_neg, SIGN16.
      replace 32768 with (2 ^ 15) by reflexivity.
      replace 65535 with (Z.ones 16) by reflexivity.
      assert (Hbit : forall x, (Z.land x (2 ^ 15) =? 0) = negb (Z.testbit x 15)).
      { intro x. destruct (Z.testbit x 15) eqn:Hb.
        - assert (Z.land x (2 ^ 15) = 2 ^ 15).
          { apply Z.bits_inj. intro n. rewrite Z.land_spec.
            destruct (Z.eq_dec n 15) as [->|];
              [rewrite Hb, Z.pow2_bits_true by lia | rewrite Z.pow2_bits_false by lia; rewrite Bool.andb_false_r];
              reflexivity. }
          rewrite H. reflexivity.
        - assert (Z.land x (2 ^ 15) = 0).
          { apply Z.bits_inj. intro n. rewrite Z.land_spec, Z.bits_0.
            destruct (Z.eq_dec n 15) as [->|];
              [rewrite Hb | rewrite Z.pow2_bits_false by lia; rewrite Bool.andb_false_r];
              reflexivity. }
          rewrite H. reflexivity. }
      rewrite !Hbit, Z.lxor_spec, Z.land_spec, Z.ones_spec_low, Z.pow2_bits_true by lia.
      destruct (Z.testbit c 15); reflexivity. }
    rewrite Hr, Hs.
    destruct (Z.eqb_spec (code_r c) 0) as [|Hnz']; [lia|].
    rewrite Z.leb_refl.
    unfold p16_combine_ge.
    rewrite Z.eqb_refl.
    destruct (code_neg c); reflexivity.
Qed.

Theorem p16_mul_zero_l : forall c, p16_mul 0 c = 0.
Proof. intro c. reflexivity. Qed.

Theorem p16_mul_zero_r : forall c, p16_mul c 0 = 0.
Proof.
  intro c. unfold p16_mul.
  replace (code_r 0 =? 0) with true by reflexivity.
  rewrite Bool.orb_true_r. reflexivity.
Qed.

Theorem p16_div_zero_l : forall c, p16_div 0 c = 0.
Proof. intro c. reflexivity. Qed.

Theorem p16_div_by_zero : forall c, p16_div c 0 = 0.
Proof.
  intro c. unfold p16_div.
  replace (code_r 0 =? 0) with true by reflexivity.
  rewrite Bool.orb_true_r. reflexivity.
Qed.

Theorem zt_add_comm : forall u v, zt_add u v = zt_add v u.
Proof.
  intros [[a1 b1] c1] [[a2 b2] c2]. unfold zt_add.
  f_equal; [f_equal|]; lia.
Qed.

Theorem zt_mul_comm : forall u v, zt_mul u v = zt_mul v u.
Proof.
  intros [[a1 b1] c1] [[a2 b2] c2].
  unfold zt_mul, zt_add, zt_up, zt_scale.
  f_equal; [f_equal|]; ring.
Qed.

Theorem p16_add_comm : forall c1 c2, p16_add c1 c2 = p16_add c2 c1.
Proof.
  intros c1 c2. unfold p16_add.
  destruct (Z.eqb_spec (code_r c1) 0) as [H1|H1];
    destruct (Z.eqb_spec (code_r c2) 0) as [H2|H2]; try reflexivity.
  assert (Heqb : Bool.eqb (code_neg c2) (code_neg c1) = Bool.eqb (code_neg c1) (code_neg c2))
    by (destruct (code_neg c1), (code_neg c2); reflexivity).
  rewrite Heqb.
  destruct (Z.lt_trichotomy (code_r c1) (code_r c2)) as [Hlt|[Heq|Hgt]].
  - replace (code_r c2 <=? code_r c1) with false by (symmetry; apply Z.leb_gt; lia).
    replace (code_r c1 <=? code_r c2) with true by (symmetry; apply Z.leb_le; lia).
    reflexivity.
  - rewrite Heq, Z.leb_refl.
    unfold p16_combine_ge. rewrite Z.eqb_refl.
    destruct (Bool.eqb (code_neg c1) (code_neg c2)) eqn:Hsame; simpl.
    + assert (Hn : code_neg c1 = code_neg c2)
        by (apply Bool.eqb_prop; exact Hsame).
      rewrite Hn. reflexivity.
    + reflexivity.
  - replace (code_r c2 <=? code_r c1) with true by (symmetry; apply Z.leb_le; lia).
    replace (code_r c1 <=? code_r c2) with false by (symmetry; apply Z.leb_gt; lia).
    reflexivity.
Qed.

Theorem p16_mul_comm : forall c1 c2, p16_mul c1 c2 = p16_mul c2 c1.
Proof.
  intros c1 c2. unfold p16_mul.
  rewrite Bool.orb_comm, Bool.xorb_comm.
  destruct (orb (code_r c2 =? 0) (code_r c1 =? 0)); [reflexivity|].
  rewrite Z.add_comm, zt_mul_comm. reflexivity.
Qed.

(* Concrete checks evaluated inside Rocq's integer VM *)
Example p16_one_decode : decode BIAS16 = 1%R.
Proof.
  unfold decode, BIAS16, code_r, code_neg, CODE_MAX16, SIGN16, p16_mag,
    p16_q, p16_k, frac16, pw.
  simpl. lra.
Qed.

Example p16_mul_one_one : p16_mul BIAS16 BIAS16 = BIAS16.
Proof. vm_compute. reflexivity. Qed.

Example p16_div_one_one : p16_div BIAS16 BIAS16 = BIAS16.
Proof. vm_compute. reflexivity. Qed.

Example p16_sub_one_one : p16_sub BIAS16 BIAS16 = 0.
Proof. vm_compute. reflexivity. Qed.

Example p16_mul_T_T : p16_mul (BIAS16 + RUNGS16) (BIAS16 + RUNGS16) = BIAS16 + 2 * RUNGS16.
Proof. vm_compute. reflexivity. Qed.

Example p16_div_T2_T : p16_div (BIAS16 + 2 * RUNGS16) (BIAS16 + RUNGS16) = BIAS16 + RUNGS16.
Proof. vm_compute. reflexivity. Qed.

(* T^2 + T + 1 = T^3 in PTLF16 integer arithmetic *)
Example p16_trib_sum :
  p16_add (p16_add (BIAS16 + 2 * RUNGS16) (BIAS16 + RUNGS16)) BIAS16
  = BIAS16 + 3 * RUNGS16.
Proof. vm_compute. reflexivity. Qed.
