(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_mformats.v -- PTLF m32 block format, tribonacci Hadamard, and    *)
(*                    B = 7..2 subcodes (no drop-out to float).          *)
(*                                                                       *)
(* An m32 block encodes 1 <= n <= 32 PTLF16 values with no padding:      *)
(*   1. Chunked Walsh-Hadamard on chunk_exps n using p16_add / p16_sub   *)
(*      butterflies, normalized per 2^k chunk by tribonacci rung shift   *)
(*      T^(-had_trib_exp k), with exact 2^k / T^(2*f_k) compensation     *)
(*      folded before quantization so inverse rotation is exact on Z[T]. *)
(*   2. Unsigned PTLF16 block max scale s_B = max_i (code_r c_i).        *)
(*   3. Per-weight 1-bit sign + B-bit magnitude subcode for B in 7..2:   *)
(*      - code 0 is exact zero;                                          *)
(*      - codes j in [1 .. 2^B - 1] cover a 4-rung tribonacci window     *)
(*        (2-bit rung exponent + (B - 2)-bit linear mantissa, i.e.       *)
(*        stride = 2^(10 - B) PTLF16 code steps down from s_B).          *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Exact tribonacci rung shift on PTLF16 codes                        *)
(* --------------------------------------------------------------------- *)

(* Shifting a nonzero PTLF16 code by dq rungs adds dq * RUNGS16 to the
   unsigned code and clamps to [1, CODE_MAX16], preserving sign and zero. *)
Definition p16_shift_rung (dq : Z) (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then 0
  else
    let r' := r + dq * RUNGS16 in
    let rc := if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r' in
    if code_neg c then Z.lor SIGN16 rc else rc.

Theorem p16_shift_rung_zero : forall dq, p16_shift_rung dq 0 = 0.
Proof. reflexivity. Qed.

Theorem p16_shift_rung_range : forall dq c,
  code_r c <> 0 -> 1 <= code_r (p16_shift_rung dq c) <= CODE_MAX16.
Proof.
  intros dq c Hnz. unfold p16_shift_rung.
  destruct (Z.eqb_spec (code_r c) 0); [lia|].
  set (r' := code_r c + dq * RUNGS16).
  set (rc := if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r').
  assert (Hrc : 1 <= rc <= CODE_MAX16).
  { unfold rc, CODE_MAX16.
    destruct (Z.ltb_spec r' 1); [lia|].
    destruct (Z.ltb_spec 32767 r'); lia. }
  destruct (code_neg c).
  - pose proof (proj1 (bit16_lor_sign rc Hrc)) as Hl. rewrite Hl. exact Hrc.
  - unfold code_r, CODE_MAX16 in *.
    assert (rc < 32768) by lia.
    replace 32767 with (Z.ones 15) in * by reflexivity.
    rewrite Z.land_ones by lia.
    rewrite Z.mod_small by (change (2 ^ 15) with 32768; lia).
    exact Hrc.
Qed.

(* Unclamped rung shift multiplies the decoded value by T^dq with zero
   mantissa error: p16_k is unchanged and p16_q shifts by dq. *)
Theorem p16_shift_rung_exact : forall dq c,
  code_r c <> 0 ->
  1 <= code_r c + dq * RUNGS16 <= CODE_MAX16 ->
  decode (p16_shift_rung dq c) = (pw dq * decode c)%R.
Proof.
  intros dq c Hnz Hrng.
  unfold p16_shift_rung.
  destruct (Z.eqb_spec (code_r c) 0); [lia|].
  set (rc := code_r c + dq * RUNGS16).
  replace (if rc <? 1 then 1 else if CODE_MAX16 <? rc then CODE_MAX16 else rc)
     with rc by (unfold CODE_MAX16 in *;
                 destruct (Z.ltb_spec rc 1); [lia|];
                 destruct (Z.ltb_spec 32767 rc); lia).
  assert (Hmag : p16_mag (rc - BIAS16) = (pw dq * p16_mag (code_r c - BIAS16))%R).
  { unfold p16_mag, rc.
    assert (Hq : p16_q (code_r c + dq * RUNGS16 - BIAS16)
                 = p16_q (code_r c - BIAS16) + dq).
    { rewrite !p16_q_is_floor.
      replace (code_r c + dq * RUNGS16 - BIAS16)
         with ((code_r c - BIAS16) + dq * RUNGS16) by lia.
      apply Z.div_add. unfold RUNGS16; lia. }
    assert (Hk : p16_k (code_r c + dq * RUNGS16 - BIAS16)
                 = p16_k (code_r c - BIAS16)).
    { unfold p16_k. rewrite Hq. ring. }
    rewrite Hq, Hk, pw_add. ring. }
  destruct (code_neg c) eqn:Hneg.
  - pose proof (bit16_lor_sign rc Hrng) as [Hcr Hcn].
    unfold decode at 1. rewrite Hcr, Hcn.
    destruct (Z.eqb_spec rc 0); [lia|].
    unfold decode. destruct (Z.eqb_spec (code_r c) 0); [lia|].
    rewrite Hneg, Hmag. ring.
  - assert (Hrc_bnd : 1 <= rc <= 32767) by (unfold rc, CODE_MAX16 in *; lia).
    assert (Hcr : code_r rc = rc).
    { unfold code_r, CODE_MAX16.
      replace 32767 with (Z.ones 15) by reflexivity.
      rewrite Z.land_ones by lia.
      apply Z.mod_small. change (2 ^ 15) with 32768; lia. }
    assert (Hcn : code_neg rc = false).
    { unfold code_neg, SIGN16.
      replace 32768 with (2 ^ 15) by reflexivity.
      assert (Z.land rc (2 ^ 15) = 0).
      { apply Z.bits_inj. intro m. rewrite Z.land_spec, Z.bits_0.
        destruct (Z.eq_dec m 15) as [->|];
          [|rewrite Z.pow2_bits_false by lia; apply Bool.andb_false_r].
        assert (Z.testbit rc 15 = false).
        { apply Z.bits_above_log2; [lia|].
          apply Z.log2_lt_pow2; [lia|]. change (2 ^ 15) with 32768; lia. }
        rewrite H. reflexivity. }
      rewrite H. reflexivity. }
    unfold decode at 1. rewrite Hcr, Hcn.
    destruct (Z.eqb_spec rc 0); [lia|].
    unfold decode. destruct (Z.eqb_spec (code_r c) 0); [lia|].
    rewrite Hneg, Hmag. lra.
Qed.

(* --------------------------------------------------------------------- *)
(* 2. Integer-only PTLF16 chunked Hadamard (1..32 values, no padding)    *)
(* --------------------------------------------------------------------- *)

Fixpoint p16_vzip (f : Z -> Z -> Z) (u w : list Z) : list Z :=
  match u, w with
  | a :: u', b :: w' => f a b :: p16_vzip f u' w'
  | _, _ => []
  end.

Lemma p16_vzip_length : forall f u w,
  length u = length w -> length (p16_vzip f u w) = length u.
Proof.
  intros f u. induction u as [|a u IH]; intros [|b w] H; simpl in *;
    try lia; try reflexivity.
  f_equal. apply IH. lia.
Qed.

(* Unnormalized FWHT on 2^k PTLF16 codes via p16_add and p16_sub. *)
Fixpoint p16_fwht (k : nat) (v : list Z) : list Z :=
  match k with
  | O => v
  | S k' =>
      let ha := p16_fwht k' (firstn (2 ^ k') v) in
      let hb := p16_fwht k' (skipn (2 ^ k') v) in
      p16_vzip p16_add ha hb ++ p16_vzip p16_sub ha hb
  end.

Lemma p16_fwht_length : forall k v,
  length v = (2 ^ k)%nat -> length (p16_fwht k v) = (2 ^ k)%nat.
Proof.
  induction k as [|k IH]; intros v Hv; cbn [p16_fwht]; [exact Hv|].
  rewrite pow2_S in *.
  assert (Ha : length (firstn (2 ^ k) v) = (2 ^ k)%nat)
    by (rewrite length_firstn; lia).
  assert (Hb : length (skipn (2 ^ k) v) = (2 ^ k)%nat)
    by (rewrite length_skipn; lia).
  pose proof (IH _ Ha). pose proof (IH _ Hb).
  rewrite length_app, !p16_vzip_length by lia. lia.
Qed.

(* Tribonacci exponent f_k matching sqrt(2^k) for k in 0..5:
   k=0 -> 0 (T^0=1), k=1,2 -> 1 (T^1~1.84), k=3,4 -> 2 (T^2~3.38), k=5 -> 3 (T^3~6.22). *)
Definition had_trib_exp (k : nat) : Z :=
  match k with
  | O => 0
  | 1%nat | 2%nat => 1
  | 3%nat | 4%nat => 2
  | _ => 3
  end.

(* PTLF16 codes for the residual factor T^(2*f_k) / 2^k for k in 0..5.
   Multiplying once on forward (or folding into the block scale) makes the
   symmetric T^(-f_k) forward and inverse FWHT compose to the identity. *)
Definition had_trib_corr_code (k : nat) : Z :=
  match k with
  | O     => 16384  (* 1.000000 = T^0 / 1  *)
  | 1%nat => 16595  (* 1.691488 = T^2 / 2  *)
  | 2%nat => 16297  (* 0.845744 = T^2 / 4  *)
  | 3%nat => 16515  (* 1.430566 = T^4 / 8  *)
  | 4%nat => 16224  (* 0.715283 = T^4 / 16 *)
  | _     => 16448  (* 1.209892 = T^6 / 32 *)
  end.

(* Forward 2^k Hadamard: symmetric FWHT + tribonacci rung shift -f_k (zero mul!). *)
Definition p16_rot_pow2 (k : nat) (v : list Z) : list Z :=
  let fk := had_trib_exp k in
  map (p16_shift_rung (- fk)) (p16_fwht k v).

(* Inverse 2^k Hadamard: FWHT -> shift by -f_k rungs -> fold T^(2*f_k)/2^k.
   Only needed when materializing dequantized weights; mulmat stays rotated. *)
Definition p16_irot_pow2 (k : nat) (v : list Z) : list Z :=
  let fk := had_trib_exp k in
  let cc := had_trib_corr_code k in
  map (fun c => p16_mul cc (p16_shift_rung (- fk) c)) (p16_fwht k v).

Lemma p16_rot_pow2_length : forall k v,
  length v = (2 ^ k)%nat -> length (p16_rot_pow2 k v) = (2 ^ k)%nat.
Proof.
  intros k v H. unfold p16_rot_pow2. rewrite length_map.
  apply p16_fwht_length, H.
Qed.

Lemma p16_irot_pow2_length : forall k v,
  length v = (2 ^ k)%nat -> length (p16_irot_pow2 k v) = (2 ^ k)%nat.
Proof.
  intros k v H. unfold p16_irot_pow2. rewrite length_map.
  apply p16_fwht_length, H.
Qed.

(* Chunked rotation over any list of chunk exponents ks (from chunk_exps n). *)
Fixpoint p16_crot_ks (ks : list nat) (v : list Z) : list Z :=
  match ks with
  | [] => v
  | k :: ks' => p16_rot_pow2 k (firstn (2 ^ k) v) ++ p16_crot_ks ks' (skipn (2 ^ k) v)
  end.

Fixpoint p16_cirot_ks (ks : list nat) (v : list Z) : list Z :=
  match ks with
  | [] => v
  | k :: ks' => p16_irot_pow2 k (firstn (2 ^ k) v) ++ p16_cirot_ks ks' (skipn (2 ^ k) v)
  end.

(* Non-padded block rotation and inverse rotation for any length n <= 32. *)
Definition p16_block_rot (v : list Z) : list Z :=
  p16_crot_ks (chunk_exps (length v)) v.

Definition p16_block_irot (v : list Z) : list Z :=
  p16_cirot_ks (chunk_exps (length v)) v.

Lemma p16_crot_ks_length : forall ks v,
  length v = span ks -> length (p16_crot_ks ks v) = length v.
Proof.
  induction ks as [|k ks IH]; intros v H; cbn [p16_crot_ks]; [reflexivity|].
  simpl in H.
  rewrite length_app, p16_rot_pow2_length by (rewrite length_firstn; lia).
  rewrite IH by (rewrite length_skipn; lia).
  rewrite length_skipn. lia.
Qed.

Lemma p16_cirot_ks_length : forall ks v,
  length v = span ks -> length (p16_cirot_ks ks v) = length v.
Proof.
  induction ks as [|k ks IH]; intros v H; cbn [p16_cirot_ks]; [reflexivity|].
  simpl in H.
  rewrite length_app, p16_irot_pow2_length by (rewrite length_firstn; lia).
  rewrite IH by (rewrite length_skipn; lia).
  rewrite length_skipn. lia.
Qed.

Theorem p16_block_rot_length : forall v,
  (length v <= 32)%nat -> length (p16_block_rot v) = length v.
Proof.
  intros v Hv. unfold p16_block_rot.
  apply p16_crot_ks_length. symmetry. apply chunk_span, Hv.
Qed.

Theorem p16_block_irot_length : forall v,
  (length v <= 32)%nat -> length (p16_block_irot v) = length v.
Proof.
  intros v Hv. unfold p16_block_irot.
  apply p16_cirot_ks_length. symmetry. apply chunk_span, Hv.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. B-bit tribonacci + mantissa subcodes (B in 7..2)                   *)
(* --------------------------------------------------------------------- *)

(* Valid magnitude bit-widths B in {2, 3, 4, 5, 6, 7} (+ 1 sign bit -> 3..8 bpw).
   4-rung tribonacci window = 4 * RUNGS16 = 1024 PTLF16 code steps:
   - 2 bits select the relative rung in {0, 1, 2, 3}
   - (B - 2) bits select the linear mantissa subdivision inside that rung
   - step stride in PTLF16 code space is 2^(10 - B) = 2^(8 - (B - 2)):
       B=7 -> stride 8   (32 mantissa steps/rung, 127 nonzero levels)
       B=6 -> stride 16  (16 mantissa steps/rung,  63 nonzero levels)
       B=5 -> stride 32  ( 8 mantissa steps/rung,  31 nonzero levels)
       B=4 -> stride 64  ( 4 mantissa steps/rung,  15 nonzero levels)
       B=3 -> stride 128 ( 2 mantissa steps/rung,   7 nonzero levels)
       B=2 -> stride 256 ( 1 mantissa step/rung,    3 nonzero levels) *)

Definition M32_WINDOW_RUNGS : Z := 4.
Definition M32_WINDOW_STEPS : Z := M32_WINDOW_RUNGS * RUNGS16. (* 1024 *)

Definition valid_bpw (B : Z) : Prop := 2 <= B <= 7.

Definition m32_levels (B : Z) : Z := 2 ^ B - 1.
Definition m32_stride (B : Z) : Z := 2 ^ (10 - B).

(* Decompose a nonzero subcode j in [1 .. 2^B - 1] into its 2-bit relative
   rung displacement (0..3) and (B - 2)-bit mantissa offset. *)
Definition m32_sub_rung (B j : Z) : Z :=
  let idx := m32_levels B - j in idx / (2 ^ (B - 2)).

Definition m32_sub_mant (B j : Z) : Z :=
  let idx := m32_levels B - j in idx mod (2 ^ (B - 2)).

Lemma m32_stride_pos : forall B, valid_bpw B -> 0 < m32_stride B.
Proof.
  intros B HB. unfold valid_bpw, m32_stride in *.
  apply Z.pow_pos_nonneg; lia.
Qed.

Lemma m32_levels_pos : forall B, valid_bpw B -> 3 <= m32_levels B.
Proof.
  intros B HB. unfold valid_bpw, m32_levels in *.
  assert (2 ^ 2 <= 2 ^ B) by (apply Z.pow_le_mono_r; lia).
  change (2 ^ 2) with 4 in H. lia.
Qed.

(* Rung + mantissa split of subcode j reconstructs the exact PTLF16 delta. *)
Theorem m32_sub_split : forall B j,
  valid_bpw B ->
  1 <= j <= m32_levels B ->
  (m32_levels B - j) * m32_stride B
  = m32_sub_rung B j * RUNGS16 + m32_sub_mant B j * m32_stride B.
Proof.
  intros B j HB Hj.
  unfold m32_sub_rung, m32_sub_mant, m32_stride, RUNGS16, valid_bpw in *.
  set (idx := m32_levels B - j).
  assert (Hm : 0 < 2 ^ (B - 2)) by (apply Z.pow_pos_nonneg; lia).
  pose proof (Z.div_mod idx (2 ^ (B - 2)) ltac:(lia)) as Hdm.
  assert (Hpow : 2 ^ (B - 2) * 2 ^ (10 - B) = 256).
  { rewrite <- Z.pow_add_r by lia.
    replace (B - 2 + (10 - B)) with 8 by lia. reflexivity. }
  transitivity ((2 ^ (B - 2) * (idx / 2 ^ (B - 2)) + idx mod 2 ^ (B - 2)) * 2 ^ (10 - B)).
  - f_equal. exact Hdm.
  - rewrite Z.mul_add_distr_r.
    replace (2 ^ (B - 2) * (idx / 2 ^ (B - 2)) * 2 ^ (10 - B))
       with ((idx / 2 ^ (B - 2)) * (2 ^ (B - 2) * 2 ^ (10 - B))) by ring.
    rewrite Hpow. ring.
Qed.

(* Every nonzero subcode sits inside the 4-rung (0..3) tribonacci window. *)
Theorem m32_sub_rung_range : forall B j,
  valid_bpw B ->
  1 <= j <= m32_levels B ->
  0 <= m32_sub_rung B j < M32_WINDOW_RUNGS.
Proof.
  intros B j HB Hj.
  unfold m32_sub_rung, m32_levels, M32_WINDOW_RUNGS, valid_bpw in *.
  assert (Hm : 0 < 2 ^ (B - 2)) by (apply Z.pow_pos_nonneg; lia).
  assert (H4 : 2 ^ B = 4 * 2 ^ (B - 2)).
  { replace B with (2 + (B - 2)) at 1 by lia.
    rewrite Z.pow_add_r by lia. reflexivity. }
  split.
  - apply Z.div_pos; lia.
  - apply Z.div_lt_upper_bound; lia.
Qed.

(* Quantize one PTLF16 code c relative to unsigned PTLF16 block max scale s_B. *)
Record m32_elem : Type := mk_m32_elem {
  m32_neg : bool;
  m32_mag : Z
}.

Definition m32_quant_elem (B s_B c : Z) : m32_elem :=
  let r := code_r c in
  if orb (s_B <=? 0) (r =? 0) then mk_m32_elem false 0
  else
    let delta := if s_B <=? r then 0 else s_B - r in
    let idx   := div_rnd delta (m32_stride B) in
    let lvls  := m32_levels B in
    if lvls <=? idx then mk_m32_elem false 0
    else mk_m32_elem (code_neg c) (lvls - idx).

(* Dequantize one (sign, B-bit subcode) element back to a PTLF16 code. *)
Definition m32_dequant_elem (B s_B : Z) (q : m32_elem) : Z :=
  if orb (s_B <=? 0) (m32_mag q <=? 0) then 0
  else
    let lvls := m32_levels B in
    let j    := if lvls <? m32_mag q then lvls else m32_mag q in
    let r'   := s_B - (lvls - j) * m32_stride B in
    let rc   := if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r' in
    if m32_neg q then Z.lor SIGN16 rc else rc.

Theorem m32_quant_elem_bounds : forall B s_B c,
  valid_bpw B ->
  0 <= m32_mag (m32_quant_elem B s_B c) <= m32_levels B.
Proof.
  intros B s_B c HB. unfold m32_quant_elem.
  destruct (orb (s_B <=? 0) (code_r c =? 0)); simpl;
    [pose proof (m32_levels_pos B HB); lia|].
  set (delta := if s_B <=? code_r c then 0 else s_B - code_r c).
  assert (Hd0 : 0 <= delta) by (unfold delta; destruct (Z.leb_spec s_B (code_r c)); lia).
  pose proof (m32_stride_pos B HB) as Hs.
  assert (Hidx0 : 0 <= div_rnd delta (m32_stride B)).
  { unfold div_rnd. apply Z.div_pos; lia. }
  destruct (Z.leb_spec (m32_levels B) (div_rnd delta (m32_stride B))); simpl;
    [pose proof (m32_levels_pos B HB); lia|].
  lia.
Qed.

(* At the block maximum (code_r c = s_B), subcode is the top level 2^B - 1
   and dequantization recovers c with ZERO quantization error! *)
Theorem m32_block_max_exact : forall B c,
  valid_bpw B ->
  1 <= code_r c <= CODE_MAX16 ->
  m32_dequant_elem B (code_r c) (m32_quant_elem B (code_r c) c)
  = (if code_neg c then Z.lor SIGN16 (code_r c) else code_r c).
Proof.
  intros B c HB Hr.
  unfold m32_quant_elem.
  replace (orb (code_r c <=? 0) (code_r c =? 0)) with false
    by (destruct (Z.leb_spec (code_r c) 0); [lia|];
        destruct (Z.eqb_spec (code_r c) 0); [lia|]; reflexivity).
  rewrite Z.leb_refl.
  assert (H0 : div_rnd 0 (m32_stride B) = 0).
  { unfold div_rnd. pose proof (m32_stride_pos B HB).
    apply Z.div_small; lia. }
  rewrite H0, Z.sub_0_r.
  pose proof (m32_levels_pos B HB) as Hlv.
  replace (m32_levels B <=? 0) with false by (symmetry; apply Z.leb_gt; lia).
  unfold m32_dequant_elem; simpl.
  replace (orb (code_r c <=? 0) (m32_levels B <=? 0)) with false
    by (destruct (Z.leb_spec (code_r c) 0); [lia|];
        destruct (Z.leb_spec (m32_levels B) 0); [lia|]; reflexivity).
  replace (m32_levels B <? m32_levels B) with false by (symmetry; apply Z.ltb_irrefl).
  rewrite Z.sub_diag, Z.mul_0_l, Z.sub_0_r.
  replace (if code_r c <? 1 then 1 else if CODE_MAX16 <? code_r c then CODE_MAX16 else code_r c)
     with (code_r c)
     by (unfold CODE_MAX16 in *;
         destruct (Z.ltb_spec (code_r c) 1); [lia|];
         destruct (Z.ltb_spec 32767 (code_r c)); lia).
  reflexivity.
Qed.

(* Inside the 4-rung window, the PTLF16 code error of m32_quant_elem is at
   most m32_stride B / 2 (half a subcode step). *)
Theorem m32_subcode_half_step : forall B s_B r,
  valid_bpw B ->
  1 <= r <= s_B ->
  s_B <= CODE_MAX16 ->
  div_rnd (s_B - r) (m32_stride B) < m32_levels B ->
  2 * Z.abs (code_r (m32_dequant_elem B s_B (m32_quant_elem B s_B r)) - r)
  <= m32_stride B.
Proof.
  intros B s_B r HB Hr HsB Hwin.
  assert (Hr_bnd : 1 <= r <= 32767) by (unfold CODE_MAX16 in *; lia).
  assert (Hcr : code_r r = r).
  { unfold code_r, CODE_MAX16.
    replace 32767 with (Z.ones 15) by reflexivity.
    rewrite Z.land_ones by lia.
    apply Z.mod_small. change (2 ^ 15) with 32768; lia. }
  assert (Hcn : code_neg r = false).
  { unfold code_neg, SIGN16.
    replace 32768 with (2 ^ 15) by reflexivity.
    assert (Z.land r (2 ^ 15) = 0).
    { apply Z.bits_inj. intro m. rewrite Z.land_spec, Z.bits_0.
      destruct (Z.eq_dec m 15) as [->|];
        [|rewrite Z.pow2_bits_false by lia; apply Bool.andb_false_r].
      assert (Z.testbit r 15 = false).
      { apply Z.bits_above_log2; [lia|].
        apply Z.log2_lt_pow2; [lia|]. change (2 ^ 15) with 32768; lia. }
      rewrite H. reflexivity. }
    rewrite H. reflexivity. }
  set (idx := div_rnd (s_B - r) (m32_stride B)) in *.
  pose proof (m32_stride_pos B HB) as Hst.
  assert (Hidx0 : 0 <= idx) by (unfold idx, div_rnd; apply Z.div_pos; lia).
  pose proof (Z.div_mod (2 * (s_B - r) + m32_stride B) (2 * m32_stride B) ltac:(lia)) as Hdm.
  pose proof (Z.mod_pos_bound (2 * (s_B - r) + m32_stride B) (2 * m32_stride B) ltac:(lia)) as Hmd.
  change ((2 * (s_B - r) + m32_stride B) / (2 * m32_stride B)) with idx in Hdm.
  remember (s_B - idx * m32_stride B) as r' eqn:Heqr'.
  assert (Hbnd : 2 * Z.abs (r' - r) <= m32_stride B) by nia.
  assert (Hr'hi : r' <= CODE_MAX16) by nia.
  set (r_hat := m32_dequant_elem B s_B (m32_quant_elem B s_B r)).
  assert (Hrh : r_hat = (if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r')).
  { unfold r_hat, m32_quant_elem. rewrite Hcr, Hcn.
    replace (orb (s_B <=? 0) (r =? 0)) with false
      by (destruct (Z.leb_spec s_B 0); [lia|];
          destruct (Z.eqb_spec r 0); [lia|]; reflexivity).
    replace (if s_B <=? r then 0 else s_B - r) with (s_B - r)
      by (destruct (Z.leb_spec s_B r); lia).
    fold idx.
    replace (m32_levels B <=? idx) with false by (symmetry; apply Z.leb_gt; lia).
    unfold m32_dequant_elem; simpl.
    replace (orb (s_B <=? 0) (m32_levels B - idx <=? 0)) with false
      by (destruct (Z.leb_spec s_B 0); [lia|];
          destruct (Z.leb_spec (m32_levels B - idx) 0); [lia|]; reflexivity).
    replace (m32_levels B <? m32_levels B - idx) with false
      by (symmetry; apply Z.ltb_ge; lia).
    replace (m32_levels B - (m32_levels B - idx)) with idx by lia.
    rewrite <- Heqr'. reflexivity. }
  fold r_hat. rewrite Hrh.
  destruct (Z.ltb_spec r' 1) as [Hlt1|Hge1].
  - replace (code_r 1) with 1 by reflexivity.
    clear Heqr' Hrh r_hat. lia.
  - replace (if CODE_MAX16 <? r' then CODE_MAX16 else r') with r'
      by (unfold CODE_MAX16 in *; destruct (Z.ltb_spec 32767 r'); lia).
    assert (Hr'_bnd : 1 <= r' <= 32767) by (unfold CODE_MAX16 in *; lia).
    assert (Hcr' : code_r r' = r').
    { unfold code_r, CODE_MAX16.
      replace 32767 with (Z.ones 15) by reflexivity.
      rewrite Z.land_ones by lia.
      apply Z.mod_small. change (2 ^ 15) with 32768; lia. }
    rewrite Hcr'. exact Hbnd.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. Complete m32 block record and block quant / dequant                *)
(* --------------------------------------------------------------------- *)

Fixpoint p16_max_r (v : list Z) : Z :=
  match v with
  | [] => 0
  | c :: v' => Z.max (code_r c) (p16_max_r v')
  end.

Lemma p16_max_r_nonneg : forall v, 0 <= p16_max_r v.
Proof.
  induction v as [|c v IH]; simpl; [lia|].
  unfold code_r, CODE_MAX16.
  assert (0 <= Z.land c 32767) by (apply Z.land_nonneg; right; lia).
  lia.
Qed.

Lemma p16_max_r_le_max : forall v, p16_max_r v <= CODE_MAX16.
Proof.
  induction v as [|c v IH]; simpl; [unfold CODE_MAX16; lia|].
  apply Z.max_lub; [|exact IH].
  unfold code_r, CODE_MAX16.
  replace (Z.land c 32767) with (Z.land c (Z.ones 15)) by reflexivity.
  rewrite Z.land_ones by lia.
  pose proof (Z.mod_pos_bound c (2 ^ 15) ltac:(lia)) as Hmod.
  change (2 ^ 15) with 32768 in *. lia.
Qed.

Lemma p16_max_r_ub : forall v c, In c v -> code_r c <= p16_max_r v.
Proof.
  induction v as [|a v IH]; intros c Hin; simpl in *; [ contradiction |].
  destruct Hin as [->|Hin].
  - apply Z.le_max_l.
  - apply Z.le_trans with (p16_max_r v); [apply IH, Hin | apply Z.le_max_r].
Qed.

(* An m32 block holds its unsigned PTLF16 block scale s_B and 1..32 quantized
   elements (each 1 sign bit + B magnitude bits). *)
Record m32_block : Type := mk_m32_block {
  m32_scale : Z;
  m32_qs    : list m32_elem
}.

(* Quantize an ALREADY-ROTATED list of 1..32 PTLF16 coefficients. *)
Definition m32_quant_rot (B : Z) (rot_v : list Z) : m32_block :=
  let s_B := p16_max_r rot_v in
  mk_m32_block s_B (map (m32_quant_elem B s_B) rot_v).

(* Dequantize an m32_block back to rotated PTLF16 coefficients. *)
Definition m32_dequant_rot (B : Z) (blk : m32_block) : list Z :=
  map (m32_dequant_elem B (m32_scale blk)) (m32_qs blk).

(* Full standalone m32 block quantize (rotate -> block-max quantize)
   and dequantize (block dequantize -> inverse rotate). *)
Definition m32_quant (B : Z) (v : list Z) : m32_block :=
  m32_quant_rot B (p16_block_rot v).

Definition m32_dequant (B : Z) (blk : m32_block) : list Z :=
  p16_block_irot (m32_dequant_rot B blk).

Theorem m32_quant_rot_length : forall B rot_v,
  length (m32_qs (m32_quant_rot B rot_v)) = length rot_v.
Proof. intros. unfold m32_quant_rot; simpl. apply length_map. Qed.

Theorem m32_dequant_rot_length : forall B blk,
  length (m32_dequant_rot B blk) = length (m32_qs blk).
Proof. intros. unfold m32_dequant_rot. apply length_map. Qed.

Theorem m32_roundtrip_length : forall B v,
  (length v <= 32)%nat -> length (m32_dequant B (m32_quant B v)) = length v.
Proof.
  intros B v Hv. unfold m32_dequant, m32_quant.
  assert (Hrl : length (p16_block_rot v) = length v)
    by (apply p16_block_rot_length, Hv).
  assert (Hdl : length (m32_dequant_rot B (m32_quant_rot B (p16_block_rot v))) = length v)
    by (rewrite m32_dequant_rot_length, m32_quant_rot_length; exact Hrl).
  rewrite p16_block_irot_length by lia. exact Hdl.
Qed.

Theorem m32_scale_range : forall B v,
  0 <= m32_scale (m32_quant B v) <= CODE_MAX16.
Proof.
  intros B v. unfold m32_quant, m32_quant_rot; simpl.
  split; [apply p16_max_r_nonneg | apply p16_max_r_le_max].
Qed.
