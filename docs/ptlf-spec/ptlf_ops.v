(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_ops.v -- Transformer ops in pure PTLF16 / max-m8 log-float       *)
(*               (no 32-bit float or 32-bit accumulation).               *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Residual Add (PTLF16 vector + rotated m32 domain via linearity)  *)
(*   2. ReLU (sign-bit mask)                                             *)
(*   3. Log-domain sqrt / rsqrt (halving/negating biased exponent)       *)
(*   4. RMSNorm and LayerNorm (using log-domain rsqrt + PTLF16 ops)      *)
(*   5. Log-domain exp, sigmoid, SiLU, SwiGLU, and Softmax               *)
(*   6. Triangle-ratio RoPE (right-triangle legs (a,b) -> cos, sin in    *)
(*      PTLF16 via p16_sqrt, plus half-angle Weierstrass triangle)       *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Residual Add (PTLF16 and rotated m32 domain, max m8 = B <= 7)      *)
(* --------------------------------------------------------------------- *)

Definition p16_res_add (x y : list Z) : list Z :=
  p16_vzip p16_add x y.

Theorem p16_res_add_length : forall x y,
  length x = length y -> length (p16_res_add x y) = length x.
Proof. intros x y H. unfold p16_res_add. apply p16_vzip_length, H. Qed.

Theorem p16_res_add_comm : forall x y,
  p16_res_add x y = p16_res_add y x.
Proof.
  intro x. unfold p16_res_add.
  induction x as [|a x IH]; intros [|b y]; simpl; try reflexivity.
  f_equal; [apply p16_add_comm | apply IH].
Qed.

(* Rotated-domain residual add on quantized m32 activations (max m8):
   by Hadamard linearity H(x + y) = H(x) + H(y), add rotated blocks
   directly via p16_add (no inverse Hadamard), then re-quantize at B<=7. *)
Definition m32_rot_res_add (B_out : Z) (qx qy : ptlf_quant_act) : ptlf_quant_act :=
  let rx := p16_act_rot_coeffs qx in
  let ry := p16_act_rot_coeffs qy in
  let rot_sum := map (fun '(bx, by_) => p16_vzip p16_add bx by_) (combine rx ry) in
  let q_blks  := map (m32_quant_rot B_out) rot_sum in
  let rhat    := map (m32_dequant_rot B_out) q_blks in
  let res     := map (fun '(a, b) => p16_vzip p16_sub a b) (combine rot_sum rhat) in
  let n_cols  := fold_left Nat.add (map (@length Z) rot_sum) 0%nat in
  let corr    := m32_quant_rot CORR_BPW (mean_residual_vec n_cols res) in
  mk_ptlf_quant_act B_out q_blks corr.

Open Scope R_scope.

(* Hadamard linearity for addition: underlies rotated-domain residual add. *)
Theorem rot_vadd : forall k u w,
  length u = (2 ^ k)%nat -> length w = (2 ^ k)%nat ->
  rot k (vadd u w) = vadd (rot k u) (rot k w).
Proof.
  intros k u w Hu Hw. unfold rot.
  rewrite fwht_vadd by assumption. apply vscale_vadd.
Qed.

Theorem crot_vadd : forall ks u w,
  length u = span ks -> length w = span ks ->
  crot ks (vadd u w) = vadd (crot ks u) (crot ks w).
Proof.
  induction ks as [|k ks IH]; intros u w Hu Hw; cbn [crot]; [reflexivity|].
  simpl in Hu, Hw.
  rewrite firstn_vzip, skipn_vzip.
  rewrite rot_vadd by (rewrite length_firstn; lia).
  rewrite IH by (rewrite length_skipn; lia).
  rewrite vzip_app; [reflexivity|].
  rewrite !rot_length by (rewrite length_firstn; lia). reflexivity.
Qed.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 2. ReLU (sign-bit mask in PTLF16)                                     *)
(* --------------------------------------------------------------------- *)

Definition p16_relu (c : Z) : Z :=
  if code_neg c then 0 else Z.land c 65535.

Definition p16_relu_vec (v : list Z) : list Z :=
  map p16_relu v.

Theorem p16_relu_zero : p16_relu 0 = 0.
Proof. reflexivity. Qed.

Theorem p16_relu_decode : forall c,
  decode (p16_relu c) = Rmax 0 (decode c).
Proof.
  intro c. unfold p16_relu, decode.
  destruct (code_neg c) eqn:Hneg.
  - replace (code_r 0 =? 0) with true by reflexivity.
    destruct (Z.eqb_spec (code_r c) 0) as [Hz|Hnz].
    + symmetry. apply Rmax_left. lra.
    + pose proof (p16_mag_pos (code_r c - BIAS16)).
      symmetry. apply Rmax_left. lra.
  - assert (Hcr : code_r (Z.land c 65535) = code_r c).
    { unfold code_r, CODE_MAX16. rewrite <- Z.land_assoc.
      replace (Z.land 65535 32767) with 32767 by reflexivity. reflexivity. }
    assert (Hcn : code_neg (Z.land c 65535) = code_neg c).
    { unfold code_neg, SIGN16. rewrite <- Z.land_assoc.
      replace (Z.land 65535 32768) with 32768 by reflexivity. reflexivity. }
    rewrite Hcr, Hcn, Hneg.
    destruct (Z.eqb_spec (code_r c) 0) as [Hz|Hnz].
    + symmetry. apply Rmax_left. lra.
    + pose proof (p16_mag_pos (code_r c - BIAS16)).
      symmetry. apply Rmax_right. lra.
Qed.

Theorem p16_relu_idemp : forall c,
  p16_relu (p16_relu c) = p16_relu c.
Proof.
  intro c. unfold p16_relu.
  destruct (code_neg c) eqn:Hneg; [reflexivity|].
  assert (Hcn : code_neg (Z.land c 65535) = false).
  { unfold code_neg, SIGN16 in *. rewrite <- Z.land_assoc.
    replace (Z.land 65535 32768) with 32768 by reflexivity. exact Hneg. }
  rewrite Hcn, <- Z.land_assoc.
  replace (Z.land 65535 65535) with 65535 by reflexivity. reflexivity.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Log-domain sqrt / rsqrt (halving/negating biased exponent)         *)
(* --------------------------------------------------------------------- *)

(* In PTLF16 log-float, T^q * (1 + k*(T-1)/256) has biased exponent
   e = q * 256 + k.  sqrt halves e via floor division by 2:
     - even q = 2*m   -> q' = m, k' = k / 2
     - odd  q = 2*m+1 -> q' = m, k' = (k + 256) / 2
   which is literally e' = e / 2 (Z.div e 2)!
   rsqrt negates the halved exponent: e' = - (e / 2).
   Zero Newton iterations, zero 32-bit accumulation. *)
Definition p16_sqrt (c : Z) : Z :=
  let r := code_r c in
  if orb (r =? 0) (code_neg c) then 0
  else
    let e' := (r - BIAS16) / 2 in
    let r' := BIAS16 + e' in
    if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r'.

Definition p16_rsqrt (c : Z) : Z :=
  let r := code_r c in
  if orb (r =? 0) (code_neg c) then 0
  else
    let e' := - ((r - BIAS16) / 2) in
    let r' := BIAS16 + e' in
    if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r'.

Theorem p16_sqrt_one : p16_sqrt BIAS16 = BIAS16.
Proof. vm_compute. reflexivity. Qed.

Theorem p16_rsqrt_one : p16_rsqrt BIAS16 = BIAS16.
Proof. vm_compute. reflexivity. Qed.

Theorem p16_sqrt_T2 : p16_sqrt (BIAS16 + 2 * RUNGS16) = BIAS16 + RUNGS16.
Proof. vm_compute. reflexivity. Qed.

Theorem p16_rsqrt_T2 : p16_rsqrt (BIAS16 + 2 * RUNGS16) = BIAS16 - RUNGS16.
Proof. vm_compute. reflexivity. Qed.

Lemma clamp16_code_r : forall r',
  1 <= code_r (if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r') <= CODE_MAX16.
Proof.
  intro r'.
  set (rc := if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r').
  assert (Hrc : 1 <= rc <= CODE_MAX16).
  { unfold rc, CODE_MAX16.
    destruct (Z.ltb_spec r' 1); [lia|]; destruct (Z.ltb_spec 32767 r'); lia. }
  unfold code_r, CODE_MAX16 in *.
  assert (Hlt : rc < 32768) by lia.
  replace (Z.land rc 32767) with (Z.land rc (Z.ones 15)) by reflexivity.
  rewrite Z.land_ones, Z.mod_small by (try lia; change (2 ^ 15) with 32768; lia).
  exact Hrc.
Qed.

Theorem p16_sqrt_pos : forall c,
  code_r c <> 0 -> code_neg c = false ->
  1 <= code_r (p16_sqrt c) <= CODE_MAX16.
Proof.
  intros c Hnz Hpos. unfold p16_sqrt.
  replace (orb (code_r c =? 0) (code_neg c)) with false
    by (destruct (Z.eqb_spec (code_r c) 0); [lia|]; rewrite Hpos; reflexivity).
  apply clamp16_code_r.
Qed.

Theorem p16_rsqrt_pos : forall c,
  code_r c <> 0 -> code_neg c = false ->
  1 <= code_r (p16_rsqrt c) <= CODE_MAX16.
Proof.
  intros c Hnz Hpos. unfold p16_rsqrt.
  replace (orb (code_r c =? 0) (code_neg c)) with false
    by (destruct (Z.eqb_spec (code_r c) 0); [lia|]; rewrite Hpos; reflexivity).
  apply clamp16_code_r.
Qed.

(* --------------------------------------------------------------------- *)
(* 4. RMSNorm and LayerNorm (log-domain rsqrt + PTLF16 ops)              *)
(* --------------------------------------------------------------------- *)

Definition p16_sum (v : list Z) : Z :=
  fold_left p16_add v 0.

Definition p16_mean (v : list Z) : Z :=
  match v with
  | [] => 0
  | _ => p16_div (p16_sum v) (p16_of_pos_int (Z.of_nat (length v)))
  end.

Definition p16_rmsnorm (eps : Z) (gamma x : list Z) : list Z :=
  let sqs     := map (fun v => p16_mul v v) x in
  let mean_sq := p16_mean sqs in
  let inv_rms := p16_rsqrt (p16_add mean_sq eps) in
  map (fun '(xi, gi) => p16_mul gi (p16_mul xi inv_rms)) (combine x gamma).

Definition p16_layernorm (eps : Z) (gamma beta x : list Z) : list Z :=
  let mu      := p16_mean x in
  let xc      := map (fun xi => p16_sub xi mu) x in
  let var     := p16_mean (map (fun v => p16_mul v v) xc) in
  let inv_std := p16_rsqrt (p16_add var eps) in
  map (fun '(xci, (gi, bi)) => p16_add bi (p16_mul gi (p16_mul xci inv_std)))
      (combine xc (combine gamma beta)).

Theorem p16_rmsnorm_length : forall eps gamma x,
  length gamma = length x ->
  length (p16_rmsnorm eps gamma x) = length x.
Proof.
  intros eps gamma x Hlen. unfold p16_rmsnorm.
  rewrite length_map, length_combine, Hlen. lia.
Qed.

Theorem p16_layernorm_length : forall eps gamma beta x,
  length gamma = length x -> length beta = length x ->
  length (p16_layernorm eps gamma beta x) = length x.
Proof.
  intros eps gamma beta x Hg Hb. unfold p16_layernorm.
  rewrite length_map, length_combine, length_map, length_combine, Hg, Hb. lia.
Qed.

(* --------------------------------------------------------------------- *)
(* 5. Log-domain exp, sigmoid, SiLU, SwiGLU, and Softmax                 *)
(* --------------------------------------------------------------------- *)

(* PTLF16 code for 1 / ln(T) ~ 1.642579 (nearest to 1.641018 = BIAS16 + 196). *)
Definition INV_LN_T16 : Z := 16580.

(* Convert a PTLF16 code t = x / ln(T) into a biased PTLF16 exponent
   for exp(x) = T^(x / ln T), using small Z[T] power tpow q_t (no 32-bit acc). *)
Definition p16_exp (c : Z) : Z :=
  let r := code_r c in
  if r =? 0 then ONE16
  else
    let t  := p16_mul c INV_LN_T16 in
    let rt := code_r t in
    if rt =? 0 then ONE16
    else
      let neg := code_neg t in
      let et  := rt - BIAS16 in
      let qt  := p16_q et in
      let kt  := p16_k et in
      if 7 <=? qt then (if neg then 1 else CODE_MAX16)
      else
        (* For qt <= 6, |t| < T^7 ~ 71; zt_fp(tpow qt * mant) / 2^30 is in [0, 18176] *)
        let u   := zt_mul (tpow qt) (p16_mant_zt kt) in
        let de  := div_rnd (zt_fp u) FP_ONE in
        let r'  := if neg then BIAS16 - de else BIAS16 + de in
        if r' <? 1 then 1 else if CODE_MAX16 <? r' then CODE_MAX16 else r'.

Definition p16_sigmoid (c : Z) : Z :=
  p16_div ONE16 (p16_add ONE16 (p16_exp (p16_neg c))).

Definition p16_silu (c : Z) : Z :=
  p16_mul c (p16_sigmoid c).

Definition p16_swiglu (gate up : Z) : Z :=
  p16_mul (p16_silu gate) up.

(* Signed PTLF16 comparison and max for max-subtracted softmax. *)
Definition p16_le_signed (a b : Z) : bool :=
  let ra := code_r a in
  let rb := code_r b in
  if ra =? 0 then orb (negb (code_neg b)) (rb =? 0)
  else if rb =? 0 then code_neg a
  else
    match code_neg a, code_neg b with
    | true, false => true
    | false, true => false
    | true, true  => rb <=? ra
    | false, false => ra <=? rb
    end.

Definition p16_max_signed (a b : Z) : Z :=
  if p16_le_signed a b then b else a.

Definition p16_vec_max (v : list Z) : Z :=
  match v with
  | [] => 0
  | x :: xs => fold_left p16_max_signed xs x
  end.

Definition p16_softmax (v : list Z) : list Z :=
  let m    := p16_vec_max v in
  let exps := map (fun x => p16_exp (p16_sub x m)) v in
  let s    := p16_sum exps in
  map (fun e => p16_div e s) exps.

Theorem p16_exp_zero : p16_exp 0 = ONE16.
Proof. reflexivity. Qed.

Theorem p16_silu_zero : p16_silu 0 = 0.
Proof. vm_compute. reflexivity. Qed.

Theorem p16_exp_pos : forall c,
  1 <= code_r (p16_exp c) <= CODE_MAX16.
Proof.
  intro c. unfold p16_exp.
  destruct (code_r c =? 0); [vm_compute; split; discriminate|].
  set (t := p16_mul c INV_LN_T16).
  destruct (code_r t =? 0); [vm_compute; split; discriminate|].
  destruct (7 <=? p16_q (code_r t - BIAS16)).
  - destruct (code_neg t); vm_compute; split; discriminate.
  - apply clamp16_code_r.
Qed.

Theorem p16_softmax_length : forall v,
  length (p16_softmax v) = length v.
Proof. intro v. unfold p16_softmax. rewrite !length_map. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 6. Triangle-ratio RoPE (right-triangle (a, b) & half-angle slope t)   *)
(* --------------------------------------------------------------------- *)

(* Convert a standard angle given by right-triangle legs (a, b) in PTLF16
   to (cos, sin) in PTLF16 via log-domain p16_sqrt:
     h = sqrt(a^2 + b^2),  cos = a / h,  sin = b / h. *)
Definition p16_tri_cs (a b : Z) : Z * Z :=
  let h := p16_sqrt (p16_add (p16_mul a a) (p16_mul b b)) in
  (p16_div a h, p16_div b h).

(* Rational Weierstrass triangle from half-angle tangent t = tan(theta/2):
   legs (1 - t^2, 2t), hypotenuse (1 + t^2) -> zero sqrt needed. *)
Definition p16_weierstrass_cs (t : Z) : Z * Z :=
  let t2  := p16_mul t t in
  let hyp := p16_add ONE16 t2 in
  let two := p16_add ONE16 ONE16 in
  (p16_div (p16_sub ONE16 t2) hyp, p16_div (p16_mul two t) hyp).

Definition p16_rope_pair (cs : Z * Z) (x0 x1 : Z) : Z * Z :=
  let '(c, s) := cs in
  (p16_sub (p16_mul x0 c) (p16_mul x1 s),
   p16_add (p16_mul x0 s) (p16_mul x1 c)).

Fixpoint p16_rope (angles : list (Z * Z)) (x : list Z) : list Z :=
  match angles, x with
  | cs :: angs', x0 :: x1 :: xs' =>
      let '(y0, y1) := p16_rope_pair cs x0 x1 in
      y0 :: y1 :: p16_rope angs' xs'
  | _, _ => x
  end.

Theorem p16_rope_length : forall angles x,
  length (p16_rope angles x) = length x.
Proof.
  intro angles. induction angles as [|cs angs IH]; intros [|x0 [|x1 xs']];
    simpl; try reflexivity.
  destruct (p16_rope_pair cs x0 x1) as [y0 y1]. simpl.
  rewrite IH. reflexivity.
Qed.

Open Scope R_scope.

(* Real-valued Pythagorean identity for triangle-ratio (cos, sin) and
   exact 2D rotation norm invariance for RoPE. *)
Theorem tri_cs_unit_circle : forall a b,
  a * a + b * b <> 0 ->
  let h := sqrt (a * a + b * b) in
  (a / h) * (a / h) + (b / h) * (b / h) = 1.
Proof.
  intros a b Hnz. cbn zeta.
  assert (Hpos : 0 < a * a + b * b).
  { pose proof (Rle_0_sqr a). pose proof (Rle_0_sqr b).
    unfold Rsqr in *. lra. }
  assert (Hs : sqrt (a * a + b * b) * sqrt (a * a + b * b) = a * a + b * b)
    by (apply sqrt_def; lra).
  assert (Hsnz : sqrt (a * a + b * b) <> 0)
    by (intro E; rewrite E in Hs; lra).
  replace ((a / sqrt (a * a + b * b)) * (a / sqrt (a * a + b * b)) +
           (b / sqrt (a * a + b * b)) * (b / sqrt (a * a + b * b)))
     with ((a * a + b * b) / (sqrt (a * a + b * b) * sqrt (a * a + b * b)))
     by (field; exact Hsnz).
  rewrite Hs. field; exact Hnz.
Qed.

Theorem weierstrass_cs_unit_circle : forall t,
  ((1 - t * t) / (1 + t * t)) * ((1 - t * t) / (1 + t * t))
  + ((2 * t) / (1 + t * t)) * ((2 * t) / (1 + t * t)) = 1.
Proof.
  intro t. pose proof (Rle_0_sqr t) as Ht. unfold Rsqr in Ht.
  field. lra.
Qed.

Theorem rope_pair_norm_pres : forall c s x0 x1,
  c * c + s * s = 1 ->
  (x0 * c - x1 * s) * (x0 * c - x1 * s)
  + (x0 * s + x1 * c) * (x0 * s + x1 * c)
  = x0 * x0 + x1 * x1.
Proof.
  intros c s x0 x1 Hcs.
  replace ((x0 * c - x1 * s) * (x0 * c - x1 * s) + (x0 * s + x1 * c) * (x0 * s + x1 * c))
     with ((x0 * x0 + x1 * x1) * (c * c + s * s)) by ring.
  rewrite Hcs. ring.
Qed.

Open Scope Z_scope.

(* Concrete VM checks for log-domain ops *)
Example p16_ops_smoke :
  p16_relu (SIGN16 + BIAS16) = 0 /\
  p16_relu BIAS16 = BIAS16 /\
  p16_exp 0 = ONE16 /\
  p16_silu 0 = 0 /\
  p16_sqrt BIAS16 = BIAS16 /\
  p16_rsqrt (BIAS16 + 2 * RUNGS16) = BIAS16 - RUNGS16.
Proof. vm_compute. repeat split; reflexivity. Qed.
