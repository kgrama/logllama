(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_kernel.v -- Lane kernels for PTLF16 bit-level ops.               *)
(*                                                                       *)
(* A kernel is one expression over 16-bit lanes.  Each constructor is    *)
(* one SIMD instruction that AVX2, AVX-512BW, and NEON all have.         *)
(* ptlf_cprint.v prints the same expression as C for each ISA.           *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Kernel expression and its integer semantics                      *)
(*   2. Exhaustive check over all 65536 lane values                      *)
(*   3. Kernels: relu, neg, shift_rung, sqrt, rsqrt                      *)
(*   4. Each kernel equals its spec op on every 16-bit code              *)
(* ===================================================================== *)

From Stdlib Require Import Bool ZArith Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_mformats ptlf_ops.

Open Scope bool_scope.
Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Kernel expression                                                  *)
(* --------------------------------------------------------------------- *)

(* KX is the input lane, KP is one scalar parameter in every lane. *)
Inductive kexpr : Type :=
  | KX
  | KP
  | KConst  (z : Z)
  | KAnd    (a b : kexpr)
  | KOr     (a b : kexpr)
  | KXor    (a b : kexpr)
  | KAndNot (a b : kexpr)        (* ~a & b *)
  | KAdd    (a b : kexpr)        (* wrapping *)
  | KSub    (a b : kexpr)        (* wrapping *)
  | KAddSat (a b : kexpr)        (* signed saturating *)
  | KMaxS   (a b : kexpr)        (* signed max *)
  | KSra    (n : Z) (a : kexpr)  (* arithmetic shift right *)
  | KCmpEq  (a b : kexpr).       (* all ones if equal, else 0 *)

Definition W16 : Z := 65536.

(* A lane holds a value in [0, W16).  s16 is its signed view. *)
Definition u16 (z : Z) : Z := z mod W16.
Definition s16 (z : Z) : Z := if z <? 32768 then z else z - W16.
Definition sat16 (z : Z) : Z := Z.max (-32768) (Z.min 32767 z).

Fixpoint keval (e : kexpr) (x p : Z) : Z :=
  match e with
  | KX          => x
  | KP          => p
  | KConst z    => u16 z
  | KAnd a b    => Z.land (keval a x p) (keval b x p)
  | KOr a b     => Z.lor (keval a x p) (keval b x p)
  | KXor a b    => Z.lxor (keval a x p) (keval b x p)
  | KAndNot a b => Z.ldiff (keval b x p) (keval a x p)
  | KAdd a b    => u16 (keval a x p + keval b x p)
  | KSub a b    => u16 (keval a x p - keval b x p)
  | KAddSat a b => u16 (sat16 (s16 (keval a x p) + s16 (keval b x p)))
  | KMaxS a b   => u16 (Z.max (s16 (keval a x p)) (s16 (keval b x p)))
  | KSra n a    => u16 (Z.shiftr (s16 (keval a x p)) n)
  | KCmpEq a b  => if keval a x p =? keval b x p then 65535 else 0
  end.

(* --------------------------------------------------------------------- *)
(* 2. Exhaustive check                                                   *)
(* --------------------------------------------------------------------- *)

Fixpoint all_from (fuel : nat) (z : Z) (f : Z -> bool) : bool :=
  match fuel with
  | O => true
  | S fuel' => if f z then all_from fuel' (z + 1) f else false
  end.

Lemma all_from_sound : forall fuel z f,
  all_from fuel z f = true ->
  forall c, z <= c < z + Z.of_nat fuel -> f c = true.
Proof.
  induction fuel as [|n IH]; intros z f H c Hc; [lia|].
  cbn [all_from] in H. destruct (f z) eqn:Hz; [|discriminate].
  destruct (Z.eq_dec c z) as [->|Hne]; [exact Hz|].
  apply (IH (z + 1) f H). lia.
Qed.

(* High byte then low byte, so the fuel stays small. *)
Definition all_u16 (f : Z -> bool) : bool :=
  all_from 256 0 (fun hi => all_from 256 0 (fun lo => f (hi * 256 + lo))).

Lemma all_u16_sound : forall f,
  all_u16 f = true -> forall c, 0 <= c < W16 -> f c = true.
Proof.
  intros f H c Hc. unfold W16 in Hc.
  assert (Hhi : 0 <= c / 256 < 0 + Z.of_nat 256).
  { change (Z.of_nat 256) with 256. split.
    - apply Z.div_pos; lia.
    - apply Z.div_lt_upper_bound; lia. }
  assert (Hlo : 0 <= c mod 256 < 0 + Z.of_nat 256).
  { change (Z.of_nat 256) with 256.
    pose proof (Z.mod_pos_bound c 256 ltac:(lia)). lia. }
  pose proof (all_from_sound _ _ _ H (c / 256) Hhi) as H1. cbv beta in H1.
  pose proof (all_from_sound _ _ _ H1 (c mod 256) Hlo) as H2. cbv beta in H2.
  assert (E : c / 256 * 256 + c mod 256 = c).
  { pose proof (Z.div_mod c 256 ltac:(lia)). lia. }
  rewrite E in H2. exact H2.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Kernels                                                            *)
(* --------------------------------------------------------------------- *)

Definition k_r    : kexpr := KAnd KX (KConst CODE_MAX16).
Definition k_sign : kexpr := KAnd KX (KConst SIGN16).
Definition k_zero : kexpr := KCmpEq k_r (KConst 0).

(* Sign lanes become 0. *)
Definition k_relu : kexpr := KAndNot (KSra 15 KX) KX.

Definition k_neg : kexpr := KAndNot k_zero (KXor KX (KConst SIGN16)).

(* KP is rung_delta dq.  The saturating add then max with 1 is the clamp
   to [1, CODE_MAX16]. *)
Definition k_shift_rung : kexpr :=
  KAndNot k_zero (KOr (KMaxS (KAddSat k_r KP) (KConst 1)) k_sign).

Definition k_half_e : kexpr := KSra 1 (KSub k_r (KConst BIAS16)).
Definition k_bad    : kexpr := KOr k_zero (KSra 15 KX).

Definition k_sqrt  : kexpr := KAndNot k_bad (KAdd (KConst BIAS16) k_half_e).
Definition k_rsqrt : kexpr := KAndNot k_bad (KSub (KConst BIAS16) k_half_e).

(* Lane parameter of k_shift_rung for a shift of dq rungs. *)
Definition rung_delta (dq : Z) : Z := u16 (sat16 (dq * RUNGS16)).

(* --------------------------------------------------------------------- *)
(* 4. Kernel = spec                                                      *)
(* --------------------------------------------------------------------- *)

Definition kernel_ok (k : kexpr) (spec : Z -> Z) : Prop :=
  forall c, 0 <= c < W16 -> keval k c 0 = spec c.

Lemma kernel_ok_by_check : forall k spec,
  all_u16 (fun c => keval k c 0 =? spec c) = true -> kernel_ok k spec.
Proof.
  intros k spec H c Hc. apply Z.eqb_eq. exact (all_u16_sound _ H c Hc).
Qed.

Theorem k_relu_ok : kernel_ok k_relu p16_relu.
Proof. apply kernel_ok_by_check. vm_compute. reflexivity. Qed.

Theorem k_neg_ok : kernel_ok k_neg p16_neg.
Proof. apply kernel_ok_by_check. vm_compute. reflexivity. Qed.

Theorem k_sqrt_ok : kernel_ok k_sqrt p16_sqrt.
Proof. apply kernel_ok_by_check. vm_compute. reflexivity. Qed.

Theorem k_rsqrt_ok : kernel_ok k_rsqrt p16_rsqrt.
Proof. apply kernel_ok_by_check. vm_compute. reflexivity. Qed.

Lemma code_r_range : forall c, 0 <= code_r c <= CODE_MAX16.
Proof.
  intro c. unfold code_r, CODE_MAX16.
  change 32767 with (Z.ones 15). rewrite Z.land_ones by lia.
  pose proof (Z.mod_pos_bound c (2 ^ 15) ltac:(lia)) as H.
  change (2 ^ 15) with 32768 in *. change (Z.ones 15) with 32767. lia.
Qed.

Lemma s16_small : forall z, 0 <= z <= 32767 -> s16 z = z.
Proof. intros z Hz. unfold s16. destruct (Z.ltb_spec z 32768); lia. Qed.

Lemma s16_u16 : forall z, -32768 <= z <= 32767 -> s16 (u16 z) = z.
Proof.
  intros z Hz. unfold s16, u16, W16. destruct (Z_lt_le_dec z 0).
  - assert (E : z mod 65536 = z + 65536).
    { symmetry. apply (Z.mod_unique z 65536 (-1)); [left; lia | lia]. }
    rewrite E. destruct (Z.ltb_spec (z + 65536) 32768); lia.
  - rewrite Z.mod_small by lia. destruct (Z.ltb_spec z 32768); lia.
Qed.

(* Saturating add then signed max with 1 is the spec clamp, at every dq. *)
Lemma shift_core : forall r dq,
  0 <= r <= 32767 ->
  u16 (Z.max (s16 (u16 (sat16 (s16 r + s16 (rung_delta dq))))) (s16 (u16 1)))
  = (if r + dq * RUNGS16 <? 1 then 1
     else if CODE_MAX16 <? r + dq * RUNGS16 then CODE_MAX16
     else r + dq * RUNGS16).
Proof.
  intros r dq Hr. unfold rung_delta.
  rewrite (s16_small r) by lia.
  rewrite (s16_u16 (sat16 (dq * RUNGS16))) by (unfold sat16; lia).
  rewrite s16_u16 by (unfold sat16; lia).
  change (s16 (u16 1)) with 1.
  unfold u16, W16. rewrite Z.mod_small by (unfold sat16; lia).
  unfold sat16, RUNGS16, CODE_MAX16.
  destruct (Z.ltb_spec (r + dq * 256) 1); [lia|].
  destruct (Z.ltb_spec 32767 (r + dq * 256)); lia.
Qed.

(* Mask and sign merge on a clamped code m, sign lane s, zero mask z. *)
Definition shift_outer (m s z : Z) : Z := Z.ldiff (Z.lor m s) z.

Definition shift_outer_check : bool :=
  all_u16 (fun m =>
    if (1 <=? m) && (m <=? CODE_MAX16) then
      (shift_outer m 0 0 =? m) && (shift_outer m SIGN16 0 =? Z.lor SIGN16 m) &&
      (shift_outer m 0 65535 =? 0) && (shift_outer m SIGN16 65535 =? 0)
    else true).

Lemma shift_outer_check_ok : shift_outer_check = true.
Proof. vm_compute. reflexivity. Qed.

Definition sign_check : bool :=
  all_u16 (fun c =>
    ((Z.land c SIGN16 =? 0) && negb (code_neg c)) ||
    ((Z.land c SIGN16 =? SIGN16) && code_neg c)).

Lemma sign_check_ok : sign_check = true.
Proof. vm_compute. reflexivity. Qed.

Theorem k_shift_rung_ok : forall dq c,
  0 <= c < W16 ->
  keval k_shift_rung c (rung_delta dq) = p16_shift_rung dq c.
Proof.
  intros dq c Hc. unfold p16_shift_rung. cbv zeta.
  change (keval k_shift_rung c (rung_delta dq))
    with (shift_outer
            (u16 (Z.max (s16 (u16 (sat16 (s16 (code_r c) + s16 (rung_delta dq)))))
                        (s16 (u16 1))))
            (Z.land c SIGN16)
            (if code_r c =? 0 then 65535 else 0)).
  pose proof (code_r_range c) as Hr. unfold CODE_MAX16 in Hr.
  rewrite shift_core by exact Hr.
  set (rc := if code_r c + dq * RUNGS16 <? 1 then 1
             else if CODE_MAX16 <? code_r c + dq * RUNGS16 then CODE_MAX16
             else code_r c + dq * RUNGS16).
  assert (Hrc : 1 <= rc <= CODE_MAX16).
  { unfold rc, CODE_MAX16.
    destruct (Z.ltb_spec (code_r c + dq * RUNGS16) 1); [lia|].
    destruct (Z.ltb_spec 32767 (code_r c + dq * RUNGS16)); lia. }
  assert (Hrw : 0 <= rc < W16) by (unfold CODE_MAX16, W16 in *; lia).
  pose proof (all_u16_sound _ shift_outer_check_ok rc Hrw) as Ho.
  cbv beta in Ho.
  replace ((1 <=? rc) && (rc <=? CODE_MAX16))%bool with true in Ho
    by (symmetry; apply andb_true_intro; split; apply Z.leb_le; lia).
  apply Bool.andb_true_iff in Ho. destruct Ho as [Ho H4].
  apply Bool.andb_true_iff in Ho. destruct Ho as [Ho H3].
  apply Bool.andb_true_iff in Ho. destruct Ho as [H1 H2].
  apply Z.eqb_eq in H1, H2, H3, H4.
  pose proof (all_u16_sound _ sign_check_ok c Hc) as Hs. cbv beta in Hs.
  apply Bool.orb_true_iff in Hs.
  destruct Hs as [Hs|Hs]; apply Bool.andb_true_iff in Hs; destruct Hs as [Hs Hn];
    apply Z.eqb_eq in Hs; rewrite Hs.
  - apply Bool.negb_true_iff in Hn. rewrite Hn.
    destruct (code_r c =? 0); [exact H3 | exact H1].
  - rewrite Hn. destruct (code_r c =? 0); [exact H4 | exact H2].
Qed.

(* The C helper clamps dq first so that dq * 256 cannot overflow. *)
Definition RUNG_SAT : Z := 128.

Definition clamp_dq (dq : Z) : Z := Z.max (- RUNG_SAT) (Z.min RUNG_SAT dq).

Lemma rung_delta_clamp : forall dq, rung_delta dq = rung_delta (clamp_dq dq).
Proof.
  intro dq. unfold rung_delta, sat16, clamp_dq, RUNG_SAT, RUNGS16.
  f_equal. lia.
Qed.

(* Every kernel output is again a 16-bit lane value. *)
Definition out_u16 (k : kexpr) (p : Z) : bool :=
  all_u16 (fun c => (0 <=? keval k c p) && (keval k c p <? W16)).

Lemma kernels_out_u16 :
  out_u16 k_relu 0 = true /\ out_u16 k_neg 0 = true /\
  out_u16 k_sqrt 0 = true /\ out_u16 k_rsqrt 0 = true.
Proof. vm_compute. repeat split; reflexivity. Qed.
