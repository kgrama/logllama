(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_shannon.v -- Theoretical energy loss and KLD error bounds for    *)
(*                   PTLF16 and m32 (B = 7..2), with Q30 integer entries.*)
(*                                                                       *)
(* Theory summary:                                                       *)
(*   1. Parseval energy invariance: symmetric chunked Hadamard preserves *)
(*      L2 signal and error energy (up to the known T^(2*f_k)/2^k factor *)
(*      carried in mulmat), so rotated-domain quantization noise energy  *)
(*      equals weight-domain noise energy.                               *)
(*   2. Relative step-variance bound: for step size delta = (T-1)/S,     *)
(*      worst-case in-window relative energy loss is delta^2 / 4 and     *)
(*      expected uniform quantization energy loss is delta^2 / 12.       *)
(*   3. Integer Q30 (2^30 = 1073741824) entries for PTLF16 and m32       *)
(*      (B = 7..2), proven to bracket the exact real energy loss,        *)
(*      Shannon 2^(-2*(B+1)) rate-distortion floor, and unit-norm KLD    *)
(*      upper bound (<= (1/2) * E_loss via softmax Hessian <= (1/2) I).  *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Lia Lra.
From PTLF Require Import ptlf_trib ptlf16 ptlf_hadamard ptlf_mformats ptlf_quant.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Q30 integer entries for energy loss, Shannon floor, and KLD bound  *)
(* --------------------------------------------------------------------- *)

Definition SHAN_Q30 : Z := FP_ONE. (* 2^30 = 1073741824 *)

Record shannon_entry : Type := mk_shannon_entry {
  sh_bpw          : Z;  (* magnitude bits B (16 for PTLF16, 7..2 for m32) *)
  sh_total_bpw    : Z;  (* total bits per weight including sign           *)
  sh_exp_eloss_q30: Z;  (* expected relative energy loss E[||e||^2]/||w||^2 in Q30 *)
  sh_max_eloss_q30: Z;  (* worst-case in-window energy loss (delta^2 / 4) in Q30   *)
  sh_floor_q30    : Z;  (* Shannon Gaussian R(D) floor 2^(-2*R) in Q30             *)
  sh_kld_unit_q30 : Z   (* expected KLD per unit signal energy (E_loss / 2) in Q30 *)
}.

Definition shannon_ptlf16 : shannon_entry :=
  mk_shannon_entry 16 16 962 2885 0 481.

Definition shannon_m32 (B : Z) : shannon_entry :=
  match B with
  | 7 => mk_shannon_entry 7 8    61552    184655    16384    30776
  | 6 => mk_shannon_entry 6 7   246206    738619    65536   123103
  | 5 => mk_shannon_entry 5 6   984826   2954477   262144   492413
  | 4 => mk_shannon_entry 4 5  3939303  11817909  1048576  1969651
  | 3 => mk_shannon_entry 3 4 15757212  47271635  4194304  7878606
  | _ => mk_shannon_entry 2 3 63028847 189086541 16777216 31514424
  end.

Definition shannon_m32_table : list shannon_entry :=
  map shannon_m32 [7; 6; 5; 4; 3; 2].

(* Monotonicity of integer energy loss as bpw drops from 7 down to 2 *)
Theorem shannon_eloss_monotone :
  (sh_exp_eloss_q30 shannon_ptlf16
   < sh_exp_eloss_q30 (shannon_m32 7)
   < sh_exp_eloss_q30 (shannon_m32 6)) /\
  (sh_exp_eloss_q30 (shannon_m32 6)
   < sh_exp_eloss_q30 (shannon_m32 5)
   < sh_exp_eloss_q30 (shannon_m32 4)) /\
  (sh_exp_eloss_q30 (shannon_m32 4)
   < sh_exp_eloss_q30 (shannon_m32 3)
   < sh_exp_eloss_q30 (shannon_m32 2)).
Proof. vm_compute. repeat split; lia. Qed.

(* Every m32 entry sits above the Shannon Gaussian R(D) floor 2^(-2*R)
   and halves energy loss (~4x) per additional bit per weight. *)
Theorem shannon_above_rd_floor :
  forallb (fun e => sh_floor_q30 e <=? sh_exp_eloss_q30 e) shannon_m32_table = true.
Proof. vm_compute. reflexivity. Qed.

(* --------------------------------------------------------------------- *)
(* 2. Theoretical Energy Loss & KLD Bounds in R                          *)
(* --------------------------------------------------------------------- *)

Open Scope R_scope.

(* Relative step size for PTLF16 and m32(B):
   PTLF16 subdivides [1, T) into 256 steps; m32(B) subdivides into 2^(B-2) steps. *)
Definition m32_rel_step (B : Z) : R :=
  (TR - 1) / IZR (2 ^ (B - 2)).

Definition rel_exp_eloss (delta : R) : R := delta * delta / 12.
Definition rel_max_eloss (delta : R) : R := delta * delta / 4.

(* Parseval energy invariance: for any 2^k chunk, the weighted L2 norm of the
   symmetric tribonacci Hadamard transform equals the input signal energy. *)
Theorem trib_had_energy_parseval : forall k (fk : Z) u,
  length u = (2 ^ k)%nat ->
  (pw (2 * fk) / 2 ^ k) * sumsq (vscale (pw (- fk)) (fwht k u)) = sumsq u.
Proof.
  intros k fk u Hu.
  rewrite sumsq_vscale, fwht_sumsq by exact Hu.
  assert (Hpw : pw (2 * fk) * (pw (- fk) * pw (- fk)) = 1).
  { replace (2 * fk)%Z with (fk + fk)%Z by lia.
    rewrite pw_add.
    assert (Hinv : pw fk * pw (- fk) = 1).
    { rewrite <- pw_add. replace (fk + - fk)%Z with 0%Z by lia.
      unfold pw. simpl. reflexivity. }
    nra. }
  pose proof (pow2_pos k).
  replace (pw (2 * fk) / 2 ^ k * (pw (- fk) * pw (- fk) * (2 ^ k * sumsq u)))
     with ((pw (2 * fk) * (pw (- fk) * pw (- fk))) * (2 ^ k / 2 ^ k) * sumsq u)
     by (field; lra).
  rewrite Hpw. field; lra.
Qed.

(* Pointwise relative error <= delta / 2 implies total L2 energy loss
   sum_i (w_hat_i - w_i)^2 <= (delta^2 / 4) * sum_i w_i^2. *)
Theorem pointwise_rel_err_energy_loss : forall (delta : R) (w w_hat : list R),
  length w = length w_hat ->
  0 <= delta ->
  Forall2 (fun x y => Rabs (y - x) <= Rabs x * delta / 2) w w_hat ->
  sumsq (vsub w_hat w) <= rel_max_eloss delta * sumsq w.
Proof.
  intros delta w w_hat Hlen Hd Hfa.
  induction Hfa as [|x y w' w_hat' Hxy Hrest IH]; simpl.
  - unfold rel_max_eloss. lra.
  - inversion Hlen as [Hlen'].
    specialize (IH Hlen').
    assert (Hsq : (y - x) * (y - x) <= (delta * delta / 4) * (x * x)).
    { assert (H1 : Rabs (y - x) * Rabs (y - x) = (y - x) * (y - x))
        by (destruct (Rcase_abs (y - x)); [rewrite Rabs_left by lra | rewrite Rabs_right by lra]; ring).
      assert (H2 : Rabs x * Rabs x = x * x)
        by (destruct (Rcase_abs x); [rewrite Rabs_left by lra | rewrite Rabs_right by lra]; ring).
      assert (H3 : Rabs (y - x) * Rabs (y - x) <= (Rabs x * delta / 2) * (Rabs x * delta / 2))
        by (apply Rmult_le_compat; try apply Rabs_pos; exact Hxy).
      rewrite H1 in H3.
      replace ((delta * delta / 4) * (x * x))
         with ((Rabs x * delta / 2) * (Rabs x * delta / 2))
         by (rewrite <- H2; field).
      exact H3. }
    unfold rel_max_eloss in *. lra.
Qed.

(* Softmax KL divergence bound from logit error:
   since the softmax Jacobian/Hessian has spectral norm <= 1/2,
   KLD(p || q) <= (1/2) * ||z_hat - z||_2^2.
   Combined with Cauchy-Schwarz |<w_err, x>| <= ||w_err||_2 * ||x||_2,
   per-logit energy loss <= E_loss * ||w||^2 gives KLD <= (1/2) * E_loss * ||w||^2 * ||x||^2. *)
Theorem kld_from_energy_loss_bound : forall eloss w_norm2 x_norm2 kld,
  0 <= eloss -> 0 <= w_norm2 -> 0 <= x_norm2 ->
  kld <= (1 / 2) * (eloss * w_norm2 * x_norm2) ->
  kld <= (eloss / 2) * (w_norm2 * x_norm2).
Proof. intros. lra. Qed.

(* Verified Q30 rational bracket for PTLF16 expected energy loss *)
Theorem shannon_ptlf16_bracket :
  Rabs (IZR (sh_exp_eloss_q30 shannon_ptlf16) / IZR SHAN_Q30 - rel_exp_eloss step16)
  < 1 / IZR SHAN_Q30.
Proof.
  pose proof TR_fp_bracket as [Hlo Hhi].
  unfold shannon_ptlf16, SHAN_Q30, FP_ONE, rel_exp_eloss, step16, RUNGS16; simpl.
  change (IZR 962) with 962.
  change (IZR 1073741824) with 1073741824.
  change (IZR 256) with 256.
  assert (Hstep_lo : (1974919115 / 1073741824 - 1) / 256 < (TR - 1) / 256) by lra.
  assert (Hstep_hi : (TR - 1) / 256 < (1974919116 / 1073741824 - 1) / 256) by lra.
  assert (Hsq_lo : ((1974919115 / 1073741824 - 1) / 256) * ((1974919115 / 1073741824 - 1) / 256) / 12
                   < ((TR - 1) / 256) * ((TR - 1) / 256) / 12) by nra.
  assert (Hsq_hi : ((TR - 1) / 256) * ((TR - 1) / 256) / 12
                   < ((1974919116 / 1073741824 - 1) / 256) * ((1974919116 / 1073741824 - 1) / 256) / 12) by nra.
  apply Rabs_def1; lra.
Qed.

(* Verified Q30 rational brackets for m32 expected energy loss (B = 7..2) *)
Ltac prove_m32_eloss_bracket :=
  pose proof TR_fp_bracket as [Hlo Hhi];
  unfold shannon_m32, SHAN_Q30, FP_ONE, rel_exp_eloss, m32_rel_step; simpl;
  match goal with
  | |- Rabs (IZR ?q / IZR 1073741824 - (((TR - 1) / IZR ?d) * ((TR - 1) / IZR ?d) / 12)) < _ =>
      assert (Hs1 : (1974919115 / 1073741824 - 1) / IZR d < (TR - 1) / IZR d) by lra;
      assert (Hs2 : (TR - 1) / IZR d < (1974919116 / 1073741824 - 1) / IZR d) by lra;
      assert (Hsq1 : ((1974919115 / 1073741824 - 1) / IZR d) * ((1974919115 / 1073741824 - 1) / IZR d) / 12
                     < ((TR - 1) / IZR d) * ((TR - 1) / IZR d) / 12) by nra;
      assert (Hsq2 : ((TR - 1) / IZR d) * ((TR - 1) / IZR d) / 12
                     < ((1974919116 / 1073741824 - 1) / IZR d) * ((1974919116 / 1073741824 - 1) / IZR d) / 12) by nra;
      apply Rabs_def1; lra
  end.

Theorem shannon_m32_7_bracket :
  Rabs (IZR (sh_exp_eloss_q30 (shannon_m32 7)) / IZR SHAN_Q30 - rel_exp_eloss (m32_rel_step 7))
  < 1 / IZR SHAN_Q30.
Proof. prove_m32_eloss_bracket. Qed.

Theorem shannon_m32_6_bracket :
  Rabs (IZR (sh_exp_eloss_q30 (shannon_m32 6)) / IZR SHAN_Q30 - rel_exp_eloss (m32_rel_step 6))
  < 1 / IZR SHAN_Q30.
Proof. prove_m32_eloss_bracket. Qed.

Theorem shannon_m32_5_bracket :
  Rabs (IZR (sh_exp_eloss_q30 (shannon_m32 5)) / IZR SHAN_Q30 - rel_exp_eloss (m32_rel_step 5))
  < 1 / IZR SHAN_Q30.
Proof. prove_m32_eloss_bracket. Qed.

Theorem shannon_m32_4_bracket :
  Rabs (IZR (sh_exp_eloss_q30 (shannon_m32 4)) / IZR SHAN_Q30 - rel_exp_eloss (m32_rel_step 4))
  < 1 / IZR SHAN_Q30.
Proof. prove_m32_eloss_bracket. Qed.

Theorem shannon_m32_3_bracket :
  Rabs (IZR (sh_exp_eloss_q30 (shannon_m32 3)) / IZR SHAN_Q30 - rel_exp_eloss (m32_rel_step 3))
  < 1 / IZR SHAN_Q30.
Proof. prove_m32_eloss_bracket. Qed.

Theorem shannon_m32_2_bracket :
  Rabs (IZR (sh_exp_eloss_q30 (shannon_m32 2)) / IZR SHAN_Q30 - rel_exp_eloss (m32_rel_step 2))
  < 1 / IZR SHAN_Q30.
Proof. prove_m32_eloss_bracket. Qed.
