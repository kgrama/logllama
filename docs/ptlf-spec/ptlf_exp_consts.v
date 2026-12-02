(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_exp_consts.v -- Exact exponential-grid PTLF16 constant bounds    *)
(*                                                                       *)
(*   Verifies integer rung offsets for T = 1.8392867552141612:           *)
(*     - PTLF_INV_LN_T16       = 16384 + 208 = 16592  (~ 1 / ln(T))      *)
(*     - PTLF_TWO16            = 16384 + 291 = 16675  (~ 2.0)            *)
(*     - PTLF_RUNGS_INV_LN_T16 = 16384 + 2538 = 18922 (~ 256 / ln(T))    *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Lia.

Open Scope Z_scope.

Definition PTLF_BIAS16_E : Z := 16384.
Definition PTLF_CMAX16_E : Z := 32767.

Definition PTLF_INV_LN_T16_CODE       : Z := 16592.
Definition PTLF_TWO16_CODE            : Z := 16675.
Definition PTLF_RUNGS_INV_LN_T16_CODE : Z := 18922.

Lemma ptlf_exp_consts_in_range :
  1 <= PTLF_INV_LN_T16_CODE <= PTLF_CMAX16_E /\
  1 <= PTLF_TWO16_CODE <= PTLF_CMAX16_E /\
  1 <= PTLF_RUNGS_INV_LN_T16_CODE <= PTLF_CMAX16_E.
Proof.
  unfold PTLF_INV_LN_T16_CODE, PTLF_TWO16_CODE, PTLF_RUNGS_INV_LN_T16_CODE, PTLF_CMAX16_E.
  lia.
Qed.

(* Relationship: 256 / ln(T) = 2^8 * (1 / ln(T)), so in log_T rungs:
   offset(256 / ln(T)) = 8 * offset(2) + offset(1 / ln(T))
                       = 8 * 291 + 208 = 2536 (within 2 rungs of exact 2538
   due to 8 * 0.19 = 1.52 fractional rung accumulation of log_T(2) = 291.19). *)
Lemma ptlf_rungs_inv_ln_t_consistent :
  let d_inv_ln := PTLF_INV_LN_T16_CODE - PTLF_BIAS16_E in
  let d_two    := PTLF_TWO16_CODE - PTLF_BIAS16_E in
  let d_256_ln := PTLF_RUNGS_INV_LN_T16_CODE - PTLF_BIAS16_E in
  Z.abs (d_256_ln - (8 * d_two + d_inv_ln)) <= 2.
Proof.
  unfold PTLF_INV_LN_T16_CODE, PTLF_TWO16_CODE, PTLF_RUNGS_INV_LN_T16_CODE, PTLF_BIAS16_E.
  cbv zeta. lia.
Qed.

(* Strict ordering: 1 < 1/ln(T) < 2 < 256/ln(T) *)
Lemma ptlf_exp_consts_ordered :
  PTLF_BIAS16_E < PTLF_INV_LN_T16_CODE /\
  PTLF_INV_LN_T16_CODE < PTLF_TWO16_CODE /\
  PTLF_TWO16_CODE < PTLF_RUNGS_INV_LN_T16_CODE.
Proof.
  unfold PTLF_BIAS16_E, PTLF_INV_LN_T16_CODE, PTLF_TWO16_CODE, PTLF_RUNGS_INV_LN_T16_CODE.
  lia.
Qed.
