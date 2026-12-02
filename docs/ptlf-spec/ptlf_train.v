(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_train.v -- Coq specification for pure-PTLF16 training using      *)
(*                 PTLF16 primitives and Shannon noise-floor bounds.     *)
(* ===================================================================== *)

From Stdlib Require Import ZArith Lia.
From PTLF Require Import ptlf_trib ptlf16 ptlf_shannon.

Open Scope Z_scope.

(* Pure-PTLF16 constants for RoPE Taylor cos/sin and AdamW. *)
Definition P16_PI       : Z := 16865.
Definition P16_TWOPI    : Z := 17156.
Definition P16_INV_2PI  : Z := 15612.
Definition P16_HALF     : Z := 16093.
Definition P16_INV_6    : Z := 15631.
Definition P16_INV_24   : Z := 15049.
Definition P16_INV_120  : Z := 14373.
Definition P16_ADAM_B1  : Z := 16340.
Definition P16_ADAM_B2  : Z := 16383.
Definition P16_ADAM_EPS : Z := 10580.

(* Log-domain square via p16_mul (g * g). *)
Definition p16_sq_prim (c : Z) : Z := p16_mul c c.

Theorem p16_shannon_train_floor_valid :
  0 < sh_exp_eloss_q30 shannon_ptlf16 /\
  sh_exp_eloss_q30 shannon_ptlf16 < SHAN_Q30 /\
  1 <= P16_ADAM_EPS < P16_ADAM_B1 /\
  P16_ADAM_B1 < P16_ADAM_B2 < BIAS16.
Proof.
  unfold shannon_ptlf16, SHAN_Q30, FP_ONE, P16_ADAM_EPS, P16_ADAM_B1, P16_ADAM_B2, BIAS16.
  simpl. lia.
Qed.
