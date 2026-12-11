(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_model_recurrent.v -- Hybrid recurrent and attention class.       *)
(*                                                                       *)
(* A layer is recurrent or it is an attention layer.  A recurrent layer  *)
(* does not read or grow the KV cache.  The token mixer of a recurrent   *)
(* layer is a parameter here: this spec has no graph definition of it.   *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Layer schedule with a full-attention interval                    *)
(*   2. Recurrent block: dimension and cache                             *)
(*   3. Real gated delta rule: the state stays inside its inputs         *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Reals Bool Lia Lra.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn
                         ptlf_deltanet ptlf_model_common.
Import ListNotations.

(* --------------------------------------------------------------------- *)
(* 1. Layer schedule                                                     *)
(* --------------------------------------------------------------------- *)

Section Schedule.

Open Scope nat_scope.

(* Layer i is recurrent unless (i + 1) is a multiple of the interval. *)
Definition is_recr_layer (interval i : nat) : bool :=
  negb ((i + 1) mod interval =? 0).

Theorem is_recr_layer_false_iff : forall interval i,
  is_recr_layer interval i = false <-> (i + 1) mod interval = 0.
Proof.
  intros interval i. unfold is_recr_layer.
  rewrite negb_false_iff. apply Nat.eqb_eq.
Qed.

(* Layers before interval - 1 are recurrent. *)
Theorem recr_before_first_attn : forall interval i,
  i + 1 < interval -> is_recr_layer interval i = true.
Proof.
  intros interval i H. unfold is_recr_layer.
  rewrite Nat.mod_small by exact H.
  destruct (i + 1) eqn:E; [lia | reflexivity].
Qed.

(* Layer interval - 1 is the first attention layer. *)
Theorem first_attn_layer : forall interval,
  0 < interval -> is_recr_layer interval (interval - 1) = false.
Proof.
  intros interval H. apply is_recr_layer_false_iff.
  replace (interval - 1 + 1) with interval by lia.
  apply Nat.Div0.mod_same.
Qed.

(* The schedule has period interval. *)
Theorem is_recr_layer_periodic : forall interval i,
  is_recr_layer interval (i + interval) = is_recr_layer interval i.
Proof.
  intros interval i. unfold is_recr_layer.
  replace (i + interval + 1) with (i + 1 + 1 * interval) by lia.
  rewrite Nat.Div0.mod_add. reflexivity.
Qed.

End Schedule.

(* --------------------------------------------------------------------- *)
(* 2. Recurrent block                                                    *)
(* --------------------------------------------------------------------- *)

Definition mixer : Type := ptlf_quant_act -> ptlf_quant_act.

Definition mixer_keeps_dim (d : nat) (mix : mixer) : Prop :=
  forall x, m7_has_dim d x -> m7_has_dim d (mix x).

(* x1 = x + mix(x), out = x1 + ffn(x1).  The cache passes through. *)
Definition recr_block (f : Z -> Z -> Z) (mix : mixer) (pf : ffn_params) : block_fn :=
  fun cache x => (ffn_glu f pf (m7_add x (mix x)), cache).

Theorem recr_block_keeps_dim : forall d f mix pf,
  mixer_keeps_dim d mix -> ffn_ok d pf ->
  block_keeps_dim d (recr_block f mix pf).
Proof.
  intros d f mix pf Hm Hf c x Hx. unfold recr_block. cbn [fst].
  apply ffn_glu_has_dim; [|exact Hf].
  apply m7_add_has_dim; [exact Hx | apply Hm, Hx].
Qed.

Theorem recr_block_cache_same : forall f mix pf cache x,
  snd (recr_block f mix pf cache x) = cache.
Proof. reflexivity. Qed.

(* Pick the block of layer i from the schedule. *)
Definition hybrid_block (interval i : nat) (recr attn : block_fn) : block_fn :=
  if is_recr_layer interval i then recr else attn.

Theorem hybrid_block_keeps_dim : forall d interval i recr attn,
  block_keeps_dim d recr -> block_keeps_dim d attn ->
  block_keeps_dim d (hybrid_block interval i recr attn).
Proof.
  intros d interval i recr attn Hr Ha. unfold hybrid_block.
  destruct (is_recr_layer interval i); assumption.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Real gated delta rule                                              *)
(* --------------------------------------------------------------------- *)

Section DeltaRule.

Open Scope R_scope.

(* One state element with a unit key: s' = decay * (1 - beta) * s + beta * v. *)
Definition r_delta_step (decay beta s v : R) : R :=
  decay * (1 - beta) * s + beta * v.

Theorem r_delta_step_bounded : forall decay beta s v,
  0 < decay <= 1 -> 0 < beta < 1 ->
  Rabs (r_delta_step decay beta s v) <= Rmax (Rabs s) (Rabs v).
Proof.
  intros decay beta s v Hd Hb. unfold r_delta_step.
  set (M := Rmax (Rabs s) (Rabs v)).
  assert (Hs : Rabs s <= M) by apply Rmax_l.
  assert (Hv : Rabs v <= M) by apply Rmax_r.
  pose proof (Rabs_pos s) as Hs0.
  pose proof (Rabs_pos v) as Hv0.
  eapply Rle_trans; [apply Rabs_triang|].
  rewrite !Rabs_mult.
  rewrite (Rabs_pos_eq decay) by lra.
  rewrite (Rabs_pos_eq (1 - beta)) by lra.
  rewrite (Rabs_pos_eq beta) by lra.
  assert (H1 : decay * (1 - beta) * Rabs s <= (1 - beta) * M).
  { assert (decay * Rabs s <= M) by nra. nra. }
  assert (H2 : beta * Rabs v <= beta * M) by nra.
  lra.
Qed.

(* The same bound with the gates of ptlf_deltanet.v. *)
Theorem r_delta_step_gates_bounded : forall a x bx s v,
  a <= 0 ->
  Rabs (r_delta_step (r_decay a x) (r_dn_beta bx) s v) <= Rmax (Rabs s) (Rabs v).
Proof.
  intros a x bx s v Ha.
  apply r_delta_step_bounded; [apply r_decay_bounds, Ha | apply r_dn_beta_bounds].
Qed.

(* A zero update gate keeps the decayed state; a zero state takes beta * v. *)
Theorem r_delta_step_zero_state : forall decay beta v,
  r_delta_step decay beta 0 v = beta * v.
Proof. intros. unfold r_delta_step. ring. Qed.

End DeltaRule.
