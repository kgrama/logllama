(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_model_moe.v -- Sparse mixture-of-experts decoder class.          *)
(*                                                                       *)
(* Each layer is x1 = x + attn(norm x), out = x1 + moe(x1) [+ dense(x1)].*)
(* The optional dense branch is the shared expert or the second          *)
(* feed-forward of a dual layer.  The per-model files in models/         *)
(* instantiate this class.                                               *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Layer block and decode step                                      *)
(*   2. Dimension, cache and logit-count theorems                        *)
(*   3. Loader facts for the router and the weight normalization         *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn
                         ptlf_pure_log ptlf_loader ptlf_model_common.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Layer block and decode step                                        *)
(* --------------------------------------------------------------------- *)

Record moe_layer : Type := mk_moe_layer {
  ml_attn  : attn_params;
  ml_moe   : moe_params;
  ml_dense : option ffn_params
}.

Record moe_model : Type := mk_moe_model {
  mm_layers : list moe_layer;
  mm_eps    : Z;
  mm_head   : ptlf_quant_tensor
}.

(* k is the expert GLU, kd the GLU of the dense branch.  With pre_attn the
   router reads the layer input, else it reads the state after attention. *)
Definition moe_block (k kd : glu_kind) (pre_attn : bool) (rope : list (Z * Z))
    (l : moe_layer) : block_fn :=
  fun cache x =>
    let r  := attn_step (ml_attn l) rope cache x in
    let x1 := fst r in
    let xr := if pre_attn then x else x1 in
    let m  := moe_branch (glu_fn k) (ml_moe l) xr x1 in
    let y  := match ml_dense l with
              | Some pf => m7_add m (ffn_glu_branch (glu_fn kd) pf x1)
              | None => m
              end in
    (m7_add x1 y, snd r).

Definition moe_step (k kd : glu_kind) (pre_attn : bool) (p : moe_model)
    (rope : list (Z * Z)) (caches : list kv_cache) (x : ptlf_quant_act)
    : list Z * list kv_cache :=
  let r := stack (map (moe_block k kd pre_attn rope) (mm_layers p)) caches x in
  (lm_head (mm_eps p) (mm_head p) (fst r), snd r).

Definition moe_layer_ok (d : nat) (l : moe_layer) : Prop :=
  attn_ok d (ml_attn l) /\ moe_ok d (ml_moe l) /\
  match ml_dense l with Some pf => ffn_ok d pf | None => True end.

(* --------------------------------------------------------------------- *)
(* 2. Theorems                                                           *)
(* --------------------------------------------------------------------- *)

Theorem moe_block_keeps_dim : forall d k kd pre rope l,
  moe_layer_ok d l -> block_keeps_dim d (moe_block k kd pre rope l).
Proof.
  intros d k kd pre rope l [Ha [Hm Hd]] c x Hx.
  unfold moe_block. cbv zeta. cbn [fst].
  assert (H1 : m7_has_dim d (fst (attn_step (ml_attn l) rope c x))).
  { rewrite attn_step_eq_branch. cbn [fst].
    apply m7_add_has_dim; [exact Hx | apply attn_branch_has_dim, Ha]. }
  apply m7_add_has_dim; [exact H1|].
  destruct (ml_dense l) as [pf|].
  - apply m7_add_has_dim; [apply moe_branch_has_dim, Hm | apply ffn_glu_branch_has_dim, Hd].
  - apply moe_branch_has_dim, Hm.
Qed.

Theorem moe_block_cache_grow : forall k kd pre rope l cache x,
  length (at_heads (ml_attn l)) = length cache ->
  map (@length kv_entry) (snd (moe_block k kd pre rope l cache x))
  = map (fun c => S (length c)) cache.
Proof.
  intros k kd pre rope l cache x H. unfold moe_block. cbv zeta. cbn [snd].
  apply attn_step_cache_grow, H.
Qed.

Theorem moe_stack_has_dim : forall d k kd pre p rope caches x,
  Forall (moe_layer_ok d) (mm_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (moe_block k kd pre rope) (mm_layers p)) caches x)).
Proof.
  intros d k kd pre p rope caches x Hall Hx. apply stack_has_dim; [|exact Hx].
  apply Forall_map. eapply Forall_impl; [|exact Hall].
  intros l Hl. apply moe_block_keeps_dim, Hl.
Qed.

Theorem moe_step_logits_length : forall k kd pre p rope caches x,
  length (fst (moe_step k kd pre p rope caches x)) = length (qten_rows (mm_head p)).
Proof. intros. unfold moe_step. cbv zeta. cbn [fst]. apply lm_head_length. Qed.

(* The experts a layer selects are distinct and each is below moe_E. *)
Theorem moe_layer_selection : forall d l xr,
  moe_layer_ok d l ->
  NoDup (moe_ids (ml_moe l) xr) /\
  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\
  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.
Proof.
  intros d l xr [_ [[[_ Hle] _] _]].
  split; [apply moe_ids_nodup, Hle|].
  split; [apply moe_ids_length|].
  intros e Hin. apply (moe_ids_in_range _ xr e Hle Hin).
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Loader facts                                                       *)
(* --------------------------------------------------------------------- *)

(* Router gamma source: 0 none, 1 ffn norm, 2 second pre-norm, 3 router scale. *)
Theorem router_gamma_pre_attn : forall s n,
  loader_router_gamma_sel true s n = 0.
Proof. reflexivity. Qed.

Theorem router_gamma_plain : loader_router_gamma_sel false false false = 1.
Proof. reflexivity. Qed.

Theorem router_gamma_scale : forall n,
  loader_router_gamma_sel false true n = 3.
Proof. reflexivity. Qed.

(* Weight normalization is on for arch_id 4 and for a router bias or scale. *)
Theorem moe_norm_weights_qwen3moe : forall a b c,
  loader_moe_norm_weights ARCH_QWEN3MOE a b c = true.
Proof. intros [] [] []; reflexivity. Qed.

Theorem moe_norm_weights_router_bias : forall arch a c,
  loader_moe_norm_weights arch a true c = true.
Proof.
  intros arch a c. unfold loader_moe_norm_weights.
  destruct a; reflexivity.
Qed.

Theorem moe_norm_weights_plain : forall arch,
  arch <> ARCH_QWEN3MOE ->
  loader_moe_norm_weights arch false false false = false.
Proof.
  intros arch H. unfold loader_moe_norm_weights, ARCH_QWEN3MOE in *. cbn [orb].
  apply Z.eqb_neq, H.
Qed.

(* MoE tensors load at 9 bits for every user width. *)
Theorem moe_tensor_bpw : forall B_user rank,
  select_tensor_bpw B_user rank RoleMoE = 9.
Proof. reflexivity. Qed.
