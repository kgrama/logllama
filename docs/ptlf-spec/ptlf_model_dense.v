(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* ===================================================================== *)
(* ptlf_model_dense.v -- Dense pre-norm decoder class.                   *)
(*                                                                       *)
(* Each layer is x1 = x + attn(norm x), out = x1 + ffn(norm x1).  The    *)
(* feed-forward is a gated linear unit of one glu_kind.  The per-model   *)
(* files in models/ instantiate this class.                              *)
(*                                                                       *)
(* Covers:                                                               *)
(*   1. Layer block and decode step                                      *)
(*   2. Dimension, cache and logit-count theorems                        *)
(*   3. Loader facts for a model with no optional tensors                *)
(* ===================================================================== *)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn
                         ptlf_pure_log ptlf_loader ptlf_model_common.
Import ListNotations.

Open Scope Z_scope.

(* --------------------------------------------------------------------- *)
(* 1. Layer block and decode step                                        *)
(* --------------------------------------------------------------------- *)

Record dense_layer : Type := mk_dense_layer {
  dl_attn : attn_params;
  dl_ffn  : ffn_params
}.

Record dense_params : Type := mk_dense_params {
  dp_layers : list dense_layer;
  dp_eps    : Z;
  dp_head   : ptlf_quant_tensor
}.

Definition dense_block (k : glu_kind) (rope : list (Z * Z)) (l : dense_layer) : block_fn :=
  block_prenorm (glu_fn k) (dl_attn l) (dl_ffn l) rope.

(* One decode step for one token: all layers, then the LM head. *)
Definition dense_step (k : glu_kind) (p : dense_params) (rope : list (Z * Z))
    (caches : list kv_cache) (x : ptlf_quant_act) : list Z * list kv_cache :=
  let r := stack (map (dense_block k rope) (dp_layers p)) caches x in
  (lm_head (dp_eps p) (dp_head p) (fst r), snd r).

Definition dense_layer_ok (d : nat) (l : dense_layer) : Prop :=
  attn_ok d (dl_attn l) /\ ffn_ok d (dl_ffn l).

(* --------------------------------------------------------------------- *)
(* 2. Theorems                                                           *)
(* --------------------------------------------------------------------- *)

Theorem dense_block_keeps_dim : forall d k rope l,
  dense_layer_ok d l -> block_keeps_dim d (dense_block k rope l).
Proof.
  intros d k rope l [Ha Hf]. apply block_prenorm_keeps_dim; assumption.
Qed.

Theorem dense_block_cache_grow : forall k rope l cache x,
  length (at_heads (dl_attn l)) = length cache ->
  map (@length kv_entry) (snd (dense_block k rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply block_prenorm_cache_grow. assumption. Qed.

(* The hidden state keeps dimension d through every layer. *)
Theorem dense_stack_has_dim : forall d k p rope caches x,
  Forall (dense_layer_ok d) (dp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (dense_block k rope) (dp_layers p)) caches x)).
Proof.
  intros d k p rope caches x Hall Hx. apply stack_has_dim; [|exact Hx].
  apply Forall_map. eapply Forall_impl; [|exact Hall].
  intros l Hl. apply dense_block_keeps_dim, Hl.
Qed.

(* One logit code per row of the output weights. *)
Theorem dense_step_logits_length : forall k p rope caches x,
  length (fst (dense_step k p rope caches x)) = length (qten_rows (dp_head p)).
Proof. intros. unfold dense_step. cbv zeta. cbn [fst]. apply lm_head_length. Qed.

Theorem dense_step_cache_count : forall k p rope caches x,
  length (dp_layers p) = length caches ->
  length (snd (dense_step k p rope caches x)) = length caches.
Proof.
  intros k p rope caches x H. unfold dense_step. cbv zeta. cbn [snd].
  apply stack_cache_count. rewrite length_map. exact H.
Qed.

(* --------------------------------------------------------------------- *)
(* 3. Loader facts, arch_id 0, no PLE, no AltUp                          *)
(* --------------------------------------------------------------------- *)

Definition other_cfg : model_cfg := mk_model_cfg ARCH_OTHER false false.

Theorem other_flags :
  model_flags_of other_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Theorem other_dense_glu : dense_glu_kind (model_flags_of other_cfg) = GluSwi.
Proof. reflexivity. Qed.

Theorem other_moe_glu : moe_glu_kind None (model_flags_of other_cfg) = GluSwi.
Proof. reflexivity. Qed.

(* The attention scale is the code of 1 / sqrt(head_dim). *)
Definition dense_attn_scale (head_dim : nat) : Z := p16_inv_sqrt_dim head_dim.

(* With no post-norm, Laurel, out-scale, PLE or AltUp, the output weights
   take the left rotation exactly when n_embd is a multiple of 32. *)
Theorem plain_can_left_rot : forall embd_div32,
  loader_can_left_rot false false false false embd_div32 = embd_div32.
Proof. intros []; reflexivity. Qed.

(* A layer that has its own key and value weights owns its cache. *)
Theorem own_kv_no_source : forall kv_src l,
  loader_kv_src_layer true kv_src l = -1.
Proof. reflexivity. Qed.
