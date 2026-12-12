(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   qwen3next.v -- src/models/qwen3next.cpp

   Spec classes: dense, moe, hybrid.
   Source tokens: attn, attn_gate, attn_kv, attn_post_norm, base_delta_net, build_ffn, embd_scale, ffn_par, ffn_silu, is_recr, moe, norm_rms, qk_norm, rope, shexp, ssm.
   Source features with no node in the spec graph: attention output gate; query and key norm; state-space or delta-net mixer.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_moe ptlf_model_recurrent.
Import ListNotations.

Open Scope Z_scope.

Definition m_qwen3next_cfg : model_cfg := mk_model_cfg ARCH_QWEN false false.

Theorem m_qwen3next_flags :
  model_flags_of m_qwen3next_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_qwen3next_opt : model_opt_settings := opt_settings_of true.

Theorem m_qwen3next_opt_eq :
  m_qwen3next_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_qwen3next_glu : glu_kind := dense_glu_kind (model_flags_of m_qwen3next_cfg).

Theorem m_qwen3next_glu_eq : m_qwen3next_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_qwen3next_src_ffn : src_ffn := SrcSwiGLU.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_qwen3next_glu_vs_source : glu_matches_src m_qwen3next_glu m_qwen3next_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_qwen3next_zero_gate : forall up, glu_fn m_qwen3next_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

Definition m_qwen3next_step := dense_step m_qwen3next_glu.

Theorem m_qwen3next_stack_has_dim : forall d p rope caches x,
  Forall (dense_layer_ok d) (dp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (dense_block m_qwen3next_glu rope) (dp_layers p)) caches x)).
Proof. intros. apply dense_stack_has_dim; assumption. Qed.

Theorem m_qwen3next_logits_length : forall p rope caches x,
  length (fst (m_qwen3next_step p rope caches x)) = length (qten_rows (dp_head p)).
Proof. intros. apply dense_step_logits_length. Qed.

Theorem m_qwen3next_cache_grow : forall rope l cache x,
  length (at_heads (dl_attn l)) = length cache ->
  map (@length kv_entry) (snd (dense_block m_qwen3next_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply dense_block_cache_grow. assumption. Qed.

(* Expert GLU: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)
Definition m_qwen3next_moe_glu : glu_kind :=
  moe_glu_kind None (model_flags_of m_qwen3next_cfg).

Theorem m_qwen3next_moe_glu_eq : m_qwen3next_moe_glu = GluSwi.
Proof. reflexivity. Qed.

Theorem m_qwen3next_moe_glu_vs_source : 
  glu_matches_src (m_qwen3next_moe_glu) m_qwen3next_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_qwen3next_moe_zero_gate : forall up, glu_fn m_qwen3next_moe_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The router reads the layer input when the flag is set. *)
Definition m_qwen3next_pre_attn : bool := mf_moe_pre_attn (model_flags_of m_qwen3next_cfg).

Theorem m_qwen3next_pre_attn_eq : m_qwen3next_pre_attn = false.
Proof. reflexivity. Qed.

Definition m_qwen3next_moe_step :=
  moe_step (m_qwen3next_moe_glu) m_qwen3next_glu m_qwen3next_pre_attn.

Theorem m_qwen3next_moe_stack_has_dim : forall d k p rope caches x,
  Forall (moe_layer_ok d) (mm_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (moe_block k m_qwen3next_glu m_qwen3next_pre_attn rope) (mm_layers p))
                           caches x)).
Proof. intros. apply moe_stack_has_dim; assumption. Qed.

Theorem m_qwen3next_moe_logits_length : forall k p rope caches x,
  length (fst (moe_step k m_qwen3next_glu m_qwen3next_pre_attn p rope caches x))
  = length (qten_rows (mm_head p)).
Proof. intros. apply moe_step_logits_length. Qed.

(* The selected experts are distinct and inside the expert count. *)
Theorem m_qwen3next_moe_selection : forall d l xr,
  moe_layer_ok d l ->
  NoDup (moe_ids (ml_moe l) xr) /\
  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\
  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.
Proof. exact moe_layer_selection. Qed.

(* Loader weight normalization with no expert_weights_norm key. *)
Theorem m_qwen3next_moe_norm_weights : forall router_scale,
  loader_moe_norm_weights ARCH_QWEN false false router_scale
  = orb false router_scale.
Proof. intros []; reflexivity. Qed.

(* A recurrent layer keeps the cache.  The mixer is a parameter. *)
Definition m_qwen3next_layer_block (recr : bool) (mix : mixer) (pf : ffn_params)
    (attn : block_fn) : block_fn :=
  if recr then recr_block (glu_fn m_qwen3next_glu) mix pf else attn.

Theorem m_qwen3next_layer_keeps_dim : forall d recr mix pf attn,
  mixer_keeps_dim d mix -> ffn_ok d pf -> block_keeps_dim d attn ->
  block_keeps_dim d (m_qwen3next_layer_block recr mix pf attn).
Proof.
  intros d recr mix pf attn Hm Hf Ha. unfold m_qwen3next_layer_block.
  destruct recr; [apply recr_block_keeps_dim; assumption | exact Ha].
Qed.

Theorem m_qwen3next_recr_cache_same : forall mix pf attn cache x,
  snd (m_qwen3next_layer_block true mix pf attn cache x) = cache.
Proof. reflexivity. Qed.

(* The source marks layer i recurrent unless (i + 1) is a multiple of
   the full-attention interval. *)
Theorem m_qwen3next_first_attn_layer : forall interval,
  (0 < interval)%nat ->
  is_recr_layer interval (interval - 1) = false /\
  forall i, (i + 1 < interval)%nat -> is_recr_layer interval i = true.
Proof.
  intros interval H. split; [apply first_attn_layer, H|].
  intros i Hi. apply recr_before_first_attn, Hi.
Qed.
