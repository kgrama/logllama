(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   gemma4.v -- src/models/gemma4.cpp

   Spec classes: sandwich, moe.
   Source tokens: attn, attn_kv, attn_post_norm, build_ffn, embd_scale, ffn_gelu, ffn_par, ffn_post_norm, kv_share, moe, norm_rms, out_scale, ple, qk_norm, rope, softcap.
   Source features with no node in the spec graph: layer output scale; query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_sandwich ptlf_model_moe ptlf_altup_ple ptlf_model_features.
Import ListNotations.

Open Scope Z_scope.

Definition m_gemma4_cfg : model_cfg := mk_model_cfg ARCH_GEMMA4 false true.

Theorem m_gemma4_flags :
  model_flags_of m_gemma4_cfg = mk_model_flags true false true false true true false false.
Proof. reflexivity. Qed.

Definition m_gemma4_opt : model_opt_settings := opt_settings_of true.

Theorem m_gemma4_opt_eq :
  m_gemma4_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_gemma4_glu : glu_kind := dense_glu_kind (model_flags_of m_gemma4_cfg).

Theorem m_gemma4_glu_eq : m_gemma4_glu = GluGe.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_gemma4_src_ffn : src_ffn := SrcGeGLU.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_gemma4_glu_vs_source : glu_matches_src m_gemma4_glu m_gemma4_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_gemma4_zero_gate : forall up, glu_fn m_gemma4_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The loader sets the embedding scale from the flags. *)
Definition m_gemma4_scale_embd : bool := mf_embd_scale (model_flags_of m_gemma4_cfg).

Theorem m_gemma4_scale_embd_eq : m_gemma4_scale_embd = true.
Proof. reflexivity. Qed.

Definition m_gemma4_step := sandwich_step m_gemma4_glu.

Theorem m_gemma4_stack_has_dim : forall d p rope caches x,
  Forall (sandwich_layer_ok d) (gp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (sandwich_glu_block m_gemma4_glu rope) (gp_layers p)) caches
                           (sandwich_embed p x))).
Proof. intros. apply sandwich_stack_has_dim; assumption. Qed.

Theorem m_gemma4_logits_length : forall p rope caches x,
  length (fst (m_gemma4_step p rope caches x)) = length (qten_rows (gp_head p)).
Proof. intros. apply sandwich_step_logits_length. Qed.

Theorem m_gemma4_cache_grow : forall rope l cache x,
  length (at_heads (sl_attn l)) = length cache ->
  map (@length kv_entry) (snd (sandwich_glu_block m_gemma4_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply sandwich_block_cache_grow. assumption. Qed.

(* Expert GLU: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)
Definition m_gemma4_moe_glu : glu_kind :=
  moe_glu_kind None (model_flags_of m_gemma4_cfg).

Theorem m_gemma4_moe_glu_eq : m_gemma4_moe_glu = GluGe.
Proof. reflexivity. Qed.

Theorem m_gemma4_moe_glu_vs_source : 
  glu_matches_src (m_gemma4_moe_glu) m_gemma4_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_gemma4_moe_zero_gate : forall up, glu_fn m_gemma4_moe_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The router reads the layer input when the flag is set. *)
Definition m_gemma4_pre_attn : bool := mf_moe_pre_attn (model_flags_of m_gemma4_cfg).

Theorem m_gemma4_pre_attn_eq : m_gemma4_pre_attn = false.
Proof. reflexivity. Qed.

Definition m_gemma4_moe_step :=
  moe_step (m_gemma4_moe_glu) m_gemma4_glu m_gemma4_pre_attn.

Theorem m_gemma4_moe_stack_has_dim : forall d k p rope caches x,
  Forall (moe_layer_ok d) (mm_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (moe_block k m_gemma4_glu m_gemma4_pre_attn rope) (mm_layers p))
                           caches x)).
Proof. intros. apply moe_stack_has_dim; assumption. Qed.

Theorem m_gemma4_moe_logits_length : forall k p rope caches x,
  length (fst (moe_step k m_gemma4_glu m_gemma4_pre_attn p rope caches x))
  = length (qten_rows (mm_head p)).
Proof. intros. apply moe_step_logits_length. Qed.

(* The selected experts are distinct and inside the expert count. *)
Theorem m_gemma4_moe_selection : forall d l xr,
  moe_layer_ok d l ->
  NoDup (moe_ids (ml_moe l) xr) /\
  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\
  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.
Proof. exact moe_layer_selection. Qed.

(* Loader weight normalization with no expert_weights_norm key. *)
Theorem m_gemma4_moe_norm_weights : forall router_scale,
  loader_moe_norm_weights ARCH_GEMMA4 false false router_scale
  = orb false router_scale.
Proof. intros []; reflexivity. Qed.

(* The soft-cap keeps the logit count. *)
Theorem m_gemma4_softcap_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof. exact softcap_logits_length. Qed.

(* A layer with no KV weights reads the cache of an owner layer. *)
Theorem m_gemma4_shared_kv_src : forall n_kv_from_start l is_swa,
  2 <= n_kv_from_start ->
  n_kv_from_start <= l ->
  0 <= loader_kv_src_layer false (kv_shared_src n_kv_from_start is_swa) l < n_kv_from_start.
Proof. intros. apply shared_kv_src_is_owner; lia. Qed.
