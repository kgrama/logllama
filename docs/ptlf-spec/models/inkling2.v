(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   inkling2.v -- src/models/inkling2.cpp

   Spec classes: moe.
   Source tokens: attn, attn_gate, embd_scale, ffn_other, moe, norm_rms, softcap.
   Source features with no node in the spec graph: attention output gate; an activation other than SiLU, GELU, ReLU.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_sandwich ptlf_model_moe.
Import ListNotations.

Open Scope Z_scope.

Definition m_inkling2_cfg : model_cfg := mk_model_cfg ARCH_OTHER false false.

Theorem m_inkling2_flags :
  model_flags_of m_inkling2_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_inkling2_opt : model_opt_settings := opt_settings_of true.

Theorem m_inkling2_opt_eq :
  m_inkling2_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_inkling2_glu : glu_kind := dense_glu_kind (model_flags_of m_inkling2_cfg).

Theorem m_inkling2_glu_eq : m_inkling2_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_inkling2_src_ffn : src_ffn := SrcOther.

(* Expert GLU: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)
Definition m_inkling2_moe_glu : glu_kind :=
  moe_glu_kind None (model_flags_of m_inkling2_cfg).

Theorem m_inkling2_moe_glu_eq : m_inkling2_moe_glu = GluSwi.
Proof. reflexivity. Qed.

Theorem m_inkling2_moe_glu_vs_source : 
  glu_matches_src (m_inkling2_moe_glu) m_inkling2_src_ffn = false.
Proof. reflexivity. Qed.

Theorem m_inkling2_moe_zero_gate : forall up, glu_fn m_inkling2_moe_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The router reads the layer input when the flag is set. *)
Definition m_inkling2_pre_attn : bool := mf_moe_pre_attn (model_flags_of m_inkling2_cfg).

Theorem m_inkling2_pre_attn_eq : m_inkling2_pre_attn = false.
Proof. reflexivity. Qed.

Definition m_inkling2_moe_step :=
  moe_step (m_inkling2_moe_glu) m_inkling2_glu m_inkling2_pre_attn.

Theorem m_inkling2_moe_stack_has_dim : forall d k p rope caches x,
  Forall (moe_layer_ok d) (mm_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (moe_block k m_inkling2_glu m_inkling2_pre_attn rope) (mm_layers p))
                           caches x)).
Proof. intros. apply moe_stack_has_dim; assumption. Qed.

Theorem m_inkling2_moe_logits_length : forall k p rope caches x,
  length (fst (moe_step k m_inkling2_glu m_inkling2_pre_attn p rope caches x))
  = length (qten_rows (mm_head p)).
Proof. intros. apply moe_step_logits_length. Qed.

(* The selected experts are distinct and inside the expert count. *)
Theorem m_inkling2_moe_selection : forall d l xr,
  moe_layer_ok d l ->
  NoDup (moe_ids (ml_moe l) xr) /\
  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\
  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.
Proof. exact moe_layer_selection. Qed.

(* Loader weight normalization with no expert_weights_norm key. *)
Theorem m_inkling2_moe_norm_weights : forall router_scale,
  loader_moe_norm_weights ARCH_OTHER false false router_scale
  = orb false router_scale.
Proof. intros []; reflexivity. Qed.

(* The soft-cap keeps the logit count. *)
Theorem m_inkling2_softcap_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof. exact softcap_logits_length. Qed.
