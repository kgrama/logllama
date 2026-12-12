(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   openai_moe.v -- src/models/openai-moe.cpp

   Spec classes: moe.
   Source tokens: attn, attn_kv, attn_post_norm, attn_sinks, exps_b, ffn_swiglu_oai, gate_inp_b, moe, norm_rms, rope.
   Source features with no node in the spec graph: expert biases; router bias.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_moe ptlf_altup_ple ptlf_model_features.
Import ListNotations.

Open Scope Z_scope.

Definition m_openai_moe_cfg : model_cfg := mk_model_cfg ARCH_SWIGLU_CLAMPED false false.

Theorem m_openai_moe_flags :
  model_flags_of m_openai_moe_cfg = mk_model_flags false false false false false false false true.
Proof. reflexivity. Qed.

Definition m_openai_moe_opt : model_opt_settings := opt_settings_of true.

Theorem m_openai_moe_opt_eq :
  m_openai_moe_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_openai_moe_glu : glu_kind := dense_glu_kind (model_flags_of m_openai_moe_cfg).

Theorem m_openai_moe_glu_eq : m_openai_moe_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_openai_moe_src_ffn : src_ffn := SrcSwiGLUClamped.

(* Expert GLU: clamped SwiGLU, then ReGLU, then GeGLU, then SwiGLU. *)
Definition m_openai_moe_moe_glu (alpha limit : Z) : glu_kind :=
  moe_glu_kind (Some (alpha, limit)) (model_flags_of m_openai_moe_cfg).

Theorem m_openai_moe_moe_glu_eq : forall alpha limit, m_openai_moe_moe_glu alpha limit = GluSwiClamped alpha limit.
Proof. reflexivity. Qed.

Theorem m_openai_moe_moe_glu_vs_source : forall alpha limit, 
  glu_matches_src (m_openai_moe_moe_glu alpha limit) m_openai_moe_src_ffn = true.
Proof. reflexivity. Qed.

Theorem m_openai_moe_moe_zero_gate : forall alpha limit up,
  code_neg limit = false -> glu_fn (m_openai_moe_moe_glu alpha limit) 0 up = 0.
Proof. intros alpha limit up H. apply glu_fn_zero_gate. exact H. Qed.

(* The router reads the layer input when the flag is set. *)
Definition m_openai_moe_pre_attn : bool := mf_moe_pre_attn (model_flags_of m_openai_moe_cfg).

Theorem m_openai_moe_pre_attn_eq : m_openai_moe_pre_attn = false.
Proof. reflexivity. Qed.

Definition m_openai_moe_moe_step (alpha limit : Z) :=
  moe_step (m_openai_moe_moe_glu alpha limit) m_openai_moe_glu m_openai_moe_pre_attn.

Theorem m_openai_moe_moe_stack_has_dim : forall d k p rope caches x,
  Forall (moe_layer_ok d) (mm_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (moe_block k m_openai_moe_glu m_openai_moe_pre_attn rope) (mm_layers p))
                           caches x)).
Proof. intros. apply moe_stack_has_dim; assumption. Qed.

Theorem m_openai_moe_moe_logits_length : forall k p rope caches x,
  length (fst (moe_step k m_openai_moe_glu m_openai_moe_pre_attn p rope caches x))
  = length (qten_rows (mm_head p)).
Proof. intros. apply moe_step_logits_length. Qed.

(* The selected experts are distinct and inside the expert count. *)
Theorem m_openai_moe_moe_selection : forall d l xr,
  moe_layer_ok d l ->
  NoDup (moe_ids (ml_moe l) xr) /\
  length (moe_ids (ml_moe l) xr) = moe_used (ml_moe l) /\
  forall e, In e (moe_ids (ml_moe l) xr) -> (e < moe_E (ml_moe l))%nat.
Proof. exact moe_layer_selection. Qed.

(* Loader weight normalization with no expert_weights_norm key. *)
Theorem m_openai_moe_moe_norm_weights : forall router_scale,
  loader_moe_norm_weights ARCH_SWIGLU_CLAMPED false true router_scale
  = orb true router_scale.
Proof. intros []; reflexivity. Qed.

(* The sink score joins the softmax and its weight is dropped. *)
Theorem m_openai_moe_sink_softmax_length : forall sink scores,
  length (p16_sink_softmax sink scores) = length scores.
Proof. exact p16_sink_softmax_length. Qed.
