(* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 *)
(* Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF. *)
(* Written by gen_models.py from model_tokens.tsv.  Do not edit. *)
(*
   dflash.v -- src/models/dflash.cpp

   Spec classes: sandwich.
   Source tokens: attn, attn_kv, attn_post_norm, attn_sinks, build_ffn, embd_scale, ffn_gelu, ffn_par, ffn_post_norm, ffn_silu, ffn_swiglu_oai, norm_rms, out_scale, qk_norm, rope, softcap.
   Source features with no node in the spec graph: layer output scale; query and key norm.
   The token list comes from a text search of the source.  No theorem
   links these definitions to the C graph builder.
*)

From Stdlib Require Import List ZArith Bool Lia.
From PTLF Require Import ptlf16 ptlf_quant ptlf_ops ptlf_graph_ffn ptlf_graph_attn ptlf_loader ptlf_model_common ptlf_model_dense ptlf_model_sandwich ptlf_altup_ple ptlf_model_features.
Import ListNotations.

Open Scope Z_scope.

Definition m_dflash_cfg : model_cfg := mk_model_cfg ARCH_OTHER false false.

Theorem m_dflash_flags :
  model_flags_of m_dflash_cfg = mk_model_flags false false false false false false false false.
Proof. reflexivity. Qed.

Definition m_dflash_opt : model_opt_settings := opt_settings_of true.

Theorem m_dflash_opt_eq :
  m_dflash_opt = mk_model_opt_settings 7 8 1 16 false.
Proof. reflexivity. Qed.

Definition m_dflash_glu : glu_kind := dense_glu_kind (model_flags_of m_dflash_cfg).

Theorem m_dflash_glu_eq : m_dflash_glu = GluSwi.
Proof. reflexivity. Qed.

(* The gated feed-forward of the model source. *)
Definition m_dflash_src_ffn : src_ffn := SrcOther.

(* Whether the loader GLU kind is the kind of the model source. *)
Theorem m_dflash_glu_vs_source : glu_matches_src m_dflash_glu m_dflash_src_ffn = false.
Proof. reflexivity. Qed.

Theorem m_dflash_zero_gate : forall up, glu_fn m_dflash_glu 0 up = 0.
Proof. intro up. apply glu_fn_zero_gate. exact I. Qed.

(* The loader sets the embedding scale from the flags. *)
Definition m_dflash_scale_embd : bool := mf_embd_scale (model_flags_of m_dflash_cfg).

Theorem m_dflash_scale_embd_eq : m_dflash_scale_embd = false.
Proof. reflexivity. Qed.

Definition m_dflash_step := sandwich_step m_dflash_glu.

Theorem m_dflash_stack_has_dim : forall d p rope caches x,
  Forall (sandwich_layer_ok d) (gp_layers p) ->
  m7_has_dim d x ->
  m7_has_dim d (fst (stack (map (sandwich_glu_block m_dflash_glu rope) (gp_layers p)) caches
                           (sandwich_embed p x))).
Proof. intros. apply sandwich_stack_has_dim; assumption. Qed.

Theorem m_dflash_logits_length : forall p rope caches x,
  length (fst (m_dflash_step p rope caches x)) = length (qten_rows (gp_head p)).
Proof. intros. apply sandwich_step_logits_length. Qed.

Theorem m_dflash_cache_grow : forall rope l cache x,
  length (at_heads (sl_attn l)) = length cache ->
  map (@length kv_entry) (snd (sandwich_glu_block m_dflash_glu rope l cache x))
  = map (fun c => S (length c)) cache.
Proof. intros. apply sandwich_block_cache_grow. assumption. Qed.

(* The sink score joins the softmax and its weight is dropped. *)
Theorem m_dflash_sink_softmax_length : forall sink scores,
  length (p16_sink_softmax sink scores) = length scores.
Proof. exact p16_sink_softmax_length. Qed.

(* The soft-cap keeps the logit count. *)
Theorem m_dflash_softcap_length : forall cap logits,
  length (softcap_logits cap logits) = length logits.
Proof. exact softcap_logits_length. Qed.
